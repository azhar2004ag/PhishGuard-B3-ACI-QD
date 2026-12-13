import json
from pathlib import Path

import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve
)

PROJECT = Path(__file__).resolve().parents[1]

BASE = PROJECT / "artifacts/feature_engineering/model_b_v3"
ROOT = PROJECT / "artifacts/model_training/model_b_v3"
OUT = ROOT / "final_selection"

OUT.mkdir(parents=True, exist_ok=True)

print("PhishGuard B3-ACI-QD")
print("Stage 4 - Final Model Selection V3")

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )
    temp.replace(path)

schema = read_json(BASE / "feature_schema.json")

equal = {
    "word": 1.0,
    "character": 1.0,
    "structural": 1.0,
    "entropy": 1.0,
    "brand": 1.0
}

candidates = []
excluded = []

def add(name, path, weights, result):

    if not result["converged"]:
        excluded.append({
            "name": name,
            "reason": "Not converged"
        })
        return

    if not path.is_file():
        raise FileNotFoundError(path)

    candidates.append({
        "name": name,
        "path": path,
        "weights": weights
    })

# 1. Baseline

add(
    "baseline",
    ROOT / "baseline/baseline_linear_svm.joblib",
    equal,
    read_json(ROOT / "baseline/baseline_results.json")
)

# 2. C tuning

for r in read_json(
    ROOT / "c_tuning/c_tuning_results.json"
):
    c = r["C"]

    add(
        f"C_{c}",
        ROOT / "c_tuning" /
        f"linear_svm_C_{c}.joblib",
        equal,
        r
    )

# 3. Best saved feature-weight model

r = read_json(
    ROOT / "weight_tuning/best_weights.json"
)

add(
    "best_feature_weights",
    ROOT / "weight_tuning/best_weighted_model.joblib",
    r["weights"],
    r
)

# 4. Class weight models

for r in read_json(
    ROOT / "class_weight_tuning/class_weight_results.json"
):
    w = r["phishing_weight"]

    add(
        f"class_weight_{w}",
        ROOT / "class_weight_tuning" /
        f"model_weight_{w}.joblib",
        r["feature_weights"],
        r
    )

# 5. Original Hinge experiments

for r in read_json(
    ROOT / "loss_tuning/hinge_results.json"
):
    w = r["phishing_weight"]

    add(
        f"hinge_weight_{w}",
        ROOT / "loss_tuning" /
        f"hinge_weight_{w}.joblib",
        r["feature_weights"],
        r
    )

# 6. Hinge retry models

for r in read_json(
    ROOT / "hinge_retry/hinge_retry_results.json"
):
    c = r["C"]

    add(
        f"hinge_retry_C_{c}",
        ROOT / "hinge_retry" /
        f"hinge_C_{c}.joblib",
        r["feature_weights"],
        r
    )

# 7. Joint optimization

for r in read_json(
    ROOT / "joint_tuning/joint_tuning_results.json"
):
    name = r["experiment"]

    add(
        name,
        ROOT / "joint_tuning" /
        f"{name}.joblib",
        r["feature_weights"],
        r
    )

print("Eligible candidates:", len(candidates))
print("Excluded candidates:", excluded)

print("Loading Validation only...", flush=True)

X = load_npz(BASE / "validation_features.npz")
y = np.load(BASE / "validation_labels.npy")

assert X.shape == (77468, 6652241)
assert y.shape == (77468,)
assert X.format == "csr"
assert set(np.unique(y)) == {0, 1}

results = []

for i, candidate in enumerate(candidates, 1):

    name = candidate["name"]

    print(
        f"[{i}/{len(candidates)}] Evaluating {name}",
        flush=True
    )

    # Apply the original model's feature weights

    scale = np.ones(
        schema["n_features"],
        dtype=np.float32
    )

    for block, weight in candidate["weights"].items():

        start = schema["blocks"][block]["offset"]
        size = schema["blocks"][block]["size"]

        scale[start:start + size] = weight

    V = X.copy()

    V.data *= scale[V.indices]

    del scale

    model = joblib.load(candidate["path"])

    assert model.n_features_in_ == X.shape[1]
    assert np.array_equal(model.classes_, [0, 1])

    pred = model.predict(V)
    scores = model.decision_function(V)

    assert np.isfinite(scores).all()

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    fpr, tpr, _ = roc_curve(
        y,
        scores,
        drop_intermediate=False
    )

    result = {
        "name": name,
        "model_path": str(candidate["path"]),
        "feature_weights": candidate["weights"],
        "loss": model.loss,
        "C": float(model.C),
        "class_weight": model.class_weight,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(
            y, pred, zero_division=0
        )),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "FPR": float(fp / (fp + tn)),
        "FNR": float(fn / (fn + tp)),
        "TPR_at_FPR_0.01": float(
            tpr[fpr <= 0.01].max()
        ),
        "TPR_at_FPR_0.001": float(
            tpr[fpr <= 0.001].max()
        ),
        "TPR_at_FPR_0.0001": float(
            tpr[fpr <= 0.0001].max()
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    results.append(result)

    save_json(
        OUT / "all_candidates_results.json",
        results
    )

    del model, V, pred, scores

ranking = sorted(
    results,
    key=lambda r: r["f1"],
    reverse=True
)

criteria = [
    "accuracy",
    "f1",
    "recall",
    "roc_auc",
    "average_precision",
    "TPR_at_FPR_0.01",
    "TPR_at_FPR_0.001",
    "TPR_at_FPR_0.0001"
]

best_by_metric = {
    metric: max(results, key=lambda r: r[metric])
    for metric in criteria
}

save_json(
    OUT / "candidate_ranking.json",
    ranking
)

save_json(
    OUT / "best_by_metric.json",
    best_by_metric
)

save_json(
    OUT / "excluded_candidates.json",
    excluded
)

print("\nFINAL CANDIDATE RANKING")

for r in ranking:

    print(
        f"{r['name']:24s} "
        f"ACC={r['accuracy']:.6f} "
        f"F1={r['f1']:.6f} "
        f"Recall={r['recall']:.6f} "
        f"FPR={r['FPR']:.6f} "
        f"AUC={r['roc_auc']:.6f} "
        f"FN={r['FN']} "
        f"FP={r['FP']}"
    )

print("\nBEST MODEL BY EACH METRIC")

for metric, r in best_by_metric.items():

    print(
        f"{metric:24s} "
        f"{r['name']:24s} "
        f"{r[metric]:.6f}"
    )

save_json(
    OUT / "selection_status.json",
    {
        "status": "READY_FOR_FINAL_SELECTION",
        "evaluated_models": len(results),
        "excluded_models": excluded,
        "training_performed": False,
        "testing_used": False,
        "calibration_used": False,
        "final_model_approved": False
    }
)

print("\nFINAL_SELECTION_COMPARISON_COMPLETED")
print("Waiting for final approval.")