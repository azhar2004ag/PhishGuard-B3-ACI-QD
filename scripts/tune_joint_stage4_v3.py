import json
import time
import warnings
from pathlib import Path

import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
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
OUT = ROOT / "joint_tuning"

OUT.mkdir(parents=True, exist_ok=True)

print("PhishGuard B3-ACI-QD")
print("Stage 4 - Joint Hyperparameter Optimization V3")

schema = json.loads(
    (BASE / "feature_schema.json").read_text(
        encoding="utf-8"
    )
)

experiments = [
    ("joint_01", 0.5, 3.0, 0.5, 1.0),
    ("joint_02", 1.0, 3.0, 0.5, 1.0),
    ("joint_03", 2.0, 2.0, 0.5, 2.0),
    ("joint_04", 2.0, 3.0, 0.5, 2.0),
    ("joint_05", 1.0, 3.0, 0.5, 2.0),
    ("joint_06", 1.0, 2.0, 0.75, 2.0)
]

config = {
    "experiments": [list(e) for e in experiments],
    "algorithm": "LinearSVC",
    "loss": "squared_hinge",
    "penalty": "l2",
    "dual": True,
    "max_iter": 5000,
    "tol": 0.0001,
    "random_state": 42,
    "fit_split": "training",
    "selection_split": "validation"
}

def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )
    tmp.replace(path)

config_file = OUT / "joint_config.json"

if config_file.exists():
    assert json.loads(
        config_file.read_text(encoding="utf-8")
    ) == config
else:
    save_json(config_file, config)

print("Loading Training and Validation...", flush=True)

X = load_npz(BASE / "training_features.npz")
Xv = load_npz(BASE / "validation_features.npz")

y = np.load(BASE / "training_labels.npy")
yv = np.load(BASE / "validation_labels.npy")

assert X.shape == (480152, 6652241)
assert Xv.shape == (77468, 6652241)
assert y.shape == (480152,)
assert yv.shape == (77468,)
assert X.format == Xv.format == "csr"

results = []

previous = json.loads(
    (ROOT / "class_weight_tuning/class_weight_results.json")
    .read_text(encoding="utf-8")
)

reference = max(
    [r for r in previous if r["converged"]],
    key=lambda r: r["f1"]
)

reference = {
    **reference,
    "experiment": "previous_best",
    "loss": "squared_hinge",
    "model_path": str(
        ROOT / "class_weight_tuning" /
        f"model_weight_{reference['phishing_weight']}.joblib"
    )
}

assert Path(reference["model_path"]).is_file()

for i, experiment in enumerate(experiments, 1):

    name, c, phishing, char, structural = experiment

    model_path = OUT / f"{name}.joblib"
    result_path = OUT / f"{name}.json"

    if model_path.exists() and result_path.exists():
        saved = json.loads(
            result_path.read_text(encoding="utf-8")
        )
        results.append(saved)
        print(f"Skipping completed {name}")
        continue

    weights = {
        "word": 1.0,
        "character": char,
        "structural": structural,
        "entropy": 1.0,
        "brand": 1.0
    }

    print(f"\n[{i}/{len(experiments)}] {name}")
    print("C:", c)
    print("Phishing weight:", phishing)
    print("Feature weights:", weights, flush=True)

    start = time.perf_counter()

    scale = np.ones(
        schema["n_features"],
        dtype=np.float32
    )

    for block, weight in weights.items():
        offset = schema["blocks"][block]["offset"]
        size = schema["blocks"][block]["size"]

        scale[offset:offset + size] = weight

    Xt = X.copy()
    Vt = Xv.copy()

    Xt.data *= scale[Xt.indices]
    Vt.data *= scale[Vt.indices]

    del scale

    model = LinearSVC(
        C=c,
        penalty="l2",
        loss="squared_hinge",
        dual=True,
        max_iter=5000,
        tol=0.0001,
        random_state=42,
        class_weight={0: 1.0, 1: phishing}
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(Xt, y)

    converged = not any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    ) and model.n_iter_ < model.max_iter

    pred = model.predict(Vt)
    scores = model.decision_function(Vt)

    tn, fp, fn, tp = confusion_matrix(
        yv, pred, labels=[0, 1]
    ).ravel()

    fpr, tpr, _ = roc_curve(
        yv, scores, drop_intermediate=False
    )

    result = {
        "experiment": name,
        "loss": "squared_hinge",
        "C": c,
        "legitimate_weight": 1.0,
        "phishing_weight": phishing,
        "feature_weights": weights,
        "accuracy": float(accuracy_score(yv, pred)),
        "precision": float(precision_score(
            yv, pred, zero_division=0
        )),
        "recall": float(recall_score(yv, pred)),
        "f1": float(f1_score(yv, pred)),
        "roc_auc": float(roc_auc_score(yv, scores)),
        "average_precision": float(
            average_precision_score(yv, scores)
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
        "TP": int(tp),
        "iterations": int(model.n_iter_),
        "converged": bool(converged),
        "warnings": [str(w.message) for w in caught],
        "seconds": time.perf_counter() - start,
        "model_path": str(model_path),
        "testing_used": False,
        "calibration_used": False
    }

    tmp_model = model_path.with_suffix(".tmp")

    joblib.dump(model, tmp_model)
    tmp_model.replace(model_path)

    save_json(result_path, result)

    results.append(result)

    save_json(
        OUT / "joint_tuning_results.json",
        results
    )

    print(json.dumps(result, indent=2))

    del model, Xt, Vt

comparison = [reference] + results

valid = [
    r for r in comparison
    if r["converged"]
]

valid.sort(
    key=lambda r: r["f1"],
    reverse=True
)

save_json(
    OUT / "joint_comparison.json",
    comparison
)

print("\nFINAL JOINT COMPARISON")

for r in valid:

    print(
        f"{r['experiment']:16s} "
        f"ACC={r['accuracy']:.6f} "
        f"Recall={r['recall']:.6f} "
        f"F1={r['f1']:.6f} "
        f"FPR={r['FPR']:.6f} "
        f"FN={r['FN']} "
        f"FP={r['FP']}"
    )

best = valid[0]

save_json(
    OUT / "best_joint_candidate.json",
    best
)

print("\nBest candidate by F1:")
print(json.dumps(best, indent=2))

print("\nJOINT_TUNING_COMPLETED")
print("Waiting for final model selection.")