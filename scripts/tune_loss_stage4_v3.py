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
OUT = ROOT / "loss_tuning"

OUT.mkdir(parents=True, exist_ok=True)

print("PhishGuard B3-ACI-QD")
print("Stage 4 - Loss Function Optimization V3")

schema = json.loads(
    (BASE / "feature_schema.json").read_text(
        encoding="utf-8"
    )
)

weights = {
    "word": 1.0,
    "character": 0.5,
    "structural": 1.0,
    "entropy": 1.0,
    "brand": 1.0
}

values = [1.0, 1.25, 1.5, 2.0, 3.0]

config = {
    "C": 2.0,
    "feature_weights": weights,
    "phishing_class_weights": values,
    "loss": "hinge",
    "penalty": "l2",
    "dual": True,
    "max_iter": 5000,
    "tol": 0.0001,
    "random_state": 42,
    "fit_split": "training",
    "selection_split": "validation"
}

config_file = OUT / "loss_config.json"

if config_file.exists():
    assert json.loads(
        config_file.read_text(encoding="utf-8")
    ) == config
else:
    config_file.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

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

scale = np.ones(
    schema["n_features"],
    dtype=np.float32
)

for name, weight in weights.items():
    block = schema["blocks"][name]
    start = block["offset"]
    end = start + block["size"]
    scale[start:end] = weight

X.data *= scale[X.indices]
Xv.data *= scale[Xv.indices]

del scale

previous_file = (
    ROOT / "class_weight_tuning/class_weight_results.json"
)

previous_config = json.loads(
    (ROOT / "class_weight_tuning/class_weight_config.json")
    .read_text(encoding="utf-8")
)

assert previous_config == {
    **config, "loss": "squared_hinge"
}

previous = json.loads(
    previous_file.read_text(encoding="utf-8")
)

assert sorted(
    r["phishing_weight"] for r in previous
) == values

squared_results = [
    {**r, "loss": "squared_hinge"}
    for r in previous
]

results_file = OUT / "hinge_results.json"

if results_file.exists():
    results = json.loads(
        results_file.read_text(encoding="utf-8")
    )
else:
    results = []

for i, weight in enumerate(values, 1):

    model_file = OUT / f"hinge_weight_{weight}.joblib"

    if model_file.exists() and any(
        r["phishing_weight"] == weight
        for r in results
    ):
        print(f"Skipping completed weight {weight}")
        continue

    results = [
        r for r in results
        if r["phishing_weight"] != weight
    ]

    print(f"\n[{i}/{len(values)}] Hinge Loss")
    print("Phishing weight:", weight, flush=True)

    start = time.perf_counter()

    model = LinearSVC(
        C=2.0,
        penalty="l2",
        loss="hinge",
        dual=True,
        max_iter=5000,
        tol=0.0001,
        random_state=42,
        class_weight={0: 1.0, 1: weight}
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)

    converged = not any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    ) and model.n_iter_ < model.max_iter

    pred = model.predict(Xv)
    scores = model.decision_function(Xv)

    tn, fp, fn, tp = confusion_matrix(
        yv, pred, labels=[0, 1]
    ).ravel()

    fpr_curve, tpr_curve, _ = roc_curve(
        yv, scores, drop_intermediate=False
    )

    result = {
        "loss": "hinge",
        "C": 2.0,
        "legitimate_weight": 1.0,
        "phishing_weight": weight,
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
            tpr_curve[fpr_curve <= 0.01].max()
        ),
        "TPR_at_FPR_0.001": float(
            tpr_curve[fpr_curve <= 0.001].max()
        ),
        "TPR_at_FPR_0.0001": float(
            tpr_curve[fpr_curve <= 0.0001].max()
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "iterations": int(model.n_iter_),
        "converged": bool(converged),
        "warnings": [str(w.message) for w in caught],
        "seconds": time.perf_counter() - start,
        "testing_used": False,
        "calibration_used": False
    }

    tmp_model = OUT / f"hinge_weight_{weight}.tmp"

    joblib.dump(model, tmp_model)
    tmp_model.replace(model_file)

    results.append(result)

    tmp = OUT / "hinge_results.tmp"

    tmp.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    tmp.replace(results_file)

    print(json.dumps(result, indent=2))

    del model

comparison = squared_results + results

valid = [
    r for r in comparison
    if r["converged"]
]

valid.sort(key=lambda r: r["f1"], reverse=True)

(OUT / "loss_comparison.json").write_text(
    json.dumps(comparison, indent=2),
    encoding="utf-8"
)

print("\nFINAL LOSS COMPARISON")

for r in valid:
    print(
        f"Loss={r['loss']:14s} "
        f"Weight={r['phishing_weight']:4} "
        f"ACC={r['accuracy']:.6f} "
        f"Recall={r['recall']:.6f} "
        f"F1={r['f1']:.6f} "
        f"FPR={r['FPR']:.6f} "
        f"FN={r['FN']}"
    )

if not valid:
    raise SystemExit("No converged model.")

best = valid[0]

(OUT / "best_loss_candidate.json").write_text(
    json.dumps(best, indent=2),
    encoding="utf-8"
)

print("\nBest candidate by F1:")
print(json.dumps(best, indent=2))

print("\nLOSS_TUNING_COMPLETED")
print("Waiting for review.")