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

OUT = ROOT / "class_weight_tuning"
OUT.mkdir(parents=True, exist_ok=True)

print("PhishGuard B3-ACI-QD")
print("Stage 4 - Class Weight Optimization V3")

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

values = [1.0, 1.25, 1.5, 2.0, 3.0]

results_file = OUT / "class_weight_results.json"

config = {
    "C": 2.0,
    "feature_weights": weights,
    "phishing_class_weights": values,
    "loss": "squared_hinge",
    "penalty": "l2",
    "dual": True,
    "max_iter": 5000,
    "tol": 0.0001,
    "random_state": 42,
    "fit_split": "training",
    "selection_split": "validation"
}

config_file = OUT / "class_weight_config.json"

if config_file.exists():
    previous = json.loads(
        config_file.read_text(encoding="utf-8")
    )
    assert previous == config
else:
    config_file.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

if results_file.exists():
    results = json.loads(
        results_file.read_text(encoding="utf-8")
    )
else:
    results = []

for i, weight in enumerate(values, 1):

    model_file = OUT / f"model_weight_{weight}.joblib"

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

    print(f"\n[{i}/{len(values)}]")
    print("Legitimate weight: 1.0")
    print("Phishing weight:", weight, flush=True)

    start = time.perf_counter()

    model = LinearSVC(
        C=2.0,
        penalty="l2",
        loss="squared_hinge",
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
        "legitimate_weight": 1.0,
        "phishing_weight": weight,
        "C": 2.0,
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

    temporary_model = OUT / f"model_weight_{weight}.tmp"

    joblib.dump(model, temporary_model)
    temporary_model.replace(model_file)

    results.append(result)

    temporary = OUT / "class_weight_results.tmp"

    temporary.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    temporary.replace(results_file)

    print(json.dumps(result, indent=2))

    del model

valid = [
    r for r in results
    if r["converged"]
]

if valid:
    best = max(valid, key=lambda r: r["f1"])

    (OUT / "best_class_weight.json").write_text(
        json.dumps(best, indent=2),
        encoding="utf-8"
    )

    print("\nBest candidate by F1:")
    print(json.dumps(best, indent=2))
else:
    raise SystemExit("No converged model. Review required.")

print("\nCLASS_WEIGHT_TUNING_COMPLETED")
print("Waiting for review.")