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
OUT = PROJECT / "artifacts/model_training/model_b_v3/hinge_retry"

OUT.mkdir(parents=True, exist_ok=True)

print("PhishGuard B3-ACI-QD")
print("Stage 4 - Hinge Convergence Retry")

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

values = [0.1, 0.5]
results = []

for i, c in enumerate(values, 1):

    model_path = OUT / f"hinge_C_{c}.joblib"
    result_path = OUT / f"result_C_{c}.json"

    config = {
        "C": c,
        "penalty": "l2",
        "loss": "hinge",
        "dual": True,
        "max_iter": 5000,
        "tol": 0.001,
        "random_state": 42,
        "class_weight": {0: 1.0, 1: 1.0}
    }

    if model_path.exists() and result_path.exists():
        saved = json.loads(
            result_path.read_text(encoding="utf-8")
        )
        results.append(saved)
        print(f"Skipping completed C={c}")
        continue

    print(f"\n[{i}/{len(values)}] Hinge C={c}", flush=True)

    start = time.perf_counter()

    model = LinearSVC(**config)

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

    fpr, tpr, _ = roc_curve(
        yv, scores, drop_intermediate=False
    )

    result = {
        "C": c,
        "loss": "hinge",
        "parameters": config,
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
        "testing_used": False,
        "calibration_used": False
    }

    tmp_model = model_path.with_suffix(".tmp")
    joblib.dump(model, tmp_model)
    tmp_model.replace(model_path)

    tmp_result = result_path.with_suffix(".tmp")
    tmp_result.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )
    tmp_result.replace(result_path)

    results.append(result)

    print(json.dumps(result, indent=2))

    del model

(OUT / "hinge_retry_results.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

valid = [r for r in results if r["converged"]]

if valid:
    best = max(valid, key=lambda r: r["f1"])

    (OUT / "best_hinge_candidate.json").write_text(
        json.dumps(best, indent=2),
        encoding="utf-8"
    )

    print("\nBest converged Hinge candidate:")
    print(json.dumps(best, indent=2))
else:
    print("\nNo converged Hinge candidate.")

print("\nHINGE_RETRY_COMPLETED")
print("Waiting for review.")