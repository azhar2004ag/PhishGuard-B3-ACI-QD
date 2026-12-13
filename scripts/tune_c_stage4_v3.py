import json
import time
import warnings
import numpy as np
import joblib

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

root = Path("artifacts")
p = root / "feature_engineering/model_b_v3"
out = root / "model_training/model_b_v3/c_tuning"
out.mkdir(parents=True, exist_ok=True)

print("Loading Training and Validation...")

X = load_npz(p / "training_features.npz")
y = np.load(p / "training_labels.npy")

Xv = load_npz(p / "validation_features.npz")
yv = np.load(p / "validation_labels.npy")

assert X.shape == (480152, 6652241)
assert Xv.shape == (77468, 6652241)
assert y.shape == (480152,)
assert yv.shape == (77468,)

values = [0.01, 0.1, 0.5, 1, 2, 5, 10]
results = []

for c in values:

    print(f"\nTraining C = {c}", flush=True)
    start = time.perf_counter()

    model = LinearSVC(
        C=c,
        penalty="l2",
        loss="squared_hinge",
        dual=True,
        max_iter=5000,
        tol=0.0001,
        random_state=42,
        class_weight=None
    )

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model.fit(X, y)

    converged = not any(
        issubclass(a.category, ConvergenceWarning)
        for a in w
    )

    pred = model.predict(Xv)
    scores = model.decision_function(Xv)

    tn, fp, fn, tp = confusion_matrix(
        yv, pred, labels=[0, 1]
    ).ravel()

    result = {
        "C": c,
        "accuracy": float(accuracy_score(yv, pred)),
        "precision": float(precision_score(
            yv, pred, zero_division=0)),
        "recall": float(recall_score(yv, pred)),
        "f1": float(f1_score(yv, pred)),
        "roc_auc": float(roc_auc_score(yv, scores)),
        "FPR": float(fp / (fp + tn)),
        "FNR": float(fn / (fn + tp)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "iterations": int(model.n_iter_),
        "converged": converged,
        "warnings": [str(a.message) for a in w],
        "seconds": time.perf_counter() - start
    }

    results.append(result)

    joblib.dump(model, out / f"linear_svm_C_{c}.joblib")

    with open(out / "c_tuning_results.json",
              "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(result, indent=2))

print("\nC_TUNING_COMPLETED")
print("Waiting for review.")