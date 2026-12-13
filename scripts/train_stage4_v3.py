import json
import time
import warnings
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn
import joblib

from scipy.sparse import load_npz
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "artifacts/feature_engineering/model_b_v3"
OUT = ROOT / "artifacts/model_training/model_b_v3/baseline"

OUT.mkdir(parents=True, exist_ok=True)

if (OUT / "baseline_results.json").exists():
    raise SystemExit("Baseline results already exist.")

print("=" * 60)
print("PhishGuard B3-ACI-QD")
print("Stage 4 - Baseline Linear SVM V3")
print("=" * 60)

start = time.perf_counter()

print("[1/5] Loading Training and Validation...", flush=True)

X_train = load_npz(DATA / "training_features.npz")
y_train = np.load(DATA / "training_labels.npy")

X_val = load_npz(DATA / "validation_features.npz")
y_val = np.load(DATA / "validation_labels.npy")

assert X_train.shape == (480152, 6652241)
assert X_val.shape == (77468, 6652241)
assert y_train.shape == (480152,)
assert y_val.shape == (77468,)
assert X_train.format == "csr"
assert X_val.format == "csr"
assert np.isfinite(X_train.data).all()
assert np.isfinite(X_val.data).all()
assert set(np.unique(y_train)) == {0, 1}
assert set(np.unique(y_val)) == {0, 1}

print("Training:", X_train.shape)
print("Validation:", X_val.shape)

config = {
    "C": 1.0,
    "penalty": "l2",
    "loss": "squared_hinge",
    "dual": True,
    "max_iter": 5000,
    "tol": 0.0001,
    "random_state": 42,
    "class_weight": None
}

settings = {
    "algorithm": "LinearSVC",
    "parameters": config,
    "feature_weights": {
        "word": 1.0,
        "character": 1.0,
        "structural": 1.0,
        "entropy": 1.0,
        "brand": 1.0
    },
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "sklearn": sklearn.__version__,
    "joblib": joblib.__version__,
    "fit_split": "training",
    "evaluation_split": "validation"
}

with open(OUT / "baseline_config.json", "w") as f:
    json.dump(settings, f, indent=4)

print("[2/5] Training Linear SVM...", flush=True)

model = LinearSVC(**config)

train_start = time.perf_counter()

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ConvergenceWarning)
    model.fit(X_train, y_train)

train_time = time.perf_counter() - train_start

converged = not any(
    issubclass(w.category, ConvergenceWarning)
    for w in caught
)

print("Training seconds:", train_time)
print("Iterations:", model.n_iter_)
print("Converged:", converged)

print("[3/5] Evaluating Validation...", flush=True)

pred = model.predict(X_val)
scores = model.decision_function(X_val)

tn, fp, fn, tp = confusion_matrix(
    y_val, pred, labels=[0, 1]
).ravel()

results = {
    "status": (
        "BASELINE_COMPLETED"
        if converged else
        "BASELINE_CONVERGENCE_REVIEW_REQUIRED"
    ),
    "training_samples": int(X_train.shape[0]),
    "validation_samples": int(X_val.shape[0]),
    "features": int(X_train.shape[1]),
    "accuracy": float(accuracy_score(y_val, pred)),
    "precision": float(precision_score(y_val, pred, zero_division=0)),
    "recall": float(recall_score(y_val, pred, zero_division=0)),
    "f1": float(f1_score(y_val, pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_val, scores)),
    "average_precision": float(average_precision_score(y_val, scores)),
    "specificity": float(tn / (tn + fp)),
    "false_positive_rate": float(fp / (fp + tn)),
    "false_negative_rate": float(fn / (fn + tp)),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp),
    "iterations": int(model.n_iter_),
    "converged": converged,
    "warnings": [str(w.message) for w in caught],
    "training_seconds": train_time,
    "testing_used": False,
    "calibration_used": False
}

print("[4/5] Saving baseline model...", flush=True)

joblib.dump(model, OUT / "baseline_linear_svm.joblib")

np.save(OUT / "validation_predictions.npy", pred)
np.save(OUT / "validation_scores.npy", scores)

results["total_seconds"] = time.perf_counter() - start

print("[5/5] Saving results...", flush=True)

with open(OUT / "baseline_results.json.tmp", "w") as f:
    json.dump(results, f, indent=4)

(OUT / "baseline_results.json.tmp").replace(
    OUT / "baseline_results.json"
)

print(json.dumps(results, indent=4))

print("=" * 60)
print(results["status"])
print("Waiting for review before hyperparameter tuning.")
print("=" * 60)