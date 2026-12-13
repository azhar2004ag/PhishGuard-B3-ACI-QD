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
    confusion_matrix
)

BASE = Path("artifacts/feature_engineering/model_b_v3")
OUT = Path("artifacts/model_training/model_b_v3/weight_tuning")
OUT.mkdir(parents=True, exist_ok=True)

schema = json.loads(
    (BASE / "feature_schema.json").read_text(encoding="utf-8")
)

blocks = schema["blocks"]
names = ["word", "character", "structural", "entropy", "brand"]

experiments = [
    ("equal",       [1, 1, 1, 1, 1]),
    ("word_up",     [2, 1, 1, 1, 1]),
    ("char_up",     [1, 2, 1, 1, 1]),
    ("struct_up",   [1, 1, 2, 1, 1]),
    ("entropy_up",  [1, 1, 1, 2, 1]),
    ("brand_up",    [1, 1, 1, 1, 2]),
    ("text_up",     [2, 2, 1, 1, 1]),
    ("numeric_up",  [1, 1, 2, 2, 2]),
    ("word_down",   [0.5, 1, 1, 1, 1]),
    ("char_down",   [1, 0.5, 1, 1, 1]),
    ("mixed",       [1, 1.5, 1.5, 1, 1])
]

print("PhishGuard B3-ACI-QD")
print("Stage 4 - Feature Weight Tuning V3")
print("Loading Training and Validation...")

X_train = load_npz(BASE / "training_features.npz").tocsr()
X_val = load_npz(BASE / "validation_features.npz").tocsr()

y_train = np.load(BASE / "training_labels.npy")
y_val = np.load(BASE / "validation_labels.npy")

assert X_train.shape == (480152, 6652241)
assert X_val.shape == (77468, 6652241)
assert len(y_train) == X_train.shape[0]
assert len(y_val) == X_val.shape[0]

results = []
best_f1 = -1.0

for i, (name, values) in enumerate(experiments, 1):

    start = time.perf_counter()
    weights = dict(zip(names, values))

    print(f"\n[{i}/{len(experiments)}] {name}")
    print(weights)

    scale = np.ones(
        schema["n_features"],
        dtype=np.float32
    )

    for block, weight in weights.items():
        offset = blocks[block]["offset"]
        size = blocks[block]["size"]
        scale[offset:offset + size] = weight

    Xt = X_train.copy()
    Xv = X_val.copy()

    Xt.data *= scale[Xt.indices]
    Xv.data *= scale[Xv.indices]

    model = LinearSVC(
        C=2.0,
        penalty="l2",
        loss="squared_hinge",
        dual=True,
        max_iter=5000,
        tol=0.0001,
        random_state=42,
        class_weight=None
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(Xt, y_train)

    converged = not any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    ) and model.n_iter_ < model.max_iter

    pred = model.predict(Xv)
    scores = model.decision_function(Xv)

    tn, fp, fn, tp = confusion_matrix(
        y_val, pred, labels=[0, 1]
    ).ravel()

    result = {
        "experiment": name,
        "C": 2.0,
        "weights": weights,
        "accuracy": float(accuracy_score(y_val, pred)),
        "precision": float(precision_score(y_val, pred)),
        "recall": float(recall_score(y_val, pred)),
        "f1": float(f1_score(y_val, pred)),
        "roc_auc": float(roc_auc_score(y_val, scores)),
        "FPR": float(fp / (fp + tn)),
        "FNR": float(fn / (fn + tp)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "iterations": int(model.n_iter_),
        "converged": bool(converged),
        "warnings": [str(w.message) for w in caught],
        "seconds": time.perf_counter() - start
    }

    results.append(result)

    print(json.dumps(result, indent=2))

    (OUT / "weight_tuning_results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    if converged and result["f1"] > best_f1:

        best_f1 = result["f1"]

        joblib.dump(
            model,
            OUT / "best_weighted_model.joblib"
        )

        (OUT / "best_weights.json").write_text(
            json.dumps(result, indent=2),
            encoding="utf-8"
        )

        np.save(OUT / "validation_predictions.npy", pred)
        np.save(OUT / "validation_scores.npy", scores)

    del Xt, Xv, scale, model

print("\nWEIGHT_TUNING_COMPLETED")
print("Best converged F1:", best_f1)
print("Waiting for review.")