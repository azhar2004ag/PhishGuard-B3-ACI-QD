import csv
import json
import hashlib
import shutil

from pathlib import Path
from datetime import datetime, timezone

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
OUT = ROOT / "final_model"

OUT.mkdir(parents=True, exist_ok=True)

print("PhishGuard B3-ACI-QD")
print("Stage 4 - Finalization V3")

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )

def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )
    tmp.replace(path)

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()

# 1. Verify frozen input fingerprints

print("\n[1/7] Verifying input SHA256 hashes...",
      flush=True)

hash_file = ROOT / "input_hashes_before.csv"

assert hash_file.is_file()

raw = hash_file.read_bytes()

if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
    text = raw.decode("utf-16")
else:
    text = raw.decode("utf-8-sig")

records = list(csv.DictReader(text.splitlines()))

assert len(records) > 0

mismatches = []
verified = 0
expected_paths = set()

for row in records:

    path = Path(row["Path"]).resolve()
    expected = row["Hash"].lower()

    expected_paths.add(path)

    if not path.is_file():
        mismatches.append({
            "path": str(path),
            "reason": "Missing file"
        })
        continue

    actual = sha256(path)

    if actual != expected:
        mismatches.append({
            "path": str(path),
            "expected": expected,
            "actual": actual
        })
    else:
        verified += 1

current_paths = {
    p.resolve()
    for p in BASE.rglob("*")
    if p.is_file()
    and not p.name.endswith(
        ("-wal", "-shm")
    )
}

unexpected = sorted(
    str(p)
    for p in current_paths - expected_paths
)

integrity = {
    "expected_files": len(records),
    "verified_files": verified,
    "mismatches": mismatches,
    "unexpected_files": unexpected,
    "passed": (
        verified == len(records)
        and not mismatches
        and not unexpected
    )
}

save_json(
    OUT / "input_integrity_report.json",
    integrity
)

assert integrity["passed"], (
    "Input integrity verification failed. "
    "Review input_integrity_report.json"
)

print("Verified files:", verified)
print("INPUT_INTEGRITY_PASSED")

# 2. Load selected model

print("\n[2/7] Loading selected Baseline model...",
      flush=True)

source_model = (
    ROOT / "baseline/baseline_linear_svm.joblib"
)

model = joblib.load(source_model)

assert model.n_features_in_ == 6652241
assert np.array_equal(model.classes_, [0, 1])

assert model.C == 1.0
assert model.loss == "squared_hinge"
assert model.penalty == "l2"
assert model.class_weight is None
assert model.dual is True
assert model.random_state == 42
assert model.n_iter_ < model.max_iter

assert np.isfinite(model.coef_).all()
assert np.isfinite(model.intercept_).all()

weights = {
    "word": 1.0,
    "character": 1.0,
    "structural": 1.0,
    "entropy": 1.0,
    "brand": 1.0
}

# 3. Reproduce validation results

print("\n[3/7] Reproducing Validation results...",
      flush=True)

X = load_npz(BASE / "validation_features.npz")

y = np.load(BASE / "validation_labels.npy")

assert X.shape == (77468, 6652241)
assert y.shape == (77468,)
assert X.format == "csr"

pred = model.predict(X)
scores = model.decision_function(X)

assert np.isfinite(scores).all()

tn, fp, fn, tp = confusion_matrix(
    y, pred, labels=[0, 1]
).ravel()

fpr, tpr, _ = roc_curve(
    y,
    scores,
    drop_intermediate=False
)

metrics = {
    "accuracy": float(
        accuracy_score(y, pred)
    ),
    "precision": float(
        precision_score(y, pred)
    ),
    "recall": float(
        recall_score(y, pred)
    ),
    "f1": float(
        f1_score(y, pred)
    ),
    "roc_auc": float(
        roc_auc_score(y, scores)
    ),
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

ranking = read_json(
    ROOT / "final_selection/all_candidates_results.json"
)

baseline = next(
    r for r in ranking
    if r["name"] == "baseline"
)

for key, value in metrics.items():

    assert np.isclose(
        value,
        baseline[key],
        rtol=1e-8,
        atol=1e-10
    ), f"Metric mismatch: {key}"

old_pred = np.load(
    ROOT / "baseline/validation_predictions.npy"
)

old_scores = np.load(
    ROOT / "baseline/validation_scores.npy"
)

assert np.array_equal(pred, old_pred)

assert np.allclose(
    scores,
    old_scores,
    rtol=1e-6,
    atol=1e-7
)

print(json.dumps(metrics, indent=2))
print("VALIDATION_REPRODUCTION_PASSED")

# 4. Review selection evidence

print("\n[4/7] Reviewing selection evidence...")

joint = next(
    r for r in ranking
    if r["name"] == "joint_01"
)

selection = {
    "selected_model": "baseline",
    "evaluated_saved_models": len(ranking),
    "selection_split": "validation",
    "selection_rationale": [
        "Highest observed ROC-AUC",
        "Highest observed Average Precision",
        "Lower default FPR than Joint 01",
        "Strong low-FPR ranking performance",
        "Suitable candidate for subsequent calibration"
    ],
    "limitations": [
        "Joint 01 has higher default F1 and Recall",
        "Other candidates lead at some low-FPR points",
        "Repeated validation tuning may introduce optimism",
        "No independent external Gold evaluation yet",
        "Low-FPR estimates require uncertainty analysis",
        "Final test performance remains unknown"
    ],
    "baseline_metrics": metrics,
    "joint_01_metrics": joint,
    "training_repeated": False,
    "testing_used_for_model_selection": False,
    "calibration_used": False
}

save_json(
    OUT / "selection_decision.json",
    selection
)

# 5. Freeze selected model and predictions

print("\n[5/7] Freezing final model...")

final_model = OUT / "final_linear_svm.joblib"

tmp_model = OUT / "final_linear_svm.tmp"

shutil.copy2(source_model, tmp_model)

assert sha256(source_model) == sha256(tmp_model)

tmp_model.replace(final_model)

np.save(
    OUT / "validation_predictions.npy",
    pred
)

np.save(
    OUT / "validation_scores.npy",
    scores
)

final_config = {
    "project": "PhishGuard B3-ACI-QD",
    "architecture": "Model B V3",
    "stage": 4,
    "model_name": "LinearSVC",
    "selected_candidate": "baseline",
    "model_parameters": model.get_params(),
    "feature_weights": weights,
    "feature_count": 6652241,
    "training_samples": 480152,
    "validation_samples": 77468,
    "dataset_total": 790103,
    "fit_split": "training",
    "selection_split": "validation",
    "classes": [0, 1],
    "positive_class": 1,
    "iterations": int(model.n_iter_),
    "model_sha256": sha256(final_model),
    "training_repeated": False,
    "testing_used": False,
    "calibration_used": False
}

save_json(
    OUT / "final_model_config.json",
    final_config
)

save_json(
    OUT / "final_validation_metrics.json",
    metrics
)

# 6. Preserve existing error analyses

print("\n[6/7] Preserving error analysis...")

for name in [
    "error_analysis_v3.json",
    "bias_analysis_v3.json"
]:

    source = ROOT / "baseline" / name

    assert source.is_file(), (
        f"Missing analysis: {source}"
    )

    target = OUT / name

    shutil.copy2(source, target)

    assert sha256(source) == sha256(target)

# 7. Final manifest

print("\n[7/7] Generating final manifest...")

report = {
    "project": "PhishGuard B3-ACI-QD",
    "architecture": "Model B V3",
    "stage": 4,
    "status": "STAGE_4_FINALIZED",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "selected_model": "baseline",
    "saved_candidates_evaluated": len(ranking),
    "input_integrity_passed": True,
    "validation_reproduction_passed": True,
    "previous_error_analysis_preserved": True,
    "model_frozen": True,
    "architecture_changed": False,
    "dataset_changed": False,
    "feature_engineering_changed": False,
    "training_repeated": False,
    "testing_used_for_evaluation": False,
    "testing_used_for_model_selection": False,
    "sigmoid_calibration_used": False,
    "mondrian_calibration_used": False,
    "validation_metrics": metrics,
    "remaining_validation_work": [
        "Extended shortcut and bias diagnostics",
        "Domain-cluster bootstrap uncertainty",
        "Independent external Gold evaluation",
        "Calibration quality evaluation",
        "ONNX parity verification"
    ],
    "next_stage": "Stage 5 - Sigmoid Calibration"
}

save_json(
    OUT / "stage4_final_report.json",
    report
)

manifest = {}

for path in sorted(OUT.iterdir()):

    if path.is_file() and path.name != "final_manifest.json":

        manifest[path.name] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size
        }

save_json(
    OUT / "final_manifest.json",
    manifest
)

print("\nFINAL MODEL:", final_model)
print("MODEL SHA256:", sha256(final_model))
print("Input files verified:", verified)
print("Selected model: Baseline Linear SVM")
print("Training repeated: False")
print("Testing used for evaluation: False")
print("Calibration used: False")

print("\nSTAGE_4_FINALIZED")
print("READY_FOR_STAGE_5")