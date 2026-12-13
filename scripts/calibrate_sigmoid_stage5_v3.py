import csv
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import joblib

from scipy.sparse import load_npz
from scipy.optimize import minimize
from scipy.special import expit

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score
)

PROJECT = Path(__file__).resolve().parents[1]

BASE = PROJECT / "artifacts/feature_engineering/model_b_v3"

ROOT = PROJECT / "artifacts/model_training/model_b_v3"

FINAL = ROOT / "final_model"

OUT = PROJECT / "artifacts/calibration/model_b_v3/sigmoid"

OUT.mkdir(parents=True, exist_ok=True)

print("PhishGuard B3-ACI-QD")
print("Stage 5 - Sigmoid Calibration V3")

EXPECTED_MODEL_HASH = (
    "a1df4167e5d4d31e765bd9691ac7a7373"
    "7559b7700d400bb91bf4ce3928d9952"
)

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
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# 1. Verify frozen Stage 4

print("\n[1/8] Verifying frozen Stage 4...",
      flush=True)

report = read_json(
    FINAL / "stage4_final_report.json"
)

assert report["status"] == "STAGE_4_FINALIZED"

manifest = read_json(
    FINAL / "final_manifest.json"
)

for name, info in manifest.items():

    path = FINAL / name

    assert path.is_file()
    assert sha256(path) == info["sha256"]

model_path = FINAL / "final_linear_svm.joblib"

assert sha256(model_path) == EXPECTED_MODEL_HASH

config = read_json(
    FINAL / "final_model_config.json"
)

assert config["selected_candidate"] == "baseline"

assert config["model_sha256"] == EXPECTED_MODEL_HASH

assert all(
    v == 1.0
    for v in config["feature_weights"].values()
)

print("FROZEN_MODEL_VERIFIED")

# 2. Locate dedicated Sigmoid split

print("\n[2/8] Locating Sigmoid Calibration split...")

matches = [
    p for p in BASE.iterdir()
    if p.is_file()
    and "sigmoid" in p.name.lower()
    and p.name.lower().endswith("_features.npz")
]

assert len(matches) == 1, (
    f"Expected one Sigmoid feature file: {matches}"
)

feature_path = matches[0]

label_path = feature_path.with_name(
    feature_path.name.replace(
        "_features.npz",
        "_labels.npy"
    )
)

assert label_path.is_file()

# Verify original input hashes

raw = (ROOT / "input_hashes_before.csv").read_bytes()

if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
    text = raw.decode("utf-16")
else:
    text = raw.decode("utf-8-sig")

hash_records = {
    Path(r["Path"]).resolve(): r["Hash"].lower()
    for r in csv.DictReader(text.splitlines())
}

for path in [feature_path, label_path]:

    assert path.resolve() in hash_records

    assert sha256(path) == hash_records[
        path.resolve()
    ]

print("Sigmoid features:", feature_path.name)
print("Sigmoid labels:", label_path.name)
print("SIGMOID_INPUT_INTEGRITY_PASSED")

# 3. Load Sigmoid data only

print("\n[3/8] Loading calibration data...",
      flush=True)

X = load_npz(feature_path)

y = np.load(
    label_path,
    allow_pickle=False
)

assert X.shape == (77458, 6652241)
assert y.shape == (77458,)
assert X.format == "csr"

assert np.isfinite(X.data).all()
assert set(np.unique(y)) == {0, 1}

assert int(np.sum(y == 0)) == 40972
assert int(np.sum(y == 1)) == 36486

print("Samples:", len(y))
print("Legitimate:", int(np.sum(y == 0)))
print("Phishing:", int(np.sum(y == 1)))

# 4. Extract frozen SVM scores

print("\n[4/8] Extracting SVM decision scores...",
      flush=True)

model = joblib.load(model_path)

assert model.n_features_in_ == 6652241
assert np.array_equal(model.classes_, [0, 1])

scores = np.asarray(
    model.decision_function(X),
    dtype=np.float64
)

assert scores.shape == (77458,)
assert np.isfinite(scores).all()

del X
del model

print("Minimum score:", float(scores.min()))
print("Maximum score:", float(scores.max()))
print("Mean score:", float(scores.mean()))

# 5. Fit Sigmoid calibrator

print("\n[5/8] Fitting Sigmoid calibrator...",
      flush=True)

# P(phishing) = sigmoid(A * score + B)

mean_score = float(scores.mean())
std_score = float(scores.std())

assert std_score > 0

z = (scores - mean_score) / std_score

yf = y.astype(np.float64)

def objective(params):

    a, b = params

    logits = a * z + b

    loss = np.mean(
        np.logaddexp(0, logits)
        - yf * logits
    )

    error = expit(logits) - yf

    gradient = np.array([
        np.mean(error * z),
        np.mean(error)
    ])

    return float(loss), gradient

prior = float(yf.mean())

initial = np.array([
    0.0,
    np.log(prior / (1.0 - prior))
])

fit = minimize(
    objective,
    initial,
    method="L-BFGS-B",
    jac=True,
    options={
        "maxiter": 1000,
        "ftol": 1e-14,
        "gtol": 1e-9
    }
)

assert fit.success, str(fit.message)

gradient_norm = float(
    np.max(np.abs(fit.jac))
)

assert gradient_norm < 1e-6

a_std, b_std = fit.x

A = float(a_std / std_score)

B = float(
    b_std - a_std * mean_score / std_score
)

assert np.isfinite([A, B]).all()
assert A > 0, "Unexpected calibration slope"

probabilities = expit(A * scores + B)

assert np.isfinite(probabilities).all()
assert np.all(probabilities >= 0)
assert np.all(probabilities <= 1)

print("A:", A)
print("B:", B)
print("Converged:", bool(fit.success))
print("Iterations:", int(fit.nit))
print("Gradient norm:", gradient_norm)

# 6. Calculate risk scores and calibration metrics

print("\n[6/8] Evaluating calibration fit...")

risk_scores = probabilities * 100.0

def calibration_error(y_true, probs, bins=15):

    indices = np.minimum(
        (probs * bins).astype(int),
        bins - 1
    )

    ece = 0.0
    mce = 0.0
    details = []

    for i in range(bins):

        mask = indices == i
        count = int(mask.sum())

        if count == 0:
            continue

        confidence = float(
            probs[mask].mean()
        )

        observed = float(
            y_true[mask].mean()
        )

        gap = abs(confidence - observed)

        ece += count / len(y_true) * gap
        mce = max(mce, gap)

        details.append({
            "bin": i + 1,
            "lower": i / bins,
            "upper": (i + 1) / bins,
            "samples": count,
            "mean_probability": confidence,
            "observed_phishing_rate": observed,
            "absolute_gap": gap
        })

    return float(ece), float(mce), details

def evaluate(probs):

    ece, mce, bins = calibration_error(
        yf,
        probs,
        bins=15
    )

    return {
        "brier_score": float(
            brier_score_loss(yf, probs)
        ),
        "log_loss": float(
            log_loss(yf, probs, labels=[0, 1])
        ),
        "ECE_15_bins": ece,
        "MCE_15_bins": mce,
        "roc_auc": float(
            roc_auc_score(yf, probs)
        ),
        "average_precision": float(
            average_precision_score(yf, probs)
        ),
        "mean_probability": float(probs.mean()),
        "observed_phishing_rate": prior,
        "reliability_bins": bins
    }

# Naive sigmoid is only a comparison reference

naive_probabilities = expit(scores)

before = evaluate(naive_probabilities)

after = evaluate(probabilities)

metrics = {
    "evaluation_split": "sigmoid_calibration",
    "in_sample_calibration_metrics": True,
    "reference": "naive_sigmoid_of_svm_scores",
    "before_calibration": before,
    "after_calibration": after
}

print("\nCALIBRATION COMPARISON")

for name in [
    "brier_score",
    "log_loss",
    "ECE_15_bins",
    "MCE_15_bins",
    "roc_auc",
    "average_precision"
]:

    print(
        f"{name:24s} "
        f"Before={before[name]:.8f} "
        f"After={after[name]:.8f}"
    )

print("\nRisk score statistics")

print("Minimum:", float(risk_scores.min()))
print("Maximum:", float(risk_scores.max()))
print("Mean:", float(risk_scores.mean()))

# 7. Save calibrator and evidence

print("\n[7/8] Saving calibration artifacts...")

calibrator = {
    "project": "PhishGuard B3-ACI-QD",
    "architecture": "Model B V3",
    "stage": 5,
    "method": "Sigmoid Calibration",
    "optimizer": "L-BFGS-B",
    "objective": "Binary Log Loss",
    "formula": "P = sigmoid(A * score + B)",
    "A": A,
    "B": B,
    "positive_class": 1,
    "fit_samples": 77458,
    "legitimate_samples": 40972,
    "phishing_samples": 36486,
    "calibration_prior": prior,
    "risk_formula": "Risk = 100 * P",
    "risk_range": [0, 100],
    "thresholds_defined": False,
    "converged": bool(fit.success),
    "iterations": int(fit.nit),
    "gradient_norm": gradient_norm,
    "svm_model_sha256": EXPECTED_MODEL_HASH,
    "feature_file_sha256": sha256(feature_path),
    "label_file_sha256": sha256(label_path),
    "svm_retrained": False,
    "mondrian_used": False,
    "testing_used": False
}

save_json(
    OUT / "sigmoid_calibrator.json",
    calibrator
)

save_json(
    OUT / "calibration_metrics.json",
    metrics
)

save_json(
    OUT / "reliability_bins.json",
    after["reliability_bins"]
)

np.save(
    OUT / "svm_scores.npy",
    scores
)

np.save(
    OUT / "calibrated_probabilities.npy",
    probabilities
)

np.save(
    OUT / "risk_scores.npy",
    risk_scores
)

np.save(
    OUT / "calibration_labels.npy",
    y
)

# 8. Final integrity and report

print("\n[8/8] Final verification...")

assert sha256(model_path) == EXPECTED_MODEL_HASH

for name, info in manifest.items():

    assert sha256(
        FINAL / name
    ) == info["sha256"]

for path in [feature_path, label_path]:

    assert sha256(path) == hash_records[
        path.resolve()
    ]

saved = read_json(
    OUT / "sigmoid_calibrator.json"
)

reproduced = expit(
    saved["A"] * scores + saved["B"]
)

assert np.allclose(
    probabilities,
    reproduced,
    rtol=1e-12,
    atol=1e-12
)

final_report = {
    "project": "PhishGuard B3-ACI-QD",
    "architecture": "Model B V3",
    "stage": 5,
    "status": "READY_FOR_REVIEW",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "calibration_completed": True,
    "fit_split": "sigmoid_calibration",
    "calibration_samples": len(y),
    "svm_unchanged": True,
    "input_integrity_passed": True,
    "probability_reproduction_passed": True,
    "training_used": False,
    "validation_used": False,
    "mondrian_used": False,
    "testing_used": False,
    "metrics_are_in_sample": True,
    "limitations": [
        "Independent calibration evaluation is pending",
        "Probabilities depend on calibration distribution",
        "Deployment prevalence may differ",
        "Risk score is not a guarantee of URL safety",
        "Decision thresholds are not defined yet"
    ],
    "next_stage": "Mondrian Conformal Prediction"
}

save_json(
    OUT / "stage5_report.json",
    final_report
)

output_manifest = {}

for path in sorted(OUT.iterdir()):

    if path.is_file() and path.name != "manifest.json":

        output_manifest[path.name] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size
        }

save_json(
    OUT / "manifest.json",
    output_manifest
)

print("\nSVM_UNCHANGED")
print("INPUT_INTEGRITY_PASSED")
print("CALIBRATOR_REPRODUCTION_PASSED")
print("Mondrian used: False")
print("Testing used: False")

print("\nSTAGE_5_CALIBRATION_COMPLETED")
print("READY_FOR_REVIEW")