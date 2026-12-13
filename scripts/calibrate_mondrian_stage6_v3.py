import csv
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import joblib

from scipy.sparse import load_npz
from scipy.special import expit

PROJECT = Path(__file__).resolve().parents[1]

BASE = PROJECT / "artifacts/feature_engineering/model_b_v3"

ROOT = PROJECT / "artifacts/model_training/model_b_v3"

FINAL = ROOT / "final_model"

SIGMOID = PROJECT / "artifacts/calibration/model_b_v3/sigmoid"

OUT = PROJECT / "artifacts/calibration/model_b_v3/mondrian"

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_MODEL_HASH = (
    "a1df4167e5d4d31e765bd9691ac7a7373"
    "7559b7700d400bb91bf4ce3928d9952"
)

print("PhishGuard B3-ACI-QD")
print("Stage 6A - Mondrian Conformal Prediction V3")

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

def verify_manifest(folder, filename):

    manifest = read_json(folder / filename)

    assert len(manifest) > 0

    for name, info in manifest.items():

        path = folder / name

        assert path.is_file(), name

        assert sha256(path) == info["sha256"], (
            f"Hash mismatch: {name}"
        )

    return len(manifest)

# 1. Verify previous stages

print("\n[1/9] Verifying frozen previous stages...",
      flush=True)

stage4 = read_json(
    FINAL / "stage4_final_report.json"
)

stage5 = read_json(
    SIGMOID / "stage5_report.json"
)

assert stage4["status"] == "STAGE_4_FINALIZED"

assert stage5["calibration_completed"] is True
assert stage5["svm_unchanged"] is True
assert stage5["mondrian_used"] is False
assert stage5["testing_used"] is False

verify_manifest(
    FINAL,
    "final_manifest.json"
)

verify_manifest(
    SIGMOID,
    "manifest.json"
)

model_path = FINAL / "final_linear_svm.joblib"

assert sha256(model_path) == EXPECTED_MODEL_HASH

calibrator_path = (
    SIGMOID / "sigmoid_calibrator.json"
)

calibrator = read_json(calibrator_path)

assert calibrator["svm_model_sha256"] == (
    EXPECTED_MODEL_HASH
)

assert calibrator["converged"] is True

A = float(calibrator["A"])
B = float(calibrator["B"])

assert np.isfinite([A, B]).all()
assert A > 0

calibrator_hash = sha256(calibrator_path)

print("SVM verified")
print("Sigmoid calibrator verified")
print("A:", A)
print("B:", B)

# 2. Locate independent Mondrian split

print("\n[2/9] Locating Mondrian split...")

matches = [
    p for p in BASE.iterdir()
    if p.is_file()
    and "mondrian" in p.name.lower()
    and p.name.lower().endswith("_features.npz")
]

assert len(matches) == 1, matches

feature_path = matches[0]

label_path = feature_path.with_name(
    feature_path.name.replace(
        "_features.npz",
        "_labels.npy"
    )
)

assert label_path.is_file()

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

print("Features:", feature_path.name)
print("Labels:", label_path.name)

print("MONDRIAN_INPUT_INTEGRITY_PASSED")

# 3. Load Mondrian Calibration only

print("\n[3/9] Loading Mondrian Calibration...",
      flush=True)

X = load_npz(feature_path)

y = np.load(
    label_path,
    allow_pickle=False
)

assert X.shape == (77532, 6652241)
assert y.shape == (77532,)
assert X.format == "csr"

assert np.isfinite(X.data).all()

assert set(np.unique(y)) == {0, 1}

n0 = int(np.sum(y == 0))
n1 = int(np.sum(y == 1))

assert n0 == 40917
assert n1 == 36615

print("Total samples:", len(y))
print("Legitimate:", n0)
print("Phishing:", n1)

# 4. Generate calibrated probabilities

print("\n[4/9] Generating calibrated probabilities...",
      flush=True)

model = joblib.load(model_path)

assert model.n_features_in_ == 6652241

assert np.array_equal(
    model.classes_,
    [0, 1]
)

scores = np.asarray(
    model.decision_function(X),
    dtype=np.float64
)

assert scores.shape == (77532,)
assert np.isfinite(scores).all()

logits = A * scores + B

p1 = expit(logits)
p0 = expit(-logits)

assert np.isfinite(p0).all()
assert np.isfinite(p1).all()

assert np.allclose(
    p0 + p1,
    1.0,
    atol=1e-12
)

del X
del model

print("Mean phishing probability:", float(p1.mean()))

# 5. Class-conditional nonconformity

print("\n[5/9] Building class-specific scores...")

# Nonconformity = 1 - P(true class)
#
# Class 0: nonconformity = P(class 1)
# Class 1: nonconformity = P(class 0)

cal0 = np.sort(
    p1[y == 0]
)

cal1 = np.sort(
    p0[y == 1]
)

assert cal0.shape == (40917,)
assert cal1.shape == (36615,)

for arr in [cal0, cal1]:

    assert np.isfinite(arr).all()

    assert np.all(arr >= 0)
    assert np.all(arr <= 1)

    assert np.all(np.diff(arr) >= 0)

def describe(arr):

    return {
        "samples": len(arr),
        "minimum": float(arr.min()),
        "maximum": float(arr.max()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "q90": float(np.quantile(arr, 0.90)),
        "q95": float(np.quantile(arr, 0.95)),
        "q99": float(np.quantile(arr, 0.99))
    }

print("Class 0 nonconformity:")
print(json.dumps(describe(cal0), indent=2))

print("Class 1 nonconformity:")
print(json.dumps(describe(cal1), indent=2))

# 6. Implement conformal p-values

print("\n[6/9] Verifying conformal p-value logic...")

def conformal_pvalue(calibration_scores, candidate_scores):

    n = len(calibration_scores)

    indices = np.searchsorted(
        calibration_scores,
        candidate_scores,
        side="left"
    )

    return (
        1.0 + n - indices
    ) / (n + 1.0)

def prediction_set(pvalue0, pvalue1, alpha):

    return [
        label
        for label, pv in [
            (0, pvalue0),
            (1, pvalue1)
        ]
        if pv > alpha
    ]

# Mathematical unit tests, not URL samples

toy = np.array([
    0.1, 0.2, 0.2, 0.8
])

assert np.isclose(
    conformal_pvalue(toy, 0.2),
    0.8
)

assert np.isclose(
    conformal_pvalue(toy, 0.9),
    0.2
)

assert np.isclose(
    conformal_pvalue(toy, 0.0),
    1.0
)

assert prediction_set(
    0.9, 0.01, 0.05
) == [0]

assert prediction_set(
    0.01, 0.9, 0.05
) == [1]

assert prediction_set(
    0.9, 0.9, 0.05
) == [0, 1]

assert prediction_set(
    0.01, 0.01, 0.05
) == []

assert prediction_set(
    0.05, 0.9, 0.05
) == [1]

print("CONFORMAL_UNIT_TESTS_PASSED")

# 7. Calibration-only leave-one-out diagnostics

print("\n[7/9] Computing internal diagnostics...")

pv0 = conformal_pvalue(cal0, p1)
pv1 = conformal_pvalue(cal1, p0)

# Remove each observation from its own
# class reference for internal diagnostics.

mask0 = y == 0
mask1 = y == 1

pv0[mask0] = (
    n0 - np.searchsorted(
        cal0, p1[mask0], side="left"
    )
) / n0

pv1[mask1] = (
    n1 - np.searchsorted(
        cal1, p0[mask1], side="left"
    )
) / n1

assert np.all((pv0 > 0) & (pv0 <= 1))
assert np.all((pv1 > 0) & (pv1 <= 1))

alpha_levels = [
    0.01,
    0.05,
    0.10
]

diagnostics = []

for alpha in alpha_levels:

    include0 = pv0 > alpha
    include1 = pv1 > alpha

    covered = np.where(
        y == 0,
        include0,
        include1
    )

    only0 = int(np.sum(
        include0 & ~include1
    ))

    only1 = int(np.sum(
        ~include0 & include1
    ))

    both = int(np.sum(
        include0 & include1
    ))

    empty = int(np.sum(
        ~include0 & ~include1
    ))

    assert (
        only0 + only1 + both + empty
    ) == len(y)

    result = {
        "alpha": alpha,
        "nominal_coverage": 1.0 - alpha,
        "internal_loo_coverage": float(
            covered.mean()
        ),
        "class_0_coverage": float(
            covered[mask0].mean()
        ),
        "class_1_coverage": float(
            covered[mask1].mean()
        ),
        "singleton_legitimate": only0,
        "singleton_phishing": only1,
        "both_classes": both,
        "empty_set": empty,
        "singleton_rate": (
            only0 + only1
        ) / len(y),
        "ambiguity_rate": both / len(y),
        "empty_rate": empty / len(y),
        "average_set_size": (
            only0 + only1 + 2 * both
        ) / len(y)
    }

    diagnostics.append(result)

    print(json.dumps(result, indent=2))

# 8. Save calibration artifacts

print("\n[8/9] Saving Mondrian artifacts...")

np.save(
    OUT / "nonconformity_class_0.npy",
    cal0
)

np.save(
    OUT / "nonconformity_class_1.npy",
    cal1
)

np.save(
    OUT / "svm_scores.npy",
    scores
)

np.save(
    OUT / "phishing_probabilities.npy",
    p1
)

np.save(
    OUT / "calibration_labels.npy",
    y
)

np.save(
    OUT / "loo_pvalues_class_0.npy",
    pv0
)

np.save(
    OUT / "loo_pvalues_class_1.npy",
    pv1
)

config = {
    "project": "PhishGuard B3-ACI-QD",
    "architecture": "Model B V3",
    "stage": "6A",
    "method": "Mondrian Split Conformal",
    "partition": "class_label",
    "nonconformity": "1 - P(candidate_class)",
    "pvalue_formula": "(1 + count(cal >= score)) / (n + 1)",
    "tie_handling": "conservative_greater_equal",
    "prediction_set_rule": "pvalue > alpha",
    "class_0_samples": n0,
    "class_1_samples": n1,
    "total_samples": len(y),
    "diagnostic_alpha_levels": alpha_levels,
    "operational_alpha_selected": False,
    "svm_model_sha256": EXPECTED_MODEL_HASH,
    "sigmoid_calibrator_sha256": calibrator_hash,
    "feature_file_sha256": sha256(feature_path),
    "label_file_sha256": sha256(label_path),
    "sigmoid_A": A,
    "sigmoid_B": B,
    "aci_enabled": False,
    "testing_used": False
}

save_json(
    OUT / "mondrian_config.json",
    config
)

save_json(
    OUT / "nonconformity_statistics.json",
    {
        "class_0": describe(cal0),
        "class_1": describe(cal1)
    }
)

save_json(
    OUT / "mondrian_diagnostics.json",
    {
        "evaluation": "calibration_leave_one_out",
        "independent_evaluation": False,
        "results": diagnostics
    }
)

# 9. Final integrity verification

print("\n[9/9] Final integrity verification...")

assert sha256(model_path) == EXPECTED_MODEL_HASH

assert sha256(calibrator_path) == calibrator_hash

verify_manifest(
    FINAL,
    "final_manifest.json"
)

verify_manifest(
    SIGMOID,
    "manifest.json"
)

for path in [feature_path, label_path]:

    assert sha256(path) == hash_records[
        path.resolve()
    ]

saved0 = np.load(
    OUT / "nonconformity_class_0.npy",
    allow_pickle=False
)

saved1 = np.load(
    OUT / "nonconformity_class_1.npy",
    allow_pickle=False
)

assert np.array_equal(saved0, cal0)
assert np.array_equal(saved1, cal1)

report = {
    "project": "PhishGuard B3-ACI-QD",
    "architecture": "Model B V3",
    "stage": "6A",
    "status": "READY_FOR_REVIEW",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "mondrian_calibration_completed": True,
    "samples": len(y),
    "class_0_samples": n0,
    "class_1_samples": n1,
    "input_integrity_passed": True,
    "unit_tests_passed": True,
    "artifact_reproduction_passed": True,
    "svm_unchanged": True,
    "sigmoid_unchanged": True,
    "training_repeated": False,
    "testing_used": False,
    "aci_enabled": False,
    "operational_alpha_selected": False,
    "limitations": [
        "Diagnostics are not independent evaluation",
        "Class-conditional validity requires exchangeability",
        "Domain dependence may affect theoretical coverage",
        "Distribution shift may reduce coverage",
        "Dataset labels may contain errors",
        "Independent test coverage remains unknown"
    ],
    "next_stage": "Stage 6B - Adaptive Conformal Inference"
}

save_json(
    OUT / "stage6a_report.json",
    report
)

manifest = {}

for path in sorted(OUT.iterdir()):

    if path.is_file() and path.name != "manifest.json":

        manifest[path.name] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size
        }

save_json(
    OUT / "manifest.json",
    manifest
)

print("\nSVM_UNCHANGED")
print("SIGMOID_UNCHANGED")
print("INPUT_INTEGRITY_PASSED")
print("MONDRIAN_REPRODUCTION_PASSED")
print("Testing used: False")
print("ACI enabled: False")

print("\nSTAGE_6A_MONDRIAN_COMPLETED")
print("READY_FOR_REVIEW")