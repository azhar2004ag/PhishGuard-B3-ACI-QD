import csv
import json
import hashlib

from pathlib import Path

import numpy as np
from scipy.special import expit

PROJECT = Path(__file__).resolve().parents[1]

BASE = PROJECT / "artifacts/feature_engineering/model_b_v3"

ROOT = PROJECT / "artifacts/model_training/model_b_v3"

FINAL = ROOT / "final_model"

CAL = PROJECT / "artifacts/calibration/model_b_v3"

SIGMOID = CAL / "sigmoid"
MONDRIAN = CAL / "mondrian"
ACI = CAL / "aci"

DEFENSE = PROJECT / "artifacts/query_defense/model_b_v3"

DECISION = PROJECT / "artifacts/decision_system/model_b_v3"

OUT = DECISION / "threshold_review"

OUT.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [10.0, 5.0, 1.0]

ALPHA = 0.05
HIGH_RISK = 90.0

EXPECTED_MODEL_HASH = (
    "a1df4167e5d4d31e765bd9691ac7a7373"
    "7559b7700d400bb91bf4ce3928d9952"
)

print("PhishGuard B3-ACI-QD")
print("Stage 8 - Decision Threshold Review V3")

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )

def save_json(path, data):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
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

    assert manifest

    for name, info in manifest.items():

        path = folder / name

        assert path.is_file(), name

        assert sha256(path) == info["sha256"], (
            f"Hash mismatch: {name}"
        )

def verify_all():

    verify_manifest(
        FINAL,
        "final_manifest.json"
    )

    for folder in [
        SIGMOID,
        MONDRIAN,
        ACI,
        DEFENSE,
        DECISION
    ]:

        verify_manifest(
            folder,
            "manifest.json"
        )

    assert sha256(
        FINAL / "final_linear_svm.joblib"
    ) == EXPECTED_MODEL_HASH

    config = read_json(
        DECISION / "decision_config.json"
    )

    assert config["alpha"] == ALPHA

    assert config[
        "high_risk_threshold"
    ] == HIGH_RISK

    assert config[
        "low_risk_threshold"
    ] == 10.0

    assert config["testing_used"] is False

    assert config[
        "implementation_sha256"
    ] == sha256(
        PROJECT / "scripts/build_decision_stage8_v3.py"
    )

# 1. Integrity verification

print("\n[1/6] Verifying frozen artifacts...")

verify_all()

print("FROZEN_ARTIFACTS_VERIFIED")

# 2. Load Validation only

print("\n[2/6] Loading Validation data...")

label_path = BASE / "validation_labels.npy"

raw = (
    ROOT / "input_hashes_before.csv"
).read_bytes()

if raw.startswith(
    (b"\xff\xfe", b"\xfe\xff")
):

    text = raw.decode("utf-16")

else:

    text = raw.decode("utf-8-sig")

hashes = {
    Path(r["Path"]).resolve():
        r["Hash"].lower()
    for r in csv.DictReader(
        text.splitlines()
    )
}

assert sha256(label_path) == hashes[
    label_path.resolve()
]

y = np.load(
    label_path,
    allow_pickle=False
)

scores = np.load(
    FINAL / "validation_scores.npy",
    allow_pickle=False
)

assert y.shape == (77468,)
assert scores.shape == (77468,)

assert np.isfinite(scores).all()

n0 = int(np.sum(y == 0))
n1 = int(np.sum(y == 1))

assert n0 == 40980
assert n1 == 36488

# 3. Reproduce calibrated probabilities

print("\n[3/6] Reproducing calibrated scores...")

sigmoid = read_json(
    SIGMOID / "sigmoid_calibrator.json"
)

A = float(sigmoid["A"])
B = float(sigmoid["B"])

assert A > 0
assert np.isfinite([A, B]).all()

logits = A * scores + B

p1 = expit(logits)
p0 = expit(-logits)

risk = p1 * 100.0

cal0 = np.load(
    MONDRIAN / "nonconformity_class_0.npy",
    allow_pickle=False
)

cal1 = np.load(
    MONDRIAN / "nonconformity_class_1.npy",
    allow_pickle=False
)

assert cal0.shape == (40917,)
assert cal1.shape == (36615,)

def conformal_pvalue(reference, values):

    n = len(reference)

    index = np.searchsorted(
        reference,
        values,
        side="left"
    )

    return (
        1.0 + n - index
    ) / (n + 1.0)

pv0 = conformal_pvalue(
    cal0,
    p1
)

pv1 = conformal_pvalue(
    cal1,
    p0
)

include0 = pv0 > ALPHA
include1 = pv1 > ALPHA

only0 = include0 & ~include1
only1 = include1 & ~include0

covered = np.where(
    y == 0,
    include0,
    include1
)

# 4. Review candidate thresholds

print("\n[4/6] Evaluating candidate thresholds...")

results = []

for threshold in THRESHOLDS:

    allow = (
        only0
        & (risk <= threshold)
    )

    high = (
        only1
        & (risk >= HIGH_RISK)
    )

    assert not np.any(allow & high)

    warning = ~(allow | high)

    legit_allow = int(np.sum(
        (y == 0) & allow
    ))

    phish_allow = int(np.sum(
        (y == 1) & allow
    ))

    legit_warning = int(np.sum(
        (y == 0) & warning
    ))

    phish_warning = int(np.sum(
        (y == 1) & warning
    ))

    legit_high = int(np.sum(
        (y == 0) & high
    ))

    phish_high = int(np.sum(
        (y == 1) & high
    ))

    total_allow = int(allow.sum())
    total_warning = int(warning.sum())
    total_high = int(high.sum())

    assert (
        total_allow
        + total_warning
        + total_high
    ) == len(y)

    assert (
        legit_allow
        + legit_warning
        + legit_high
    ) == n0

    assert (
        phish_allow
        + phish_warning
        + phish_high
    ) == n1

    result = {
        "low_risk_threshold": threshold,
        "high_risk_threshold": HIGH_RISK,
        "alpha": ALPHA,
        "total_allow": total_allow,
        "total_warning": total_warning,
        "total_high_risk": total_high,
        "legitimate_allow": legit_allow,
        "phishing_allow": phish_allow,
        "legitimate_warning": legit_warning,
        "phishing_warning": phish_warning,
        "legitimate_high_risk": legit_high,
        "phishing_high_risk": phish_high,
        "legitimate_allow_rate":
            legit_allow / n0,
        "phishing_allow_rate":
            phish_allow / n1,
        "phishing_non_allow_rate":
            1.0 - phish_allow / n1,
        "phishing_high_risk_rate":
            phish_high / n1,
        "legitimate_high_risk_rate":
            legit_high / n0,
        "allow_phishing_fraction": (
            phish_allow / total_allow
            if total_allow else None
        ),
        "warning_rate":
            total_warning / len(y),
        "conformal_coverage": float(
            covered.mean()
        )
    }

    results.append(result)

    print(json.dumps(
        result,
        indent=2
    ))

# 5. Verify previous results

print("\n[5/6] Verifying original policy reproduction...")

original = read_json(
    DECISION / "decision_validation_metrics.json"
)

baseline = results[0]

assert baseline["legitimate_allow"] == (
    original["legitimate_decisions"]["ALLOW"]
)

assert baseline["phishing_allow"] == (
    original["phishing_decisions"]["ALLOW"]
)

assert baseline["total_warning"] == (
    original["decision_totals"]["WARNING"]
)

assert baseline["total_high_risk"] == (
    original["decision_totals"]["HIGH_RISK"]
)

assert np.isclose(
    baseline["conformal_coverage"],
    original["conformal_coverage"]
)

print("ORIGINAL_POLICY_REPRODUCTION_PASSED")

for r in results:

    r["phishing_allow_reduction"] = (
        baseline["phishing_allow"]
        - r["phishing_allow"]
    )

    r["legitimate_allow_reduction"] = (
        baseline["legitimate_allow"]
        - r["legitimate_allow"]
    )

    r["additional_warnings"] = (
        r["total_warning"]
        - baseline["total_warning"]
    )

assert all(
    r["total_high_risk"]
    == baseline["total_high_risk"]
    for r in results
)

assert (
    results[0]["phishing_allow"]
    >= results[1]["phishing_allow"]
    >= results[2]["phishing_allow"]
)

# 6. Save independent review artifacts

print("\n[6/6] Saving threshold comparison...")

save_json(
    OUT / "threshold_comparison.json",
    results
)

with (
    OUT / "threshold_comparison.csv"
).open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

verify_all()

assert sha256(label_path) == hashes[
    label_path.resolve()
]

report = {
    "project": "PhishGuard B3-ACI-QD",
    "stage": 8,
    "status": "READY_FOR_THRESHOLD_APPROVAL",
    "evaluated_thresholds": THRESHOLDS,
    "evaluation_split": "validation",
    "evaluation_mode": "offline_ml_only",
    "samples": len(y),
    "alpha_unchanged": True,
    "high_risk_threshold_unchanged": True,
    "original_policy_reproduced": True,
    "previous_artifacts_unchanged": True,
    "model_retrained": False,
    "testing_used": False,
    "gsb_used": False,
    "aci_updates": 0,
    "threshold_selected": False,
    "limitations": [
        "Validation results are not independent test results",
        "Additional warnings increase review burden",
        "Warning is not confirmed phishing detection",
        "No live external verification"
    ]
}

save_json(
    OUT / "threshold_review_report.json",
    report
)

manifest = {}

for path in sorted(OUT.iterdir()):

    if (
        path.is_file()
        and path.name != "manifest.json"
    ):

        manifest[path.name] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size
        }

save_json(
    OUT / "manifest.json",
    manifest
)

print("\nFINAL THRESHOLD COMPARISON")

for r in results:

    print(
        f"Threshold={r['low_risk_threshold']:5.1f} "
        f"Phishing_ALLOW={r['phishing_allow']:5d} "
        f"Phishing_ALLOW_RATE={r['phishing_allow_rate']:.4%} "
        f"Legitimate_ALLOW_RATE={r['legitimate_allow_rate']:.4%} "
        f"WARNING_RATE={r['warning_rate']:.4%}"
    )

print("\nTRADE-OFF ANALYSIS")

for r in results:

    print(
        f"Threshold={r['low_risk_threshold']:5.1f} "
        f"Phishing_removed_from_ALLOW={r['phishing_allow_reduction']} "
        f"Legitimate_removed_from_ALLOW={r['legitimate_allow_reduction']} "
        f"Additional_warnings={r['additional_warnings']}"
    )

print("\nALL_PREVIOUS_ARTIFACTS_UNCHANGED")
print("Testing used: False")
print("Training repeated: False")
print("Threshold selected: False")

print("\nSTAGE_8_THRESHOLD_REVIEW_COMPLETED")
print("READY_FOR_THRESHOLD_APPROVAL")