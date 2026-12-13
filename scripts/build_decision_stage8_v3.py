import csv
import json
import math
import hashlib

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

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

OUT = PROJECT / "artifacts/decision_system/model_b_v3"

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_MODEL_HASH = (
    "a1df4167e5d4d31e765bd9691ac7a7373"
    "7559b7700d400bb91bf4ce3928d9952"
)

LOW_RISK_THRESHOLD = 10.0
HIGH_RISK_THRESHOLD = 90.0
ALPHA = 0.05

DECISIONS = [
    "ALLOW",
    "WARNING",
    "HIGH_RISK"
]

GSB_STATUSES = {
    "MATCH",
    "NO_MATCH",
    "UNAVAILABLE",
    "NOT_CHECKED"
}

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()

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

    return True

def verify_all():

    verify_manifest(
        FINAL,
        "final_manifest.json"
    )

    for folder in [
        SIGMOID,
        MONDRIAN,
        ACI,
        DEFENSE
    ]:

        verify_manifest(
            folder,
            "manifest.json"
        )

    assert sha256(
        FINAL / "final_linear_svm.joblib"
    ) == EXPECTED_MODEL_HASH

    aci_config = read_json(
        ACI / "aci_config.json"
    )

    defense_config = read_json(
        DEFENSE / "query_defense_config.json"
    )

    assert (
        aci_config["implementation_sha256"]
        == sha256(
            PROJECT /
            "scripts/build_aci_stage6_v3.py"
        )
    )

    assert (
        defense_config["implementation_sha256"]
        == sha256(
            PROJECT /
            "scripts/build_query_defense_stage7_v3.py"
        )
    )

    assert (
        aci_config["operational_enabled"]
        is False
    )

    assert float(
        aci_config["initial_alpha"]
    ) == ALPHA

def result(decision, reason, review=False):

    return {
        "decision": decision,
        "reason": reason,
        "human_review_required": review
    }

def decide(
    risk_score,
    prediction_set,
    query_admitted=True,
    gsb_status="NOT_CHECKED",
    require_gsb=True
):

    # All arguments must originate from trusted
    # server-side components in production.

    if type(query_admitted) is not bool:

        raise ValueError(
            "Invalid query admission status"
        )

    if not query_admitted:

        return result(
            "REJECTED",
            "QUERY_DEFENSE_REJECTION"
        )

    risk_score = float(risk_score)

    if not math.isfinite(risk_score):

        raise ValueError("Invalid risk score")

    if not 0 <= risk_score <= 100:

        raise ValueError("Risk out of range")

    if not isinstance(
        prediction_set,
        (list, tuple)
    ):

        raise ValueError(
            "Invalid prediction set"
        )

    if any(
        type(v) is not int or v not in [0, 1]
        for v in prediction_set
    ):

        raise ValueError("Invalid class label")

    if len(prediction_set) != len(
        set(prediction_set)
    ):

        raise ValueError("Duplicate class label")

    labels = set(prediction_set)

    if gsb_status not in GSB_STATUSES:

        raise ValueError(
            "Invalid external verification status"
        )

    if type(require_gsb) is not bool:

        raise ValueError(
            "Invalid verification policy"
        )

    # Independent external threat evidence.
    # A threat match does not retrain the model.

    if gsb_status == "MATCH":

        return result(
            "HIGH_RISK",
            "EXTERNAL_THREAT_MATCH"
        )

    # Empty conformal prediction set.

    if labels == set():

        return result(
            "WARNING",
            "EMPTY_PREDICTION_SET",
            True
        )

    # Both classes are plausible.

    if labels == {0, 1}:

        return result(
            "WARNING",
            "AMBIGUOUS_PREDICTION",
            True
        )

    # Strong phishing decision.

    if (
        labels == {1}
        and risk_score >= HIGH_RISK_THRESHOLD
    ):

        return result(
            "HIGH_RISK",
            "PHISHING_SINGLETON_HIGH_RISK"
        )

    # Conservative legitimate decision.

    if (
        labels == {0}
        and risk_score <= LOW_RISK_THRESHOLD
    ):

        if (
            require_gsb
            and gsb_status != "NO_MATCH"
        ):

            return result(
                "WARNING",
                "EXTERNAL_VERIFICATION_PENDING",
                True
            )

        return result(
            "ALLOW",
            "LOW_RISK_LEGITIMATE_SINGLETON"
        )

    # Intermediate or conflicting evidence.

    return result(
        "WARNING",
        "INSUFFICIENT_DECISION_CONFIDENCE",
        True
    )

def public_response(decision_result):

    messages = {
        "ALLOW":
            "Low estimated risk; safety is not guaranteed.",

        "WARNING":
            "Uncertain or potentially unsafe link.",

        "HIGH_RISK":
            "High-risk link detected.",

        "REJECTED":
            "Request could not be accepted."
    }

    decision = decision_result["decision"]

    return {
        "decision": decision,
        "message": messages[decision]
    }

def audit_event(event_id, decision_result):

    if not isinstance(event_id, str):

        raise ValueError("Invalid event ID")

    if not event_id.strip():

        raise ValueError("Missing event ID")

    return {
        "event_id": event_id,
        "decision": decision_result["decision"],
        "reason": decision_result["reason"],
        "human_review_required":
            decision_result["human_review_required"],
        "created_utc": utc_now()
    }

def expect_rejection(exception, function):

    try:

        function()

    except exception:

        return

    raise AssertionError(
        "Expected rejection did not occur"
    )

def conformal_pvalue(reference, scores):

    n = len(reference)

    index = np.searchsorted(
        reference,
        scores,
        side="left"
    )

    return (
        1.0 + n - index
    ) / (n + 1.0)

def main():

    print("PhishGuard B3-ACI-QD")

    print("Stage 8 - Decision System V3")

    # 1. Verify previous stages.

    print("\n[1/8] Verifying frozen artifacts...")

    verify_all()

    print("FROZEN_ARTIFACTS_VERIFIED")

    # 2. Test decision policy.

    print("\n[2/8] Testing decision rules...")

    cases = [
        (
            "legitimate_low_risk",
            (5, [0], True, "NO_MATCH"),
            "ALLOW"
        ),
        (
            "legitimate_threshold",
            (10, [0], True, "NO_MATCH"),
            "ALLOW"
        ),
        (
            "legitimate_intermediate",
            (20, [0], True, "NO_MATCH"),
            "WARNING"
        ),
        (
            "phishing_high_risk",
            (95, [1], True, "NO_MATCH"),
            "HIGH_RISK"
        ),
        (
            "phishing_threshold",
            (90, [1], True, "NOT_CHECKED"),
            "HIGH_RISK"
        ),
        (
            "phishing_intermediate",
            (80, [1], True, "NO_MATCH"),
            "WARNING"
        ),
        (
            "ambiguous_prediction",
            (50, [0, 1], True, "NO_MATCH"),
            "WARNING"
        ),
        (
            "empty_prediction",
            (50, [], True, "NO_MATCH"),
            "WARNING"
        ),
        (
            "external_override",
            (5, [0], True, "MATCH"),
            "HIGH_RISK"
        ),
        (
            "external_match_ambiguous",
            (50, [0, 1], True, "MATCH"),
            "HIGH_RISK"
        ),
        (
            "query_rejection",
            (None, None, False, "NOT_CHECKED"),
            "REJECTED"
        ),
        (
            "external_unavailable",
            (5, [0], True, "UNAVAILABLE"),
            "WARNING"
        ),
        (
            "external_not_checked",
            (5, [0], True, "NOT_CHECKED"),
            "WARNING"
        ),
        (
            "conflicting_high_risk",
            (95, [0], True, "NO_MATCH"),
            "WARNING"
        )
    ]

    tests = {}

    for name, args, expected in cases:

        output = decide(*args)

        assert output["decision"] == expected, name

        tests[name] = True

    assert decide(
        5,
        [0],
        require_gsb=False
    )["decision"] == "ALLOW"

    tests["offline_evaluation_mode"] = True

    assert decide(
        50,
        [0, 1]
    )["human_review_required"]

    tests["human_review"] = True

    print("DECISION_RULE_TESTS_PASSED")

    # 3. Validate inputs and public output.

    print("\n[3/8] Testing safety controls...")

    expect_rejection(
        ValueError,
        lambda: decide(float("nan"), [0])
    )

    expect_rejection(
        ValueError,
        lambda: decide(101, [1])
    )

    expect_rejection(
        ValueError,
        lambda: decide(-1, [0])
    )

    expect_rejection(
        ValueError,
        lambda: decide(50, [2])
    )

    expect_rejection(
        ValueError,
        lambda: decide(50, [0, 0])
    )

    expect_rejection(
        ValueError,
        lambda: decide(
            50, [0], True, "INVALID"
        )
    )

    tests["invalid_input_rejection"] = True

    warning = decide(
        50,
        [0, 1]
    )

    public = public_response(warning)

    assert set(public) == {
        "decision",
        "message"
    }

    tests["public_output_minimization"] = True

    audit = audit_event(
        "test_event_001",
        warning
    )

    assert audit["decision"] == "WARNING"

    assert "raw_url" not in audit
    assert "risk_score" not in audit
    assert "pvalues" not in audit

    tests["audit_record_format"] = True

    print("SAFETY_CONTROL_TESTS_PASSED")

    # 4. Load frozen calibration parameters.

    print("\n[4/8] Loading calibration artifacts...")

    sigmoid = read_json(
        SIGMOID / "sigmoid_calibrator.json"
    )

    mondrian = read_json(
        MONDRIAN / "mondrian_config.json"
    )

    A = float(sigmoid["A"])
    B = float(sigmoid["B"])

    assert A > 0
    assert np.isfinite([A, B]).all()

    assert (
        mondrian["sigmoid_calibrator_sha256"]
        == sha256(
            SIGMOID / "sigmoid_calibrator.json"
        )
    )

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

    for arr in [cal0, cal1]:

        assert np.isfinite(arr).all()
        assert np.all(np.diff(arr) >= 0)
        assert np.all((arr >= 0) & (arr <= 1))

    # 5. Load Validation only.

    print("\n[5/8] Loading frozen Validation scores...")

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

    assert int(np.sum(y == 0)) == 40980
    assert int(np.sum(y == 1)) == 36488

    assert np.isfinite(scores).all()

    logits = A * scores + B

    p1 = expit(logits)
    p0 = expit(-logits)

    risk = p1 * 100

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

    # 6. Offline decision diagnostics.
    #
    # No external verification requests.
    # No ACI updates.
    # No query budgets on offline dataset rows.

    print("\n[6/8] Evaluating decision policy...")

    decisions = []
    reasons = []

    reviews = 0

    for i in range(len(y)):

        labels = []

        if include0[i]:

            labels.append(0)

        if include1[i]:

            labels.append(1)

        output = decide(
            risk[i],
            labels,
            query_admitted=True,
            gsb_status="NOT_CHECKED",
            require_gsb=False
        )

        decisions.append(
            output["decision"]
        )

        reasons.append(
            output["reason"]
        )

        reviews += int(
            output["human_review_required"]
        )

    decisions = np.asarray(decisions)

    totals = {
        name: int(np.sum(decisions == name))
        for name in DECISIONS
    }

    legitimate = {
        name: int(np.sum(
            (y == 0)
            & (decisions == name)
        ))
        for name in DECISIONS
    }

    phishing = {
        name: int(np.sum(
            (y == 1)
            & (decisions == name)
        ))
        for name in DECISIONS
    }

    assert sum(totals.values()) == len(y)

    assert sum(legitimate.values()) == 40980

    assert sum(phishing.values()) == 36488

    covered = np.where(
        y == 0,
        include0,
        include1
    )

    metrics = {
        "split": "validation",
        "evaluation_mode": "offline_ml_only",
        "samples": len(y),
        "alpha": ALPHA,
        "low_risk_threshold": LOW_RISK_THRESHOLD,
        "high_risk_threshold": HIGH_RISK_THRESHOLD,
        "decision_totals": totals,
        "legitimate_decisions": legitimate,
        "phishing_decisions": phishing,
        "conformal_coverage": float(
            covered.mean()
        ),
        "legitimate_coverage": float(
            covered[y == 0].mean()
        ),
        "phishing_coverage": float(
            covered[y == 1].mean()
        ),
        "legitimate_allow_rate":
            legitimate["ALLOW"] / 40980,
        "phishing_allow_rate":
            phishing["ALLOW"] / 36488,
        "phishing_high_risk_rate":
            phishing["HIGH_RISK"] / 36488,
        "legitimate_high_risk_rate":
            legitimate["HIGH_RISK"] / 40980,
        "phishing_non_allow_rate": (
            36488 - phishing["ALLOW"]
        ) / 36488,
        "warning_rate":
            totals["WARNING"] / len(y),
        "human_review_required": reviews,
        "reason_counts": dict(
            Counter(reasons)
        ),
        "gsb_used": False,
        "aci_updates": 0,
        "testing_used": False,
        "independent_final_evaluation": False
    }

    print("\nDECISION RESULTS")

    print(json.dumps(
        metrics,
        indent=2
    ))

    # 7. Save configuration and report.

    print("\n[7/8] Saving decision artifacts...")

    config = {
        "project": "PhishGuard B3-ACI-QD",
        "architecture": "Model B V3",
        "stage": 8,
        "alpha": ALPHA,
        "alpha_mode": "static",
        "low_risk_threshold": LOW_RISK_THRESHOLD,
        "high_risk_threshold": HIGH_RISK_THRESHOLD,
        "thresholds_provisional": True,
        "operational_enabled": False,
        "decisions": DECISIONS,
        "query_rejection_separate": True,
        "human_review_for_warning": True,
        "external_threat_match_override": True,
        "external_no_match_guarantees_safety": False,
        "external_verification_required_for_allow": True,
        "public_exact_score_disclosure": False,
        "public_pvalue_disclosure": False,
        "verified_feedback_required": True,
        "aci_operational_enabled": False,
        "outside_onnx": True,
        "svm_model_sha256": EXPECTED_MODEL_HASH,
        "implementation_sha256": sha256(
            Path(__file__)
        ),
        "testing_used": False
    }

    config_path = OUT / "decision_config.json"

    if config_path.exists():

        assert read_json(config_path) == config

    else:

        save_json(
            config_path,
            config
        )

    save_json(
        OUT / "decision_validation_metrics.json",
        metrics
    )

    save_json(
        OUT / "decision_unit_tests.json",
        tests
    )

    save_json(
        OUT / "example_audit_record.json",
        audit
    )

    np.save(
        OUT / "validation_decisions.npy",
        decisions
    )

    # 8. Final integrity checks.

    print("\n[8/8] Final integrity verification...")

    verify_all()

    assert sha256(label_path) == hashes[
        label_path.resolve()
    ]

    report = {
        "project": "PhishGuard B3-ACI-QD",
        "stage": 8,
        "status": "DECISION_PROTOTYPE_READY",
        "created_utc": utc_now(),
        "tests_passed": sum(tests.values()),
        "all_tests_passed": all(tests.values()),
        "validation_diagnostics_completed": True,
        "thresholds_frozen": False,
        "previous_artifacts_unchanged": True,
        "model_retrained": False,
        "testing_used": False,
        "gsb_live_integration": False,
        "aci_operational_enabled": False,
        "human_review_workflow_integrated": False,
        "audit_storage_integrated": False,
        "limitations": [
            "Thresholds require approval before final testing",
            "Validation results are not independent test results",
            "External verification is not integrated yet",
            "Warning is not a confirmed phishing prediction",
            "Human review workflow is pending",
            "Operational audit persistence is pending",
            "ALLOW is not a guarantee of URL safety"
        ],
        "next_stage": "Stage 9 - Final Evaluation"
    }

    save_json(
        OUT / "stage8_report.json",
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

    print("\nTests passed:", sum(tests.values()))

    print("ALL_PREVIOUS_ARTIFACTS_UNCHANGED")
    print("Testing used: False")
    print("GSB used: False")
    print("ACI updates: 0")

    print("\nSTAGE_8_DECISION_PROTOTYPE_COMPLETED")
    print("READY_FOR_REVIEW")

if __name__ == "__main__":

    main()