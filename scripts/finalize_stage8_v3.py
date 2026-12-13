import csv
import json
import math

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from scipy.special import expit

import build_decision_stage8_v3 as base

PROJECT = Path(__file__).resolve().parents[1]

BASE = PROJECT / "artifacts/feature_engineering/model_b_v3"

ROOT = PROJECT / "artifacts/model_training/model_b_v3"

FINAL = ROOT / "final_model"

CAL = PROJECT / "artifacts/calibration/model_b_v3"

SIGMOID = CAL / "sigmoid"
MONDRIAN = CAL / "mondrian"

DECISION = PROJECT / "artifacts/decision_system/model_b_v3"

REVIEW = DECISION / "threshold_review"

OUT = DECISION / "final_policy"

LOW_RISK = 5.0
HIGH_RISK = 90.0
ALPHA = 0.05

read_json = base.read_json
save_json = base.save_json
sha256 = base.sha256

def verify_all():

    base.verify_all()

    base.verify_manifest(
        DECISION,
        "manifest.json"
    )

    base.verify_manifest(
        REVIEW,
        "manifest.json"
    )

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

    report = read_json(
        REVIEW / "threshold_review_report.json"
    )

    assert report["status"] == (
        "READY_FOR_THRESHOLD_APPROVAL"
    )

    assert report["testing_used"] is False

    assert report["model_retrained"] is False

def decide_final(
    risk_score,
    prediction_set,
    query_admitted=True,
    gsb_status="NOT_CHECKED",
    require_gsb=True
):

    output = base.decide(
        risk_score,
        prediction_set,
        query_admitted=query_admitted,
        gsb_status=gsb_status,
        require_gsb=require_gsb
    )

    if output["reason"] in [
        "LOW_RISK_LEGITIMATE_SINGLETON",
        "EXTERNAL_VERIFICATION_PENDING"
    ]:

        if float(risk_score) > LOW_RISK:

            return base.result(
                "WARNING",
                "INSUFFICIENT_DECISION_CONFIDENCE",
                True
            )

    return output

def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("PhishGuard B3-ACI-QD")
    print("Stage 8 - Final Decision Policy V3")

    # 1. Verify frozen artifacts.

    print("\n[1/7] Verifying frozen artifacts...")

    verify_all()

    print("FROZEN_ARTIFACTS_VERIFIED")

    # 2. Load approved candidate.

    print("\n[2/7] Loading selected threshold...")

    candidates = read_json(
        REVIEW / "threshold_comparison.json"
    )

    selected = next(
        r for r in candidates
        if r["low_risk_threshold"] == LOW_RISK
    )

    assert selected["alpha"] == ALPHA

    assert selected[
        "high_risk_threshold"
    ] == HIGH_RISK

    assert selected["phishing_allow"] == 437

    assert selected["legitimate_allow"] == 27495

    print("Low risk threshold:", LOW_RISK)
    print("High risk threshold:", HIGH_RISK)
    print("Alpha:", ALPHA)

    # 3. Test final policy.

    print("\n[3/7] Testing final decision rules...")

    cases = [
        (
            (4, [0], True, "NO_MATCH"),
            "ALLOW"
        ),
        (
            (5, [0], True, "NO_MATCH"),
            "ALLOW"
        ),
        (
            (5.0001, [0], True, "NO_MATCH"),
            "WARNING"
        ),
        (
            (10, [0], True, "NO_MATCH"),
            "WARNING"
        ),
        (
            (90, [1], True, "NO_MATCH"),
            "HIGH_RISK"
        ),
        (
            (89.999, [1], True, "NO_MATCH"),
            "WARNING"
        ),
        (
            (50, [0, 1], True, "NO_MATCH"),
            "WARNING"
        ),
        (
            (50, [], True, "NO_MATCH"),
            "WARNING"
        ),
        (
            (1, [0], True, "MATCH"),
            "HIGH_RISK"
        ),
        (
            (1, [0], True, "UNAVAILABLE"),
            "WARNING"
        ),
        (
            (1, [0], True, "NOT_CHECKED"),
            "WARNING"
        ),
        (
            (None, None, False, "NOT_CHECKED"),
            "REJECTED"
        )
    ]

    for args, expected in cases:

        actual = decide_final(*args)

        assert actual["decision"] == expected

    assert decide_final(
        5,
        [0],
        require_gsb=False
    )["decision"] == "ALLOW"

    assert decide_final(
        6,
        [0],
        require_gsb=False
    )["decision"] == "WARNING"

    assert decide_final(
        6,
        [0],
        gsb_status="UNAVAILABLE"
    )["reason"] == (
        "INSUFFICIENT_DECISION_CONFIDENCE"
    )

    assert decide_final(
        5,
        [0],
        gsb_status="UNAVAILABLE"
    )["human_review_required"]

    print("FINAL_POLICY_TESTS_PASSED")

    # 4. Reproduce Validation results.

    print("\n[4/7] Reproducing Validation results...")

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

    assert int(np.sum(y == 0)) == 40980
    assert int(np.sum(y == 1)) == 36488

    sigmoid = read_json(
        SIGMOID / "sigmoid_calibrator.json"
    )

    A = float(sigmoid["A"])
    B = float(sigmoid["B"])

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

    pv0 = base.conformal_pvalue(
        cal0,
        p1
    )

    pv1 = base.conformal_pvalue(
        cal1,
        p0
    )

    decisions = []

    for i in range(len(y)):

        labels = []

        if pv0[i] > ALPHA:

            labels.append(0)

        if pv1[i] > ALPHA:

            labels.append(1)

        output = decide_final(
            risk[i],
            labels,
            query_admitted=True,
            gsb_status="NOT_CHECKED",
            require_gsb=False
        )

        decisions.append(
            output["decision"]
        )

    decisions = np.asarray(decisions)

    results = {}

    for label, name in [
        (0, "legitimate"),
        (1, "phishing")
    ]:

        for decision in [
            "ALLOW",
            "WARNING",
            "HIGH_RISK"
        ]:

            key = (
                name + "_" + decision.lower()
            )

            results[key] = int(np.sum(
                (y == label)
                & (decisions == decision)
            ))

    for key, value in results.items():

        assert value == selected[key], (
            f"Metric mismatch: {key}"
        )

    assert sum(results.values()) == len(y)

    covered = np.where(
        y == 0,
        pv0 > ALPHA,
        pv1 > ALPHA
    )

    coverage = float(covered.mean())

    assert math.isclose(
        coverage,
        selected["conformal_coverage"],
        abs_tol=1e-12
    )

    print(json.dumps(results, indent=2))

    print("VALIDATION_REPRODUCTION_PASSED")

    # 5. Freeze final policy.

    print("\n[5/7] Freezing final decision policy...")

    config = {
        "project": "PhishGuard B3-ACI-QD",
        "architecture": "Model B V3",
        "stage": 8,
        "selected_model": "baseline",
        "alpha": ALPHA,
        "alpha_mode": "static",
        "low_risk_threshold": LOW_RISK,
        "high_risk_threshold": HIGH_RISK,
        "thresholds_frozen": True,
        "selection_split": "validation",
        "selection_rationale": [
            "Reduced phishing allow rate",
            "Balanced legitimate allow rate",
            "Lower review burden than threshold 1"
        ],
        "external_threat_match_override": True,
        "external_verification_required_for_allow": True,
        "external_no_match_guarantees_safety": False,
        "human_review_for_warning": True,
        "query_rejection_separate": True,
        "public_exact_score_disclosure": False,
        "public_pvalue_disclosure": False,
        "aci_operational_enabled": False,
        "query_defense_operational_enabled": False,
        "gsb_live_integration": False,
        "operational_enabled": False,
        "svm_model_sha256":
            base.EXPECTED_MODEL_HASH,
        "implementation_sha256":
            sha256(Path(__file__)),
        "base_policy_sha256":
            sha256(
                PROJECT /
                "scripts/build_decision_stage8_v3.py"
            ),
        "threshold_review_sha256":
            sha256(
                REVIEW / "threshold_comparison.json"
            ),
        "testing_used": False,
        "model_retrained": False
    }

    config_path = OUT / "final_policy_config.json"

    if config_path.exists():

        assert read_json(config_path) == config

    else:

        save_json(
            config_path,
            config
        )

    save_json(
        OUT / "final_validation_metrics.json",
        selected
    )

    np.save(
        OUT / "validation_decisions.npy",
        decisions
    )

    # 6. Verify integrity again.

    print("\n[6/7] Final integrity verification...")

    verify_all()

    assert sha256(label_path) == hashes[
        label_path.resolve()
    ]

    print("ALL_PREVIOUS_ARTIFACTS_UNCHANGED")

    # 7. Generate final report and manifest.

    print("\n[7/7] Generating final report...")

    report = {
        "project": "PhishGuard B3-ACI-QD",
        "architecture": "Model B V3",
        "stage": 8,
        "status": "STAGE_8_FINALIZED",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "policy_frozen": True,
        "tests_passed": len(cases) + 4,
        "validation_reproduction_passed": True,
        "previous_artifacts_unchanged": True,
        "low_risk_threshold": LOW_RISK,
        "high_risk_threshold": HIGH_RISK,
        "alpha": ALPHA,
        "validation_metrics": selected,
        "testing_used": False,
        "training_repeated": False,
        "gsb_used": False,
        "aci_updates": 0,
        "operational_enabled": False,
        "remaining_work": [
            "Extended bias and shortcut analysis",
            "Final independent test evaluation",
            "Domain-cluster bootstrap",
            "External Gold dataset evaluation",
            "Verified ACI distribution shift evaluation",
            "ONNX parity",
            "Production integration"
        ],
        "next_stage": "Stage 9 - Final Evaluation"
    }

    save_json(
        OUT / "stage8_final_report.json",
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

    print("\nFINAL POLICY")
    print("Low risk:", LOW_RISK)
    print("High risk:", HIGH_RISK)
    print("Alpha:", ALPHA)

    print("Policy frozen: True")
    print("Testing used: False")
    print("Training repeated: False")

    print("\nSTAGE_8_FINALIZED")
    print("READY_FOR_STAGE_9")

if __name__ == "__main__":

    main()