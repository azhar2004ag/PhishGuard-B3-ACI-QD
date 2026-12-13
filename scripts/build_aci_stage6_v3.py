import json
import math
import hashlib
import copy
import tempfile

from pathlib import Path
from datetime import datetime, timezone

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]

ROOT = PROJECT / "artifacts/calibration/model_b_v3"

FINAL = (
    PROJECT /
    "artifacts/model_training/model_b_v3/final_model"
)

SIGMOID = ROOT / "sigmoid"
MONDRIAN = ROOT / "mondrian"
OUT = ROOT / "aci"

OUT.mkdir(parents=True, exist_ok=True)

TARGET_ALPHA = 0.05
INITIAL_ALPHA = 0.05
GAMMA = 0.005

EXPECTED_MODEL_HASH = (
    "a1df4167e5d4d31e765bd9691ac7a7373"
    "7559b7700d400bb91bf4ce3928d9952"
)

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )

def save_json(path, data):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False),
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

def new_state():

    return {
        "alpha": INITIAL_ALPHA,
        "updates": 0,
        "coverage_errors": 0,
        "pending": {},
        "processed": {},
        "used_evidence": [],
        "history": []
    }

def valid_probability(value):

    value = float(value)

    if not math.isfinite(value):

        raise ValueError("Non-finite p-value")

    if not 0 <= value <= 1:

        raise ValueError("Invalid p-value")

    return value

def prediction_set(pvalue0, pvalue1, alpha):

    pvalue0 = valid_probability(pvalue0)
    pvalue1 = valid_probability(pvalue1)

    if not math.isfinite(alpha):

        raise ValueError("Invalid alpha")

    if alpha <= 0:
        return [0, 1]

    if alpha >= 1:
        return []

    return [
        label
        for label, pv in [
            (0, pvalue0),
            (1, pvalue1)
        ]
        if pv > alpha
    ]

def conformal_pvalue(reference, score):

    score = valid_probability(score)

    n = len(reference)

    idx = np.searchsorted(
        reference,
        score,
        side="left"
    )

    return float(
        (1 + n - idx) / (n + 1)
    )

class ACIController:

    def __init__(self, state_path, verifier=None):

        self.state_path = Path(state_path)

        # Default deny: no trusted verifier,
        # no feedback updates.

        self.verifier = verifier

        if self.state_path.exists():

            self.state = read_json(
                self.state_path
            )

        else:

            self.state = new_state()

            save_json(
                self.state_path,
                self.state
            )

    def commit(self, state):

        save_json(
            self.state_path,
            state
        )

        self.state = state

    def predict(self, event_id, pvalue0, pvalue1):

        if not isinstance(event_id, str):

            raise ValueError("Invalid event ID")

        if not event_id.strip():

            raise ValueError("Empty event ID")

        state = copy.deepcopy(self.state)

        if (
            event_id in state["pending"]
            or event_id in state["processed"]
        ):

            raise ValueError("Duplicate event ID")

        alpha = state["alpha"]

        labels = prediction_set(
            pvalue0,
            pvalue1,
            alpha
        )

        event = {
            "event_id": event_id,
            "alpha_at_prediction": alpha,
            "pvalue0": float(pvalue0),
            "pvalue1": float(pvalue1),
            "prediction_set": labels,
            "created_utc": utc_now()
        }

        state["pending"][event_id] = event

        self.commit(state)

        return copy.deepcopy(event)

    def update(
        self,
        event_id,
        true_label,
        evidence_id
    ):

        if type(true_label) is not int:

            raise ValueError("Invalid label type")

        if true_label not in [0, 1]:

            raise ValueError("Invalid true label")

        if not isinstance(evidence_id, str):

            raise ValueError("Invalid evidence ID")

        if not evidence_id.strip():

            raise ValueError("Missing evidence")

        state = copy.deepcopy(self.state)

        if event_id in state["processed"]:

            raise ValueError(
                "Feedback already processed"
            )

        if event_id not in state["pending"]:

            raise ValueError(
                "Unknown prediction event"
            )

        if evidence_id in state["used_evidence"]:

            raise ValueError(
                "Evidence already used"
            )

        if self.verifier is None:

            raise PermissionError(
                "No trusted feedback verifier"
            )

        verified = self.verifier(
            event_id,
            true_label,
            evidence_id
        )

        if verified is not True:

            raise PermissionError(
                "Unverified feedback rejected"
            )

        event = state["pending"][event_id]

        # Use the ORIGINAL prediction set.
        # Do not recompute it after alpha changes.

        error = int(
            true_label not in
            event["prediction_set"]
        )

        old_alpha = state["alpha"]

        new_alpha = (
            old_alpha
            + GAMMA * (TARGET_ALPHA - error)
        )

        assert math.isfinite(new_alpha)

        state["alpha"] = new_alpha
        state["updates"] += 1

        state["coverage_errors"] += error

        record = {
            "event_id": event_id,
            "true_label": true_label,
            "evidence_id": evidence_id,
            "prediction_set": event["prediction_set"],
            "alpha_at_prediction":
                event["alpha_at_prediction"],
            "error": error,
            "alpha_before_update": old_alpha,
            "alpha_after_update": new_alpha,
            "updated_utc": utc_now()
        }

        state["history"].append(record)

        state["processed"][event_id] = record

        state["used_evidence"].append(
            evidence_id
        )

        del state["pending"][event_id]

        self.commit(state)

        return copy.deepcopy(record)

    def statistics(self):

        n = self.state["updates"]

        errors = self.state["coverage_errors"]

        return {
            "current_alpha": self.state["alpha"],
            "target_alpha": TARGET_ALPHA,
            "gamma": GAMMA,
            "verified_updates": n,
            "coverage_errors": errors,
            "empirical_coverage": (
                1.0 - errors / n
                if n > 0 else None
            ),
            "pending_feedback": len(
                self.state["pending"]
            )
        }

def expect_rejection(exception, function):

    try:

        function()

    except exception:

        return

    raise AssertionError(
        "Expected rejection did not occur"
    )

def main():

    print("PhishGuard B3-ACI-QD")
    print("Stage 6B - Adaptive Conformal Inference V3")

    # 1. Verify all frozen stages

    print("\n[1/7] Verifying frozen artifacts...")

    verify_manifest(
        FINAL,
        "final_manifest.json"
    )

    verify_manifest(
        SIGMOID,
        "manifest.json"
    )

    verify_manifest(
        MONDRIAN,
        "manifest.json"
    )

    model_path = FINAL / "final_linear_svm.joblib"

    assert sha256(model_path) == EXPECTED_MODEL_HASH

    mondrian_config = read_json(
        MONDRIAN / "mondrian_config.json"
    )

    assert (
        mondrian_config["svm_model_sha256"]
        == EXPECTED_MODEL_HASH
    )

    assert (
        mondrian_config["sigmoid_calibrator_sha256"]
        == sha256(SIGMOID / "sigmoid_calibrator.json")
    )

    report = read_json(
        MONDRIAN / "stage6a_report.json"
    )

    assert report[
        "mondrian_calibration_completed"
    ] is True

    assert report["testing_used"] is False

    print("FROZEN_ARTIFACTS_VERIFIED")

    # 2. Load frozen Mondrian references

    print("\n[2/7] Loading Mondrian references...")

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

    print("Class 0 references:", len(cal0))
    print("Class 1 references:", len(cal1))

    # 3. Mathematical unit tests

    print("\n[3/7] Running mathematical tests...")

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
        0.01, 0.01, -0.01
    ) == [0, 1]

    assert prediction_set(
        0.9, 0.9, 1.01
    ) == []

    assert prediction_set(
        0.05, 0.9, 0.05
    ) == [1]

    toy = np.array([
        0.1, 0.2, 0.2, 0.8
    ])

    assert np.isclose(
        conformal_pvalue(toy, 0.2),
        0.8
    )

    print("MATHEMATICAL_TESTS_PASSED")

    # 4. Feedback and persistence tests
    #
    # Mathematical test events only.
    # No synthetic URLs or dataset records.

    print("\n[4/7] Testing feedback controls...")

    fixtures = {
        ("event_1", 0, "evidence_1"),
        ("event_2", 1, "evidence_2"),
        ("event_3", 0, "evidence_3")
    }

    def test_verifier(event_id, label, evidence):

        return (
            event_id,
            label,
            evidence
        ) in fixtures

    with tempfile.TemporaryDirectory() as folder:

        state_path = (
            Path(folder) / "test_state.json"
        )

        aci = ACIController(
            state_path,
            verifier=test_verifier
        )

        # Issue delayed prediction first

        delayed = aci.predict(
            "event_3",
            0.0501,
            0.01
        )

        assert delayed["prediction_set"] == [0]

        # Covered event: alpha increases

        aci.predict(
            "event_1",
            0.9,
            0.01
        )

        hit = aci.update(
            "event_1",
            0,
            "evidence_1"
        )

        assert hit["error"] == 0

        assert np.isclose(
            aci.state["alpha"],
            0.05025
        )

        print(
            "Covered update:",
            aci.state["alpha"]
        )

        # Current alpha differs from issue alpha.
        # The delayed update must use the old set.

        old = aci.update(
            "event_3",
            0,
            "evidence_3"
        )

        assert old["error"] == 0

        # Miscoverage: alpha decreases

        aci.predict(
            "event_2",
            0.9,
            0.01
        )

        miss = aci.update(
            "event_2",
            1,
            "evidence_2"
        )

        assert miss["error"] == 1

        assert np.isclose(
            aci.state["alpha"],
            0.04575
        )

        print(
            "Missed coverage update:",
            aci.state["alpha"]
        )

        # Reject duplicate feedback

        expect_rejection(
            ValueError,
            lambda: aci.update(
                "event_2",
                1,
                "evidence_2"
            )
        )

        # Reject unknown events

        expect_rejection(
            ValueError,
            lambda: aci.update(
                "unknown",
                0,
                "unknown_evidence"
            )
        )

        # Reject unverified feedback

        aci.predict(
            "unverified_event",
            0.9,
            0.01
        )

        before = copy.deepcopy(aci.state)

        expect_rejection(
            PermissionError,
            lambda: aci.update(
                "unverified_event",
                0,
                "unverified_evidence"
            )
        )

        assert aci.state == before

        assert read_json(state_path) == before

        # Reject reuse of existing evidence

        expect_rejection(
            ValueError,
            lambda: aci.update(
                "unverified_event",
                0,
                "evidence_1"
            )
        )

        # Verify restart persistence

        restarted = ACIController(
            state_path
        )

        assert restarted.state == aci.state

        # Without verifier: deny updates

        expect_rejection(
            PermissionError,
            lambda: restarted.update(
                "unverified_event",
                0,
                "new_evidence"
            )
        )

        assert restarted.state == before

        print("DELAYED_FEEDBACK_TEST_PASSED")
        print("DUPLICATE_FEEDBACK_TEST_PASSED")
        print("UNVERIFIED_FEEDBACK_REJECTED")
        print("STATE_PERSISTENCE_TEST_PASSED")

        test_statistics = aci.statistics()

    # 5. Save experimental configuration

    print("\n[5/7] Saving ACI configuration...")

    config = {
        "project": "PhishGuard B3-ACI-QD",
        "architecture": "Model B V3",
        "stage": "6B",
        "algorithm": "Adaptive Conformal Inference",
        "mode": "global_alpha",
        "initial_alpha": INITIAL_ALPHA,
        "target_alpha": TARGET_ALPHA,
        "target_coverage": 1.0 - TARGET_ALPHA,
        "gamma": GAMMA,
        "update_formula":
            "alpha_next = alpha + gamma * (target_alpha - error)",
        "error_definition":
            "true_label not in original prediction set",
        "alpha_clipping": False,
        "verified_feedback_required": True,
        "default_feedback_policy": "deny",
        "duplicate_feedback_rejected": True,
        "operational_enabled": False,
        "parameters_provisional": True,
        "svm_model_sha256": EXPECTED_MODEL_HASH,
        "sigmoid_sha256": sha256(
            SIGMOID / "sigmoid_calibrator.json"
        ),
        "mondrian_config_sha256": sha256(
            MONDRIAN / "mondrian_config.json"
        ),
        "mondrian_class_0_sha256": sha256(
            MONDRIAN / "nonconformity_class_0.npy"
        ),
        "mondrian_class_1_sha256": sha256(
            MONDRIAN / "nonconformity_class_1.npy"
        ),
        "implementation_sha256": sha256(
            Path(__file__)
        ),
        "testing_used": False
    }

    config_path = OUT / "aci_config.json"

    if config_path.exists():

        assert read_json(config_path) == config

    else:

        save_json(
            config_path,
            config
        )

    # 6. Create initial inactive state

    print("\n[6/7] Initializing inactive ACI state...")

    initial_path = OUT / "aci_initial_state.json"

    if initial_path.exists():

        assert read_json(
            initial_path
        ) == new_state()

    else:

        save_json(
            initial_path,
            new_state()
        )

    print("Initial alpha:", INITIAL_ALPHA)
    print("Target coverage:", 1 - TARGET_ALPHA)
    print("Gamma:", GAMMA)
    print("Real feedback updates: 0")
    print("Operational ACI enabled: False")

    # 7. Final report and integrity checks

    print("\n[7/7] Final verification...")

    verify_manifest(
        FINAL,
        "final_manifest.json"
    )

    verify_manifest(
        SIGMOID,
        "manifest.json"
    )

    verify_manifest(
        MONDRIAN,
        "manifest.json"
    )

    final_report = {
        "project": "PhishGuard B3-ACI-QD",
        "stage": "6B",
        "status": "ACI_PROTOTYPE_READY",
        "created_utc": utc_now(),
        "mathematical_tests_passed": True,
        "feedback_control_tests_passed": True,
        "delayed_feedback_test_passed": True,
        "persistence_test_passed": True,
        "unit_test_statistics": test_statistics,
        "unit_tests_are_not_real_evaluation": True,
        "real_feedback_updates": 0,
        "operational_enabled": False,
        "svm_unchanged": True,
        "sigmoid_unchanged": True,
        "mondrian_unchanged": True,
        "training_repeated": False,
        "testing_used": False,
        "distribution_shift_evaluated": False,
        "trusted_verifier_integrated": False,
        "limitations": [
            "Global alpha targets marginal coverage",
            "Class-conditional adaptive coverage not established",
            "Real verified feedback integration is pending",
            "Distribution shift evaluation is pending",
            "Delayed feedback requires separate evaluation",
            "Single-writer prototype storage only",
            "Concurrent production storage is pending"
        ],
        "next_stage": "Query Defense"
    }

    save_json(
        OUT / "stage6b_report.json",
        final_report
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

    print("\nSVM_UNCHANGED")
    print("SIGMOID_UNCHANGED")
    print("MONDRIAN_UNCHANGED")
    print("Testing used: False")
    print("Real feedback updates: 0")

    print("\nSTAGE_6B_ACI_PROTOTYPE_COMPLETED")
    print("READY_FOR_REVIEW")

if __name__ == "__main__":
    main()