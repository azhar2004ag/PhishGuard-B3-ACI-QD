import csv
import json
import hashlib
import math

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import joblib

from scipy.sparse import load_npz
from scipy.special import expit

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    brier_score_loss,
    log_loss,
    balanced_accuracy_score,
    matthews_corrcoef
)

import finalize_stage8_v3 as policy

PROJECT = Path(__file__).resolve().parents[1]

BASE = PROJECT / "artifacts/feature_engineering/model_b_v3"

ROOT = PROJECT / "artifacts/model_training/model_b_v3"

FINAL = ROOT / "final_model"

CAL = PROJECT / "artifacts/calibration/model_b_v3"

SIGMOID = CAL / "sigmoid"
MONDRIAN = CAL / "mondrian"
ACI = CAL / "aci"

DEFENSE = PROJECT / "artifacts/query_defense/model_b_v3"

POLICY = (
    PROJECT /
    "artifacts/decision_system/model_b_v3/final_policy"
)

OUT = PROJECT / "artifacts/evaluation/model_b_v3/final_test"

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_MODEL_HASH = (
    "a1df4167e5d4d31e765bd9691ac7a7373"
    "7559b7700d400bb91bf4ce3928d9952"
)

LOW_RISK = 5.0
HIGH_RISK = 90.0
ALPHA = 0.05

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
            f"Hash mismatch: {path}"
        )

    return True

def verify_all():

    policy.verify_all()

    verify_manifest(
        FINAL,
        "final_manifest.json"
    )

    for folder in [
        SIGMOID,
        MONDRIAN,
        ACI,
        DEFENSE,
        POLICY
    ]:

        verify_manifest(
            folder,
            "manifest.json"
        )

    assert sha256(
        FINAL / "final_linear_svm.joblib"
    ) == EXPECTED_MODEL_HASH

    config = read_json(
        POLICY / "final_policy_config.json"
    )

    assert config["thresholds_frozen"] is True

    assert config["alpha"] == ALPHA

    assert config[
        "low_risk_threshold"
    ] == LOW_RISK

    assert config[
        "high_risk_threshold"
    ] == HIGH_RISK

    assert config[
        "implementation_sha256"
    ] == sha256(
        PROJECT / "scripts/finalize_stage8_v3.py"
    )

    assert config[
        "base_policy_sha256"
    ] == sha256(
        PROJECT / "scripts/build_decision_stage8_v3.py"
    )

    report = read_json(
        POLICY / "stage8_final_report.json"
    )

    assert report["status"] == "STAGE_8_FINALIZED"

    assert report["testing_used"] is False

def binary_metrics(y, pred, scores):

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "precision": float(
            precision_score(
                y, pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(y, pred)
        ),
        "f1": float(
            f1_score(y, pred)
        ),
        "specificity": float(
            tn / (tn + fp)
        ),
        "FPR": float(
            fp / (fp + tn)
        ),
        "FNR": float(
            fn / (fn + tp)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "MCC": float(
            matthews_corrcoef(y, pred)
        ),
        "roc_auc": float(
            roc_auc_score(y, scores)
        ),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

def calibration_metrics(y, probabilities):

    bins = 15

    ids = np.minimum(
        (probabilities * bins).astype(int),
        bins - 1
    )

    ece = 0.0
    mce = 0.0

    reliability = []

    for i in range(bins):

        mask = ids == i

        count = int(mask.sum())

        if count == 0:

            continue

        confidence = float(
            probabilities[mask].mean()
        )

        observed = float(
            y[mask].mean()
        )

        gap = abs(
            confidence - observed
        )

        ece += (
            count / len(y)
        ) * gap

        mce = max(mce, gap)

        reliability.append({
            "bin": i + 1,
            "lower": i / bins,
            "upper": (i + 1) / bins,
            "samples": count,
            "mean_probability": confidence,
            "observed_phishing_rate": observed,
            "absolute_gap": gap
        })

    return {
        "brier_score": float(
            brier_score_loss(y, probabilities)
        ),
        "log_loss": float(
            log_loss(
                y,
                probabilities,
                labels=[0, 1]
            )
        ),
        "ECE_15_bins": float(ece),
        "MCE_15_bins": float(mce),
        "mean_probability": float(
            probabilities.mean()
        ),
        "observed_phishing_rate": float(
            y.mean()
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                y, probabilities
            )
        ),
        "reliability_bins": reliability
    }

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

def main():

    print("PhishGuard B3-ACI-QD")
    print("Stage 9A - Independent Final Evaluation V3")

    if (OUT / "manifest.json").exists():

        verify_manifest(
            OUT,
            "manifest.json"
        )

        print("Existing final evaluation verified.")
        print("No new evaluation performed.")
        return

    # 1. Verify all frozen artifacts.

    print("\n[1/10] Verifying frozen artifacts...",
          flush=True)

    verify_all()

    print("FROZEN_ARTIFACTS_VERIFIED")

    # 2. Locate Testing files.

    print("\n[2/10] Locating independent Testing split...")

    matches = [
        p for p in BASE.iterdir()
        if p.is_file()
        and p.name.lower() in [
            "testing_features.npz",
            "test_features.npz"
        ]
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

    for path in [
        feature_path,
        label_path
    ]:

        assert path.resolve() in hashes

        assert sha256(path) == hashes[
            path.resolve()
        ]

    print("Testing features:", feature_path.name)
    print("Testing labels:", label_path.name)

    print("TEST_INPUT_INTEGRITY_PASSED")

    # 3. Load independent Testing data.

    print("\n[3/10] Loading Testing data...",
          flush=True)

    X = load_npz(feature_path)

    y = np.load(
        label_path,
        allow_pickle=False
    )

    assert X.shape == (77493, 6652241)
    assert y.shape == (77493,)
    assert X.format == "csr"

    assert np.isfinite(X.data).all()

    assert set(np.unique(y)) == {0, 1}

    n0 = int(np.sum(y == 0))
    n1 = int(np.sum(y == 1))

    assert n0 == 40966
    assert n1 == 36527

    print("Samples:", len(y))
    print("Legitimate:", n0)
    print("Phishing:", n1)

    # 4. Evaluate frozen SVM.

    print("\n[4/10] Evaluating Linear SVM...",
          flush=True)

    model = joblib.load(
        FINAL / "final_linear_svm.joblib"
    )

    assert model.n_features_in_ == 6652241

    assert np.array_equal(
        model.classes_,
        [0, 1]
    )

    assert model.C == 1.0
    assert model.loss == "squared_hinge"

    scores = np.asarray(
        model.decision_function(X),
        dtype=np.float64
    )

    pred = model.predict(X)

    assert np.isfinite(scores).all()

    svm = binary_metrics(
        y,
        pred,
        scores
    )

    print(json.dumps(svm, indent=2))

    del X
    del model

    # 5. Low-FPR ranking performance.

    print("\n[5/10] Evaluating low-FPR performance...")

    fpr, tpr, _ = roc_curve(
        y,
        scores,
        drop_intermediate=False
    )

    low_fpr = {}

    for target in [
        0.01,
        0.001,
        0.0001
    ]:

        low_fpr[str(target)] = {
            "FPR_limit": target,
            "maximum_observed_TPR": float(
                tpr[fpr <= target].max()
            ),
            "false_positive_budget": int(
                math.floor(target * n0)
            )
        }

    print(json.dumps(low_fpr, indent=2))

    # 6. Independent Sigmoid evaluation.

    print("\n[6/10] Evaluating Sigmoid calibration...")

    sigmoid = read_json(
        SIGMOID / "sigmoid_calibrator.json"
    )

    A = float(sigmoid["A"])
    B = float(sigmoid["B"])

    assert A > 0

    logits = A * scores + B

    p1 = expit(logits)
    p0 = expit(-logits)

    risk = p1 * 100.0

    assert np.isfinite(p1).all()

    assert np.allclose(
        p0 + p1,
        1.0,
        atol=1e-12
    )

    naive = calibration_metrics(
        y,
        expit(scores)
    )

    calibrated = calibration_metrics(
        y,
        p1
    )

    calibration = {
        "reference_naive_sigmoid": naive,
        "frozen_sigmoid_calibration": calibrated,
        "independent_evaluation": True
    }

    calibrated_pred = (
        p1 >= 0.5
    ).astype(np.int8)

    calibrated_binary = binary_metrics(
        y,
        calibrated_pred,
        p1
    )

    for metric in [
        "brier_score",
        "log_loss",
        "ECE_15_bins",
        "MCE_15_bins",
        "roc_auc",
        "average_precision"
    ]:

        print(
            f"{metric:24s} "
            f"Before={naive[metric]:.8f} "
            f"After={calibrated[metric]:.8f}"
        )

    # 7. Independent Mondrian evaluation.

    print("\n[7/10] Evaluating Mondrian coverage...")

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

    covered = np.where(
        y == 0,
        include0,
        include1
    )

    only0 = include0 & ~include1
    only1 = include1 & ~include0

    both = include0 & include1
    empty = ~include0 & ~include1

    singleton = only0 | only1

    singleton_correct = (
        (only0 & (y == 0))
        | (only1 & (y == 1))
    )

    mondrian = {
        "alpha": ALPHA,
        "target_coverage": 1 - ALPHA,
        "observed_coverage": float(
            covered.mean()
        ),
        "legitimate_coverage": float(
            covered[y == 0].mean()
        ),
        "phishing_coverage": float(
            covered[y == 1].mean()
        ),
        "singleton_legitimate": int(
            only0.sum()
        ),
        "singleton_phishing": int(
            only1.sum()
        ),
        "both_classes": int(
            both.sum()
        ),
        "empty_set": int(
            empty.sum()
        ),
        "singleton_rate": float(
            singleton.mean()
        ),
        "singleton_accuracy": (
            float(
                singleton_correct.sum()
                / singleton.sum()
            )
            if singleton.any()
            else None
        ),
        "ambiguity_rate": float(
            both.mean()
        ),
        "empty_rate": float(
            empty.mean()
        ),
        "average_set_size": float(
            include0.mean()
            + include1.mean()
        )
    }

    print(json.dumps(mondrian, indent=2))

    # 8. Evaluate frozen decision policy.

    print("\n[8/10] Evaluating final decision system...")

    decisions = []

    for i in range(len(y)):

        labels = []

        if include0[i]:

            labels.append(0)

        if include1[i]:

            labels.append(1)

        result = policy.decide_final(
            risk[i],
            labels,
            query_admitted=True,
            gsb_status="NOT_CHECKED",
            require_gsb=False
        )

        decisions.append(
            result["decision"]
        )

    decisions = np.asarray(decisions)

    names = [
        "ALLOW",
        "WARNING",
        "HIGH_RISK"
    ]

    totals = {
        name: int(np.sum(
            decisions == name
        ))
        for name in names
    }

    legitimate = {
        name: int(np.sum(
            (y == 0)
            & (decisions == name)
        ))
        for name in names
    }

    phishing = {
        name: int(np.sum(
            (y == 1)
            & (decisions == name)
        ))
        for name in names
    }

    assert sum(totals.values()) == len(y)
    assert sum(legitimate.values()) == n0
    assert sum(phishing.values()) == n1

    decision = {
        "mode": "offline_ml_only",
        "low_risk_threshold": LOW_RISK,
        "high_risk_threshold": HIGH_RISK,
        "alpha": ALPHA,
        "decision_totals": totals,
        "legitimate_decisions": legitimate,
        "phishing_decisions": phishing,
        "phishing_allow_rate":
            phishing["ALLOW"] / n1,
        "phishing_non_allow_rate":
            1 - phishing["ALLOW"] / n1,
        "phishing_high_risk_rate":
            phishing["HIGH_RISK"] / n1,
        "legitimate_allow_rate":
            legitimate["ALLOW"] / n0,
        "legitimate_high_risk_rate":
            legitimate["HIGH_RISK"] / n0,
        "warning_rate":
            totals["WARNING"] / len(y),
        "high_risk_precision": (
            phishing["HIGH_RISK"]
            / totals["HIGH_RISK"]
            if totals["HIGH_RISK"]
            else None
        ),
        "allow_phishing_fraction": (
            phishing["ALLOW"]
            / totals["ALLOW"]
            if totals["ALLOW"]
            else None
        ),
        "human_review_required":
            totals["WARNING"],
        "gsb_used": False,
        "aci_updates": 0,
        "query_defense_applied": False
    }

    print(json.dumps(decision, indent=2))

    # 9. Save evaluation evidence.

    print("\n[9/10] Saving independent test results...")

    save_json(
        OUT / "svm_test_metrics.json",
        svm
    )

    save_json(
        OUT / "low_fpr_metrics.json",
        low_fpr
    )

    save_json(
        OUT / "calibration_test_metrics.json",
        calibration
    )

    save_json(
        OUT / "calibrated_binary_metrics.json",
        calibrated_binary
    )

    save_json(
        OUT / "mondrian_test_metrics.json",
        mondrian
    )

    save_json(
        OUT / "decision_test_metrics.json",
        decision
    )

    validation = read_json(
        FINAL / "final_validation_metrics.json"
    )

    comparison = {}

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "FPR",
        "FNR"
    ]:

        comparison[metric] = {
            "validation": validation[metric],
            "testing": svm[metric],
            "difference":
                svm[metric] - validation[metric]
        }

    save_json(
        OUT / "validation_vs_testing.json",
        comparison
    )

    # Preserve row-level evidence for subgroup
    # analysis and domain-cluster bootstrap.

    arrays = {
        "test_labels": y,
        "test_svm_predictions": pred,
        "test_svm_scores": scores,
        "test_calibrated_predictions":
            calibrated_pred,
        "test_phishing_probabilities": p1,
        "test_risk_scores": risk,
        "test_pvalues_class_0": pv0,
        "test_pvalues_class_1": pv1,
        "test_conformal_covered": covered,
        "test_decisions": decisions
    }

    for name, array in arrays.items():

        np.save(
            OUT / f"{name}.npy",
            array,
            allow_pickle=False
        )

    # 10. Final integrity verification.

    print("\n[10/10] Final integrity verification...")

    verify_all()

    for path in [
        feature_path,
        label_path
    ]:

        assert sha256(path) == hashes[
            path.resolve()
        ]

    report = {
        "project": "PhishGuard B3-ACI-QD",
        "architecture": "Model B V3",
        "stage": "9A",
        "status": "INDEPENDENT_TEST_COMPLETED",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "evaluation_split": "testing",
        "test_samples": len(y),
        "legitimate_samples": n0,
        "phishing_samples": n1,
        "svm_model_sha256":
            EXPECTED_MODEL_HASH,
        "test_features_sha256":
            sha256(feature_path),
        "test_labels_sha256":
            sha256(label_path),
        "policy_config_sha256": sha256(
            POLICY / "final_policy_config.json"
        ),
        "model_retrained": False,
        "thresholds_changed": False,
        "calibration_refitted": False,
        "test_used_for_tuning": False,
        "previous_artifacts_unchanged": True,
        "input_integrity_passed": True,
        "gsb_used": False,
        "aci_operational_enabled": False,
        "query_defense_applied": False,
        "external_gold_evaluation_completed": False,
        "domain_cluster_bootstrap_completed": False,
        "subgroup_analysis_completed": False,
        "limitations": [
            "Testing uses held-out internal dataset",
            "External Gold evaluation is pending",
            "Dataset labels may contain errors",
            "Domain dependence requires clustered intervals",
            "Low-FPR metrics are descriptive ROC points",
            "Calibration depends on dataset distribution",
            "WARNING is not confirmed phishing detection",
            "Operational GSB and ACI are not evaluated",
            "No real-world deployment claims"
        ],
        "remaining_work": [
            "Stage 9B subgroup and error analysis",
            "Stage 9C domain-cluster bootstrap",
            "Extended shortcut diagnostics",
            "Verified ACI distribution shift evaluation",
            "External Gold evaluation",
            "ONNX parity and deployment"
        ]
    }

    save_json(
        OUT / "stage9a_report.json",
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

    print("\nFINAL INDEPENDENT TEST SUMMARY")

    print("Accuracy:", svm["accuracy"])
    print("Precision:", svm["precision"])
    print("Recall:", svm["recall"])
    print("F1:", svm["f1"])
    print("ROC-AUC:", svm["roc_auc"])

    print(
        "Calibrated Brier Score:",
        calibrated["brier_score"]
    )

    print(
        "Calibrated ECE:",
        calibrated["ECE_15_bins"]
    )

    print(
        "Mondrian coverage:",
        mondrian["observed_coverage"]
    )

    print(
        "Phishing ALLOW rate:",
        decision["phishing_allow_rate"]
    )

    print(
        "Phishing HIGH RISK rate:",
        decision["phishing_high_risk_rate"]
    )

    print(
        "Phishing NON-ALLOW rate:",
        decision["phishing_non_allow_rate"]
    )

    print("\nMODEL_UNCHANGED")
    print("POLICY_UNCHANGED")
    print("TEST_INPUT_INTEGRITY_PASSED")

    print("Training repeated: False")
    print("Test used for tuning: False")

    print("\nSTAGE_9A_INDEPENDENT_TEST_COMPLETED")
    print("READY_FOR_REVIEW")

if __name__ == "__main__":

    main()