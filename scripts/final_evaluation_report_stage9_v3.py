import sys
import csv
import json

from pathlib import Path
from datetime import datetime, timezone

sys.dont_write_bytecode = True

import evaluate_final_stage9_v3 as ev

PROJECT = Path(__file__).resolve().parents[1]

EVAL = (
    PROJECT /
    "artifacts/evaluation/model_b_v3"
)

TEST = EVAL / "final_test"
SUBGROUP = EVAL / "subgroup_analysis"
BOOTSTRAP = EVAL / "domain_bootstrap"
SHORTCUT = EVAL / "shortcut_audit"
STRUCTURAL = EVAL / "structural_verification"
ACI = EVAL / "aci_shift_simulation"

ADMISSION = (
    EVAL / "external_gold/admission"
)

SUPPLEMENT = (
    ADMISSION /
    "source_evidence_supplement_2026-12-11"
)

EXTERNAL = (
    EVAL /
    "external_gold/external_evaluation"
)

OUT = EVAL / "final_evaluation_report"

read_json = ev.read_json
save_json = ev.save_json
sha256 = ev.sha256

print("PhishGuard B3-ACI-QD")
print("Stage 9G - Final Scientific Evaluation Report")

# ==================================================
# 1. VERIFY ALL COMPLETED EVALUATIONS
# ==================================================

print("\n[1/8] Verifying frozen artifacts...", flush=True)

ev.verify_all()

folders = [
    TEST,
    SUBGROUP,
    BOOTSTRAP,
    SHORTCUT,
    STRUCTURAL,
    ACI,
    EXTERNAL
]

for folder in folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

expected_statuses = [

    (
        TEST / "stage9a_report.json",
        "INDEPENDENT_TEST_COMPLETED"
    ),

    (
        SUBGROUP / "stage9b_report.json",
        "SUBGROUP_ANALYSIS_COMPLETED"
    ),

    (
        BOOTSTRAP / "stage9c_report.json",
        "DOMAIN_BOOTSTRAP_COMPLETED"
    ),

    (
        SHORTCUT / "stage9d_report.json",
        "SHORTCUT_DIAGNOSTICS_COMPLETED"
    ),

    (
        STRUCTURAL /
        "structural_verification_report.json",
        "STRUCTURAL_MAPPING_VERIFIED"
    ),

    (
        ACI / "stage9e_report.json",
        "ACI_OFFLINE_SIMULATION_COMPLETED"
    ),

    (
        EXTERNAL / "stage9f_external_report.json",
        "EXTERNAL_EVALUATION_COMPLETED"
    )
]

for path, expected in expected_statuses:

    report = read_json(path)

    assert report["status"] == expected, (
        "Unexpected stage status: " + path.name
    )

    print(path.name, "VERIFIED")

if (OUT / "manifest.json").exists():

    ev.verify_manifest(
        OUT,
        "manifest.json"
    )

    print("Existing final report verified.")

    raise SystemExit(0)

assert not OUT.exists() or not any(
    OUT.iterdir()
), "Incomplete report directory exists"

cohort = (
    ADMISSION /
    "eligible_strict_domain_independent.csv"
)

EXPECTED_COHORT_HASH = (
    "9962ec464c9ddb5f463e011d7579448ac"
    "2a1c47ecd82c797f16320d54d77965a"
)

assert sha256(cohort) == (
    EXPECTED_COHORT_HASH
)

assert (
    SUPPLEMENT /
    "ADMISSION_SOURCE_EVIDENCE_SUPPLEMENT.md"
).is_file()

print("ALL_COMPLETED_STAGES_VERIFIED")

# ==================================================
# 2. RECORD SOURCE FILE INTEGRITY
# ==================================================

print("\n[2/8] Recording source hashes...")

protected = set()

for folder in folders:

    for path in folder.rglob("*"):

        if path.is_file():

            protected.add(path.resolve())

for path in ADMISSION.rglob("*"):

    if path.is_file():

        if not path.name.endswith("-shm"):

            protected.add(path.resolve())

before = {

    str(path): sha256(path)

    for path in sorted(protected)
}

OUT.mkdir(
    parents=True,
    exist_ok=True
)

save_json(
    OUT / "source_hashes_before.json",
    before
)

print("Protected report files:", len(before))

# ==================================================
# 3. LOAD INTERNAL AND EXTERNAL RESULTS
# ==================================================

print("\n[3/8] Loading scientific results...")

internal = read_json(
    TEST / "svm_test_metrics.json"
)

internal_cal = read_json(
    TEST / "calibration_test_metrics.json"
)["frozen_sigmoid_calibration"]

internal_mon = read_json(
    TEST / "mondrian_test_metrics.json"
)

internal_decision = read_json(
    TEST / "decision_test_metrics.json"
)

internal_bootstrap = read_json(
    BOOTSTRAP /
    "bootstrap_confidence_intervals.json"
)

external = read_json(
    EXTERNAL / "external_metrics.json"
)

external_report = read_json(
    EXTERNAL / "stage9f_external_report.json"
)

external_confusion = read_json(
    EXTERNAL / "external_confusion_matrix.json"
)

external_decision = read_json(
    EXTERNAL / "external_decision_counts.json"
)

external_bootstrap = read_json(
    EXTERNAL /
    "external_bootstrap_intervals.json"
)

assert external_report["samples"] == 5370

assert external_report["legitimate"] == 3521

assert external_report["phishing"] == 1849

assert external_report["feature_parity_passed"]

assert external_report["protected_files_unchanged"]

assert external_report["training_repeated"] is False

assert external_report["external_data_used_for_tuning"] is False

assert external_report["gsb_used"] is False

assert external_report["aci_updates"] == 0

assert sum(
    external_confusion.values()
) == 5370

internal_all = dict(internal)

for key in [
    "brier_score",
    "log_loss",
    "ECE_15_bins",
    "MCE_15_bins"
]:

    internal_all[key] = internal_cal[key]

internal_all["conformal_coverage"] = (
    internal_mon["observed_coverage"]
)

for key in [
    "legitimate_coverage",
    "phishing_coverage",
    "singleton_rate",
    "singleton_accuracy",
    "ambiguity_rate",
    "empty_rate",
    "average_set_size"
]:

    internal_all[key] = internal_mon[key]

internal_all["empty_set_rate"] = (
    internal_mon["empty_rate"]
)

for key in [
    "phishing_allow_rate",
    "phishing_non_allow_rate",
    "phishing_high_risk_rate",
    "legitimate_allow_rate",
    "legitimate_high_risk_rate",
    "warning_rate",
    "high_risk_precision",
    "allow_phishing_fraction"
]:

    internal_all[key] = internal_decision[key]

internal_ci = {

    row["metric"]: row

    for row in internal_bootstrap
}

external_ci = {

    row["metric"]: row

    for row in external_bootstrap
}

print("INTERNAL_EXTERNAL_RESULTS_LOADED")

# ==================================================
# 4. BUILD COMPLETE METRIC COMPARISON
# ==================================================

print("\n[4/8] Building metric comparisons...")

comparisons = []

for name, value in external.items():

    if name not in internal_all:

        continue

    reference = internal_all[name]

    i_ci = internal_ci.get(name, {})
    e_ci = external_ci.get(name, {})

    difference = (

        value - reference

        if value is not None
        and reference is not None

        else None
    )

    comparisons.append({

        "metric": name,

        "internal": reference,

        "external": value,

        "difference": difference,

        "internal_CI95_lower":
            i_ci.get("CI95_lower"),

        "internal_CI95_upper":
            i_ci.get("CI95_upper"),

        "external_CI95_lower":
            e_ci.get("CI95_lower"),

        "external_CI95_upper":
            e_ci.get("CI95_upper")
    })

save_json(
    OUT / "complete_metric_comparison.json",
    comparisons
)

with (
    OUT / "complete_metric_comparison.csv"
).open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(comparisons[0])
    )

    writer.writeheader()

    writer.writerows(comparisons)

accuracy_drop = (
    internal["accuracy"]
    - external["accuracy"]
)

majority_baseline = (
    3521 / 5370
)

print(
    "Internal Accuracy:",
    round(internal["accuracy"] * 100, 4)
)

print(
    "External Accuracy:",
    round(external["accuracy"] * 100, 4)
)

print(
    "Accuracy drop, percentage points:",
    round(accuracy_drop * 100, 4)
)

print(
    "External majority baseline:",
    round(majority_baseline * 100, 4)
)

# ==================================================
# 5. COLLECT BIAS AND ACI EVIDENCE
# ==================================================

print("\n[5/8] Collecting diagnostic evidence...")

source_diagnostics = read_json(
    SHORTCUT /
    "source_shortcut_diagnostics.json"
)

block_diagnostics = read_json(
    SHORTCUT /
    "feature_block_diagnostics.json"
)

structural_report = read_json(
    STRUCTURAL /
    "structural_verification_report.json"
)

assert structural_report["matched_columns"] == 12

assert structural_report["mismatched_columns"] == 0

aci_metrics = read_json(
    ACI / "scenario_metrics.json"
)

aci_comparisons = read_json(
    ACI / "scenario_comparisons.json"
)

aci_summary = []

for item in aci_comparisons:

    static = item[
        "static_rolling_target_deviation"
    ]

    adaptive = item[
        "adaptive_rolling_target_deviation"
    ]

    reduction = (

        (static - adaptive) / static

        if static > 0

        else None
    )

    aci_summary.append({

        "scenario": item["scenario"],

        "method": item["method"],

        "static_coverage":
            item["static_coverage"],

        "adaptive_coverage":
            item["adaptive_coverage"],

        "static_rolling_deviation":
            static,

        "adaptive_rolling_deviation":
            adaptive,

        "rolling_deviation_reduction":
            reduction,

        "average_set_size_difference":
            item["average_set_size_difference"],

        "ambiguity_rate_difference":
            item["ambiguity_rate_difference"],

        "empty_set_rate_difference":
            item["empty_set_rate_difference"]
    })

save_json(
    OUT / "aci_simulation_summary.json",
    aci_summary
)

diagnostics = {

    "source_label_associations":
        source_diagnostics,

    "feature_block_diagnostics":
        block_diagnostics,

    "structural_mapping_verified":
        True,

    "structural_columns_matched":
        12,

    "causal_shortcut_learning_proven":
        False,

    "aci_offline_simulation_completed":
        True,

    "aci_operational_validation_completed":
        False
}

save_json(
    OUT / "diagnostic_evidence.json",
    diagnostics
)

# ==================================================
# 6. GENERATE SCIENTIFIC MARKDOWN REPORT
# ==================================================

print("\n[6/8] Writing final scientific report...")

def percent(value):

    if value is None:

        return "N/A"

    return f"{100 * value:.2f}%"

def decimal(value):

    if value is None:

        return "N/A"

    return f"{value:.6f}"

def format_metric(name, value):

    if name in {
        "MCC",
        "brier_score",
        "log_loss",
        "average_set_size"
    }:

        return decimal(value)

    return percent(value)

def ci_text(name, row):

    lower = row.get("CI95_lower")

    upper = row.get("CI95_upper")

    if lower is None or upper is None:

        return "N/A"

    return (
        format_metric(name, lower)
        + " - "
        + format_metric(name, upper)
    )

lines = [

    "# PhishGuard B3-ACI-QD V3",

    "## Final Scientific Evaluation Report",

    "",

    "Architecture 3 — Model B V3",

    "",

    "Stage 9G",

    "",

    "Generated UTC: " + datetime.now(
        timezone.utc
    ).isoformat(),

    "",

    "## 1. Executive Summary",

    "",

    "The frozen model was evaluated on an internal "
    "held-out test and an external domain-screened "
    "CompPhish V4 cohort.",

    "",

    f"Internal accuracy: "
    f"{percent(internal['accuracy'])}.",

    f"External accuracy: "
    f"{percent(external['accuracy'])}.",

    f"Accuracy reduction: "
    f"{accuracy_drop * 100:.2f} percentage points.",

    "",

    "The external results reveal substantial "
    "generalization, calibration and benign-class "
    "coverage limitations.",

    "",

    "The implementation is suitable for an academic "
    "research prototype, but the frozen model is not "
    "validated for unrestricted production deployment.",

    "",

    "## 2. Evaluation Datasets",

    "",

    "| Dataset | Legitimate | Phishing | Total |",

    "|---|---:|---:|---:|",

    "| Internal held-out | 40,966 | 36,527 | 77,493 |",

    "| External CompPhish V4 | 3,521 | 1,849 | 5,370 |",

    "",

    "External labels are documented by the source, "
    "not independently verified Gold labels.",

    "",

    "External cohort SHA-256: " + EXPECTED_COHORT_HASH,

    "",

    "The external dataset has no known overlap with "
    "the five V3 splits under the admission checks.",

    "",

    "However, 6,228 historical records have unresolved "
    "domain identities, and shared upstream provenance "
    "cannot be ruled out.",

    "",

    "## 3. Classifier and Decision Metrics",

    "",

    "| Metric | Internal | External | External 95% CI |",

    "|---|---:|---:|---:|"
]

for row in comparisons:

    name = row["metric"]

    lines.append(

        f"| {name} "

        f"| {format_metric(name, row['internal'])} "

        f"| {format_metric(name, row['external'])} "

        f"| {ci_text(name, external_ci.get(name, {}))} |"
    )

lines.extend([

    "",

    "## 4. External Confusion Matrix",

    "",

    "| True label | Predicted legitimate | Predicted phishing |",

    "|---|---:|---:|",

    f"| Legitimate | {external_confusion['TN']} "
    f"| {external_confusion['FP']} |",

    f"| Phishing | {external_confusion['FN']} "
    f"| {external_confusion['TP']} |",

    "",

    f"External majority-class accuracy baseline: "
    f"{percent(majority_baseline)}.",

    "",

    "Accuracy alone is insufficient because class "
    "prevalence differs between the two datasets.",

    "",

    "ROC-AUC and balanced accuracy provide additional "
    "evidence of discrimination.",

    "",

    "## 5. External Security Decisions",

    "",

    "| Class | ALLOW | WARNING | HIGH_RISK |",

    "|---|---:|---:|---:|"
])

for name in [
    "legitimate",
    "phishing"
]:

    r = external_decision[name]

    lines.append(

        f"| {name} "

        f"| {r['ALLOW']} "

        f"| {r['WARNING']} "

        f"| {r['HIGH_RISK']} |"
    )

lines.extend([

    "",

    f"Phishing non-allow rate: "
    f"{percent(external['phishing_non_allow_rate'])}.",

    "",

    "Non-allow combines WARNING and HIGH_RISK. "
    "It is not equivalent to detection recall or "
    "confirmed blocking.",

    "",

    "The high legitimate false-positive rate and "
    "low legitimate allow rate materially limit "
    "operational usefulness.",

    "",

    "## 6. Calibration and Conformal Prediction",

    "",

    f"Internal ECE: "
    f"{percent(internal_all['ECE_15_bins'])}.",

    f"External ECE: "
    f"{percent(external['ECE_15_bins'])}.",

    "",

    f"Internal coverage: "
    f"{percent(internal_all['conformal_coverage'])}.",

    f"External coverage: "
    f"{percent(external['conformal_coverage'])}.",

    f"External legitimate coverage: "
    f"{percent(external['legitimate_coverage'])}.",

    f"External phishing coverage: "
    f"{percent(external['phishing_coverage'])}.",

    "",

    "The nominal 95% coverage target was not "
    "achieved overall or for legitimate URLs "
    "on the external cohort.",

    "",

    "Frozen calibration should not be assumed "
    "to remain reliable under distribution shift.",

    "",

    "## 7. Source Association and Shortcut Diagnostics",

    "",

    "| Metadata field | Training groups | Label-exclusive groups | Diagnostic ROC-AUC |",

    "|---|---:|---:|---:|"
])

for r in source_diagnostics:

    lines.append(

        f"| {r['field']} "

        f"| {r['training_groups']} "

        f"| {r['label_exclusive_groups']} "

        f"| {percent(r['diagnostic_roc_auc'])} |"
    )

lines.extend([

    "",

    "Source-label association is a major confounding "
    "risk but does not establish causal shortcut "
    "learning by the deployed model.",

    "",

    "The external deterioration is consistent with "
    "distribution shift and possible source bias. "
    "Its exact causes are not independently established.",

    "",

    "## 8. Feature Block Diagnostics",

    "",

    "| Block | Features | Diagnostic AUC without contribution |",

    "|---|---:|---:|"
])

for r in block_diagnostics:

    lines.append(

        f"| {r['block']} "

        f"| {r['features']:,} "

        f"| {percent(r['diagnostic_without_block_auc'])} |"
    )

lines.extend([

    "",

    "These are frozen-model contribution diagnostics, "
    "not independently retrained ablation models.",

    "",

    "All five original feature blocks remain unchanged.",

    "",

    "The 12 structural diagnostic column mappings "
    "were verified against the frozen feature names.",

    "",

    "## 9. Adaptive Conformal Inference",

    "",

    "| Scenario | Method | Static coverage | Adaptive coverage | Rolling deviation reduction |",

    "|---|---|---:|---:|---:|"
])

for r in aci_summary:

    lines.append(

        f"| {r['scenario']} "

        f"| {r['method']} "

        f"| {percent(r['static_coverage'])} "

        f"| {percent(r['adaptive_coverage'])} "

        f"| {percent(r['rolling_deviation_reduction'])} |"
    )

lines.extend([

    "",

    "ACI reduced rolling coverage deviation in the "
    "retrospective simulations, with ambiguity and "
    "empty-set trade-offs.",

    "",

    "ACI was not enabled during external evaluation.",

    "",

    "Operational validation with independently "
    "verified feedback remains pending.",

    "",

    "## 10. Statistical Uncertainty",

    "",

    "Internal domain groups: 53,771.",

    f"External domain groups: "
    f"{external_report['unique_domain_groups']:,}.",

    "Bootstrap replicates per evaluation: 2,000.",

    "Confidence level: 95%.",

    "",

    "Intervals condition on the frozen model and "
    "the selected resampling units. They do not "
    "capture label uncertainty or training variability.",

    "",

    "A zero-width interval for an unobserved event "
    "does not prove that its population risk is zero.",

    "",

    "## 11. Reproducibility and Integrity",

    "",

    f"External evaluation protected files: "
    f"{external_report['protected_files_verified']:,}.",

    "Reference transformation parity: passed.",

    "Frozen model: unchanged.",

    "Calibration: unchanged.",

    "Decision thresholds: 5 and 90.",

    "Static alpha: 0.05.",

    "Training: not repeated.",

    "External data used for tuning: no.",

    "",

    "## 12. Research Limitations",

    "",

    "- Source-specific label associations.",

    "- External legitimate false positives.",

    "- Severe external calibration degradation.",

    "- Insufficient external legitimate coverage.",

    "- Source-assigned labels without independent verification.",

    "- Unresolved historical domain records.",

    "- Possible shared upstream data provenance.",

    "- No established prospective temporal independence.",

    "- No operational ACI validation.",

    "- No operational model-extraction resistance validation.",

    "",

    "## 13. Final Conclusion",

    "",

    "The architecture successfully implements "
    "the planned classification, calibration, "
    "uncertainty and decision pipeline.",

    "",

    "The external evaluation demonstrates that "
    "strong internal performance does not establish "
    "robust external generalization.",

    "",

    "Model B V3 must remain frozen as a reproducible "
    "research version.",

    "",

    "Any future model improvement should be developed "
    "as a separately approved version using new "
    "development data and a fresh held-out test.",

    "",

    "Google Safe Browsing is permanently excluded "
    "from the approved integration plan.",

    "",

    "## 14. External Dataset References",

    "",

    "CompPhish V4 dataset DOI: "
    "10.17632/fmbs4kp9wz.4",

    "",

    "https://data.mendeley.com/datasets/fmbs4kp9wz/4",

    "",

    "Associated article DOI: "
    "10.1016/j.dib.2026.113219",

    "",

    "https://pubmed.ncbi.nlm.nih.gov/42757042/",

    "",

    "Bibliographic evidence is inherited from the "
    "Stage 9F-A source-evidence supplement.",

    "",

    "END OF REPORT"
])

report_path = (
    OUT /
    "FINAL_SCIENTIFIC_EVALUATION_REPORT_V3.md"
)

report_path.write_text(

    "\n".join(lines) + "\n",

    encoding="utf-8"
)

print("SCIENTIFIC_REPORT_CREATED")

# ==================================================
# 7. VERIFY FINAL INTEGRITY
# ==================================================

print("\n[7/8] Verifying source integrity...", flush=True)

ev.verify_all()

for folder in folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

after = {

    str(path): sha256(path)

    for path in sorted(protected)
}

save_json(
    OUT / "source_hashes_after.json",
    after
)

assert before == after, (
    "Historical source files changed"
)

assert sha256(cohort) == (
    EXPECTED_COHORT_HASH
)

final = {

    "project": "PhishGuard B3-ACI-QD",

    "architecture": "Architecture 3",

    "model": "Model B V3",

    "stage": "9G",

    "status":
        "FINAL_SCIENTIFIC_EVALUATION_REPORT_COMPLETED",

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "internal_samples": 77493,

    "external_samples": 5370,

    "internal_accuracy":
        internal["accuracy"],

    "external_accuracy":
        external["accuracy"],

    "accuracy_reduction_percentage_points":
        accuracy_drop * 100,

    "external_majority_class_baseline":
        majority_baseline,

    "external_recall":
        external["recall"],

    "external_FPR":
        external["FPR"],

    "external_roc_auc":
        external["roc_auc"],

    "external_ECE":
        external["ECE_15_bins"],

    "external_conformal_coverage":
        external["conformal_coverage"],

    "external_phishing_non_allow_rate":
        external["phishing_non_allow_rate"],

    "external_legitimate_high_risk_rate":
        external["legitimate_high_risk_rate"],

    "comparison_metrics":
        len(comparisons),

    "source_files_verified":
        len(before),

    "previous_report_files_unchanged": True,

    "model_unchanged": True,

    "thresholds_unchanged": True,

    "training_performed": False,

    "new_inference_performed": False,

    "calibration_refitted": False,

    "aci_updates": 0,

    "gsb_used": False,

    "gsb_integration_planned": False,

    "external_gold_independently_verified": False,

    "operational_aci_validated": False,

    "operational_query_defense_validated": False,

    "external_generalization_limitations_detected":
        True,

    "production_ready": False,

    "research_prototype": True,

    "integrity_scope":
        "Frozen artifacts, supported evaluation "
        "manifests and source-report snapshots",

    "historical_admission_evidence_reused": True,

    "historical_admission_audit_rerun": False,

    "recommendation":
        "Preserve frozen V3; do not tune using "
        "disclosed external evaluation results.",

    "pending_work": [

        "Operational ACI validation with verified feedback",

        "Query Defense integration and validation",

        "ONNX export and numerical parity",

        "FastAPI integration",

        "Human review workflow",

        "User interface",

        "End-to-end system testing",

        "Production readiness reassessment"
    ]
}

save_json(
    OUT / "stage9g_final_report.json",
    final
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

ev.verify_manifest(
    OUT,
    "manifest.json"
)

# ==================================================
# 8. FINAL CONSOLE SUMMARY
# ==================================================

print("\n[8/8] Final scientific summary")

print("========================================")

print("PHISHGUARD B3-ACI-QD V3")

print("========================================")

print(
    "Internal Accuracy:",
    percent(internal["accuracy"])
)

print(
    "External Accuracy:",
    percent(external["accuracy"])
)

print(
    "External Recall:",
    percent(external["recall"])
)

print(
    "External ROC-AUC:",
    percent(external["roc_auc"])
)

print(
    "External FPR:",
    percent(external["FPR"])
)

print(
    "External ECE:",
    percent(external["ECE_15_bins"])
)

print(
    "External Mondrian Coverage:",
    percent(external["conformal_coverage"])
)

print(
    "External Phishing Non-Allow:",
    percent(external["phishing_non_allow_rate"])
)

print("Generalization limitations: DETECTED")

print("Production ready: False")

print("Research prototype: True")

print("Operational ACI validation: PENDING")

print("Operational Query Defense: PENDING")

print("GSB integration: REMOVED")

print("MODEL_UNCHANGED")

print("PREVIOUS_REPORTS_UNCHANGED")

print("NO_NEW_INFERENCE")

print("TRAINING_NOT_PERFORMED")

print("\nFINAL REPORT:")

print(report_path)

print("\nSTAGE_9G_FINAL_REPORT_COMPLETED")

print("READY_FOR_REVIEW")