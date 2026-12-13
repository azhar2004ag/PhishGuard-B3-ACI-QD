import csv
import json
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np

import evaluate_final_stage9_v3 as ev

PROJECT = Path(__file__).resolve().parents[1]

TEST = ev.OUT

SUBGROUP = (
    PROJECT /
    "artifacts/evaluation/model_b_v3/subgroup_analysis"
)

OUT = (
    PROJECT /
    "artifacts/evaluation/model_b_v3/domain_bootstrap"
)

OUT.mkdir(parents=True, exist_ok=True)

N = 77493
EXPECTED_DOMAINS = 53771

REPLICATES = 2000
CONFIDENCE = 0.95
SEED = 42
CHECKPOINT_EVERY = 100

read_json = ev.read_json
save_json = ev.save_json
sha256 = ev.sha256

print("PhishGuard B3-ACI-QD")
print("Stage 9C - Domain Cluster Bootstrap V3")

# ==================================================
# 1. VERIFY FROZEN ARTIFACTS
# ==================================================

print("\n[1/8] Verifying frozen artifacts...", flush=True)

ev.verify_all()

ev.verify_manifest(
    TEST,
    "manifest.json"
)

ev.verify_manifest(
    SUBGROUP,
    "manifest.json"
)

stage9a = read_json(
    TEST / "stage9a_report.json"
)

stage9b = read_json(
    SUBGROUP / "stage9b_report.json"
)

assert stage9a["status"] == (
    "INDEPENDENT_TEST_COMPLETED"
)

assert stage9b["status"] == (
    "SUBGROUP_ANALYSIS_COMPLETED"
)

assert stage9a["test_used_for_tuning"] is False
assert stage9b["test_used_for_tuning"] is False

if (OUT / "manifest.json").exists():

    ev.verify_manifest(
        OUT,
        "manifest.json"
    )

    print("Existing Bootstrap results verified.")
    print("STAGE_9C_DOMAIN_BOOTSTRAP_COMPLETED")

    raise SystemExit(0)

print("FROZEN_ARTIFACTS_VERIFIED")

# ==================================================
# 2. LOAD SAVED TEST RESULTS
# ==================================================

print("\n[2/8] Loading test evidence...")

def load_test(name):

    return np.load(
        TEST / f"{name}.npy",
        allow_pickle=False
    )

y = load_test("test_labels").astype(np.int64)

pred = load_test(
    "test_svm_predictions"
).astype(np.int64)

scores = load_test(
    "test_svm_scores"
).astype(np.float64)

prob = load_test(
    "test_phishing_probabilities"
).astype(np.float64)

covered = load_test(
    "test_conformal_covered"
).astype(bool)

decisions = load_test(
    "test_decisions"
)

domains = np.load(
    SUBGROUP / "testing_domain_groups.npy",
    allow_pickle=False
)

sample_ids = np.load(
    SUBGROUP / "testing_sample_ids.npy",
    allow_pickle=False
)

for arr in [
    y, pred, scores, prob,
    covered, decisions,
    domains, sample_ids
]:

    assert arr.shape == (N,)

assert set(np.unique(y)) == {0, 1}
assert set(np.unique(pred)) <= {0, 1}

assert int(np.sum(y == 0)) == 40966
assert int(np.sum(y == 1)) == 36527

assert np.isfinite(scores).all()
assert np.isfinite(prob).all()

assert np.all(
    (prob >= 0) & (prob <= 1)
)

assert set(np.unique(decisions)) == {
    "ALLOW",
    "WARNING",
    "HIGH_RISK"
}

assert len(np.unique(sample_ids)) == N

assert all(
    d.strip() for d in domains
)

# Verify row alignment with frozen Testing rows.

summary = read_json(
    SUBGROUP / "domain_summary.json"
)

rows_path = ev.BASE / "testing_rows.csv"

assert sha256(rows_path) == (
    summary["testing_rows_sha256"]
)

with rows_path.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    rows = list(csv.DictReader(f))

assert len(rows) == N

assert np.array_equal(
    sample_ids,
    np.array(
        [r["sample_id"] for r in rows],
        dtype=str
    )
)

assert np.array_equal(
    y,
    np.array(
        [int(r["label"]) for r in rows]
    )
)

row_indices = [
    int(r["row_index"])
    for r in rows
]

assert row_indices in [
    list(range(N)),
    list(range(1, N + 1))
]

del rows

print("Test samples:", N)
print("ROW_ALIGNMENT_VERIFIED")

# ==================================================
# 3. PREPARE DOMAIN CLUSTERS
# ==================================================

print("\n[3/8] Preparing domain clusters...")

unique_domains, inverse = np.unique(
    domains,
    return_inverse=True
)

G = len(unique_domains)

assert G == EXPECTED_DOMAINS

group_sizes = np.bincount(
    inverse,
    minlength=G
)

assert int(group_sizes.sum()) == N
assert int(group_sizes.max()) == 1747
assert int(np.sum(group_sizes == 1)) == 46516

print("Domain groups:", G)

print(
    "Largest domain group:",
    int(group_sizes.max())
)

print(
    "Single-sample groups:",
    int(np.sum(group_sizes == 1))
)

print("DOMAIN_CLUSTERS_PREPARED")

# ==================================================
# 4. PREPARE WEIGHTED METRIC FUNCTIONS
# ==================================================

print("\n[4/8] Preparing weighted metrics...")

METRIC_NAMES = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "FPR",
    "FNR",
    "balanced_accuracy",
    "MCC",
    "roc_auc",
    "average_precision",
    "brier_score",
    "log_loss",
    "ECE_15_bins",
    "conformal_coverage",
    "legitimate_coverage",
    "phishing_coverage",
    "phishing_allow_rate",
    "phishing_non_allow_rate",
    "phishing_high_risk_rate",
    "legitimate_allow_rate",
    "legitimate_high_risk_rate",
    "warning_rate",
    "high_risk_precision",
    "TPR_at_FPR_0.01",
    "TPR_at_FPR_0.001",
    "TPR_at_FPR_0.0001"
]

confusion_codes = 2 * y + pred

decision_codes = np.select(
    [
        decisions == "ALLOW",
        decisions == "WARNING",
        decisions == "HIGH_RISK"
    ],
    [0, 1, 2],
    default=-1
).astype(np.int64)

assert np.all(decision_codes >= 0)

class_decision_codes = (
    3 * y + decision_codes
)

squared_errors = (
    prob - y
) ** 2

eps = np.finfo(np.float64).eps

clipped_prob = np.clip(
    prob,
    eps,
    1.0 - eps
)

individual_log_losses = -(
    y * np.log(clipped_prob)
    + (1 - y) * np.log1p(-clipped_prob)
)

bin_ids = np.minimum(
    (prob * 15).astype(np.int64),
    14
)

# Sort once for weighted AUC and AP.

order = np.argsort(
    -scores,
    kind="stable"
)

sorted_scores = scores[order]

sorted_y = y[order]

tie_starts = np.r_[
    0,
    np.flatnonzero(
        sorted_scores[1:]
        != sorted_scores[:-1]
    ) + 1
]

def ratio(a, b):

    if b == 0:
        return np.nan

    return float(a / b)

def evaluate(weights):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    total = float(weights.sum())

    tn, fp, fn, tp = np.bincount(
        confusion_codes,
        weights=weights,
        minlength=4
    )

    n0 = tn + fp
    n1 = fn + tp

    if n0 == 0 or n1 == 0:

        return np.full(
            len(METRIC_NAMES),
            np.nan
        )

    accuracy = ratio(
        tn + tp, total
    )

    precision = ratio(
        tp, tp + fp
    )

    recall = ratio(
        tp, n1
    )

    f1 = ratio(
        2 * tp,
        2 * tp + fp + fn
    )

    specificity = ratio(
        tn, n0
    )

    fpr = ratio(fp, n0)
    fnr = ratio(fn, n1)

    balanced_accuracy = (
        recall + specificity
    ) / 2

    mcc_denominator = np.sqrt(
        (tp + fp)
        * (tp + fn)
        * (tn + fp)
        * (tn + fn)
    )

    mcc = ratio(
        tp * tn - fp * fn,
        mcc_denominator
    )

    # Weighted ranking metrics, preserving ties.

    sorted_weights = weights[order]

    positive_weights = np.add.reduceat(
        sorted_weights * sorted_y,
        tie_starts
    )

    negative_weights = np.add.reduceat(
        sorted_weights * (1 - sorted_y),
        tie_starts
    )

    cum_positive = np.cumsum(
        positive_weights
    )

    cum_negative = np.cumsum(
        negative_weights
    )

    auc = float(
        np.sum(
            positive_weights
            * (
                n0 - cum_negative
                + 0.5 * negative_weights
            )
        ) / (n0 * n1)
    )

    ranking_precision = np.divide(
        cum_positive,
        cum_positive + cum_negative,
        out=np.zeros_like(cum_positive),
        where=(
            cum_positive + cum_negative
        ) > 0
    )

    ap = float(
        np.sum(
            positive_weights
            * ranking_precision
        ) / n1
    )

    ranking_fpr = cum_negative / n0

    ranking_tpr = cum_positive / n1

    def low_fpr_tpr(limit):

        valid = ranking_fpr <= limit

        if not valid.any():

            return 0.0

        return float(
            ranking_tpr[valid].max()
        )

    # Calibration metrics.

    brier = float(
        np.sum(
            weights * squared_errors
        ) / total
    )

    logloss = float(
        np.sum(
            weights * individual_log_losses
        ) / total
    )

    bin_probability_sum = np.bincount(
        bin_ids,
        weights=weights * prob,
        minlength=15
    )

    bin_positive_sum = np.bincount(
        bin_ids,
        weights=weights * y,
        minlength=15
    )

    ece = float(
        np.sum(
            np.abs(
                bin_probability_sum
                - bin_positive_sum
            )
        ) / total
    )

    # Conformal coverage.

    covered_by_class = np.bincount(
        y,
        weights=weights * covered,
        minlength=2
    )

    coverage = float(
        covered_by_class.sum()
        / total
    )

    legitimate_coverage = ratio(
        covered_by_class[0], n0
    )

    phishing_coverage = ratio(
        covered_by_class[1], n1
    )

    # Frozen decision policy.

    table = np.bincount(
        class_decision_codes,
        weights=weights,
        minlength=6
    ).reshape(2, 3)

    l_allow, l_warning, l_high = table[0]
    p_allow, p_warning, p_high = table[1]

    return np.array([
        accuracy,
        precision,
        recall,
        f1,
        specificity,
        fpr,
        fnr,
        balanced_accuracy,
        mcc,
        auc,
        ap,
        brier,
        logloss,
        ece,
        coverage,
        legitimate_coverage,
        phishing_coverage,
        ratio(p_allow, n1),
        1.0 - ratio(p_allow, n1),
        ratio(p_high, n1),
        ratio(l_allow, n0),
        ratio(l_high, n0),
        ratio(l_warning + p_warning, total),
        ratio(p_high, p_high + l_high),
        low_fpr_tpr(0.01),
        low_fpr_tpr(0.001),
        low_fpr_tpr(0.0001)
    ], dtype=np.float64)

# ==================================================
# 5. REPRODUCE ORIGINAL TEST METRICS
# ==================================================

print("\n[5/8] Reproducing original test metrics...")

point_values = evaluate(
    np.ones(N, dtype=np.float64)
)

assert np.isfinite(point_values).all()

point = dict(
    zip(
        METRIC_NAMES,
        point_values.tolist()
    )
)

svm = read_json(
    TEST / "svm_test_metrics.json"
)

calibration = read_json(
    TEST / "calibration_test_metrics.json"
)["frozen_sigmoid_calibration"]

mondrian = read_json(
    TEST / "mondrian_test_metrics.json"
)

decision = read_json(
    TEST / "decision_test_metrics.json"
)

low_fpr = read_json(
    TEST / "low_fpr_metrics.json"
)

expected = {}

for name in [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "FPR",
    "FNR",
    "balanced_accuracy",
    "MCC",
    "roc_auc",
    "average_precision"
]:

    expected[name] = svm[name]

for name in [
    "brier_score",
    "log_loss",
    "ECE_15_bins"
]:

    expected[name] = calibration[name]

expected["conformal_coverage"] = (
    mondrian["observed_coverage"]
)

expected["legitimate_coverage"] = (
    mondrian["legitimate_coverage"]
)

expected["phishing_coverage"] = (
    mondrian["phishing_coverage"]
)

for name in [
    "phishing_allow_rate",
    "phishing_non_allow_rate",
    "phishing_high_risk_rate",
    "legitimate_allow_rate",
    "legitimate_high_risk_rate",
    "warning_rate",
    "high_risk_precision"
]:

    expected[name] = decision[name]

for level in [
    "0.01",
    "0.001",
    "0.0001"
]:

    expected[
        f"TPR_at_FPR_{level}"
    ] = low_fpr[level][
        "maximum_observed_TPR"
    ]

assert set(expected) == set(METRIC_NAMES)

for name, value in expected.items():

    assert np.isclose(
        point[name],
        value,
        rtol=1e-8,
        atol=1e-10
    ), (
        f"Point metric mismatch: {name}"
    )

print("Original metrics reproduced:", len(point))
print("POINT_ESTIMATE_REPRODUCTION_PASSED")

save_json(
    OUT / "point_estimates.json",
    point
)

# ==================================================
# 6. CLUSTER BOOTSTRAP WITH CHECKPOINTS
# ==================================================

print("\n[6/8] Running Domain Cluster Bootstrap...")

config = {
    "project": "PhishGuard B3-ACI-QD",
    "architecture": "Model B V3",
    "stage": "9C",
    "method": "Domain Cluster Percentile Bootstrap",
    "sampling_unit": "domain_group",
    "samples": N,
    "domain_groups": G,
    "replicates": REPLICATES,
    "confidence_level": CONFIDENCE,
    "random_seed": SEED,
    "checkpoint_every": CHECKPOINT_EVERY,
    "metric_names": METRIC_NAMES,
    "estimand": "URL-weighted performance",
    "model_retrained": False,
    "test_used_for_tuning": False,
    "test_manifest_sha256": sha256(
        TEST / "manifest.json"
    ),
    "subgroup_manifest_sha256": sha256(
        SUBGROUP / "manifest.json"
    ),
    "implementation_sha256": sha256(
        Path(__file__)
    )
}

config_path = OUT / "bootstrap_config.json"

if config_path.exists():

    assert read_json(config_path) == config

else:

    save_json(config_path, config)

checkpoint = OUT / "bootstrap_checkpoint.npz"

results = np.full(
    (REPLICATES, len(METRIC_NAMES)),
    np.nan,
    dtype=np.float64
)

sample_sizes = np.zeros(
    REPLICATES,
    dtype=np.int64
)

completed = 0

if checkpoint.exists():

    with np.load(
        checkpoint,
        allow_pickle=False
    ) as cp:

        results = cp["results"]

        sample_sizes = cp["sample_sizes"]

        completed = int(
            cp["completed"].item()
        )

    assert results.shape == (
        REPLICATES,
        len(METRIC_NAMES)
    )

    assert sample_sizes.shape == (
        REPLICATES,
    )

    assert 0 <= completed <= REPLICATES

    print(
        "Resuming from:",
        completed
    )

def save_checkpoint(done):

    temporary = OUT / "bootstrap_checkpoint.tmp"

    with temporary.open("wb") as f:

        np.savez_compressed(
            f,
            results=results,
            sample_sizes=sample_sizes,
            completed=np.array(done)
        )

    temporary.replace(checkpoint)

start = time.perf_counter()

for b in range(
    completed,
    REPLICATES
):

    # Independent deterministic seed per replicate.
    # Allows exact continuation after interruption.

    rng = np.random.default_rng(
        np.random.SeedSequence(
            [SEED, b]
        )
    )

    selected_domains = rng.integers(
        0,
        G,
        size=G
    )

    multiplicity = np.bincount(
        selected_domains,
        minlength=G
    )

    assert int(multiplicity.sum()) == G

    # Every URL from a selected domain receives
    # the same cluster multiplicity.

    weights = multiplicity[inverse]

    sample_sizes[b] = int(weights.sum())

    results[b] = evaluate(
        weights
    )

    completed = b + 1

    if (
        completed % CHECKPOINT_EVERY == 0
        or completed == REPLICATES
    ):

        save_checkpoint(completed)

        elapsed = (
            time.perf_counter() - start
        )

        print(
            f"Bootstrap {completed}/{REPLICATES} "
            f"({100 * completed / REPLICATES:.1f}%) "
            f"Elapsed={elapsed:.2f}s",
            flush=True
        )

assert completed == REPLICATES

print("BOOTSTRAP_REPLICATES_COMPLETED")

# ==================================================
# 7. COMPUTE 95% CONFIDENCE INTERVALS
# ==================================================

print("\n[7/8] Computing confidence intervals...")

tail = (
    1.0 - CONFIDENCE
) / 2.0

intervals = []

for j, name in enumerate(METRIC_NAMES):

    column = results[:, j]

    valid = column[
        np.isfinite(column)
    ]

    assert len(valid) >= int(
        0.95 * REPLICATES
    ), f"Too few valid replicates: {name}"

    lower, upper = np.quantile(
        valid,
        [tail, 1.0 - tail]
    )

    item = {
        "metric": name,
        "point_estimate": point[name],
        "bootstrap_mean": float(valid.mean()),
        "bootstrap_standard_error": float(
            valid.std(ddof=1)
        ),
        "CI95_lower": float(lower),
        "CI95_upper": float(upper),
        "CI_width": float(upper - lower),
        "valid_replicates": len(valid),
        "invalid_replicates":
            REPLICATES - len(valid)
    }

    intervals.append(item)

    print(
        f"{name:28s} "
        f"Point={point[name]:.6f} "
        f"CI95=[{lower:.6f}, {upper:.6f}]"
    )

save_json(
    OUT / "bootstrap_confidence_intervals.json",
    intervals
)

with (
    OUT / "bootstrap_confidence_intervals.csv"
).open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(intervals[0])
    )

    writer.writeheader()
    writer.writerows(intervals)

np.save(
    OUT / "bootstrap_replicates.npy",
    results,
    allow_pickle=False
)

np.save(
    OUT / "bootstrap_sample_sizes.npy",
    sample_sizes,
    allow_pickle=False
)

# Evaluate coverage relative to nominal 95%.

coverage_checks = {}

interval_map = {
    r["metric"]: r
    for r in intervals
}

for name in [
    "conformal_coverage",
    "legitimate_coverage",
    "phishing_coverage"
]:

    r = interval_map[name]

    lower = r["CI95_lower"]
    upper = r["CI95_upper"]

    if lower >= 0.95:

        interpretation = (
            "INTERVAL_AT_OR_ABOVE_TARGET"
        )

    elif upper < 0.95:

        interpretation = (
            "INTERVAL_BELOW_TARGET"
        )

    else:

        interpretation = (
            "INTERVAL_INCLUDES_TARGET"
        )

    coverage_checks[name] = {
        "nominal_target": 0.95,
        "point_estimate": point[name],
        "CI95_lower": lower,
        "CI95_upper": upper,
        "interpretation": interpretation
    }

save_json(
    OUT / "coverage_target_analysis.json",
    coverage_checks
)

print("\nCOVERAGE TARGET ANALYSIS")

print(
    json.dumps(
        coverage_checks,
        indent=2
    )
)

# ==================================================
# 8. FINAL INTEGRITY AND REPORT
# ==================================================

print("\n[8/8] Final integrity verification...")

ev.verify_all()

ev.verify_manifest(
    TEST,
    "manifest.json"
)

ev.verify_manifest(
    SUBGROUP,
    "manifest.json"
)

assert sha256(
    TEST / "manifest.json"
) == config["test_manifest_sha256"]

assert sha256(
    SUBGROUP / "manifest.json"
) == config["subgroup_manifest_sha256"]

report = {
    "project": "PhishGuard B3-ACI-QD",
    "architecture": "Model B V3",
    "stage": "9C",
    "status": "DOMAIN_BOOTSTRAP_COMPLETED",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "method": "Cluster percentile bootstrap",
    "sampling_unit": "domain_group",
    "original_samples": N,
    "unique_domain_groups": G,
    "replicates": REPLICATES,
    "completed_replicates": completed,
    "confidence_level": CONFIDENCE,
    "metrics_evaluated": len(METRIC_NAMES),
    "point_estimate_reproduction_passed": True,
    "sample_size_statistics": {
        "minimum": int(sample_sizes.min()),
        "maximum": int(sample_sizes.max()),
        "mean": float(sample_sizes.mean())
    },
    "coverage_target_analysis": coverage_checks,
    "model_changed": False,
    "calibration_changed": False,
    "thresholds_changed": False,
    "training_repeated": False,
    "test_used_for_tuning": False,
    "previous_artifacts_unchanged": True,
    "limitations": [
        "Intervals condition on the frozen trained model",
        "Domain groups are assumed suitable resampling units",
        "Dependence across domains may remain",
        "Training and calibration uncertainty are not included",
        "Intervals are individual, not simultaneous",
        "Very low-FPR intervals may be unstable",
        "Historical metadata integrity remains unverified",
        "Label uncertainty is not captured",
        "External generalization is not established"
    ],
    "next_stage": "9D Extended Bias and Shortcut Analysis"
}

save_json(
    OUT / "stage9c_report.json",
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

print("\nFINAL BOOTSTRAP SUMMARY")

print("Domain groups:", G)
print("Completed replicates:", completed)
print("Confidence level:", CONFIDENCE)
print("Metrics evaluated:", len(METRIC_NAMES))

print("ALL_PREVIOUS_ARTIFACTS_UNCHANGED")
print("Training repeated: False")
print("Thresholds changed: False")
print("Test used for tuning: False")

print("\nSTAGE_9C_DOMAIN_BOOTSTRAP_COMPLETED")
print("READY_FOR_STAGE_9D")