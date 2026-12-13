import csv
import json

from pathlib import Path
from datetime import datetime, timezone

import numpy as np

import evaluate_final_stage9_v3 as ev

PROJECT = Path(__file__).resolve().parents[1]

TEST = ev.OUT

EVAL = (
    PROJECT /
    "artifacts/evaluation/model_b_v3"
)

SUBGROUP = EVAL / "subgroup_analysis"
BOOTSTRAP = EVAL / "domain_bootstrap"
AUDIT = EVAL / "shortcut_audit"
STRUCTURAL = EVAL / "structural_verification"

OUT = EVAL / "aci_shift_simulation"

META = (
    PROJECT /
    "artifacts/data_preparation/model_b_v3/sample_metadata_v3.csv"
)

N = 77493

ALPHA_INITIAL = 0.05
ALPHA_TARGET = 0.05
GAMMA = 0.005

WINDOW = 1000
DELAY = 100
SEED = 42

read_json = ev.read_json
save_json = ev.save_json
sha256 = ev.sha256

OUT.mkdir(parents=True, exist_ok=True)

print("PhishGuard B3-ACI-QD")
print("Stage 9E - ACI Distribution Shift Simulation V3")

# ==================================================
# 1. VERIFY FROZEN ARTIFACTS
# ==================================================

print("\n[1/9] Verifying frozen artifacts...", flush=True)

ev.verify_all()

previous_folders = [
    TEST,
    SUBGROUP,
    BOOTSTRAP,
    AUDIT,
    STRUCTURAL
]

for folder in previous_folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

assert read_json(
    TEST / "stage9a_report.json"
)["status"] == "INDEPENDENT_TEST_COMPLETED"

assert read_json(
    AUDIT / "stage9d_report.json"
)["status"] == "SHORTCUT_DIAGNOSTICS_COMPLETED"

assert read_json(
    STRUCTURAL /
    "structural_verification_report.json"
)["status"] == "STRUCTURAL_MAPPING_VERIFIED"

previous_hashes = {

    str(folder.relative_to(PROJECT)):

        sha256(folder / "manifest.json")

    for folder in previous_folders
}

if (OUT / "manifest.json").exists():

    ev.verify_manifest(
        OUT,
        "manifest.json"
    )

    print("Existing simulation verified.")
    print("No new simulation performed.")

    raise SystemExit(0)

print("FROZEN_ARTIFACTS_VERIFIED")

# ==================================================
# 2. LOAD INDEPENDENT TEST EVIDENCE
# ==================================================

print("\n[2/9] Loading frozen test evidence...")

def load_test(name):

    return np.load(
        TEST / f"{name}.npy",
        allow_pickle=False
    )

y = load_test(
    "test_labels"
).astype(np.int64)

pv0 = load_test(
    "test_pvalues_class_0"
).astype(np.float64)

pv1 = load_test(
    "test_pvalues_class_1"
).astype(np.float64)

original_covered = load_test(
    "test_conformal_covered"
).astype(bool)

sample_ids = np.load(
    SUBGROUP / "testing_sample_ids.npy",
    allow_pickle=False
)

for arr in [
    y,
    pv0,
    pv1,
    original_covered,
    sample_ids
]:

    assert arr.shape == (N,)

assert set(np.unique(y)) == {0, 1}

assert int(np.sum(y == 0)) == 40966
assert int(np.sum(y == 1)) == 36527

assert np.isfinite(pv0).all()
assert np.isfinite(pv1).all()

assert np.all((pv0 > 0) & (pv0 <= 1))
assert np.all((pv1 > 0) & (pv1 <= 1))

assert len(np.unique(sample_ids)) == N

true_pvalues = np.where(
    y == 0,
    pv0,
    pv1
)

assert np.array_equal(
    true_pvalues > ALPHA_INITIAL,
    original_covered
)

print("Testing samples:", N)

print("Frozen coverage:",
      float(original_covered.mean()))

print("TEST_EVIDENCE_VERIFIED")

# ==================================================
# 3. ALIGN SOURCE METADATA
# ==================================================

print("\n[3/9] Aligning source metadata...")

domain_summary = read_json(
    SUBGROUP / "domain_summary.json"
)

metadata_hash = sha256(META)

assert metadata_hash == (
    domain_summary["metadata_sha256"]
)

id_index = {

    sid: i

    for i, sid in enumerate(
        sample_ids.tolist()
    )
}

source_values = np.full(
    N,
    None,
    dtype=object
)

with META.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    required = {
        "sample_id",
        "label",
        "source_name"
    }

    assert required.issubset(
        set(reader.fieldnames or [])
    )

    for row in reader:

        sid = row["sample_id"]

        if sid not in id_index:

            continue

        i = id_index[sid]

        assert source_values[i] is None

        assert int(row["label"]) == int(y[i])

        source_values[i] = (
            row["source_name"].strip()
            or "UNKNOWN"
        )

assert all(
    isinstance(value, str)

    for value in source_values
)

sources = np.asarray(
    source_values,
    dtype=str
)

assert len(np.unique(sources)) == 17

del id_index
del source_values

print("Source groups:",
      len(np.unique(sources)))

print("METADATA_ALIGNMENT_PASSED")

# ==================================================
# 4. BUILD SIMULATION SCENARIOS
# ==================================================

print("\n[4/9] Preparing simulation scenarios...")

rng = np.random.default_rng(SEED)

permutation = rng.permutation(N)

baseline_size = N // 3

prefix = permutation[:baseline_size]
remaining = permutation[baseline_size:]

def build_scenario(parts):

    sequence = []
    phases = []

    position = 0

    for name, indices in parts:

        indices = np.asarray(
            indices,
            dtype=np.int64
        )

        if len(indices) == 0:

            continue

        start = position
        end = start + len(indices)

        sequence.append(indices)

        phases.append({
            "phase": name,
            "start": start,
            "end": end,
            "samples": len(indices)
        })

        position = end

    order = np.concatenate(sequence)

    assert order.shape == (N,)

    assert np.array_equal(
        np.sort(order),
        np.arange(N)
    )

    return {
        "order": order,
        "phases": phases
    }

# Scenario 1:
# Random-order control.

control_parts = np.array_split(
    permutation,
    3
)

control = build_scenario([

    (
        f"random_phase_{i + 1}",
        part
    )

    for i, part in enumerate(control_parts)
])

# Scenario 2:
# Extreme class-prior shift.
# Existing samples only, without replacement.

label_shift = build_scenario([

    (
        "mixed_baseline",
        prefix
    ),

    (
        "phishing_only_shift",
        remaining[y[remaining] == 1]
    ),

    (
        "legitimate_only_shift",
        remaining[y[remaining] == 0]
    )
])

# Scenario 3:
# Source composition changes.
# Alphabetical source order, not error-based order.

source_parts = [
    ("mixed_baseline", prefix)
]

for name in sorted(
    np.unique(sources[remaining])
):

    indices = remaining[
        sources[remaining] == name
    ]

    source_parts.append(
        (f"source::{name}", indices)
    )

source_shift = build_scenario(
    source_parts
)

scenarios = {

    "random_control": control,

    "label_prior_shift": label_shift,

    "source_composition_shift": source_shift
}

for name, scenario in scenarios.items():

    print(
        name,
        "Samples:", len(scenario["order"]),
        "Phases:", len(scenario["phases"])
    )

config = {

    "project": "PhishGuard B3-ACI-QD",

    "architecture": "Model B V3",

    "stage": "9E",

    "evaluation_type":
        "Offline retrospective simulation",

    "alpha_initial": ALPHA_INITIAL,

    "alpha_target": ALPHA_TARGET,

    "gamma": GAMMA,

    "rolling_window": WINDOW,

    "feedback_delay_samples": DELAY,

    "random_seed": SEED,

    "scenarios": list(scenarios),

    "samples_per_scenario": N,

    "sampling_without_replacement": True,

    "existing_urls_only": True,

    "synthetic_urls_generated": False,

    "feedback_labels":
        "Existing dataset labels used as simulated feedback",

    "independently_verified_feedback": False,

    "operational_aci_enabled": False,

    "stage6b_implementation_executed": False,

    "previous_manifest_hashes":
        previous_hashes,

    "implementation_sha256":
        sha256(Path(__file__))
}

save_json(
    OUT / "simulation_config.json",
    config
)

print("SIMULATION_SCENARIOS_PREPARED")

# ==================================================
# 5. DEFINE STATIC AND ADAPTIVE INFERENCE
# ==================================================

print("\n[5/9] Preparing ACI simulation...")

def simulate(order, adaptive, delay):

    labels = y[order]

    p0 = pv0[order]
    p1 = pv1[order]

    n = len(order)

    alpha = ALPHA_INITIAL

    alpha_history = np.empty(
        n,
        dtype=np.float64
    )

    prediction_sets = np.empty(
        n,
        dtype=np.uint8
    )

    errors = np.zeros(
        n,
        dtype=np.int8
    )

    updates = 0
    applied_errors = 0

    for t in range(n):

        # Store alpha BEFORE current prediction.

        alpha_history[t] = alpha

        # Prediction set uses current alpha only.

        if alpha <= 0:

            code = 3

        elif alpha >= 1:

            code = 0

        else:

            include0 = int(
                p0[t] > alpha
            )

            include1 = int(
                p1[t] > alpha
            )

            code = (
                include0
                + 2 * include1
            )

        prediction_sets[t] = code

        # Evaluate using the original prediction set.
        # Labels are simulated feedback, not verified
        # operational feedback.

        true_bit = (
            1 << int(labels[t])
        )

        errors[t] = int(
            (code & true_bit) == 0
        )

        # Update AFTER the current prediction.
        # Delayed mode uses the previously stored error.

        feedback_index = t - delay

        if adaptive and feedback_index >= 0:

            error = int(
                errors[feedback_index]
            )

            alpha += GAMMA * (
                ALPHA_TARGET - error
            )

            updates += 1
            applied_errors += error

    if adaptive:

        expected_updates = max(
            0,
            n - delay
        )

        assert updates == expected_updates

        expected_alpha = (

            ALPHA_INITIAL

            + GAMMA * (

                ALPHA_TARGET * updates

                - applied_errors
            )
        )

        assert np.isclose(
            alpha,
            expected_alpha,
            atol=1e-8,
            rtol=0
        )

    else:

        assert updates == 0

        assert np.all(
            alpha_history == ALPHA_INITIAL
        )

    return {

        "labels": labels,

        "prediction_sets":
            prediction_sets,

        "covered":
            errors == 0,

        "alpha_history":
            alpha_history,

        "final_alpha":
            float(alpha),

        "feedback_updates":
            updates,

        "applied_feedback_errors":
            applied_errors,

        "pending_feedback":
            min(delay, n) if adaptive else 0
    }

# Prediction set codes:
# 0 = empty
# 1 = legitimate only
# 2 = phishing only
# 3 = both classes

def safe_mean(values):

    if len(values) == 0:

        return None

    return float(np.mean(values))

def summarize(result, start=0, end=None):

    labels = result["labels"][start:end]

    covered = result["covered"][start:end]

    sets = result["prediction_sets"][start:end]

    alphas = result["alpha_history"][start:end]

    n = len(labels)

    assert n > 0

    singleton = (
        (sets == 1)
        | (sets == 2)
    )

    return {

        "samples": n,

        "legitimate":
            int(np.sum(labels == 0)),

        "phishing":
            int(np.sum(labels == 1)),

        "phishing_fraction":
            float(labels.mean()),

        "coverage":
            float(covered.mean()),

        "legitimate_coverage":
            safe_mean(
                covered[labels == 0]
            ),

        "phishing_coverage":
            safe_mean(
                covered[labels == 1]
            ),

        "singleton_rate":
            float(singleton.mean()),

        "singleton_accuracy":
            safe_mean(
                covered[singleton]
            ),

        "ambiguity_rate":
            float(np.mean(sets == 3)),

        "empty_set_rate":
            float(np.mean(sets == 0)),

        "average_set_size": float(

            np.mean(
                (sets & 1) != 0
            )

            + np.mean(
                (sets & 2) != 0
            )
        ),

        "mean_alpha":
            float(alphas.mean()),

        "minimum_alpha":
            float(alphas.min()),

        "maximum_alpha":
            float(alphas.max()),

        "alpha_at_or_below_zero_rate":
            float(np.mean(alphas <= 0)),

        "alpha_at_or_above_one_rate":
            float(np.mean(alphas >= 1)),

        "small_phase_warning":
            n < 100
    }

def rolling_coverage(covered):

    assert len(covered) >= WINDOW

    cumulative = np.concatenate([

        [0],

        np.cumsum(
            covered,
            dtype=np.int64
        )
    ])

    return (

        cumulative[WINDOW:]

        - cumulative[:-WINDOW]

    ) / WINDOW

def rolling_summary(values):

    target = 1.0 - ALPHA_TARGET

    return {

        "window": WINDOW,

        "windows": len(values),

        "minimum_rolling_coverage":
            float(values.min()),

        "maximum_rolling_coverage":
            float(values.max()),

        "mean_rolling_coverage":
            float(values.mean()),

        "mean_absolute_target_deviation":
            float(
                np.mean(
                    np.abs(values - target)
                )
            ),

        "fraction_windows_below_target":
            float(np.mean(values < target))
    }

print("ACI_SIMULATION_FUNCTIONS_READY")

# ==================================================
# 6. RUN ALL SCENARIOS
# ==================================================

print("\n[6/9] Running simulation scenarios...")

all_results = []
all_phases = []

methods = [

    ("static_mondrian", False, 0),

    ("aci_immediate", True, 0),

    ("aci_delayed_100", True, DELAY)
]

original_mondrian = read_json(
    TEST / "mondrian_test_metrics.json"
)

for scenario_name, scenario in scenarios.items():

    print(
        "\nScenario:",
        scenario_name,
        flush=True
    )

    order = scenario["order"]

    trace = {
        "test_row_indices": order
    }

    for method_name, adaptive, delay in methods:

        result = simulate(
            order,
            adaptive,
            delay
        )

        overall = summarize(result)

        rolling = rolling_coverage(
            result["covered"]
        )

        if not adaptive:

            assert np.array_equal(

                result["covered"],

                original_covered[order]
            )

            assert np.isclose(

                overall["coverage"],

                original_mondrian[
                    "observed_coverage"
                ]
            )

            assert int(np.sum(

                result["prediction_sets"] == 3

            )) == original_mondrian["both_classes"]

            assert int(np.sum(

                result["prediction_sets"] == 0

            )) == original_mondrian["empty_set"]

        overall.update({

            "scenario": scenario_name,

            "method": method_name,

            "target_coverage":
                1.0 - ALPHA_TARGET,

            "feedback_delay":
                delay,

            "feedback_updates":
                result["feedback_updates"],

            "pending_feedback":
                result["pending_feedback"],

            "final_alpha":
                result["final_alpha"],

            "rolling_metrics":
                rolling_summary(rolling)
        })

        all_results.append(overall)

        for phase in scenario["phases"]:

            row = summarize(

                result,

                phase["start"],

                phase["end"]
            )

            row.update({

                "scenario": scenario_name,

                "method": method_name,

                "phase": phase["phase"]
            })

            all_phases.append(row)

        trace[
            method_name + "_alpha"
        ] = result["alpha_history"]

        trace[
            method_name + "_sets"
        ] = result["prediction_sets"]

        trace[
            method_name + "_covered"
        ] = result["covered"]

        trace[
            method_name + "_rolling_coverage"
        ] = rolling

        print(

            f"{method_name:20s} "

            f"Coverage={overall['coverage']:.6f} "

            f"Singleton={overall['singleton_rate']:.6f} "

            f"Empty={overall['empty_set_rate']:.6f} "

            f"AlphaFinal={overall['final_alpha']:.6f}",

            flush=True
        )

    np.savez_compressed(

        OUT / f"{scenario_name}_trace.npz",

        **trace
    )

assert len(all_results) == 9

print("\nALL_SIMULATIONS_COMPLETED")

# ==================================================
# 7. COMPARE STATIC AND ADAPTIVE METHODS
# ==================================================

print("\n[7/9] Comparing static and adaptive coverage...")

comparisons = []

for scenario_name in scenarios:

    records = {

        r["method"]: r

        for r in all_results

        if r["scenario"] == scenario_name
    }

    static = records["static_mondrian"]

    for method_name in [

        "aci_immediate",

        "aci_delayed_100"
    ]:

        adaptive = records[method_name]

        comparison = {

            "scenario": scenario_name,

            "method": method_name,

            "static_coverage":
                static["coverage"],

            "adaptive_coverage":
                adaptive["coverage"],

            "coverage_difference": (

                adaptive["coverage"]

                - static["coverage"]
            ),

            "static_rolling_target_deviation":

                static["rolling_metrics"][
                    "mean_absolute_target_deviation"
                ],

            "adaptive_rolling_target_deviation":

                adaptive["rolling_metrics"][
                    "mean_absolute_target_deviation"
                ],

            "average_set_size_difference": (

                adaptive["average_set_size"]

                - static["average_set_size"]
            ),

            "ambiguity_rate_difference": (

                adaptive["ambiguity_rate"]

                - static["ambiguity_rate"]
            ),

            "empty_set_rate_difference": (

                adaptive["empty_set_rate"]

                - static["empty_set_rate"]
            )
        }

        comparisons.append(comparison)

        print(
            json.dumps(
                comparison,
                indent=2
            )
        )

save_json(

    OUT / "scenario_comparisons.json",

    comparisons
)

# ==================================================
# 8. SAVE SIMULATION REPORTS
# ==================================================

print("\n[8/9] Saving simulation results...")

save_json(

    OUT / "scenario_metrics.json",

    all_results
)

save_json(

    OUT / "phase_metrics.json",

    all_phases
)

def export_csv(path, records):

    flattened = []

    for row in records:

        item = {}

        for key, value in row.items():

            if isinstance(value, dict):

                for subkey, subvalue in value.items():

                    item[
                        key + "_" + subkey
                    ] = subvalue

            else:

                item[key] = value

        flattened.append(item)

    with path.open(

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(flattened[0])
        )

        writer.writeheader()

        writer.writerows(flattened)

export_csv(

    OUT / "scenario_metrics.csv",

    all_results
)

export_csv(

    OUT / "phase_metrics.csv",

    all_phases
)

export_csv(

    OUT / "scenario_comparisons.csv",

    comparisons
)

# ==================================================
# 9. FINAL INTEGRITY AND REPORT
# ==================================================

print("\n[9/9] Final integrity verification...")

ev.verify_all()

for folder in previous_folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

    key = str(
        folder.relative_to(PROJECT)
    )

    assert sha256(

        folder / "manifest.json"

    ) == previous_hashes[key]

assert sha256(META) == metadata_hash

report = {

    "project": "PhishGuard B3-ACI-QD",

    "architecture": "Model B V3",

    "stage": "9E",

    "status": "ACI_OFFLINE_SIMULATION_COMPLETED",

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "scenarios": 3,

    "methods": 3,

    "completed_experiments": 9,

    "samples_per_experiment": N,

    "static_coverage_reproduced": True,

    "adaptive_update_identity_verified": True,

    "target_coverage":
        1.0 - ALPHA_TARGET,

    "gamma": GAMMA,

    "feedback_delay": DELAY,

    "model_changed": False,

    "calibration_changed": False,

    "decision_thresholds_changed": False,

    "training_repeated": False,

    "test_used_for_tuning": False,

    "operational_aci_enabled": False,

    "verified_real_feedback_available": False,

    "operational_evaluation_completed": False,

    "stage6b_implementation_parity_tested": False,

    "previous_artifacts_unchanged": True,

    "limitations": [

        "Retrospective simulation only",

        "Existing labels are not independently verified",

        "Scenarios are constructed, not chronological",

        "Class-prior shift is an extreme stress scenario",

        "Source and class distributions are confounded",

        "All scenarios reuse the same testing dataset",

        "Simulated delay is measured in sample counts",

        "ACI targets marginal, not class-wise coverage",

        "Rolling-window coverage is not guaranteed",

        "Coverage may improve by producing larger sets",

        "Real operational feedback validation is pending",

        "Stage 6B production implementation parity is pending",

        "Independent external Gold evaluation is pending"
    ],

    "next_stage": "9F External Gold Evaluation"
}

save_json(

    OUT / "stage9e_report.json",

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

ev.verify_manifest(
    OUT,
    "manifest.json"
)

print("\nFINAL ACI SIMULATION SUMMARY")

print("Scenarios: 3")

print("Methods: 3")

print("Completed experiments: 9")

print("Target coverage: 95%")

print("Gamma:", GAMMA)

print("Feedback delay:", DELAY)

print("STATIC_COVERAGE_REPRODUCED")

print("ACI_UPDATE_IDENTITY_VERIFIED")

print("ALL_PREVIOUS_ARTIFACTS_UNCHANGED")

print("Training repeated: False")

print("Test used for tuning: False")

print("Operational ACI enabled: False")

print("Verified real feedback: False")

print("\nSTAGE_9E_ACI_OFFLINE_SIMULATION_COMPLETED")

print("READY_FOR_REVIEW")