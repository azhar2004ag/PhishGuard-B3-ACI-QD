import csv
import json
import re

from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

import numpy as np
import joblib

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    f1_score
)

import evaluate_final_stage9_v3 as ev

PROJECT = Path(__file__).resolve().parents[1]

BASE = ev.BASE
ROOT = ev.ROOT
FINAL = ev.FINAL
TEST = ev.OUT

EVAL = (
    PROJECT /
    "artifacts/evaluation/model_b_v3"
)

SUBGROUP = EVAL / "subgroup_analysis"

BOOTSTRAP = EVAL / "domain_bootstrap"

OUT = EVAL / "shortcut_audit"

META = (
    PROJECT /
    "artifacts/data_preparation/model_b_v3/sample_metadata_v3.csv"
)

OUT.mkdir(parents=True, exist_ok=True)

read_json = ev.read_json
save_json = ev.save_json
sha256 = ev.sha256

print("PhishGuard B3-ACI-QD")

print("Stage 9D - Extended Bias and Shortcut Analysis V3")

# ==================================================
# 1. VERIFY FROZEN ARTIFACTS
# ==================================================

print("\n[1/9] Verifying frozen artifacts...", flush=True)

ev.verify_all()

for folder in [
    TEST,
    SUBGROUP,
    BOOTSTRAP
]:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

assert read_json(
    TEST / "stage9a_report.json"
)["status"] == "INDEPENDENT_TEST_COMPLETED"

assert read_json(
    SUBGROUP / "stage9b_report.json"
)["status"] == "SUBGROUP_ANALYSIS_COMPLETED"

assert read_json(
    BOOTSTRAP / "stage9c_report.json"
)["status"] == "DOMAIN_BOOTSTRAP_COMPLETED"

raw = (
    ROOT / "input_hashes_before.csv"
).read_bytes()

if raw.startswith((b"\xff\xfe", b"\xfe\xff")):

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

def verify_input(path):

    assert path.is_file(), str(path)

    assert path.resolve() in hashes, str(path)

    assert sha256(path) == hashes[
        path.resolve()
    ], str(path)

print("FROZEN_ARTIFACTS_VERIFIED")

if (OUT / "manifest.json").exists():

    ev.verify_manifest(
        OUT,
        "manifest.json"
    )

    print("Existing shortcut audit verified.")
    print("No previous results overwritten.")

    raise SystemExit(0)

# ==================================================
# 2. LOAD SAVED TEST EVIDENCE
# ==================================================

print("\n[2/9] Loading saved test evidence...")

def load_test(name):

    return np.load(
        TEST / f"{name}.npy",
        allow_pickle=False
    )

y = load_test("test_labels")

pred = load_test(
    "test_svm_predictions"
)

scores = load_test(
    "test_svm_scores"
).astype(np.float64)

prob = load_test(
    "test_phishing_probabilities"
)

decisions = load_test(
    "test_decisions"
)

N = 77493

for arr in [
    y, pred, scores,
    prob, decisions
]:

    assert arr.shape == (N,)

assert int(np.sum(y == 0)) == 40966

assert int(np.sum(y == 1)) == 36527

assert np.isfinite(scores).all()

assert np.isfinite(prob).all()

assert int(np.sum(
    (y == 1) & (pred == 0)
)) == 4659

assert int(np.sum(
    (y == 0) & (pred == 1)
)) == 971

assert int(np.sum(
    (y == 1) & (decisions == "ALLOW")
)) == 558

print("TEST_EVIDENCE_VERIFIED")

# ==================================================
# 3. VERIFY METADATA AND ROW ALIGNMENT
# ==================================================

print("\n[3/9] Verifying metadata alignment...")

metadata_hash = sha256(META)

domain_summary = read_json(
    SUBGROUP / "domain_summary.json"
)

assert metadata_hash == (
    domain_summary["metadata_sha256"]
)

def load_rows(split):

    rows_path = BASE / f"{split}_rows.csv"

    labels_path = BASE / f"{split}_labels.npy"

    verify_input(rows_path)

    verify_input(labels_path)

    labels = np.load(
        labels_path,
        allow_pickle=False
    )

    ids = []
    indices = []
    row_labels = []

    with rows_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        for row in csv.DictReader(f):

            ids.append(row["sample_id"])

            indices.append(
                int(row["row_index"])
            )

            row_labels.append(
                int(row["label"])
            )

    assert len(ids) == len(labels)

    assert len(set(ids)) == len(ids)

    assert np.array_equal(
        labels,
        np.asarray(row_labels)
    )

    n = len(ids)

    assert indices in [
        list(range(n)),
        list(range(1, n + 1))
    ]

    return ids, labels

train_ids, train_y = load_rows(
    "training"
)

test_ids, test_y = load_rows(
    "testing"
)

assert len(train_ids) == 480152

assert len(test_ids) == N

assert np.array_equal(
    y,
    test_y
)

assert not (
    set(train_ids) & set(test_ids)
)

saved_ids = np.load(
    SUBGROUP / "testing_sample_ids.npy",
    allow_pickle=False
)

assert np.array_equal(
    saved_ids,
    np.array(test_ids, dtype=str)
)

FIELDS = [
    "source_name",
    "source_family",
    "confidence_tier"
]

train_meta = {

    field: np.full(
        len(train_ids),
        None,
        dtype=object
    )

    for field in FIELDS
}

test_meta = {

    field: np.full(
        N,
        None,
        dtype=object
    )

    for field in FIELDS
}

train_index = {
    sid: i
    for i, sid in enumerate(train_ids)
}

test_index = {
    sid: i
    for i, sid in enumerate(test_ids)
}

with META.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    required = {
        "sample_id",
        "label",
        *FIELDS
    }

    assert required.issubset(
        set(reader.fieldnames or [])
    )

    for row in reader:

        sid = row["sample_id"]

        if sid in train_index:

            i = train_index[sid]

            target = train_meta

            expected_label = train_y[i]

        elif sid in test_index:

            i = test_index[sid]

            target = test_meta

            expected_label = y[i]

        else:

            continue

        assert int(row["label"]) == int(
            expected_label
        )

        for field in FIELDS:

            assert target[field][i] is None

            target[field][i] = (
                row[field].strip()
                or "UNKNOWN"
            )

for field in FIELDS:

    assert all(
        isinstance(v, str)
        for v in train_meta[field]
    )

    assert all(
        isinstance(v, str)
        for v in test_meta[field]
    )

print("Training rows aligned:", len(train_ids))

print("Testing rows aligned:", len(test_ids))

print("Sample ID overlap: 0")

print("METADATA_ALIGNMENT_PASSED")

del train_index, test_index

# ==================================================
# 4. SOURCE AND CONFIDENCE SHORTCUT DIAGNOSTICS
# ==================================================

print("\n[4/9] Auditing source-label associations...")

def source_diagnostic(field):

    counts = defaultdict(
        lambda: [0, 0]
    )

    for value, label in zip(
        train_meta[field],
        train_y
    ):

        counts[value][int(label)] += 1

    prior = float(train_y.mean())

    # Diagnostic lookup estimated from
    # Training labels only.
    # No changes to the deployed classifier.

    rates = {

        name:
            (c[1] + 0.5)
            / (sum(c) + 1.0)

        for name, c in counts.items()
    }

    diagnostic_scores = np.array([

        rates.get(value, prior)

        for value in test_meta[field]

    ])

    diagnostic_pred = (
        diagnostic_scores >= 0.5
    ).astype(np.int8)

    pure_groups = [

        name for name, c in counts.items()

        if c[0] == 0 or c[1] == 0
    ]

    table = []

    for name in sorted(counts):

        c0, c1 = counts[name]

        table.append({

            "group": name,

            "training_legitimate": c0,

            "training_phishing": c1,

            "training_samples": c0 + c1,

            "training_label_exclusive":
                c0 == 0 or c1 == 0
        })

    result = {

        "field": field,

        "fit_split": "training",

        "evaluation_split": "testing",

        "diagnostic_only": True,

        "deployed_model_changed": False,

        "training_groups": len(counts),

        "label_exclusive_groups":
            len(pure_groups),

        "training_rows_in_exclusive_groups":
            sum(
                sum(counts[name])
                for name in pure_groups
            ),

        "unseen_testing_rows": int(
            sum(
                value not in counts
                for value in test_meta[field]
            )
        ),

        "diagnostic_accuracy": float(
            accuracy_score(
                y,
                diagnostic_pred
            )
        ),

        "diagnostic_roc_auc": float(
            roc_auc_score(
                y,
                diagnostic_scores
            )
        ),

        "group_counts": table
    }

    return result

source_results = [

    source_diagnostic(field)

    for field in FIELDS
]

for r in source_results:

    print(
        r["field"],
        "Groups:", r["training_groups"],
        "Exclusive:", r["label_exclusive_groups"],
        "Diagnostic AUC:",
        round(r["diagnostic_roc_auc"], 6)
    )

save_json(
    OUT / "source_shortcut_diagnostics.json",
    source_results
)

print("SOURCE_SHORTCUT_AUDIT_COMPLETED")

# ==================================================
# 5. VERIFY FEATURE SCHEMA
# ==================================================

print("\n[5/9] Verifying feature schema...")

schema_path = BASE / "feature_schema.json"

verify_input(schema_path)

schema = read_json(schema_path)

assert schema["n_features"] == 6652241

blocks = schema["blocks"]

block_names = [
    "word",
    "character",
    "structural",
    "entropy",
    "brand"
]

expected_sizes = {
    "word": 553106,
    "character": 6098945,
    "structural": 57,
    "entropy": 8,
    "brand": 125
}

offset = 0

for name in block_names:

    b = blocks[name]

    assert b["offset"] == offset

    assert b["size"] == (
        expected_sizes[name]
    )

    offset += b["size"]

assert offset == 6652241

structural = blocks["structural"]

# Resolve names from schema when available.
# Do not guess missing feature names.

def extract_names(value):

    if isinstance(value, list):

        if len(value) != 57:

            return None

        if all(
            isinstance(v, str)
            for v in value
        ):

            return value

        if all(
            isinstance(v, dict)
            and isinstance(v.get("name"), str)
            for v in value
        ):

            return [
                v["name"]
                for v in value
            ]

    return None

names = None
names_source = None

for key in [
    "feature_names",
    "names",
    "features",
    "columns",
    "ordered_features"
]:

    candidate = extract_names(
        structural.get(key)
    )

    if candidate is not None:

        names = candidate

        names_source = (
            "schema.blocks.structural."
            + key
        )

        break

if names is None:

    for key in [
        "structural_feature_names",
        "structural_features"
    ]:

        candidate = extract_names(
            schema.get(key)
        )

        if candidate is not None:

            names = candidate

            names_source = "schema." + key

            break

# Search only explicitly named structural
# feature-name files with original hashes.

if names is None:

    for filename in [
        "structural_feature_names.json",
        "structural_features.json",
        "structural_columns.json"
    ]:

        path = BASE / filename

        if (
            path.is_file()
            and path.resolve() in hashes
        ):

            verify_input(path)

            data = read_json(path)

            candidate = extract_names(data)

            if (
                candidate is None
                and isinstance(data, dict)
            ):

                for key in [
                    "feature_names",
                    "names",
                    "features",
                    "columns"
                ]:

                    candidate = extract_names(
                        data.get(key)
                    )

                    if candidate is not None:

                        break

            if candidate is not None:

                names = candidate

                names_source = filename

                break

previous_columns = {

    "HTTP": 6652053,

    "HTTPS": 6652054,

    "Schemeless": 6652055,

    "IPv4": 6652056,

    "IPv6": 6652057,

    "Port": 6652058,

    "Userinfo": 6652061,

    "Fragment": 6652064,

    "Punycode": 6652066,

    "Unicode": 6652067,

    "Query": 6652070,

    "Percent Encoding": 6652075
}

mapping = []

for label, index in previous_columns.items():

    local = (
        index - structural["offset"]
    )

    assert 0 <= local < 57

    actual = (
        names[local]
        if names is not None
        else None
    )

    mapping.append({

        "previous_label": label,

        "global_index": index,

        "local_index": local,

        "schema_feature_name": actual
    })

    print(
        label,
        "->",
        actual if actual else "UNRESOLVED"
    )

schema_report = {

    "block_offsets_verified": True,

    "block_sizes_verified": True,

    "structural_names_found":
        names is not None,

    "names_source": names_source,

    "structural_block_keys":
        list(structural.keys()),

    "schema_top_level_keys":
        list(schema.keys()),

    "previous_column_mapping": mapping,

    "semantic_mapping_requires_review": True
}

save_json(
    OUT / "feature_schema_audit.json",
    schema_report
)

print("FEATURE_BLOCK_SCHEMA_VERIFIED")

# ==================================================
# 6. STRUCTURAL DISTRIBUTION DIAGNOSTICS
# ==================================================

print("\n[6/9] Auditing structural distributions...")

train_path = BASE / "training_features.npz"

test_path = BASE / "testing_features.npz"

verify_input(train_path)

verify_input(test_path)

columns = list(
    previous_columns.values()
)

Xtrain = load_npz(
    train_path
)

assert Xtrain.shape == (
    480152,
    6652241
)

train_structure = (
    Xtrain[:, columns].toarray() != 0
)

del Xtrain

Xtest = load_npz(
    test_path
)

assert Xtest.shape == (
    N,
    6652241
)

test_structure = (
    Xtest[:, columns].toarray() != 0
)

def ratio(a, b):

    if b == 0:

        return None

    return float(a / b)

structural_results = []

for i, (label, index) in enumerate(
    previous_columns.items()
):

    tr = train_structure[:, i]

    te = test_structure[:, i]

    tr0 = int(np.sum(
        tr & (train_y == 0)
    ))

    tr1 = int(np.sum(
        tr & (train_y == 1)
    ))

    te0 = int(np.sum(
        te & (y == 0)
    ))

    te1 = int(np.sum(
        te & (y == 1)
    ))

    fn = int(np.sum(
        te & (y == 1) & (pred == 0)
    ))

    fp = int(np.sum(
        te & (y == 0) & (pred == 1)
    ))

    result = {

        "previous_label": label,

        "schema_feature_name":
            mapping[i]["schema_feature_name"],

        "column_index": index,

        "training_legitimate": tr0,

        "training_phishing": tr1,

        "testing_legitimate": te0,

        "testing_phishing": te1,

        "training_phishing_fraction":
            ratio(tr1, tr0 + tr1),

        "testing_phishing_fraction":
            ratio(te1, te0 + te1),

        "testing_FN": fn,

        "testing_FP": fp,

        "testing_FNR":
            ratio(fn, te1),

        "testing_FPR":
            ratio(fp, te0),

        "small_testing_group":
            te0 + te1 < 100,

        "semantic_mapping_provisional": True
    }

    structural_results.append(result)

save_json(
    OUT / "structural_distribution_audit.json",
    structural_results
)

del train_structure, test_structure

print("STRUCTURAL_DISTRIBUTION_AUDIT_COMPLETED")

# ==================================================
# 7. FEATURE BLOCK CONTRIBUTION ANALYSIS
# ==================================================

print("\n[7/9] Auditing feature block contributions...")

model_path = FINAL / "final_linear_svm.joblib"

model = joblib.load(model_path)

config = read_json(
    FINAL / "final_model_config.json"
)

assert all(

    float(w) == 1.0

    for w in config["feature_weights"].values()
)

assert model.n_features_in_ == 6652241

assert np.array_equal(
    model.classes_,
    [0, 1]
)

coef = np.asarray(
    model.coef_[0],
    dtype=np.float64
)

intercept = float(
    model.intercept_[0]
)

assert coef.shape == (6652241,)

assert np.isfinite(coef).all()

reconstructed = np.full(
    N,
    intercept,
    dtype=np.float64
)

contributions = {}

for name in block_names:

    start = blocks[name]["offset"]

    end = start + blocks[name]["size"]

    contribution = np.asarray(

        Xtest[:, start:end]
        @ coef[start:end],

        dtype=np.float64

    ).ravel()

    assert contribution.shape == (N,)

    assert np.isfinite(contribution).all()

    contributions[name] = contribution

    reconstructed += contribution

assert np.allclose(
    reconstructed,
    scores,
    rtol=1e-6,
    atol=1e-7
)

print("SVM_SCORE_DECOMPOSITION_PASSED")

baseline_auc = float(
    roc_auc_score(y, scores)
)

baseline_ap = float(
    average_precision_score(y, scores)
)

baseline_f1 = float(
    f1_score(y, pred)
)

block_results = []

for name in block_names:

    values = contributions[name]

    start = blocks[name]["offset"]

    end = start + blocks[name]["size"]

    weights = coef[start:end]

    # Diagnostic block removal only.
    # No model refitting or artifact modification.

    diagnostic_scores = scores - values

    diagnostic_pred = (
        diagnostic_scores > 0
    ).astype(np.int8)

    auc = float(
        roc_auc_score(
            y,
            diagnostic_scores
        )
    )

    ap = float(
        average_precision_score(
            y,
            diagnostic_scores
        )
    )

    f1 = float(
        f1_score(
            y,
            diagnostic_pred,
            zero_division=0
        )
    )

    result = {

        "block": name,

        "features": end - start,

        "coefficient_l2_norm": float(
            np.linalg.norm(weights)
        ),

        "nonzero_coefficients": int(
            np.count_nonzero(weights)
        ),

        "mean_absolute_score_contribution":
            float(np.mean(np.abs(values))),

        "score_contribution_std":
            float(values.std()),

        "original_roc_auc": baseline_auc,

        "diagnostic_without_block_auc": auc,

        "auc_change": auc - baseline_auc,

        "original_average_precision":
            baseline_ap,

        "diagnostic_without_block_AP": ap,

        "AP_change": ap - baseline_ap,

        "original_f1": baseline_f1,

        "diagnostic_without_block_f1": f1,

        "f1_change": f1 - baseline_f1,

        "model_refitted": False,

        "diagnostic_only": True
    }

    block_results.append(result)

    print(
        f"{name:12s} "
        f"Features={end-start:8d} "
        f"MeanAbsContribution="
        f"{result['mean_absolute_score_contribution']:.6f} "
        f"AUCChange={result['auc_change']:.6f}"
    )

save_json(
    OUT / "feature_block_diagnostics.json",
    block_results
)

del Xtest, model, coef

del contributions

print("FEATURE_BLOCK_AUDIT_COMPLETED")

# ==================================================
# 8. REVIEW LABEL CONFIDENCE AND LIMITATIONS
# ==================================================

print("\n[8/9] Reviewing label confidence...")

confidence = read_json(
    SUBGROUP / "confidence_analysis.json"
)

confidence_results = []

for r in confidence:

    confidence_results.append({

        "confidence_tier": r["group"],

        "samples": r["samples"],

        "legitimate": r["legitimate"],

        "phishing": r["phishing"],

        "FN": r["FN"],

        "FP": r["FP"],

        "phishing_allow":
            r["phishing_allow"],

        "FNR": r["FNR"],

        "FPR": r["FPR"],

        "phishing_allow_rate":
            r["phishing_allow_rate"],

        "independent_label_reverification":
            False
    })

save_json(
    OUT / "confidence_tier_audit.json",
    confidence_results
)

findings = {

    "source_association_detected": any(

        r["label_exclusive_groups"] > 0

        for r in source_results
    ),

    "structural_schema_names_found":
        names is not None,

    "structural_semantics_fully_verified":
        False,

    "metadata_matches_stage9b": True,

    "historical_metadata_integrity_verified":
        False,

    "source_metadata_used_by_deployed_model":
        False,

    "causal_shortcut_learning_proven":
        False,

    "label_errors_independently_confirmed":
        False,

    "block_removal_is_diagnostic_only":
        True,

    "model_changes_recommended_from_test":
        False,

    "external_evaluation_required":
        True
}

save_json(
    OUT / "audit_findings.json",
    findings
)

print("CONFIDENCE_AUDIT_COMPLETED")

# ==================================================
# 9. FINAL VERIFICATION AND REPORT
# ==================================================

print("\n[9/9] Final integrity verification...")

ev.verify_all()

for folder in [
    TEST,
    SUBGROUP,
    BOOTSTRAP
]:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

verify_input(train_path)

verify_input(test_path)

verify_input(schema_path)

assert sha256(META) == metadata_hash

assert sha256(model_path) == (
    ev.EXPECTED_MODEL_HASH
)

report = {

    "project": "PhishGuard B3-ACI-QD",

    "architecture": "Model B V3",

    "stage": "9D",

    "status": "SHORTCUT_DIAGNOSTICS_COMPLETED",

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "training_samples": len(train_y),

    "testing_samples": N,

    "source_diagnostics": len(source_results),

    "structural_diagnostics":
        len(structural_results),

    "feature_blocks_analyzed":
        len(block_results),

    "metadata_alignment_passed": True,

    "feature_block_schema_verified": True,

    "svm_score_decomposition_passed": True,

    "findings": findings,

    "model_changed": False,

    "calibration_changed": False,

    "thresholds_changed": False,

    "training_repeated": False,

    "test_used_for_tuning": False,

    "previous_artifacts_unchanged": True,

    "limitations": [

        "Source association does not prove causal shortcut learning",

        "Source-only lookup is an offline diagnostic, not a deployed model",

        "Block removal can create out-of-distribution inputs",

        "Coefficient norms alone do not measure feature importance",

        "Structural semantic mapping requires review",

        "Historical metadata integrity is not established",

        "Labels were not independently reverified",

        "No performance changes were made using test results",

        "External Gold evaluation remains pending"
    ],

    "next_stage":
        "9E ACI Distribution Shift Evaluation"
}

save_json(
    OUT / "stage9d_report.json",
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

print("\nFINAL SHORTCUT AUDIT SUMMARY")

print("Source diagnostics:", len(source_results))

print(
    "Structural diagnostics:",
    len(structural_results)
)

print("Feature blocks:", len(block_results))

print(
    "Structural names found:",
    names is not None
)

print("Metadata alignment: Passed")

print("SVM score reconstruction: Passed")

print("ALL_PREVIOUS_ARTIFACTS_UNCHANGED")

print("Training repeated: False")

print("Thresholds changed: False")

print("Test used for tuning: False")

print("\nSTAGE_9D_SHORTCUT_AUDIT_COMPLETED")

print("READY_FOR_REVIEW")