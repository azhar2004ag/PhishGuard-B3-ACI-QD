import sys
import csv
import json
import hashlib
import shutil
import tempfile

from pathlib import Path
from datetime import datetime, timezone

sys.dont_write_bytecode = True

import numpy as np

from scipy.sparse import load_npz

import evaluate_final_stage9_v3 as ev

from feature_stage3_v3 import (
    FrozenTransformer,
    PSL
)

PROJECT = Path(__file__).resolve().parents[1]

BASE = ev.BASE
TEST = ev.OUT

EVAL = (
    PROJECT /
    "artifacts/evaluation/model_b_v3"
)

PREP = (
    PROJECT /
    "artifacts/data_preparation/model_b_v3"
)

ADMISSION = EVAL / "external_gold/admission"

EXTERNAL = (
    EVAL /
    "external_gold/external_evaluation"
)

FINAL_REPORT = EVAL / "final_evaluation_report"

OUT = (
    EVAL /
    "external_gold/error_investigation"
)

COHORT = (
    ADMISSION /
    "eligible_strict_domain_independent.csv"
)

EXPECTED_HASH = (
    "9962ec464c9ddb5f463e011d7579448ac"
    "2a1c47ecd82c797f16320d54d77965a"
)

N = 5370
SEED = 42
BATCH = 256
REFERENCE_PER_CLASS = 1024
REVIEW_PER_STRATUM = 50

read_json = ev.read_json
save_json = ev.save_json
sha256 = ev.sha256

print("PhishGuard B3-ACI-QD")

print("Stage 9F-C - External Error Investigation")

# ==================================================
# 1. VERIFY FROZEN ARTIFACTS
# ==================================================

print("\n[1/10] Verifying frozen artifacts...", flush=True)

ev.verify_all()

previous_folders = [

    TEST,

    EVAL / "subgroup_analysis",

    EVAL / "domain_bootstrap",

    EVAL / "shortcut_audit",

    EVAL / "structural_verification",

    EVAL / "aci_shift_simulation",

    EXTERNAL,

    FINAL_REPORT
]

for folder in previous_folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

assert sha256(COHORT) == EXPECTED_HASH

if (OUT / "manifest.json").exists():

    ev.verify_manifest(
        OUT,
        "manifest.json"
    )

    print("Existing investigation verified.")

    raise SystemExit(0)

assert not OUT.exists() or not any(
    OUT.iterdir()
), "Incomplete investigation directory exists"

print("FROZEN_ARTIFACTS_VERIFIED")

# ==================================================
# 2. PROTECT INPUT FILES
# ==================================================

print("\n[2/10] Recording input hashes...")

feature_files = [

    BASE / "feature_schema.json",

    BASE / "feature_names.json",

    BASE / "numeric_scalers.json",

    BASE / "vocabularies.sqlite3",

    BASE / "testing_features.npz",

    BASE / "testing_rows.csv",

    BASE / "testing_labels.npy"
]

wal = BASE / "vocabularies.sqlite3-wal"

protected = set(feature_files)

if wal.exists():

    protected.add(wal)

protected.add(
    Path(PSL).resolve()
)

protected.add(
    PREP / "testing.csv"
)

protected.add(
    PROJECT / "scripts/feature_stage3_v3.py"
)

protected.add(
    PROJECT / "scripts/url_features.py"
)

for folder in previous_folders + [ADMISSION]:

    for path in folder.rglob("*"):

        if (
            path.is_file()
            and not path.name.endswith("-shm")
        ):

            protected.add(path.resolve())

protected = sorted(
    p.resolve()
    for p in protected
)

before = {

    str(path): sha256(path)

    for path in protected
}

print("Protected input files:", len(before))

raw = (
    ev.ROOT / "input_hashes_before.csv"
).read_bytes()

encoding = (

    "utf-16"

    if raw.startswith(
        (b"\xff\xfe", b"\xfe\xff")
    )

    else "utf-8-sig"
)

historical_hashes = {

    str(Path(row["Path"]).resolve()):

        row["Hash"].lower()

    for row in csv.DictReader(
        raw.decode(encoding).splitlines()
    )
}

for path in feature_files:

    key = str(path.resolve())

    assert key in historical_hashes, path.name

    assert before[key] == historical_hashes[key], path.name

print("HISTORICAL_FEATURE_HASHES_VERIFIED")

# ==================================================
# 3. LOAD SAVED EXTERNAL EVIDENCE
# ==================================================

print("\n[3/10] Loading saved evaluation evidence...")

with COHORT.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    rows = list(
        csv.DictReader(f)
    )

assert len(rows) == N

ids = np.array([
    row["candidate_id"]
    for row in rows
], dtype=str)

urls = [
    row["raw_url"]
    for row in rows
]

y = np.array([
    int(row["source_label"])
    for row in rows
], dtype=np.int64)

assert len(np.unique(ids)) == N

assert len(set(urls)) == N

assert int(np.sum(y == 0)) == 3521

assert int(np.sum(y == 1)) == 1849

for row in rows:

    actual = hashlib.sha256(
        row["raw_url"].encode("utf-8")
    ).hexdigest()

    assert actual == row["raw_sha256"].lower()

with np.load(

    EXTERNAL / "external_predictions.npz",

    allow_pickle=False

) as data:

    assert np.array_equal(
        data["candidate_ids"],
        ids
    )

    assert np.array_equal(
        data["labels"],
        y
    )

    pred = data["predictions"]

    scores = data["scores"]

    prob = data["probabilities"]

    decisions = data["decisions"]

    covered = data["covered"].astype(bool)

for arr in [
    pred, scores, prob,
    decisions, covered
]:

    assert arr.shape == (N,)

assert np.isfinite(scores).all()

assert np.isfinite(prob).all()

assert np.all(
    (prob >= 0) & (prob <= 1)
)

groups = {

    "TN": (y == 0) & (pred == 0),

    "FP": (y == 0) & (pred == 1),

    "FN": (y == 1) & (pred == 0),

    "TP": (y == 1) & (pred == 1)
}

expected_counts = {

    "TN": 1883,

    "FP": 1638,

    "FN": 188,

    "TP": 1661
}

for name, mask in groups.items():

    assert int(mask.sum()) == expected_counts[name]

assert int(np.sum(

    (y == 0)
    & (decisions == "HIGH_RISK")

)) == 1004

assert int(np.sum(

    (y == 1)
    & (decisions == "ALLOW")

)) == 25

print("EXTERNAL_PREDICTION_ALIGNMENT_PASSED")

# ==================================================
# 4. LABEL INTEGRITY AUDIT
# ==================================================

print("\n[4/10] Auditing label integrity...")

audit_path = ADMISSION / "candidate_audit.csv"

candidate_audit_checked = False

matched_records = 0

if audit_path.is_file():

    with audit_path.open(

        encoding="utf-8-sig",

        newline=""

    ) as f:

        reader = csv.DictReader(f)

        required = {
            "candidate_id",
            "raw_url",
            "source_label"
        }

        if required.issubset(
            set(reader.fieldnames or [])
        ):

            selected_ids = set(ids.tolist())

            audit_records = {}

            for row in reader:

                sid = row["candidate_id"]

                if sid in selected_ids:

                    assert sid not in audit_records

                    audit_records[sid] = row

            assert len(audit_records) == N

            for row in rows:

                original = audit_records[
                    row["candidate_id"]
                ]

                assert original["raw_url"] == row["raw_url"]

                assert int(

                    original["source_label"]

                ) == int(row["source_label"])

                matched_records += 1

            candidate_audit_checked = True

label_integrity = {

    "cohort_hash_verified": True,

    "prediction_label_alignment_verified": True,

    "raw_url_hashes_verified": N,

    "candidate_audit_checked":
        candidate_audit_checked,

    "candidate_audit_records_matched":
        matched_records,

    "source_label_semantics": {

        "0": "Legitimate",

        "1": "Phishing"
    },

    "original_workbook_independently_rechecked": False,

    "original_workbook_reconciliation":
        "Inherited from Stage 9F-A",

    "independent_label_truth_verified": False,

    "confirmed_label_errors": None,

    "label_changes_performed": 0
}

print(

    "Candidate audit records matched:",

    matched_records
)

print("Source label alignment: PASSED")

print("Independent label verification: PENDING")

# ==================================================
# 5. LOAD INTERNAL TEST REFERENCE
# ==================================================

print("\n[5/10] Loading internal test reference...")

def load_internal(name):

    return np.load(

        TEST / f"{name}.npy",

        allow_pickle=False
    )

internal_y = load_internal(
    "test_labels"
)

internal_pred = load_internal(
    "test_svm_predictions"
)

internal_scores = load_internal(
    "test_svm_scores"
)

internal_prob = load_internal(
    "test_phishing_probabilities"
)

internal_covered = load_internal(
    "test_conformal_covered"
)

assert internal_y.shape == (77493,)

assert int(np.sum(internal_y == 0)) == 40966

assert int(np.sum(internal_y == 1)) == 36527

with (
    BASE / "testing_rows.csv"
).open(

    encoding="utf-8-sig",

    newline=""

) as f:

    internal_rows = list(
        csv.DictReader(f)
    )

assert len(internal_rows) == 77493

assert np.array_equal(

    internal_y,

    np.array([
        int(r["label"])
        for r in internal_rows
    ])
)

indices = [
    int(r["row_index"])
    for r in internal_rows
]

assert indices in [

    list(range(77493)),

    list(range(1, 77494))
]

rng = np.random.default_rng(SEED)

reference_indices = {}

for label in [0, 1]:

    available = np.flatnonzero(
        internal_y == label
    )

    reference_indices[label] = np.sort(

        rng.choice(

            available,

            size=REFERENCE_PER_CLASS,

            replace=False
        )
    )

needed = {

    internal_rows[i]["sample_id"]

    for label in [0, 1]

    for i in reference_indices[label]
}

internal_raw = {}

with (
    PREP / "testing.csv"
).open(

    encoding="utf-8-sig",

    newline=""

) as f:

    for row in csv.DictReader(f):

        sid = row["sample_id"]

        if sid in needed:

            assert sid not in internal_raw

            internal_raw[sid] = row

assert len(internal_raw) == (
    REFERENCE_PER_CLASS * 2
)

reference_urls = {}

for label in [0, 1]:

    items = []

    for i in reference_indices[label]:

        row = internal_rows[i]

        source = internal_raw[
            row["sample_id"]
        ]

        assert int(source["label"]) == label

        value = source["raw_url"]

        digest = hashlib.sha256(
            value.encode("utf-8")
        ).hexdigest()

        assert digest == row[
            "raw_url_sha256"
        ].lower()

        items.append(value)

    reference_urls[label] = items

print("Internal reference samples:", len(needed))

print("REFERENCE_ALIGNMENT_PASSED")

# ==================================================
# 6. STRUCTURAL FEATURE DISTRIBUTION
# ==================================================

print("\n[6/10] Preparing structural analysis...")

schema = read_json(
    BASE / "feature_schema.json"
)

assert schema["n_features"] == 6652241

offset = schema["blocks"]["structural"]["offset"]

size = schema["blocks"]["structural"]["size"]

assert offset == 6652051

assert size == 57

feature_names = read_json(
    BASE / "feature_names.json"
)

names = feature_names[
    offset:offset + size
]

assert len(names) == 57

assert all(

    name.startswith("structural::")

    for name in names
)

del feature_names

Xinternal = load_npz(
    BASE / "testing_features.npz"
)

assert Xinternal.shape == (
    77493,
    6652241
)

internal_structure = Xinternal[

    :,

    offset:offset + size

].toarray()

del Xinternal

assert np.isfinite(
    internal_structure
).all()

external_structure = np.zeros(

    (N, size),

    dtype=np.float32
)

# ==================================================
# 7. OFFLINE OOV AND FEATURE ANALYSIS
# ==================================================

print("\n[7/10] Computing offline feature diagnostics...", flush=True)

oov_results = []

def aggregate_transform(
    transformer,
    url_values,
    external_indices=None
):

    totals = {

        "word_oov": 0,

        "word_total": 0,

        "character_oov": 0,

        "character_total": 0
    }

    for start in range(
        0,
        len(url_values),
        BATCH
    ):

        end = min(
            start + BATCH,
            len(url_values)
        )

        X, block_nnz, stats = (

            transformer.transform(
                url_values[start:end]
            )
        )

        assert X.shape == (
            end - start,
            6652241
        )

        assert np.isfinite(X.data).all()

        for key in totals:

            totals[key] += int(stats[key])

        if external_indices is not None:

            selected = external_indices[
                start:end
            ]

            external_structure[selected] = X[

                :,

                offset:offset + size

            ].toarray()

    for name in [
        "word",
        "character"
    ]:

        denominator = totals[
            name + "_total"
        ]

        totals[name + "_oov_rate"] = (

            totals[name + "_oov"]
            / denominator

            if denominator

            else None
        )

    totals["samples"] = len(url_values)

    return totals

copy_files = [

    BASE / "feature_schema.json",

    BASE / "numeric_scalers.json",

    BASE / "vocabularies.sqlite3"
]

if wal.exists():

    copy_files.append(wal)

with tempfile.TemporaryDirectory() as folder:

    temp = Path(folder)

    for path in copy_files:

        shutil.copy2(

            path,

            temp / path.name
        )

        assert sha256(

            temp / path.name

        ) == before[str(path.resolve())]

    transformer = FrozenTransformer(

        folder=temp,

        psl_path=PSL
    )

    try:

        for label in [0, 1]:

            result = aggregate_transform(

                transformer,

                reference_urls[label]
            )

            result["group"] = (
                f"internal_reference_label_{label}"
            )

            oov_results.append(result)

            print(

                "OOV reference completed:",

                label,

                flush=True
            )

        for name, mask in groups.items():

            index = np.flatnonzero(mask)

            values = [
                urls[i]
                for i in index
            ]

            result = aggregate_transform(

                transformer,

                values,

                external_indices=index
            )

            result["group"] = (
                "external_" + name
            )

            oov_results.append(result)

            print(

                "OOV diagnostic completed:",

                name,

                len(index),

                flush=True
            )

    finally:

        transformer.c.close()

assert np.isfinite(
    external_structure
).all()

structural_results = []

for label in [0, 1]:

    internal_mask = (
        internal_y == label
    )

    external_mask = (
        y == label
    )

    error_mask = (
        external_mask & (pred != y)
    )

    correct_mask = (
        external_mask & (pred == y)
    )

    for i, name in enumerate(names):

        a = internal_structure[
            internal_mask, i
        ]

        b = external_structure[
            external_mask, i
        ]

        c = external_structure[
            error_mask, i
        ]

        d = external_structure[
            correct_mask, i
        ]

        structural_results.append({

            "source_label": label,

            "feature": name,

            "internal_nonzero_rate":
                float(np.mean(a != 0)),

            "external_nonzero_rate":
                float(np.mean(b != 0)),

            "external_error_nonzero_rate":
                float(np.mean(c != 0)),

            "external_correct_nonzero_rate":
                float(np.mean(d != 0)),

            "internal_mean_transformed_value":
                float(a.mean()),

            "external_mean_transformed_value":
                float(b.mean())
        })

print("Structural diagnostics:", len(structural_results))

print("OFFLINE_FEATURE_DIAGNOSTICS_COMPLETED")

# ==================================================
# 8. SAVED SCORE DISTRIBUTION ANALYSIS
# ==================================================

print("\n[8/10] Analyzing saved score distributions...")

def distribution(
    name,
    score_values,
    probabilities,
    coverage_values
):

    return {

        "group": name,

        "samples": len(score_values),

        "mean_svm_score":
            float(score_values.mean()),

        "median_svm_score":
            float(np.median(score_values)),

        "mean_phishing_probability":
            float(probabilities.mean()),

        "median_phishing_probability":
            float(np.median(probabilities)),

        "conformal_coverage":
            float(coverage_values.mean())
    }

score_results = []

for label in [0, 1]:

    mask = internal_y == label

    score_results.append(

        distribution(

            f"internal_label_{label}",

            internal_scores[mask],

            internal_prob[mask],

            internal_covered[mask]
        )
    )

    mask = y == label

    score_results.append(

        distribution(

            f"external_label_{label}",

            scores[mask],

            prob[mask],

            covered[mask]
        )
    )

for name, mask in groups.items():

    score_results.append(

        distribution(

            "external_" + name,

            scores[mask],

            prob[mask],

            covered[mask]
        )
    )

length_results = []

lengths = np.array([
    len(url)
    for url in urls
])

for name, mask in groups.items():

    selected = lengths[mask]

    length_results.append({

        "group": name,

        "samples": len(selected),

        "mean_url_length":
            float(selected.mean()),

        "median_url_length":
            float(np.median(selected))
    })

print("SCORE_DISTRIBUTION_ANALYSIS_COMPLETED")

# ==================================================
# 9. PREPARE BLINDED LABEL REVIEW
# ==================================================

print("\n[9/10] Preparing independent label review...")

review_rng = np.random.default_rng(
    SEED + 1
)

review_ids = []

review_design = []

for name, mask in groups.items():

    available = np.flatnonzero(mask)

    count = min(

        REVIEW_PER_STRATUM,

        len(available)
    )

    selected = review_rng.choice(

        available,

        size=count,

        replace=False
    )

    review_ids.extend(
        ids[selected].tolist()
    )

    review_design.append({

        "stratum": name,

        "population": len(available),

        "review_samples": count,

        "sampling_weight":
            len(available) / count
    })

review_rng.shuffle(review_ids)

assert len(review_ids) == 200

assert len(set(review_ids)) == 200

review_queue = [

    {

        "candidate_id": sid,

        "independent_label": "",

        "evidence_reference": "",

        "review_confidence": "",

        "review_notes": ""
    }

    for sid in review_ids
]

print("Independent review candidates:", len(review_queue))

print("Confirmed label errors: NOT ESTABLISHED")

print("BLINDED_REVIEW_QUEUE_PREPARED")

# ==================================================
# 10. VERIFY INTEGRITY AND SAVE REPORTS
# ==================================================

print("\n[10/10] Verifying integrity and saving reports...")

ev.verify_all()

for folder in previous_folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

after = {

    str(path): sha256(path)

    for path in protected
}

assert before == after, "Protected inputs changed"

assert sha256(COHORT) == EXPECTED_HASH

OUT.mkdir(
    parents=True,
    exist_ok=True
)

def export(name, records):

    save_json(

        OUT / f"{name}.json",

        records
    )

    with (

        OUT / f"{name}.csv"

    ).open(

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(records[0])
        )

        writer.writeheader()

        writer.writerows(records)

export(

    "structural_distribution_comparison",

    structural_results
)

export(

    "oov_diagnostics",

    oov_results
)

export(

    "score_distribution_summary",

    score_results
)

export(

    "url_length_diagnostics",

    length_results
)

save_json(

    OUT / "label_integrity_report.json",

    label_integrity
)

export(

    "independent_label_review_queue",

    review_queue
)

save_json(

    OUT / "private_review_sampling_design.json",

    review_design
)

save_json(

    OUT / "protected_hashes_before.json",

    before
)

save_json(

    OUT / "protected_hashes_after.json",

    after
)

report = {

    "project": "PhishGuard B3-ACI-QD",

    "architecture": "Model B V3",

    "stage": "9F-C",

    "status":
        "EXTERNAL_OFFLINE_DIAGNOSTICS_COMPLETED",

    "created_utc":

        datetime.now(
            timezone.utc
        ).isoformat(),

    "external_samples": N,

    "internal_structural_samples": 77493,

    "internal_oov_reference_samples": 2048,

    "structural_features": 57,

    "structural_comparisons": len(
        structural_results
    ),

    "confusion_counts": expected_counts,

    "label_integrity": label_integrity,

    "review_queue_size": 200,

    "independent_label_review_completed": False,

    "confirmed_label_errors": None,

    "causal_source_bias_established": False,

    "protected_files_verified": len(before),

    "protected_files_unchanged": True,

    "model_changed": False,

    "model_loaded_for_new_inference": False,

    "new_predictions_performed": False,

    "training_performed": False,

    "thresholds_changed": False,

    "calibration_changed": False,

    "label_changes_performed": 0,

    "aci_updates": 0,

    "gsb_used": False,

    "live_urls_accessed": False,

    "limitations": [

        "Source label integrity is not label truth.",

        "Independent label verification remains pending.",

        "Internal OOV reference is a sampled subset.",

        "OOV rates are token-occurrence weighted.",

        "Nonzero structural rates refer to frozen transformed values.",

        "Structural associations do not prove causation.",

        "The review queue is stratified by original classification outcomes.",

        "Unweighted review error rates are not representative population estimates.",

        "Historical HTML evidence has not been independently reviewed.",

        "Original evaluation results must remain unchanged."
    ]
}

save_json(

    OUT / "stage9fc_investigation_report.json",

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

print("\n========================================")

print("FINAL INVESTIGATION SUMMARY")

print("========================================")

print("External samples:", N)

print("Internal structural samples: 77493")

print("Internal OOV reference: 2048")

print("Structural features: 57")

print("Independent review candidates: 200")

print("Confirmed label errors: NOT ESTABLISHED")

print("\nOOV SUMMARY")

for row in oov_results:

    print(

        row["group"],

        "Word OOV:",

        row["word_oov_rate"],

        "Character OOV:",

        row["character_oov_rate"]
    )

print("\nAGGREGATE SCORE SUMMARY")

for row in score_results:

    print(

        row["group"],

        "Mean phishing probability:",

        round(

            row["mean_phishing_probability"],

            6
        ),

        "Coverage:",

        round(

            row["conformal_coverage"],

            6
        )
    )

print("\nPROTECTED_FILES_UNCHANGED")

print("MODEL_UNCHANGED")

print("NO_NEW_PREDICTIONS")

print("TRAINING_NOT_PERFORMED")

print("LABELS_UNCHANGED")

print("GSB_NOT_USED")

print("\nSTAGE_9FC_OFFLINE_DIAGNOSTICS_COMPLETED")

print("INDEPENDENT_LABEL_REVIEW_PENDING")

print("READY_FOR_REVIEW")