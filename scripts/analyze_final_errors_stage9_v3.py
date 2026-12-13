import csv
import json

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from scipy.sparse import load_npz

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

import evaluate_final_stage9_v3 as ev

PROJECT = Path(__file__).resolve().parents[1]

BASE = ev.BASE
ROOT = ev.ROOT
TEST = ev.OUT

META = (
    PROJECT /
    "artifacts/data_preparation/model_b_v3/sample_metadata_v3.csv"
)

OUT = (
    PROJECT /
    "artifacts/evaluation/model_b_v3/subgroup_analysis"
)

OUT.mkdir(parents=True, exist_ok=True)

read_json = ev.read_json
save_json = ev.save_json
sha256 = ev.sha256

N = 77493

print("PhishGuard B3-ACI-QD")
print("Stage 9B - Corrected Subgroup and Error Analysis V3")

# ==================================================
# 1. VERIFY FROZEN ARTIFACTS
# ==================================================

print("\n[1/8] Verifying frozen artifacts...", flush=True)

ev.verify_all()

ev.verify_manifest(
    TEST,
    "manifest.json"
)

report = read_json(
    TEST / "stage9a_report.json"
)

assert report["status"] == (
    "INDEPENDENT_TEST_COMPLETED"
)

assert report["test_used_for_tuning"] is False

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

# ==================================================
# 2. LOAD SAVED TEST EVIDENCE
# ==================================================

print("\n[2/8] Loading independent test results...")

def load_array(name):

    return np.load(
        TEST / f"{name}.npy",
        allow_pickle=False
    )

y = load_array("test_labels")

pred = load_array(
    "test_svm_predictions"
)

scores = load_array(
    "test_svm_scores"
)

prob = load_array(
    "test_phishing_probabilities"
)

covered = load_array(
    "test_conformal_covered"
)

decisions = load_array(
    "test_decisions"
)

for arr in [
    y,
    pred,
    scores,
    prob,
    covered,
    decisions
]:

    assert arr.shape == (N,)

assert set(np.unique(y)) == {0, 1}

assert set(np.unique(pred)) <= {0, 1}

assert set(np.unique(covered)) <= {False, True}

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

fn_mask = (
    (y == 1) & (pred == 0)
)

fp_mask = (
    (y == 0) & (pred == 1)
)

phish_allow_mask = (
    (y == 1)
    & (decisions == "ALLOW")
)

TOTAL_FN = int(fn_mask.sum())
TOTAL_FP = int(fp_mask.sum())
TOTAL_PHISH_ALLOW = int(phish_allow_mask.sum())

assert TOTAL_FN == 4659

assert TOTAL_FP == 971

assert TOTAL_PHISH_ALLOW == 558

print("Test samples:", N)

print("False negatives:", TOTAL_FN)

print("False positives:", TOTAL_FP)

print("Phishing ALLOW:", TOTAL_PHISH_ALLOW)

print("TEST_RESULTS_VERIFIED")

# ==================================================
# 3. CORRECTED METADATA ALIGNMENT
# ==================================================

print("\n[3/8] Matching testing metadata...", flush=True)

rows_path = BASE / "testing_rows.csv"

verify_input(rows_path)

assert META.is_file()

metadata_hash_before = sha256(META)

with rows_path.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    required_columns = {
        "row_index",
        "sample_id",
        "label",
        "raw_url_sha256"
    }

    assert required_columns.issubset(
        set(reader.fieldnames or [])
    )

    rows = list(reader)

assert len(rows) == N

ids = [
    r["sample_id"]
    for r in rows
]

assert all(ids)

assert len(set(ids)) == N

required_ids = set(ids)

metadata = {}

with META.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    required_metadata_columns = {
        "sample_id",
        "label",
        "source_name",
        "source_family",
        "confidence_tier",
        "domain_group"
    }

    missing_columns = (
        required_metadata_columns
        - set(reader.fieldnames or [])
    )

    assert not missing_columns, (
        f"Missing metadata columns: {missing_columns}"
    )

    for row in reader:

        sid = row["sample_id"]

        if sid in required_ids:

            assert sid not in metadata

            metadata[sid] = row

assert len(metadata) == N

aligned = [
    metadata[sid]
    for sid in ids
]

indices = []

# CORRECTED:
# Do not use metadata["split"].
# Do not use the old v2_split.
# Use frozen testing_rows.csv for V3 membership.

for i, row in enumerate(aligned):

    assert row["sample_id"] == (
        rows[i]["sample_id"]
    )

    assert int(row["label"]) == int(y[i])

    assert int(rows[i]["label"]) == int(y[i])

    indices.append(
        int(rows[i]["row_index"])
    )

    assert row["domain_group"].strip()

assert indices in [
    list(range(N)),
    list(range(1, N + 1))
], "Unexpected testing row index alignment"

print("Matched metadata:", len(aligned))

print("Sample IDs verified:", len(ids))

print("Row order verified:", len(indices))

print("METADATA_ALIGNMENT_PASSED")

# ==================================================
# 4. SHARED SUBGROUP METRICS
# ==================================================

print("\n[4/8] Preparing subgroup metrics...")

def ratio(numerator, denominator):

    if denominator == 0:

        return None

    return float(
        numerator / denominator
    )

def metrics(mask):

    n = int(mask.sum())

    legit = mask & (y == 0)

    phish = mask & (y == 1)

    n0 = int(legit.sum())

    n1 = int(phish.sum())

    tn = int(np.sum(
        legit & (pred == 0)
    ))

    fp = int(np.sum(
        legit & (pred == 1)
    ))

    fn = int(np.sum(
        phish & (pred == 0)
    ))

    tp = int(np.sum(
        phish & (pred == 1)
    ))

    l_allow = int(np.sum(
        legit
        & (decisions == "ALLOW")
    ))

    p_allow = int(np.sum(
        phish
        & (decisions == "ALLOW")
    ))

    l_warning = int(np.sum(
        legit
        & (decisions == "WARNING")
    ))

    p_warning = int(np.sum(
        phish
        & (decisions == "WARNING")
    ))

    l_high = int(np.sum(
        legit
        & (decisions == "HIGH_RISK")
    ))

    p_high = int(np.sum(
        phish
        & (decisions == "HIGH_RISK")
    ))

    assert tn + fp + fn + tp == n

    assert l_allow + l_warning + l_high == n0

    assert p_allow + p_warning + p_high == n1

    result = {

        "samples": n,

        "legitimate": n0,

        "phishing": n1,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "TP": tp,

        "accuracy": ratio(
            tp + tn, n
        ),

        "precision": ratio(
            tp, tp + fp
        ),

        "recall": ratio(
            tp, tp + fn
        ),

        "f1": ratio(
            2 * tp,
            2 * tp + fp + fn
        ),

        "FPR": ratio(
            fp, n0
        ),

        "FNR": ratio(
            fn, n1
        ),

        "roc_auc": (
            float(
                roc_auc_score(
                    y[mask],
                    scores[mask]
                )
            )
            if n0 and n1
            else None
        ),

        "average_precision": (
            float(
                average_precision_score(
                    y[mask],
                    scores[mask]
                )
            )
            if n0 and n1
            else None
        ),

        "brier_score": (
            float(
                np.mean(
                    (
                        prob[mask]
                        - y[mask]
                    ) ** 2
                )
            )
            if n
            else None
        ),

        "conformal_coverage": ratio(
            int(np.sum(mask & covered)),
            n
        ),

        "legitimate_coverage": ratio(
            int(np.sum(legit & covered)),
            n0
        ),

        "phishing_coverage": ratio(
            int(np.sum(phish & covered)),
            n1
        ),

        "legitimate_allow": l_allow,

        "phishing_allow": p_allow,

        "legitimate_warning": l_warning,

        "phishing_warning": p_warning,

        "legitimate_high_risk": l_high,

        "phishing_high_risk": p_high,

        "legitimate_allow_rate":
            ratio(l_allow, n0),

        "phishing_allow_rate":
            ratio(p_allow, n1),

        "phishing_non_allow_rate":
            ratio(n1 - p_allow, n1),

        "legitimate_high_risk_rate":
            ratio(l_high, n0),

        "phishing_high_risk_rate":
            ratio(p_high, n1),

        "warning_rate": ratio(
            l_warning + p_warning,
            n
        ),

        "high_risk_precision": ratio(
            p_high,
            p_high + l_high
        ),

        "share_of_all_FN": ratio(
            fn,
            TOTAL_FN
        ),

        "share_of_all_FP": ratio(
            fp,
            TOTAL_FP
        ),

        "share_of_all_phishing_ALLOW": ratio(
            p_allow,
            TOTAL_PHISH_ALLOW
        ),

        "small_sample_warning": n < 100,

        "small_legitimate_class": n0 < 100,

        "small_phishing_class": n1 < 100
    }

    return result

overall = metrics(
    np.ones(
        N,
        dtype=bool
    )
)

assert overall["FN"] == TOTAL_FN

assert overall["FP"] == TOTAL_FP

assert overall["phishing_allow"] == (
    TOTAL_PHISH_ALLOW
)

# ==================================================
# 5. SOURCE AND CONFIDENCE ANALYSIS
# ==================================================

print("\n[5/8] Analyzing sources and confidence...")

def grouped(field):

    values = np.array([

        row[field].strip() or "UNKNOWN"

        for row in aligned

    ])

    output = []

    for value in np.unique(values):

        result = metrics(
            values == value
        )

        result["group"] = str(value)

        output.append(result)

    assert sum(
        r["samples"] for r in output
    ) == N

    assert sum(
        r["FN"] for r in output
    ) == TOTAL_FN

    assert sum(
        r["FP"] for r in output
    ) == TOTAL_FP

    assert sum(
        r["phishing_allow"]
        for r in output
    ) == TOTAL_PHISH_ALLOW

    return output

sources = grouped(
    "source_name"
)

families = grouped(
    "source_family"
)

confidence = grouped(
    "confidence_tier"
)

print("Source groups:", len(sources))

print("Source families:", len(families))

print("Confidence groups:", len(confidence))

# ==================================================
# 6. STRUCTURAL URL ANALYSIS
# ==================================================

print("\n[6/8] Analyzing structural properties...")

features_path = BASE / "testing_features.npz"

schema_path = BASE / "feature_schema.json"

verify_input(features_path)

verify_input(schema_path)

schema = read_json(
    schema_path
)

assert schema["n_features"] == 6652241

structural = schema["blocks"]["structural"]

assert structural["offset"] == 6652051

assert structural["size"] == 57

# Preserve the Stage 4 structural mapping.

columns = {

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

for index in columns.values():

    assert (
        structural["offset"]
        <= index
        < structural["offset"]
        + structural["size"]
    )

X = load_npz(
    features_path
)

assert X.shape == (
    N,
    6652241
)

assert X.format == "csr"

small = X[
    :,
    list(columns.values())
].toarray()

assert np.isfinite(small).all()

del X

structure_results = []

for i, name in enumerate(columns):

    mask = small[:, i] != 0

    result = metrics(mask)

    result["group"] = name

    structure_results.append(result)

    print(
        f"{name:20s} "
        f"N={result['samples']:6d} "
        f"FN={result['FN']:5d} "
        f"FP={result['FP']:5d} "
        f"Phish_ALLOW={result['phishing_allow']:5d}"
    )

del small

# ==================================================
# 7. SAVE REPORTS AND BOOTSTRAP ALIGNMENT
# ==================================================

print("\n[7/8] Saving subgroup reports...")

def export_table(name, records):

    save_json(
        OUT / f"{name}.json",
        records
    )

    if not records:

        return

    with (
        OUT / f"{name}.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(
                records[0]
            )
        )

        writer.writeheader()

        writer.writerows(
            records
        )

export_table(
    "source_analysis",
    sources
)

export_table(
    "source_family_analysis",
    families
)

export_table(
    "confidence_analysis",
    confidence
)

export_table(
    "structural_analysis",
    structure_results
)

save_json(
    OUT / "overall_metrics.json",
    overall
)

rankings = {

    "sources_by_FN": sorted(
        sources,
        key=lambda r: r["FN"],
        reverse=True
    ),

    "sources_by_FP": sorted(
        sources,
        key=lambda r: r["FP"],
        reverse=True
    ),

    "sources_by_phishing_ALLOW": sorted(
        sources,
        key=lambda r: r["phishing_allow"],
        reverse=True
    ),

    "structures_by_phishing_ALLOW": sorted(
        structure_results,
        key=lambda r: r["phishing_allow"],
        reverse=True
    )
}

save_json(
    OUT / "error_rankings.json",
    rankings
)

# Domain groups for Stage 9C.

domains = np.array([

    row["domain_group"]

    for row in aligned

], dtype=str)

assert domains.shape == (N,)

assert all(
    d.strip()
    for d in domains
)

np.save(
    OUT / "testing_domain_groups.npy",
    domains,
    allow_pickle=False
)

np.save(
    OUT / "testing_sample_ids.npy",
    np.array(ids, dtype=str),
    allow_pickle=False
)

domain_sizes = Counter(
    domains.tolist()
)

domain_summary = {

    "samples": N,

    "unique_domain_groups":
        len(domain_sizes),

    "largest_domain_group":
        max(domain_sizes.values()),

    "single_sample_domains": sum(
        v == 1
        for v in domain_sizes.values()
    ),

    "metadata_sha256":
        metadata_hash_before,

    "testing_rows_sha256":
        sha256(rows_path),

    "row_alignment_verified": True
}

save_json(
    OUT / "domain_summary.json",
    domain_summary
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

verify_input(rows_path)

verify_input(features_path)

verify_input(schema_path)

assert sha256(META) == (
    metadata_hash_before
)

saved_domains = np.load(
    OUT / "testing_domain_groups.npy",
    allow_pickle=False
)

saved_ids = np.load(
    OUT / "testing_sample_ids.npy",
    allow_pickle=False
)

assert np.array_equal(
    saved_domains,
    domains
)

assert np.array_equal(
    saved_ids,
    np.array(ids, dtype=str)
)

final_report = {

    "project": "PhishGuard B3-ACI-QD",

    "architecture": "Model B V3",

    "stage": "9B",

    "status": "SUBGROUP_ANALYSIS_COMPLETED",

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "samples": N,

    "source_groups":
        len(sources),

    "source_families":
        len(families),

    "confidence_groups":
        len(confidence),

    "structural_groups":
        len(structure_results),

    "unique_domain_groups":
        len(domain_sizes),

    "total_FN": TOTAL_FN,

    "total_FP": TOTAL_FP,

    "total_phishing_ALLOW":
        TOTAL_PHISH_ALLOW,

    "metadata_alignment_passed": True,

    "alignment_method":
        "Frozen testing_rows.csv sample_id, label and row_index",

    "legacy_v2_split_used": False,

    "domain_groups_prepared": True,

    "model_changed": False,

    "thresholds_changed": False,

    "calibration_changed": False,

    "training_repeated": False,

    "test_used_for_tuning": False,

    "previous_artifacts_unchanged": True,

    "implementation_sha256":
        sha256(Path(__file__)),

    "limitations": [

        "Structural groups can overlap",

        "Some groups contain only one class",

        "Small subgroups produce unstable estimates",

        "Source differences do not prove causal bias",

        "Structural mapping inherited from Stage 4",

        "Metadata verified before and after this run",

        "Historical metadata integrity not established here",

        "Extended shortcut diagnostics remain pending",

        "Independent external Gold evaluation is pending"
    ],

    "next_stage":
        "9C Domain Cluster Bootstrap"
}

save_json(
    OUT / "stage9b_report.json",
    final_report
)

manifest = {}

for path in sorted(OUT.iterdir()):

    if (
        path.is_file()
        and path.name != "manifest.json"
    ):

        manifest[path.name] = {

            "sha256":
                sha256(path),

            "bytes":
                path.stat().st_size
        }

save_json(
    OUT / "manifest.json",
    manifest
)

# ==================================================
# FINAL CONSOLE SUMMARY
# ==================================================

print("\nTOP SOURCES BY FALSE NEGATIVES")

for r in rankings["sources_by_FN"][:10]:

    print(
        f"{r['group']:30s} "
        f"FN={r['FN']:5d} "
        f"Phishing={r['phishing']:6d}"
    )

print("\nTOP SOURCES BY FALSE POSITIVES")

for r in rankings["sources_by_FP"][:10]:

    print(
        f"{r['group']:30s} "
        f"FP={r['FP']:5d} "
        f"Legitimate={r['legitimate']:6d}"
    )

print("\nTOP SOURCES BY PHISHING ALLOW")

for r in rankings["sources_by_phishing_ALLOW"][:10]:

    print(
        f"{r['group']:30s} "
        f"ALLOW={r['phishing_allow']:5d} "
        f"Phishing={r['phishing']:6d}"
    )

print("\nCONFIDENCE TIER ANALYSIS")

for r in confidence:

    print(
        f"{r['group']:30s} "
        f"N={r['samples']:6d} "
        f"FN={r['FN']:5d} "
        f"FP={r['FP']:5d} "
        f"Phish_ALLOW={r['phishing_allow']:5d}"
    )

print("\nDOMAIN SUMMARY")

print(
    json.dumps(
        domain_summary,
        indent=2
    )
)

print("\nALL_PREVIOUS_ARTIFACTS_UNCHANGED")

print("Training repeated: False")

print("Thresholds changed: False")

print("Test used for tuning: False")

print("\nSTAGE_9B_SUBGROUP_ANALYSIS_COMPLETED")

print("READY_FOR_STAGE_9C")