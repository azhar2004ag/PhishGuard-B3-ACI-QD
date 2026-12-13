import sys
import csv
import ast
import time
import shutil
import hashlib
import tempfile

from pathlib import Path
from collections import Counter
from urllib.parse import urlsplit
from datetime import datetime, timezone

sys.dont_write_bytecode = True

import numpy as np
import joblib

from scipy.special import expit

import evaluate_final_stage9_v3 as ev

from feature_stage3_v3 import (
    FrozenTransformer,
    PSL
)

PROJECT = Path(__file__).resolve().parents[1]

BASE = ev.BASE

EVAL = (
    PROJECT /
    "artifacts/evaluation/model_b_v3"
)

PREP = (
    PROJECT /
    "artifacts/data_preparation/model_b_v3"
)

COLLECTION = EVAL / "benign_1000_collection"

DATA = COLLECTION / "benign_candidates.csv"

OUT = EVAL / "benign_800_evaluation"

N = 800
ALPHA = 0.05
BATCH = 256

EXPECTED_COUNTS = {
    "Technology": 80,
    "Internet_and_Cloud": 100,
    "Social_Media": 60,
    "E_Commerce": 100,
    "News_and_Media": 100,
    "Education": 60,
    "Government_and_Organizations": 60,
    "Banking_and_Finance": 60,
    "Travel_and_Tourism": 80,
    "Health_and_Science": 100
}

print("=" * 65)
print("PHISHGUARD B3-ACI-QD V3")
print("800 BENIGN CANDIDATE EVALUATION")
print("=" * 65)

# ==========================================
# 1. VERIFY FROZEN ARTIFACTS
# ==========================================

print("\n[1/8] Verifying frozen artifacts...")

ev.verify_all()

ev.verify_manifest(
    COLLECTION,
    "manifest.json"
)

model_path = (
    ev.FINAL /
    "final_linear_svm.joblib"
)

assert ev.sha256(model_path) == (
    ev.EXPECTED_MODEL_HASH
)

collection_report = ev.read_json(
    COLLECTION / "collection_report.json"
)

assert collection_report["collected"] == N

assert collection_report["status"] == (
    "COLLECTION_PARTIAL"
)

assert ev.sha256(DATA) == (
    collection_report["candidate_csv_sha256"]
)

assert collection_report[
    "candidate_pages_visited"
] is False

assert collection_report[
    "model_inference_performed"
] is False

if (OUT / "manifest.json").exists():

    ev.verify_manifest(
        OUT,
        "manifest.json"
    )

    print("Existing evaluation verified.")

    raise SystemExit(0)

assert not OUT.exists()

print("FROZEN_MODEL_VERIFIED")

print("COLLECTION_MANIFEST_VERIFIED")

# ==========================================
# 2. LOAD COLLECTED CANDIDATES
# ==========================================

print("\n[2/8] Loading benign candidates...")

with DATA.open(

    encoding="utf-8-sig",

    newline=""

) as f:

    rows = list(csv.DictReader(f))

assert len(rows) == N

urls = [
    row["raw_url"]
    for row in rows
]

categories = np.array([
    row["category"]
    for row in rows
])

hosts = np.array([
    row["source_host"]
    for row in rows
])

assert len(set(urls)) == N

assert len({
    row["candidate_id"]
    for row in rows
}) == N

assert Counter(categories.tolist()) == (
    EXPECTED_COUNTS
)

for row in rows:

    assert int(row["expected_label"]) == 0

    assert row["label_status"] == (
        "OFFICIAL_SITEMAP_CANDIDATE"
    )

    digest = hashlib.sha256(

        row["raw_url"].encode("utf-8")

    ).hexdigest()

    assert digest == row["raw_sha256"].lower()

    parsed = urlsplit(row["raw_url"])

    assert parsed.scheme == "https"

    assert parsed.hostname == row["source_host"]

    assert parsed.path not in {"", "/"}

    assert not parsed.fragment

assert all(

    count == 20

    for count in Counter(
        zip(categories, hosts)
    ).values()
)

print("Candidates:", N)

print("Unique source hosts:", len(set(hosts)))

print("Duplicate URLs: 0")

print("CANDIDATE_INTEGRITY_PASSED")

# ==========================================
# 3. PROTECT ORIGINAL FILES
# ==========================================

print("\n[3/8] Recording protected hashes...")

feature_files = [

    BASE / "feature_schema.json",

    BASE / "numeric_scalers.json",

    BASE / "vocabularies.sqlite3"
]

wal = BASE / "vocabularies.sqlite3-wal"

if wal.exists():

    feature_files.append(wal)

cal_path = (
    ev.SIGMOID /
    "sigmoid_calibrator.json"
)

ref0_path = (
    ev.MONDRIAN /
    "nonconformity_class_0.npy"
)

ref1_path = (
    ev.MONDRIAN /
    "nonconformity_class_1.npy"
)

split_files = [

    PREP / "training.csv",

    PREP / "validation.csv",

    PREP / "sigmoid_calibration.csv",

    PREP / "mondrian_conformal_calibration.csv",

    PREP / "testing.csv"
]

previous_script = (
    PROJECT /
    "scripts/legitimate_100_test_v3.py"
)

protected = set(

    feature_files

    + split_files

    + [

        model_path,

        Path(PSL),

        cal_path,

        ref0_path,

        ref1_path,

        previous_script
    ]
)

for path in COLLECTION.rglob("*"):

    if path.is_file():

        protected.add(path)

before = {

    str(path.resolve()): ev.sha256(path)

    for path in sorted(protected)
}

print("Protected files:", len(before))

# ==========================================
# 4. RECHECK ORIGINAL URL OVERLAP
# ==========================================

print("\n[4/8] Rechecking URL overlap...")

def url_key(url):

    try:

        parsed = urlsplit(url)

        scheme = parsed.scheme.lower()

        host = (parsed.hostname or "").lower()

        if scheme not in {"http", "https"}:

            return None

        if not host:

            return None

        if parsed.username or parsed.password:

            return None

        port = parsed.port

        if (

            (scheme == "https" and port == 443)

            or

            (scheme == "http" and port == 80)

        ):

            port = None

        return (

            scheme,

            host,

            port,

            parsed.path or "/",

            parsed.query
        )

    except ValueError:

        return None

candidate_keys = {
    url_key(url)
    for url in urls
}

assert None not in candidate_keys

assert len(candidate_keys) == N

previous_groups = None

tree = ast.parse(

    previous_script.read_text(
        encoding="utf-8-sig"
    )
)

for node in tree.body:

    if isinstance(node, ast.Assign):

        if any(

            isinstance(target, ast.Name)

            and target.id == "groups"

            for target in node.targets

        ):

            previous_groups = ast.literal_eval(
                node.value
            )

            break

assert isinstance(previous_groups, dict)

previous_urls = {

    url

    for values in previous_groups.values()

    for url in values
}

assert len(previous_urls) == 100

previous_keys = {
    url_key(url)
    for url in previous_urls
}

assert not candidate_keys.intersection(
    previous_keys
)

overlap_counts = {}

hostname_overlap_counts = {}

candidate_hosts = set(hosts)

for path in split_files:

    matched_keys = set()

    matched_hosts = set()

    with path.open(

        encoding="utf-8-sig",

        newline=""

    ) as f:

        for row in csv.DictReader(f):

            key = url_key(
                row["raw_url"]
            )

            if key is None:

                continue

            if key in candidate_keys:

                matched_keys.add(key)

            if key[1] in candidate_hosts:

                matched_hosts.add(key[1])

    overlap_counts[path.stem] = len(
        matched_keys
    )

    hostname_overlap_counts[path.stem] = len(
        matched_hosts
    )

    print(

        path.stem,

        "| URL overlap:",

        len(matched_keys),

        "| Host overlap:",

        len(matched_hosts)
    )

assert sum(overlap_counts.values()) == 0

print("PREVIOUS_100_EXCLUDED")

print("URL_KEY_OVERLAP_ZERO")

# ==========================================
# 5. LOAD FROZEN MODEL AND CALIBRATION
# ==========================================

print("\n[5/8] Loading frozen model...")

model = joblib.load(model_path)

assert model.n_features_in_ == 6652241

assert np.array_equal(

    model.classes_,

    [0, 1]
)

cal = ev.read_json(cal_path)

A = float(cal["A"])

B = float(cal["B"])

ref0 = np.load(

    ref0_path,

    allow_pickle=False
)

ref1 = np.load(

    ref1_path,

    allow_pickle=False
)

assert ref0.shape == (40917,)

assert ref1.shape == (36615,)

assert np.all(np.diff(ref0) >= 0)

assert np.all(np.diff(ref1) >= 0)

print("MODEL_AND_CALIBRATION_LOADED")

# ==========================================
# 6. RUN OFFLINE INFERENCE
# ==========================================

print("\n[6/8] Running offline inference...")

start = time.perf_counter()

predictions_parts = []

score_parts = []

with tempfile.TemporaryDirectory() as folder:

    temp = Path(folder)

    for path in feature_files:

        shutil.copy2(

            path,

            temp / path.name
        )

        assert ev.sha256(

            temp / path.name

        ) == before[str(path.resolve())]

    transformer = FrozenTransformer(

        folder=temp,

        psl_path=PSL
    )

    try:

        for begin in range(0, N, BATCH):

            end = min(begin + BATCH, N)

            X, _, _ = transformer.transform(

                urls[begin:end]
            )

            assert X.shape == (

                end - begin,

                6652241
            )

            assert np.isfinite(X.data).all()

            scores = np.asarray(

                model.decision_function(X)
            )

            pred = np.asarray(

                model.predict(X)
            )

            score_parts.append(scores)

            predictions_parts.append(pred)

            print(

                f"Processed: {end}/{N}",

                flush=True
            )

            del X

    finally:

        transformer.c.close()

predictions = np.concatenate(
    predictions_parts
)

scores = np.concatenate(score_parts)

assert predictions.shape == (N,)

assert scores.shape == (N,)

assert np.isfinite(scores).all()

assert set(np.unique(predictions)) <= {0, 1}

logits = A * scores + B

probabilities = expit(logits)

risk = probabilities * 100

pv0 = ev.conformal_pvalue(

    ref0,

    probabilities
)

pv1 = ev.conformal_pvalue(

    ref1,

    expit(-logits)
)

include0 = pv0 > ALPHA

include1 = pv1 > ALPHA

decisions = []

for i in range(N):

    prediction_set = []

    if include0[i]:

        prediction_set.append(0)

    if include1[i]:

        prediction_set.append(1)

    result = ev.policy.decide_final(

        float(risk[i]),

        prediction_set,

        query_admitted=True,

        gsb_status="NOT_CHECKED",

        require_gsb=False
    )

    decisions.append(

        result["decision"]
    )

decisions = np.array(decisions)

assert set(decisions.tolist()) <= {

    "ALLOW",

    "WARNING",

    "HIGH_RISK"
}

elapsed = time.perf_counter() - start

print("OFFLINE_INFERENCE_COMPLETED")

# ==========================================
# 7. CALCULATE AGGREGATE METRICS
# ==========================================

print("\n[7/8] Computing evaluation metrics...")

def summarize(mask):

    count = int(mask.sum())

    assert count > 0

    tn = int(np.sum(

        predictions[mask] == 0
    ))

    fp = count - tn

    totals = Counter(

        decisions[mask].tolist()
    )

    both = int(np.sum(

        include0[mask]

        & include1[mask]
    ))

    empty = int(np.sum(

        ~include0[mask]

        & ~include1[mask]
    ))

    return {

        "samples": count,

        "correct_legitimate": tn,

        "false_positives": fp,

        "specificity": tn / count,

        "FPR": fp / count,

        "ALLOW": totals["ALLOW"],

        "WARNING": totals["WARNING"],

        "HIGH_RISK": totals["HIGH_RISK"],

        "allow_rate": totals["ALLOW"] / count,

        "warning_rate": totals["WARNING"] / count,

        "high_risk_rate": totals["HIGH_RISK"] / count,

        "conformal_coverage":

            float(include0[mask].mean()),

        "ambiguity_rate": both / count,

        "empty_set_rate": empty / count
    }

overall = summarize(

    np.ones(N, dtype=bool)
)

category_results = []

print("\n" + "=" * 65)

print("CATEGORY RESULTS")

print("=" * 65)

for category in EXPECTED_COUNTS:

    mask = categories == category

    result = summarize(mask)

    result["category"] = category

    result["source_hosts"] = len(

        set(hosts[mask])
    )

    category_results.append(result)

    print("\nCategory:", category)

    print("Samples:", result["samples"])

    print(

        "Correct:",

        result["correct_legitimate"]
    )

    print(

        "False positives:",

        result["false_positives"]
    )

    print(

        "Specificity:",

        f"{result['specificity'] * 100:.2f}%"
    )

    print("ALLOW:", result["ALLOW"])

    print("WARNING:", result["WARNING"])

    print("HIGH_RISK:", result["HIGH_RISK"])

    print(

        "Conformal coverage:",

        f"{result['conformal_coverage'] * 100:.2f}%"
    )

macro_specificity = float(

    np.mean([

        row["specificity"]

        for row in category_results
    ])
)

macro_fpr = float(

    np.mean([

        row["FPR"]

        for row in category_results
    ])
)

macro_coverage = float(

    np.mean([

        row["conformal_coverage"]

        for row in category_results
    ])
)

# ==========================================
# 8. VERIFY INTEGRITY AND SAVE REPORT
# ==========================================

print("\n[8/8] Verifying protected files...")

ev.verify_all()

ev.verify_manifest(

    COLLECTION,

    "manifest.json"
)

after = {

    str(path.resolve()): ev.sha256(path)

    for path in sorted(protected)
}

assert before == after

report = {

    "project": "PhishGuard B3-ACI-QD",

    "architecture": "Architecture 3",

    "model": "Model B V3 Final",

    "status": "BENIGN_800_EVALUATION_COMPLETED",

    "created_utc": datetime.now(

        timezone.utc

    ).isoformat(),

    "target_collection_size": 1000,

    "evaluated_samples": N,

    "collection_shortfall": 200,

    "unique_source_hosts": len(set(hosts)),

    "category_counts": EXPECTED_COUNTS,

    "candidate_csv_sha256": ev.sha256(DATA),

    "label_status": "Official sitemap candidates",

    "independently_verified_labels": False,

    "domain_independence_established": False,

    "URL_key_overlap": overlap_counts,

    "hostname_overlap": hostname_overlap_counts,

    "metrics": overall,

    "category_macro_specificity": macro_specificity,

    "category_macro_FPR": macro_fpr,

    "category_macro_coverage": macro_coverage,

    "processing_seconds": elapsed,

    "protected_files_unchanged": True,

    "model_changed": False,

    "training_performed": False,

    "calibration_changed": False,

    "thresholds_changed": False,

    "aci_updates": 0,

    "gsb_used": False,

    "live_urls_accessed_during_evaluation": False,

    "limitations": [

        "Only presumed legitimate candidates evaluated.",

        "Official sitemap inclusion is not verified safety.",

        "Category sample sizes are unequal.",

        "URL key independence does not prove domain independence.",

        "Candidates are clustered by official source hosts.",

        "This is a diagnostic evaluation, not a representative web sample.",

        "Phishing recall and precision cannot be evaluated here."
    ]
}

OUT.parent.mkdir(

    parents=True,

    exist_ok=True
)

with tempfile.TemporaryDirectory(

    dir=OUT.parent

) as temporary:

    result = Path(temporary) / "result"

    result.mkdir()

    ev.save_json(

        result / "benign_800_report.json",

        report
    )

    ev.save_json(

        result / "category_metrics.json",

        category_results
    )

    ev.save_json(

        result / "protected_hashes_before.json",

        before
    )

    ev.save_json(

        result / "protected_hashes_after.json",

        after
    )

    with (

        result / "category_metrics.csv"

    ).open(

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(category_results[0])
        )

        writer.writeheader()

        writer.writerows(category_results)

    manifest = {}

    for path in sorted(result.iterdir()):

        manifest[path.name] = {

            "sha256": ev.sha256(path),

            "bytes": path.stat().st_size
        }

    ev.save_json(

        result / "manifest.json",

        manifest
    )

    ev.verify_manifest(

        result,

        "manifest.json"
    )

    result.rename(OUT)

ev.verify_manifest(

    OUT,

    "manifest.json"
)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)

print("FINAL 800 BENIGN CANDIDATE SUMMARY")

print("=" * 65)

print("Total URLs:", N)

print(

    "Correct legitimate:",

    overall["correct_legitimate"]
)

print(

    "False positives:",

    overall["false_positives"]
)

print(

    "Specificity:",

    f"{overall['specificity'] * 100:.2f}%"
)

print(

    "FPR:",

    f"{overall['FPR'] * 100:.2f}%"
)

print("ALLOW:", overall["ALLOW"])

print("WARNING:", overall["WARNING"])

print("HIGH_RISK:", overall["HIGH_RISK"])

print(

    "Legitimate conformal coverage:",

    f"{overall['conformal_coverage'] * 100:.2f}%"
)

print(

    "Category macro specificity:",

    f"{macro_specificity * 100:.2f}%"
)

print(

    "Category macro FPR:",

    f"{macro_fpr * 100:.2f}%"
)

print(

    "Category macro coverage:",

    f"{macro_coverage * 100:.2f}%"
)

print("URL key overlap: 0")

print("Previous 100 excluded: YES")

print("Unique source hosts:", len(set(hosts)))

print(

    "Processing seconds:",

    round(elapsed, 3)
)

print("\nMODEL_UNCHANGED")

print("PROTECTED_FILES_UNCHANGED")

print("TRAINING_NOT_PERFORMED")

print("NO_LIVE_URL_ACCESS")

print("ACI_NOT_UPDATED")

print("GSB_NOT_USED")

print("\nOutput directory:")

print(OUT)

print("\nBENIGN_800_EVALUATION_COMPLETED")

print("READY_FOR_REVIEW")