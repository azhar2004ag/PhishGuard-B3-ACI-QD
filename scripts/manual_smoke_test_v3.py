import sys
import csv
import time
import shutil
import hashlib
import tempfile

from pathlib import Path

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

PREP = (
    PROJECT /
    "artifacts/data_preparation/model_b_v3"
)

ALPHA = 0.05
SEED = 42

print("=" * 65)
print("PHISHGUARD B3-ACI-QD V3")
print("MANUAL SMOKE TEST")
print("=" * 65)

# ==========================================
# 1. VERIFY FROZEN MODEL
# ==========================================

ev.verify_all()

model_path = (
    ev.FINAL /
    "final_linear_svm.joblib"
)

assert ev.sha256(model_path) == (
    ev.EXPECTED_MODEL_HASH
)

print("FROZEN_MODEL_VERIFIED")

# ==========================================
# 2. LEGITIMATE TEST URLS
# ==========================================

legitimate = [

    ("Google", "https://www.google.com/"),

    ("YouTube", "https://www.youtube.com/"),

    ("Microsoft", "https://www.microsoft.com/"),

    ("Apple", "https://www.apple.com/"),

    ("Amazon", "https://www.amazon.com/"),

    ("Wikipedia", "https://www.wikipedia.org/"),

    ("GitHub", "https://github.com/"),

    ("Mozilla", "https://www.mozilla.org/"),

    ("BBC", "https://www.bbc.com/"),

    ("Python", "https://www.python.org/")
]

# ==========================================
# 3. SELECT FIVE PHISHTANK TEST RECORDS
# ==========================================

metadata_path = (
    PREP / "sample_metadata_v3.csv"
)

testing_path = (
    PREP / "testing.csv"
)

rows_path = (
    BASE / "testing_rows.csv"
)

with metadata_path.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    phishing_ids = {

        row["sample_id"]

        for row in csv.DictReader(f)

        if int(row["label"]) == 1

        and "phishtank" in (
            row["source_name"].lower()
        )
    }

with rows_path.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    eligible = {

        row["sample_id"]:
            row["raw_url_sha256"]

        for row in csv.DictReader(f)

        if int(row["label"]) == 1

        and row["sample_id"] in phishing_ids
    }

assert len(eligible) >= 5, (
    "Insufficient PhishTank test records"
)

rng = np.random.default_rng(SEED)

selected = rng.choice(

    sorted(eligible),

    size=5,

    replace=False
).tolist()

selected_set = set(selected)

phishing_records = {}

with testing_path.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    for row in csv.DictReader(f):

        sid = row["sample_id"]

        if sid not in selected_set:

            continue

        assert int(row["label"]) == 1

        digest = hashlib.sha256(
            row["raw_url"].encode("utf-8")
        ).hexdigest()

        assert digest == (
            eligible[sid].lower()
        )

        phishing_records[sid] = row["raw_url"]

assert len(phishing_records) == 5

phishing = [

    phishing_records[sid]

    for sid in selected
]

assert len(set(phishing)) == 5

print("PhishTank eligible test records:", len(eligible))

print("Phishing samples selected: 5")

print("PHISHING_SAMPLE_INTEGRITY_PASSED")

# ==========================================
# 4. LOAD FROZEN ARTIFACTS
# ==========================================

files = [

    BASE / "feature_schema.json",

    BASE / "numeric_scalers.json",

    BASE / "vocabularies.sqlite3"
]

wal = BASE / "vocabularies.sqlite3-wal"

if wal.exists():

    files.append(wal)

protected = files + [

    model_path,

    Path(PSL),

    metadata_path,

    testing_path,

    rows_path,

    ev.SIGMOID / "sigmoid_calibrator.json",

    ev.MONDRIAN /
    "nonconformity_class_0.npy",

    ev.MONDRIAN /
    "nonconformity_class_1.npy"
]

before = {

    str(path.resolve()): ev.sha256(path)

    for path in protected
}

model = joblib.load(model_path)

assert model.n_features_in_ == 6652241

assert np.array_equal(
    model.classes_,
    [0, 1]
)

cal = ev.read_json(

    ev.SIGMOID /
    "sigmoid_calibrator.json"
)

A = float(cal["A"])
B = float(cal["B"])

ref0 = np.load(

    ev.MONDRIAN /
    "nonconformity_class_0.npy",

    allow_pickle=False
)

ref1 = np.load(

    ev.MONDRIAN /
    "nonconformity_class_1.npy",

    allow_pickle=False
)

assert ref0.shape == (40917,)

assert ref1.shape == (36615,)

# ==========================================
# 5. OFFLINE INFERENCE
# ==========================================

urls = [

    url for _, url in legitimate

] + phishing

expected = np.array(

    [0] * 10 + [1] * 5
)

start = time.perf_counter()

with tempfile.TemporaryDirectory() as folder:

    temp = Path(folder)

    for path in files:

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

        X, _, _ = transformer.transform(urls)

        assert X.shape == (15, 6652241)

        assert np.isfinite(X.data).all()

        scores = model.decision_function(X)

        predictions = model.predict(X)

    finally:

        transformer.c.close()

probability = expit(
    A * scores + B
)

risk = 100 * probability

pv0 = ev.conformal_pvalue(
    ref0,
    probability
)

pv1 = ev.conformal_pvalue(
    ref1,
    expit(-(A * scores + B))
)

decisions = []
prediction_sets = []

for i in range(15):

    prediction_set = []

    if pv0[i] > ALPHA:

        prediction_set.append(0)

    if pv1[i] > ALPHA:

        prediction_set.append(1)

    prediction_sets.append(
        prediction_set
    )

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

elapsed = time.perf_counter() - start

# ==========================================
# 6. VERIFY PROTECTED FILES
# ==========================================

after = {

    str(path.resolve()): ev.sha256(path)

    for path in protected
}

assert before == after

ev.verify_all()

# ==========================================
# 7. LEGITIMATE RESULTS
# ==========================================

print("\n" + "=" * 65)
print("LEGITIMATE URL RESULTS")
print("=" * 65)

for i, (name, url) in enumerate(legitimate):

    predicted = (

        "LEGITIMATE"

        if predictions[i] == 0

        else "PHISHING"
    )

    print("\nWebsite:", name)

    print("URL:", url)

    print("Expected: LEGITIMATE")

    print("Prediction:", predicted)

    print(

        "Legitimate probability:",

        f"{100 * (1 - probability[i]):.4f}%"
    )

    print(

        "Phishing probability:",

        f"{100 * probability[i]:.4f}%"
    )

    print(

        "Risk score:",

        round(float(risk[i]), 6)
    )

    print(

        "Mondrian set:",

        prediction_sets[i]
    )

    print("Decision:", decisions[i])

    print("-" * 50)

# ==========================================
# 8. PHISHING AGGREGATE RESULTS
# ==========================================

print("\n" + "=" * 65)
print("PHISHING TEST RESULTS")
print("=" * 65)

phishing_correct = int(
    np.sum(predictions[10:] == 1)
)

phishing_decisions = decisions[10:]

print("Source: PhishTank")

print("Samples: 5")

print("Correct phishing predictions:", phishing_correct)

print("Incorrect predictions:", 5 - phishing_correct)

print("ALLOW:", phishing_decisions.count("ALLOW"))

print("WARNING:", phishing_decisions.count("WARNING"))

print("HIGH_RISK:", phishing_decisions.count("HIGH_RISK"))

# ==========================================
# 9. FINAL SUMMARY
# ==========================================

legitimate_correct = int(
    np.sum(predictions[:10] == 0)
)

correct = int(
    np.sum(predictions == expected)
)

print("\n" + "=" * 65)
print("FINAL SMOKE TEST SUMMARY")
print("=" * 65)

print("Legitimate samples: 10")

print("Phishing samples: 5")

print("Total samples: 15")

print("Legitimate correct:", legitimate_correct, "/ 10")

print("Phishing correct:", phishing_correct, "/ 5")

print("Total correct:", correct, "/ 15")

print("Accuracy:", f"{correct / 15 * 100:.2f}%")

print("Legitimate ALLOW:", decisions[:10].count("ALLOW"))

print("Phishing ALLOW:", phishing_decisions.count("ALLOW"))

print("Phishing WARNING:", phishing_decisions.count("WARNING"))

print("Phishing HIGH_RISK:", phishing_decisions.count("HIGH_RISK"))

print("Processing seconds:", round(elapsed, 3))

print("\nMODEL_UNCHANGED")
print("PROTECTED_FILES_UNCHANGED")
print("TRAINING_NOT_PERFORMED")
print("NO_LIVE_URL_ACCESS")
print("ACI_NOT_UPDATED")
print("GSB_NOT_USED")

print("\nSMOKE_TEST_COMPLETED")