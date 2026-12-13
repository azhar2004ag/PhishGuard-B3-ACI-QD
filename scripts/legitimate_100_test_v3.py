import sys
import time
import shutil
import tempfile
import csv

from pathlib import Path
from collections import Counter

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

# ==========================================
# 100 LEGITIMATE URLS
# ==========================================

groups = {

    "Technology": [

        "https://www.google.com/",
        "https://www.microsoft.com/",
        "https://www.apple.com/",
        "https://github.com/",
        "https://www.mozilla.org/",
        "https://www.python.org/",
        "https://www.ibm.com/",
        "https://www.intel.com/",
        "https://www.nvidia.com/",
        "https://www.oracle.com/"
    ],

    "Internet_and_Cloud": [

        "https://www.bing.com/",
        "https://duckduckgo.com/",
        "https://www.yahoo.com/",
        "https://www.cloudflare.com/",
        "https://aws.amazon.com/",
        "https://azure.microsoft.com/",
        "https://www.digitalocean.com/",
        "https://www.dropbox.com/",
        "https://www.box.com/",
        "https://ubuntu.com/"
    ],

    "Social_Media": [

        "https://www.youtube.com/",
        "https://www.facebook.com/",
        "https://www.instagram.com/",
        "https://www.linkedin.com/",
        "https://www.reddit.com/",
        "https://www.pinterest.com/",
        "https://www.twitch.tv/",
        "https://discord.com/",
        "https://www.tumblr.com/",
        "https://www.tiktok.com/"
    ],

    "E_Commerce": [

        "https://www.amazon.com/",
        "https://www.ebay.com/",
        "https://www.walmart.com/",
        "https://www.target.com/",
        "https://www.ikea.com/",
        "https://www.bestbuy.com/",
        "https://www.etsy.com/",
        "https://www.aliexpress.com/",
        "https://www.costco.com/",
        "https://www.adidas.com/"
    ],

    "News_and_Media": [

        "https://www.bbc.com/",
        "https://www.reuters.com/",
        "https://apnews.com/",
        "https://www.cnn.com/",
        "https://www.theguardian.com/",
        "https://www.nytimes.com/",
        "https://www.aljazeera.com/",
        "https://www.npr.org/",
        "https://www.dw.com/",
        "https://www.france24.com/"
    ],

    "Education": [

        "https://www.wikipedia.org/",
        "https://www.mit.edu/",
        "https://www.stanford.edu/",
        "https://www.harvard.edu/",
        "https://www.ox.ac.uk/",
        "https://www.cam.ac.uk/",
        "https://www.khanacademy.org/",
        "https://www.coursera.org/",
        "https://www.edx.org/",
        "https://arxiv.org/"
    ],

    "Government_and_Organizations": [

        "https://www.un.org/",
        "https://www.who.int/",
        "https://www.unesco.org/",
        "https://www.worldbank.org/",
        "https://www.imf.org/",
        "https://www.nasa.gov/",
        "https://www.usa.gov/",
        "https://www.gov.uk/",
        "https://europa.eu/",
        "https://www.unicef.org/"
    ],

    "Banking_and_Finance": [

        "https://www.visa.com/",
        "https://www.mastercard.com/",
        "https://www.paypal.com/",
        "https://stripe.com/",
        "https://wise.com/",
        "https://www.chase.com/",
        "https://www.hsbc.com/",
        "https://www.bankofamerica.com/",
        "https://www.citi.com/",
        "https://www.fidelity.com/"
    ],

    "Travel_and_Tourism": [

        "https://www.booking.com/",
        "https://www.expedia.com/",
        "https://www.airbnb.com/",
        "https://www.tripadvisor.com/",
        "https://www.marriott.com/",
        "https://www.hilton.com/",
        "https://www.emirates.com/",
        "https://www.qatarairways.com/",
        "https://www.lufthansa.com/",
        "https://www.turkishairlines.com/"
    ],

    "Health_and_Science": [

        "https://www.nih.gov/",
        "https://www.cdc.gov/",
        "https://www.mayoclinic.org/",
        "https://my.clevelandclinic.org/",
        "https://medlineplus.gov/",
        "https://www.nhs.uk/",
        "https://www.nature.com/",
        "https://www.science.org/",
        "https://www.nationalgeographic.com/",
        "https://www.noaa.gov/"
    ]
}

urls = []

categories = []

for category, values in groups.items():

    assert len(values) == 10

    for url in values:

        urls.append(url)

        categories.append(category)

assert len(urls) == 100

assert len(set(urls)) == 100

print("=" * 65)

print("PHISHGUARD B3-ACI-QD V3")

print("100 LEGITIMATE URL TEST")

print("=" * 65)

# ==========================================
# VERIFY ORIGINAL MODEL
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
# PROTECT ORIGINAL FILES
# ==========================================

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

protected = feature_files + [

    model_path,

    Path(PSL),

    cal_path,

    ref0_path,

    ref1_path

] + split_files

before = {

    str(path.resolve()): ev.sha256(path)

    for path in protected
}

# ==========================================
# CHECK EXACT URL OVERLAP
# ==========================================

print("\nChecking exact URL overlap...")

known_urls = set(urls)

overlap = {
    url: set()
    for url in urls
}

for path in split_files:

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        assert "raw_url" in reader.fieldnames

        for row in reader:

            raw_url = row["raw_url"]

            if raw_url in known_urls:

                overlap[raw_url].add(
                    path.stem
                )

    print(path.stem, "CHECKED")

overlap_count = sum(
    bool(value)
    for value in overlap.values()
)

print("Exact URL overlap:", overlap_count)

# ==========================================
# LOAD FROZEN MODEL
# ==========================================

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

# ==========================================
# OFFLINE INFERENCE
# ==========================================

print("\nRunning frozen offline inference...")

start = time.perf_counter()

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

        X, _, _ = transformer.transform(
            urls
        )

        assert X.shape == (
            100,
            6652241
        )

        assert np.isfinite(X.data).all()

        scores = model.decision_function(X)

        predictions = model.predict(X)

    finally:

        transformer.c.close()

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

decisions = []

prediction_sets = []

for i in range(100):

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
# VERIFY PROTECTED FILES
# ==========================================

after = {

    str(path.resolve()): ev.sha256(path)

    for path in protected
}

assert before == after

ev.verify_all()

# ==========================================
# INDIVIDUAL LEGITIMATE RESULTS
# ==========================================

print("\n" + "=" * 65)

print("INDIVIDUAL RESULTS")

print("=" * 65)

for i, url in enumerate(urls):

    prediction = (

        "LEGITIMATE"

        if predictions[i] == 0

        else "PHISHING"
    )

    print(
        f"{i + 1:03d}",
        url,
        "|",
        prediction,
        "|",
        decisions[i]
    )

# ==========================================
# CATEGORY RESULTS
# ==========================================

print("\n" + "=" * 65)

print("CATEGORY SUMMARY")

print("=" * 65)

for category in groups:

    indices = [

        i for i, value in enumerate(categories)

        if value == category
    ]

    correct = sum(

        predictions[i] == 0

        for i in indices
    )

    category_decisions = Counter(

        decisions[i]

        for i in indices
    )

    print("\nCategory:", category)

    print("Correct:", correct, "/ 10")

    print("False positives:", 10 - correct)

    print("ALLOW:", category_decisions["ALLOW"])

    print("WARNING:", category_decisions["WARNING"])

    print("HIGH_RISK:", category_decisions["HIGH_RISK"])

# ==========================================
# FALSE POSITIVE SUMMARY
# ==========================================

print("\n" + "=" * 65)

print("FALSE POSITIVE WEBSITES")

print("=" * 65)

for i, url in enumerate(urls):

    if predictions[i] == 1:

        print(

            url,

            "| Category:", categories[i],

            "| Decision:", decisions[i]
        )

# ==========================================
# OVERLAP SUMMARY
# ==========================================

print("\n" + "=" * 65)

print("EXACT URL OVERLAP SUMMARY")

print("=" * 65)

for path in split_files:

    count = sum(

        path.stem in value

        for value in overlap.values()
    )

    print(path.stem, ":", count)

unseen_indices = [

    i for i, url in enumerate(urls)

    if not overlap[url]
]

if unseen_indices:

    unseen_correct = sum(

        predictions[i] == 0

        for i in unseen_indices
    )

    print(
        "Exact-unseen URLs:",
        len(unseen_indices)
    )

    print(
        "Exact-unseen correct:",
        unseen_correct,
        "/",
        len(unseen_indices)
    )

# ==========================================
# FINAL RESULTS
# ==========================================

tn = int(
    np.sum(predictions == 0)
)

fp = int(
    np.sum(predictions == 1)
)

totals = Counter(decisions)

coverage = float(
    np.mean(pv0 > ALPHA)
)

print("\n" + "=" * 65)

print("FINAL 100 LEGITIMATE URL SUMMARY")

print("=" * 65)

print("Total URLs: 100")

print("Correct legitimate:", tn)

print("False positives:", fp)

print("Specificity:", f"{tn:.2f}%")

print("FPR:", f"{fp:.2f}%")

print("ALLOW:", totals["ALLOW"])

print("WARNING:", totals["WARNING"])

print("HIGH_RISK:", totals["HIGH_RISK"])

print(
    "Legitimate conformal coverage:",
    f"{coverage * 100:.2f}%"
)

print("Exact URL overlap:", overlap_count)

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

print("\nLEGITIMATE_100_TEST_COMPLETED")