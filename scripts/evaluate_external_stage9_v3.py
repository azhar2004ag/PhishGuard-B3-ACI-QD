import sys
import csv
import json
import time
import shutil
import hashlib
import tempfile

from pathlib import Path
from datetime import datetime, timezone

sys.dont_write_bytecode = True

import numpy as np
import joblib

from scipy.sparse import load_npz
from scipy.special import expit

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve
)

import evaluate_final_stage9_v3 as ev

from feature_stage3_v3 import (
    FrozenTransformer,
    PSL
)

PROJECT = Path(__file__).resolve().parents[1]

BASE = ev.BASE
FINAL = ev.FINAL
TEST = ev.OUT

EVAL = (
    PROJECT /
    "artifacts/evaluation/model_b_v3"
)

EXTERNAL = EVAL / "external_gold"
ADMISSION = EXTERNAL / "admission"

OUT = EXTERNAL / "external_evaluation"

PREP = (
    PROJECT /
    "artifacts/data_preparation/model_b_v3"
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

EXPECTED_LEGITIMATE = 3521
EXPECTED_PHISHING = 1849

FEATURES = 6652241

ALPHA = 0.05
LOW_RISK = 5.0
HIGH_RISK = 90.0

REPLICATES = 2000
SEED = 42
REFERENCE_SAMPLES = 128
BATCH_SIZE = 256

read_json = ev.read_json
save_json = ev.save_json
sha256 = ev.sha256

print("PhishGuard B3-ACI-QD")
print("Stage 9F-B - External Evaluation V3")

# ==================================================
# 1. VERIFY ALL FROZEN STAGES
# ==================================================

print("\n[1/12] Verifying frozen artifacts...", flush=True)

ev.verify_all()

previous_folders = [
    TEST,
    EVAL / "subgroup_analysis",
    EVAL / "domain_bootstrap",
    EVAL / "shortcut_audit",
    EVAL / "structural_verification",
    EVAL / "aci_shift_simulation"
]

for folder in previous_folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

assert COHORT.is_file()

assert sha256(COHORT) == EXPECTED_HASH

assert sha256(
    FINAL / "final_linear_svm.joblib"
) == ev.EXPECTED_MODEL_HASH

if (OUT / "manifest.json").exists():

    ev.verify_manifest(
        OUT,
        "manifest.json"
    )

    print("Existing external evaluation verified.")

    raise SystemExit(0)

assert not OUT.exists() or not any(
    OUT.iterdir()
), "Incomplete output directory exists. Review before rerun."

print("FROZEN_ARTIFACTS_VERIFIED")

print("EXTERNAL_COHORT_HASH_VERIFIED")

# ==================================================
# 2. VERIFY ORIGINAL FEATURE ARTIFACTS
# ==================================================

print("\n[2/12] Checking original feature hashes...")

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

original_hashes = {

    Path(r["Path"]).resolve():
        r["Hash"].lower()

    for r in csv.DictReader(
        raw.decode(encoding).splitlines()
    )
}

def verify_original(path):

    path = path.resolve()

    assert path.is_file()

    assert path in original_hashes, (
        "Missing historical feature hash: "
        + path.name
    )

    assert sha256(path) == (
        original_hashes[path]
    ), "Historical hash mismatch: " + path.name

feature_files = [
    BASE / "feature_schema.json",
    BASE / "numeric_scalers.json",
    BASE / "vocabularies.sqlite3",
    BASE / "validation_features.npz",
    BASE / "validation_labels.npy",
    BASE / "validation_rows.csv"
]

for path in feature_files:

    verify_original(path)

schema = read_json(
    BASE / "feature_schema.json"
)

assert schema["n_features"] == FEATURES

assert len(schema["blocks"]) == 5

assert all(
    float(block["weight"]) == 1.0
    for block in schema["blocks"].values()
)

print("ORIGINAL_FEATURE_HASHES_VERIFIED")

# ==================================================
# 3. PROTECTED FILE SNAPSHOT
# ==================================================

print("\n[3/12] Recording protected file hashes...", flush=True)

def protected_snapshot():

    paths = set()

    roots = [
        PROJECT / "artifacts",
        PROJECT / "scripts",
        PROJECT / "data",
        PROJECT / "src"
    ]

    for root in roots:

        if not root.exists():
            continue

        for path in root.rglob("*"):

            if not path.is_file():
                continue

            if path.is_relative_to(OUT):
                continue

            if "__pycache__" in path.parts:
                continue

            if path.name.endswith(
                (".pyc", "-shm")
            ):
                continue

            paths.add(path.resolve())

    paths.add(Path(PSL).resolve())

    snapshot = {}

    for i, path in enumerate(
        sorted(paths),
        start=1
    ):

        snapshot[str(path)] = sha256(path)

        if i % 100 == 0:

            print(
                f"Protected files checked: {i}",
                flush=True
            )

    return snapshot

before = protected_snapshot()

print("Protected files:", len(before))

OUT.mkdir(parents=True, exist_ok=True)

save_json(
    OUT / "protected_hashes_before.json",
    before
)

# ==================================================
# 4. LOAD APPROVED EXTERNAL COHORT
# ==================================================

print("\n[4/12] Loading approved external cohort...")

with COHORT.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    required = {
        "candidate_id",
        "raw_url",
        "source_label",
        "raw_sha256",
        "semantic_key",
        "domain_group",
        "url_independent",
        "domain_independent"
    }

    assert required.issubset(
        set(reader.fieldnames or [])
    )

    rows = list(reader)

assert len(rows) == N

ids = [
    row["candidate_id"]
    for row in rows
]

urls = [
    row["raw_url"]
    for row in rows
]

domains = np.array([
    row["domain_group"]
    for row in rows
], dtype=str)

y = np.array([
    int(row["source_label"])
    for row in rows
], dtype=np.int64)

assert len(set(ids)) == N

assert len(set(urls)) == N

assert len({
    row["semantic_key"]
    for row in rows
}) == N

assert all(
    url.strip()
    for url in urls
)

assert all(
    domain.strip()
    for domain in domains
)

assert set(np.unique(y)) == {0, 1}

assert int(np.sum(y == 0)) == (
    EXPECTED_LEGITIMATE
)

assert int(np.sum(y == 1)) == (
    EXPECTED_PHISHING
)

def true_flag(value):

    return str(value).strip().lower() in {
        "1", "true", "yes"
    }

for row in rows:

    assert true_flag(
        row["url_independent"]
    )

    assert true_flag(
        row["domain_independent"]
    )

    actual = hashlib.sha256(
        row["raw_url"].encode("utf-8")
    ).hexdigest()

    assert actual == row[
        "raw_sha256"
    ].lower()

print("External samples:", N)

print("Legitimate:", int(np.sum(y == 0)))

print("Phishing:", int(np.sum(y == 1)))

print("COHORT_INTEGRITY_PASSED")

protocol = {
    "stage": "9F-B",
    "dataset": "CompPhish V4",
    "designation":
        "External Domain-Screened Evaluation Dataset",
    "label_status": "source-documented",
    "independently_verified_gold": False,
    "cohort_sha256": EXPECTED_HASH,
    "samples": N,
    "legitimate": EXPECTED_LEGITIMATE,
    "phishing": EXPECTED_PHISHING,
    "alpha": ALPHA,
    "low_risk": LOW_RISK,
    "high_risk": HIGH_RISK,
    "reference_samples": REFERENCE_SAMPLES,
    "bootstrap_replicates": REPLICATES,
    "random_seed": SEED,
    "model_sha256": ev.EXPECTED_MODEL_HASH,
    "retraining_allowed": False,
    "tuning_allowed": False,
    "gsb_enabled": False,
    "aci_enabled": False,
    "query_defense_enabled": False
}

save_json(
    OUT / "external_evaluation_protocol.json",
    protocol
)

# ==================================================
# 5. LOAD FROZEN MODEL AND CALIBRATION
# ==================================================

print("\n[5/12] Loading frozen model...")

model = joblib.load(
    FINAL / "final_linear_svm.joblib"
)

assert model.n_features_in_ == FEATURES

assert np.array_equal(
    model.classes_,
    [0, 1]
)

assert model.C == 1.0

cal = read_json(
    ev.SIGMOID /
    "sigmoid_calibrator.json"
)

A = float(cal["A"])
B = float(cal["B"])

assert A > 0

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

assert np.all(np.diff(ref0) >= 0)

assert np.all(np.diff(ref1) >= 0)

print("MODEL_AND_CALIBRATION_LOADED")

# ==================================================
# 6. FEATURE TRANSFORMATION PARITY
# ==================================================

print("\n[6/12] Preparing isolated transformer...", flush=True)

db_files = [
    BASE / "feature_schema.json",
    BASE / "numeric_scalers.json",
    BASE / "vocabularies.sqlite3"
]

wal = BASE / "vocabularies.sqlite3-wal"

if wal.exists():

    db_files.append(wal)

scores_parts = []
prediction_parts = []

oov_stats = {
    "word_oov": 0,
    "word_total": 0,
    "character_oov": 0,
    "character_total": 0
}

block_totals = {}

start_time = time.perf_counter()

with tempfile.TemporaryDirectory() as temporary:

    temp = Path(temporary)

    for path in db_files:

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

        print(
            "Lookup mode:",
            transformer.lookup_mode
        )

        validation_path = (
            PREP / "validation.csv"
        )

        validation_rows_path = (
            BASE / "validation_rows.csv"
        )

        with validation_rows_path.open(
            encoding="utf-8-sig",
            newline=""
        ) as f:

            reference_rows = list(
                csv.DictReader(f)
            )

        validation_y = np.load(
            BASE / "validation_labels.npy",
            allow_pickle=False
        )

        assert len(reference_rows) == 77468

        assert len(validation_y) == 77468

        indices = np.linspace(
            0,
            len(reference_rows) - 1,
            REFERENCE_SAMPLES,
            dtype=np.int64
        )

        assert len(np.unique(indices)) == (
            REFERENCE_SAMPLES
        )

        selected_rows = [
            reference_rows[i]
            for i in indices
        ]

        selected_ids = [
            row["sample_id"]
            for row in selected_rows
        ]

        required_ids = set(selected_ids)

        selected_data = {}

        with validation_path.open(
            encoding="utf-8-sig",
            newline=""
        ) as f:

            for row in csv.DictReader(f):

                sid = row["sample_id"]

                if sid in required_ids:

                    assert sid not in selected_data

                    selected_data[sid] = row

        assert len(selected_data) == (
            REFERENCE_SAMPLES
        )

        reference_urls = []

        for i, row in zip(
            indices,
            selected_rows
        ):

            sid = row["sample_id"]

            original = selected_data[sid]

            assert int(original["label"]) == (
                int(validation_y[i])
            )

            assert int(row["label"]) == (
                int(validation_y[i])
            )

            raw_url = original["raw_url"]

            actual_hash = hashlib.sha256(
                raw_url.encode("utf-8")
            ).hexdigest()

            assert actual_hash == row[
                "raw_url_sha256"
            ].lower()

            reference_urls.append(raw_url)

        Xref, _, _ = transformer.transform(
            reference_urls
        )

        Xsaved_all = load_npz(
            BASE / "validation_features.npz"
        )

        assert Xsaved_all.shape == (
            77468,
            FEATURES
        )

        Xsaved = Xsaved_all[indices].tocsr()

        del Xsaved_all

        Xref = Xref.tocsr()

        Xref.eliminate_zeros()
        Xsaved.eliminate_zeros()

        Xref.sort_indices()
        Xsaved.sort_indices()

        assert Xref.shape == Xsaved.shape

        assert np.array_equal(
            Xref.indptr,
            Xsaved.indptr
        )

        assert np.array_equal(
            Xref.indices,
            Xsaved.indices
        )

        assert np.allclose(
            Xref.data,
            Xsaved.data,
            rtol=1e-6,
            atol=1e-7
        )

        reference_scores = np.asarray(
            model.decision_function(Xref)
        )

        stored_feature_scores = np.asarray(
            model.decision_function(Xsaved)
        )

        stored_validation_scores = np.load(
            FINAL / "validation_scores.npy",
            allow_pickle=False
        )

        assert stored_validation_scores.shape == (
            77468,
        )

        assert np.allclose(
            reference_scores,
            stored_feature_scores,
            rtol=1e-6,
            atol=1e-7
        )

        assert np.allclose(
            reference_scores,
            stored_validation_scores[indices],
            rtol=1e-6,
            atol=1e-7
        )

        parity = {
            "reference_split": "validation",
            "reference_samples": REFERENCE_SAMPLES,
            "selection": "evenly spaced row indices",
            "sample_ids_verified": True,
            "raw_hashes_verified": True,
            "sparse_indices_equal": True,
            "sparse_values_match": True,
            "frozen_model_scores_match": True,
            "maximum_feature_difference": (
                float(np.max(np.abs(
                    Xref.data - Xsaved.data
                )))
                if Xref.nnz else 0.0
            ),
            "maximum_score_difference": float(
                np.max(np.abs(
                    reference_scores
                    - stored_validation_scores[indices]
                ))
            )
        }

        save_json(
            OUT / "feature_parity_report.json",
            parity
        )

        print("REFERENCE_SAMPLES: 128")

        print("FEATURE_PARITY_PASSED")

        print("SVM_SCORE_PARITY_PASSED")

        del Xref, Xsaved

        # ==========================================
        # 7. EXTERNAL INFERENCE
        # ==========================================

        print(
            "\n[7/12] Running external inference...",
            flush=True
        )

        for start in range(
            0,
            N,
            BATCH_SIZE
        ):

            end = min(
                start + BATCH_SIZE,
                N
            )

            X, block_nnz, stats = (
                transformer.transform(
                    urls[start:end]
                )
            )

            assert X.shape == (
                end - start,
                FEATURES
            )

            assert np.isfinite(
                X.data
            ).all()

            batch_scores = np.asarray(
                model.decision_function(X),
                dtype=np.float64
            )

            batch_pred = np.asarray(
                model.predict(X),
                dtype=np.int64
            )

            scores_parts.append(
                batch_scores
            )

            prediction_parts.append(
                batch_pred
            )

            for key in oov_stats:

                oov_stats[key] += int(
                    stats[key]
                )

            for key, value in block_nnz.items():

                block_totals[key] = (
                    block_totals.get(key, 0)
                    + int(value)
                )

            print(
                f"External inference: {end}/{N}",
                flush=True
            )

            del X

    finally:

        transformer.c.close()

scores = np.concatenate(scores_parts)

pred = np.concatenate(prediction_parts)

assert scores.shape == (N,)

assert pred.shape == (N,)

assert np.isfinite(scores).all()

assert set(np.unique(pred)) <= {0, 1}

logits = A * scores + B

p1 = expit(logits)
p0 = expit(-logits)

risk = p1 * 100.0

pv0 = ev.conformal_pvalue(
    ref0,
    p1
)

pv1 = ev.conformal_pvalue(
    ref1,
    p0
)

include0 = pv0 > ALPHA

include1 = pv1 > ALPHA

covered = np.where(
    y == 0,
    include0,
    include1
)

set_codes = (
    include0.astype(np.int8)
    + 2 * include1.astype(np.int8)
)

decisions = []

for i in range(N):

    labels = []

    if include0[i]:

        labels.append(0)

    if include1[i]:

        labels.append(1)

    result = ev.policy.decide_final(
        float(risk[i]),
        labels,
        query_admitted=True,
        gsb_status="NOT_CHECKED",
        require_gsb=False
    )

    decisions.append(
        result["decision"]
    )

decisions = np.asarray(
    decisions,
    dtype=str
)

assert set(np.unique(decisions)) <= {
    "ALLOW",
    "WARNING",
    "HIGH_RISK"
}

elapsed = (
    time.perf_counter() - start_time
)

print("EXTERNAL_INFERENCE_COMPLETED")

print(
    "Measured processing seconds:",
    round(elapsed, 3)
)

# ==================================================
# 8. EVALUATION METRICS
# ==================================================

print("\n[8/12] Computing external metrics...")

def ratio(a, b):

    if b == 0:
        return np.nan

    return float(a / b)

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

eps = np.finfo(np.float64).eps

clipped = np.clip(
    p1,
    eps,
    1 - eps
)

loss = -(
    y * np.log(clipped)
    + (1 - y) * np.log1p(-clipped)
)

bin_ids = np.minimum(
    (p1 * 15).astype(np.int64),
    14
)

singleton = (
    (set_codes == 1)
    | (set_codes == 2)
)

def metrics(weights):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    total = weights.sum()

    tn, fp, fn, tp = np.bincount(
        confusion_codes,
        weights=weights,
        minlength=4
    )

    n0 = tn + fp
    n1 = fn + tp

    selected = weights > 0

    ranking_valid = (
        n0 > 0 and n1 > 0
    )

    if ranking_valid:

        auc = roc_auc_score(
            y[selected],
            scores[selected],
            sample_weight=weights[selected]
        )

        ap = average_precision_score(
            y[selected],
            scores[selected],
            sample_weight=weights[selected]
        )

        fpr_curve, tpr_curve, _ = roc_curve(
            y[selected],
            scores[selected],
            sample_weight=weights[selected],
            drop_intermediate=False
        )

    else:

        auc = np.nan
        ap = np.nan

        fpr_curve = None
        tpr_curve = None

    recall = ratio(tp, n1)

    specificity = ratio(tn, n0)

    denominator = np.sqrt(
        (tp + fp)
        * (tp + fn)
        * (tn + fp)
        * (tn + fn)
    )

    bin_count = np.bincount(
        bin_ids,
        weights=weights,
        minlength=15
    )

    bin_prob = np.bincount(
        bin_ids,
        weights=weights * p1,
        minlength=15
    )

    bin_true = np.bincount(
        bin_ids,
        weights=weights * y,
        minlength=15
    )

    gaps = np.abs(
        bin_prob - bin_true
    )

    nonempty = bin_count > 0

    ece = ratio(
        gaps.sum(),
        total
    )

    mce = float(
        np.max(
            gaps[nonempty]
            / bin_count[nonempty]
        )
    )

    table = np.bincount(
        class_decision_codes,
        weights=weights,
        minlength=6
    ).reshape(2, 3)

    l_allow, l_warning, l_high = table[0]

    p_allow, p_warning, p_high = table[1]

    return {

        "accuracy":
            ratio(tn + tp, total),

        "precision":
            ratio(tp, tp + fp),

        "recall":
            recall,

        "f1":
            ratio(
                2 * tp,
                2 * tp + fp + fn
            ),

        "specificity":
            specificity,

        "FPR":
            ratio(fp, n0),

        "FNR":
            ratio(fn, n1),

        "balanced_accuracy":
            (recall + specificity) / 2,

        "MCC":
            ratio(
                tp * tn - fp * fn,
                denominator
            ),

        "roc_auc":
            float(auc),

        "average_precision":
            float(ap),

        "brier_score":
            ratio(
                np.sum(
                    weights * (p1 - y) ** 2
                ),
                total
            ),

        "log_loss":
            ratio(
                np.sum(weights * loss),
                total
            ),

        "ECE_15_bins": ece,

        "MCE_15_bins": mce,

        "conformal_coverage":
            ratio(
                np.sum(weights * covered),
                total
            ),

        "legitimate_coverage":
            ratio(
                np.sum(
                    weights * covered * (y == 0)
                ),
                n0
            ),

        "phishing_coverage":
            ratio(
                np.sum(
                    weights * covered * (y == 1)
                ),
                n1
            ),

        "singleton_rate":
            ratio(
                np.sum(weights * singleton),
                total
            ),

        "singleton_accuracy":
            ratio(
                np.sum(
                    weights * singleton * covered
                ),
                np.sum(weights * singleton)
            ),

        "ambiguity_rate":
            ratio(
                np.sum(
                    weights * (set_codes == 3)
                ),
                total
            ),

        "empty_set_rate":
            ratio(
                np.sum(
                    weights * (set_codes == 0)
                ),
                total
            ),

        "average_set_size":
            ratio(
                np.sum(
                    weights * (
                        include0.astype(int)
                        + include1.astype(int)
                    )
                ),
                total
            ),

        "phishing_allow_rate":
            ratio(p_allow, n1),

        "phishing_non_allow_rate":
            ratio(n1 - p_allow, n1),

        "phishing_high_risk_rate":
            ratio(p_high, n1),

        "legitimate_allow_rate":
            ratio(l_allow, n0),

        "legitimate_high_risk_rate":
            ratio(l_high, n0),

        "warning_rate":
            ratio(
                l_warning + p_warning,
                total
            ),

        "high_risk_precision":
            ratio(
                p_high,
                p_high + l_high
            ),

        "allow_phishing_fraction":
            ratio(
                p_allow,
                p_allow + l_allow
            )
    }

point = metrics(
    np.ones(N)
)

def clean(value):

    if isinstance(value, dict):

        return {
            key: clean(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            clean(item)
            for item in value
        ]

    if isinstance(
        value,
        (float, np.floating)
    ):

        return (
            float(value)
            if np.isfinite(value)
            else None
        )

    if isinstance(value, np.integer):

        return int(value)

    return value

save_json(
    OUT / "external_metrics.json",
    clean(point)
)

for name, value in point.items():

    print(
        f"{name:30s} {value:.8f}"
    )

conf = np.bincount(
    confusion_codes,
    minlength=4
)

tn, fp, fn, tp = [
    int(value)
    for value in conf
]

confusion = {
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp
}

assert sum(confusion.values()) == N

decision_table = np.bincount(
    class_decision_codes,
    minlength=6
).reshape(2, 3)

decision_counts = {}

for i, name in enumerate(
    ["legitimate", "phishing"]
):

    decision_counts[name] = {

        decision: int(
            decision_table[i, j]
        )

        for j, decision in enumerate(
            ["ALLOW", "WARNING", "HIGH_RISK"]
        )
    }

save_json(
    OUT / "external_confusion_matrix.json",
    confusion
)

save_json(
    OUT / "external_decision_counts.json",
    decision_counts
)

print("\nCONFUSION MATRIX")

print(json.dumps(
    confusion,
    indent=2
))

print("\nDECISION COUNTS")

print(json.dumps(
    decision_counts,
    indent=2
))

calibration = {
    "naive_sigmoid": ev.calibration_metrics(
        y,
        expit(scores)
    ),
    "frozen_sigmoid": ev.calibration_metrics(
        y,
        p1
    )
}

save_json(
    OUT / "external_calibration_metrics.json",
    calibration
)

oov_stats["word_oov_rate"] = ratio(
    oov_stats["word_oov"],
    oov_stats["word_total"]
)

oov_stats["character_oov_rate"] = ratio(
    oov_stats["character_oov"],
    oov_stats["character_total"]
)

save_json(
    OUT / "external_feature_statistics.json",
    clean({
        "oov": oov_stats,
        "block_nnz": block_totals
    })
)

# ==================================================
# 9. DOMAIN CLUSTER BOOTSTRAP
# ==================================================

print("\n[9/12] Running domain cluster bootstrap...")

unique_domains, inverse = np.unique(
    domains,
    return_inverse=True
)

G = len(unique_domains)

assert G > 1

domain_sizes = np.bincount(
    inverse,
    minlength=G
)

assert int(domain_sizes.sum()) == N

metric_names = list(point)

bootstrap = np.full(
    (REPLICATES, len(metric_names)),
    np.nan,
    dtype=np.float64
)

bootstrap_sizes = np.zeros(
    REPLICATES,
    dtype=np.int64
)

print("Unique domain groups:", G)

for b in range(REPLICATES):

    rng = np.random.default_rng(
        np.random.SeedSequence(
            [SEED, b]
        )
    )

    selected = rng.integers(
        0,
        G,
        size=G
    )

    counts = np.bincount(
        selected,
        minlength=G
    )

    weights = counts[inverse]

    bootstrap_sizes[b] = int(
        weights.sum()
    )

    result = metrics(weights)

    bootstrap[b] = [
        result[name]
        for name in metric_names
    ]

    if (
        (b + 1) % 100 == 0
        or b + 1 == REPLICATES
    ):

        print(
            f"Bootstrap {b+1}/{REPLICATES}",
            flush=True
        )

intervals = []

for j, name in enumerate(metric_names):

    valid = bootstrap[:, j]

    valid = valid[
        np.isfinite(valid)
    ]

    if len(valid) >= (
        0.95 * REPLICATES
    ):

        lower, upper = np.quantile(
            valid,
            [0.025, 0.975]
        )

        standard_error = float(
            valid.std(ddof=1)
        )

    else:

        lower = np.nan
        upper = np.nan
        standard_error = np.nan

    intervals.append(
        clean({
            "metric": name,
            "point_estimate": point[name],
            "CI95_lower": lower,
            "CI95_upper": upper,
            "bootstrap_standard_error":
                standard_error,
            "valid_replicates": len(valid)
        })
    )

    print(
        f"{name:30s} "
        f"CI95=[{lower:.6f}, {upper:.6f}]"
    )

save_json(
    OUT / "external_bootstrap_intervals.json",
    intervals
)

np.save(
    OUT / "bootstrap_replicates.npy",
    bootstrap,
    allow_pickle=False
)

np.save(
    OUT / "bootstrap_sample_sizes.npy",
    bootstrap_sizes,
    allow_pickle=False
)

# ==================================================
# 10. INTERNAL VS EXTERNAL COMPARISON
# ==================================================

print("\n[10/12] Comparing internal and external results...")

internal = read_json(
    TEST / "svm_test_metrics.json"
)

internal_cal = read_json(
    TEST / "calibration_test_metrics.json"
)["frozen_sigmoid_calibration"]

internal_mondrian = read_json(
    TEST / "mondrian_test_metrics.json"
)

internal_decision = read_json(
    TEST / "decision_test_metrics.json"
)

internal.update({
    "brier_score":
        internal_cal["brier_score"],
    "log_loss":
        internal_cal["log_loss"],
    "ECE_15_bins":
        internal_cal["ECE_15_bins"],
    "MCE_15_bins":
        internal_cal["MCE_15_bins"],
    "conformal_coverage":
        internal_mondrian["observed_coverage"],
    "legitimate_coverage":
        internal_mondrian["legitimate_coverage"],
    "phishing_coverage":
        internal_mondrian["phishing_coverage"]
})

for key in [
    "phishing_allow_rate",
    "phishing_non_allow_rate",
    "phishing_high_risk_rate",
    "legitimate_allow_rate",
    "legitimate_high_risk_rate",
    "warning_rate",
    "high_risk_precision"
]:

    internal[key] = internal_decision[key]

comparison = []

for name in metric_names:

    if name not in internal:

        continue

    external_value = point[name]

    comparison.append(
        clean({
            "metric": name,
            "internal": internal[name],
            "external": external_value,
            "difference":
                external_value - internal[name]
        })
    )

save_json(
    OUT / "internal_vs_external.json",
    comparison
)

for row in comparison:

    print(
        row["metric"],
        "Internal:", row["internal"],
        "External:", row["external"]
    )

def export_csv(path, records):

    with path.open(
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

export_csv(
    OUT / "external_bootstrap_intervals.csv",
    intervals
)

export_csv(
    OUT / "internal_vs_external.csv",
    comparison
)

# ==================================================
# 11. SAVE PRIVATE PREDICTION EVIDENCE
# ==================================================

print("\n[11/12] Saving evaluation evidence...")

np.savez_compressed(
    OUT / "external_predictions.npz",
    candidate_ids=np.array(ids, dtype=str),
    labels=y,
    predictions=pred,
    scores=scores,
    probabilities=p1,
    risk_scores=risk,
    pvalues_class_0=pv0,
    pvalues_class_1=pv1,
    prediction_set_codes=set_codes,
    covered=covered,
    decisions=decisions,
    domain_cluster_ids=inverse
)

# ==================================================
# 12. FINAL INTEGRITY VERIFICATION
# ==================================================

print("\n[12/12] Verifying protected files...", flush=True)

ev.verify_all()

for folder in previous_folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

for path in feature_files:

    verify_original(path)

assert sha256(COHORT) == EXPECTED_HASH

after = protected_snapshot()

save_json(
    OUT / "protected_hashes_after.json",
    after
)

assert before == after, (
    "Protected file integrity failure"
)

report = {

    "project": "PhishGuard B3-ACI-QD",

    "architecture": "Model B V3",

    "stage": "9F-B",

    "status":
        "EXTERNAL_EVALUATION_COMPLETED",

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "dataset": "CompPhish V4",

    "dataset_doi":
        "10.17632/fmbs4kp9wz.4",

    "designation":
        "External Domain-Screened Evaluation Dataset",

    "source_documented_labels": True,

    "independently_verified_gold": False,

    "cohort_sha256": EXPECTED_HASH,

    "samples": N,

    "legitimate": EXPECTED_LEGITIMATE,

    "phishing": EXPECTED_PHISHING,

    "external_phishing_prevalence":
        float(y.mean()),

    "internal_phishing_prevalence":
        36527 / 77493,

    "unique_domain_groups": G,

    "largest_domain_group":
        int(domain_sizes.max()),

    "bootstrap_replicates":
        REPLICATES,

    "confidence_level": 0.95,

    "feature_parity_passed": True,

    "protected_files_verified":
        len(before),

    "protected_files_unchanged": True,

    "historical_manifest_scope":
        "Frozen model and supported Stage 9 manifests",

    "admission_artifacts_unchanged": True,

    "model_changed": False,

    "calibration_changed": False,

    "thresholds_changed": False,

    "training_repeated": False,

    "external_data_used_for_tuning": False,

    "aci_updates": 0,

    "query_defense_operational_tested": False,

    "gsb_used": False,

    "unresolved_historical_domains": 6228,

    "limitations": [
        "Source-documented labels, not independently verified Gold",
        "Shared upstream provenance remains possible",
        "6228 historical records have unresolved domains",
        "Prospective temporal independence is not established",
        "Internal and external class prevalence differs",
        "Domain screening does not eliminate all source dependence",
        "Bootstrap intervals condition on the frozen model",
        "Label uncertainty is not included in confidence intervals",
        "WARNING is not confirmed phishing detection",
        "Operational ACI remains unverified",
        "Operational Query Defense is not evaluated here",
        "Protected snapshot does not replay every Codex historical hash list",
        "SQLite shared-memory sidecar files excluded from snapshot"
    ],

    "metrics": clean(point),

    "confusion_matrix": confusion,

    "decision_counts": decision_counts,

    "next_stage": "9G Final Evaluation Report"
}

save_json(
    OUT / "stage9f_external_report.json",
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

print("FINAL EXTERNAL EVALUATION SUMMARY")

print("========================================")

print("Samples:", N)

print("Legitimate:", EXPECTED_LEGITIMATE)

print("Phishing:", EXPECTED_PHISHING)

print("Domain groups:", G)

print("Accuracy:", point["accuracy"])

print("Precision:", point["precision"])

print("Recall:", point["recall"])

print("F1:", point["f1"])

print("ROC-AUC:", point["roc_auc"])

print("ECE:", point["ECE_15_bins"])

print(
    "Mondrian Coverage:",
    point["conformal_coverage"]
)

print(
    "Phishing ALLOW rate:",
    point["phishing_allow_rate"]
)

print(
    "Phishing NON-ALLOW rate:",
    point["phishing_non_allow_rate"]
)

print(
    "High Risk Precision:",
    point["high_risk_precision"]
)

print("Bootstrap replicates:", REPLICATES)

print("Protected files:", len(before))

print("FEATURE_PARITY_PASSED")

print("MODEL_UNCHANGED")

print("PROTECTED_FILES_UNCHANGED")

print("TRAINING_NOT_PERFORMED")

print("ACI_NOT_UPDATED")

print("GSB_NOT_USED")

print("\nSTAGE_9F_EXTERNAL_EVALUATION_COMPLETED")

print("READY_FOR_REVIEW")