import numpy as np
import json
from pathlib import Path
from scipy.sparse import load_npz

root = Path("artifacts/feature_engineering/model_b_v3")
out = Path("artifacts/model_training/model_b_v3")
base = out / "baseline"

print("Loading validation data...")

X = load_npz(root / "validation_features.npz")
y = np.load(root / "validation_labels.npy")
pred = np.load(base / "validation_predictions.npy")

assert X.shape == (77468, 6652241)
assert y.shape == pred.shape == (77468,)

fn = (y == 1) & (pred == 0)
fp = (y == 0) & (pred == 1)

print("False Negatives:", fn.sum())
print("False Positives:", fp.sum())

features = {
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

results = {}

for name, col in features.items():
    mask = X[:, col].toarray().ravel() != 0

    total = int(mask.sum())
    phishing = int((mask & (y == 1)).sum())
    benign = int((mask & (y == 0)).sum())

    missed = int((mask & fn).sum())
    false_alarm = int((mask & fp).sum())

    results[name] = {
        "total": total,
        "phishing": phishing,
        "benign": benign,
        "FN": missed,
        "FP": false_alarm,
        "FNR_percent": round(
            100 * missed / phishing, 4
        ) if phishing else None,
        "FPR_percent": round(
            100 * false_alarm / benign, 4
        ) if benign else None
    }

    print(name, results[name])

report = {
    "status": "STRUCTURAL_ERROR_ANALYSIS_COMPLETED",
    "validation_samples": len(y),
    "total_FN": int(fn.sum()),
    "total_FP": int(fp.sum()),
    "testing_used": False,
    "calibration_used": False,
    "features": results
}

with open(out / "error_analysis_v3.json", "w") as f:
    json.dump(report, f, indent=4)

print("ERROR_ANALYSIS_COMPLETED")