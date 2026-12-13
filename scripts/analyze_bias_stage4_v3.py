import csv
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

root = Path("artifacts")

features = root / "feature_engineering/model_b_v3"
prep = root / "data_preparation/model_b_v3"
output = root / "model_training/model_b_v3/baseline"

print("Loading validation data...")

y = np.load(features / "validation_labels.npy")
pred = np.load(output / "validation_predictions.npy")

with open(features / "validation_rows.csv",
          encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == len(y) == len(pred) == 77468

ids = [r["sample_id"] for r in rows]
wanted = set(ids)
metadata = {}

with open(prep / "sample_metadata_v3.csv",
          encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        if row["sample_id"] in wanted:
            metadata[row["sample_id"]] = row

assert len(metadata) == len(wanted) == len(ids)
assert all(int(metadata[s]["label"]) == int(y[i])
           for i, s in enumerate(ids))

results = {}

for field in ["source_name", "source_family",
              "confidence_tier"]:

    groups = defaultdict(list)

    for i, sid in enumerate(ids):
        groups[metadata[sid][field]].append(i)

    results[field] = {}

    print("\nANALYSIS:", field)

    for name, indices in sorted(groups.items()):
        a = y[indices]
        b = pred[indices]

        tp = int(np.sum((a == 1) & (b == 1)))
        tn = int(np.sum((a == 0) & (b == 0)))
        fp = int(np.sum((a == 0) & (b == 1)))
        fn = int(np.sum((a == 1) & (b == 0)))

        result = {
            "samples": len(indices),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "accuracy_percent": round(
                100 * (tp + tn) / len(indices), 4),
            "FNR_percent": round(
                100 * fn / (tp + fn), 4)
                if tp + fn else None,
            "FPR_percent": round(
                100 * fp / (tn + fp), 4)
                if tn + fp else None
        }

        results[field][name] = result
        print(name, result)

with open(output / "bias_analysis_v3.json",
          "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2,
              ensure_ascii=False)

print("\nBIAS_ANALYSIS_COMPLETED")