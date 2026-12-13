"""Streaming cross-checks of recorded labels and metadata, without verification claims."""
import csv
import json
from collections import Counter
from audit_stage1 import ROOT, OUT, FILES

out = {}
for name in FILES:
    counts, agreement, schemes = Counter(), Counter(), Counter()
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            label = row.get('label', '(absent)')
            sl = row.get('source_label', '(absent)')
            counts[(label, sl, row.get('dataset_label_status', ''), row.get('security_status', ''))] += 1
            known = {'benign': '0', 'legitimate': '0', 'phishing': '1',
                     '0 (legitimate in source dataset)': '0'}
            if sl.lower() in known:
                agreement['match' if label == known[sl.lower()] else 'mismatch'] += 1
            else:
                agreement['unmapped_or_absent_source_label'] += 1
            if 'scheme' in row:
                raw = row.get('raw_url', row.get('url', ''))
                actual = raw.split(':', 1)[0].upper() if ':' in raw else '(missing)'
                schemes['match' if actual == row['scheme'].upper() else 'mismatch'] += 1
    out[name] = {
        'label_source_status_crosstab': [dict(zip(
            ['label', 'source_label', 'dataset_label_status', 'security_status', 'count'], (*k, v)))
            for k, v in counts.items()],
        'source_label_consistency': dict(agreement),
        'scheme_column_consistency': dict(schemes),
    }
(OUT / 'label_semantics_checks.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(out, indent=2, ensure_ascii=False))
