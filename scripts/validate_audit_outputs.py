"""Verify final evidence consistency without changing source data."""
import csv
import json
import sqlite3
from datetime import datetime, timezone
from audit_stage1 import ROOT, OUT, digest

r = json.loads((OUT / 'audit_results.json').read_text(encoding='utf-8'))
c = sqlite3.connect(f'file:{(OUT / "audit.sqlite3").as_posix()}?mode=ro', uri=True)
check = c.execute('PRAGMA integrity_check').fetchall()
assert check == [('ok',)], check
assert c.execute('SELECT COUNT(*) FROM records').fetchone()[0] == r['global']['rows']
for item in r['files']:
    assert digest(ROOT / item['name']) == item['sha256_before'] == item['sha256_after']
    assert sum(item['labels'].values()) == item['rows']
    assert all(p['empty'] + p['nonempty'] == item['rows'] for p in item['column_profiles'].values())
    assert c.execute('SELECT COUNT(*) FROM records WHERE file_id=?', (item['file_id'],)).fetchone()[0] == item['rows']

expected = {
    'quarantine_manifest.csv': r['global']['rows'],
    'syntax_review.csv': sum(x['rows'] - x['url_flags']['syntax_screen_pass'] for x in r['files']),
    'label_conflicts.csv': r['global']['conflict_affected_rows'],
    'duplicate_urls.csv': r['global']['duplicate_url_groups'],
}
actual = {}
for name, n in expected.items():
    with (OUT / name).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        next(reader)
        actual[name] = sum(1 for _ in reader)
    assert actual[name] == n, (name, actual[name], n)
assert (OUT / 'DATA_AUDIT_REPORT_AR.md').stat().st_size > 1000
result = {'validated_utc': datetime.now(timezone.utc).isoformat(),
          'sqlite_integrity_check': 'ok', 'original_sha256_all_unchanged': True,
          'column_and_label_totals_consistent': True, 'export_row_counts': actual,
          'stage2_started': False}
(OUT / 'validation_results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
c.close()
print(json.dumps(result, indent=2))
