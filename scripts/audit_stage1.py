"""Read-only, offline, streaming Stage 1 audit. Standard library only.

Outputs are evidence, never a training dataset. No URL is requested/resolved.
"""
import csv
import hashlib
import ipaddress
import json
import re
import sqlite3
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
FILES = ['PhishGuard_Phishing_enriched_468253.csv',
         'combined_candidate_inventory_1004229.csv', 'original_extracted_candidates.csv']
OUT = ROOT / 'artifacts' / 'audit_stage1'
LONG = 2048


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect_url(raw):
    """Conservative HTTP(S) lexical screen, not proof of safety/reachability.
    Parse raw strings without rewriting; detect parser-stripped characters first.
    """
    flags, issues = Counter(), set()
    flags['long_gt_2048'] = int(len(raw) > LONG)
    flags['unicode_anywhere'] = int(any(ord(c) > 127 for c in raw))
    flags['fragment_delimiter'] = int('#' in raw)
    flags['query_delimiter'] = int('?' in raw.split('#', 1)[0])
    if not raw:
        issues.add('empty_url')
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in raw):
        issues.add('whitespace_or_control')
    if '\\' in raw:
        issues.add('backslash')
    if re.search(r'%(?![0-9a-fA-F]{2})', raw):
        issues.add('malformed_percent_escape')
    scheme = re.match(r'^([A-Za-z][A-Za-z0-9+.-]*):', raw)
    scheme = scheme.group(1).lower() if scheme else '(missing)'
    flags['http'] = int(scheme == 'http')
    flags['https'] = int(scheme == 'https')
    if scheme not in ('http', 'https'):
        issues.add('non_http_s_or_missing_scheme')
    host, param_count = '', 0
    try:
        p = urlsplit(raw)
        host = p.hostname or ''
        if not p.netloc or not host:
            issues.add('missing_authority_or_host')
        flags['userinfo'] = int('@' in p.netloc)
        authority = p.netloc.rsplit('@', 1)[-1]
        flags['explicit_port'] = int((']:' in authority) if authority.startswith('[') else (':' in authority))
        try:
            port = p.port
            if flags['explicit_port'] and port is None:
                issues.add('empty_port')
        except ValueError:
            issues.add('invalid_port')
        flags['fragment_nonempty'] = int(bool(p.fragment))
        parts = [x for x in p.query.split('&') if x]
        param_count = len(parts)
        flags['query_parameters'] = int(bool(parts))
        flags['unicode_hostname'] = int(any(ord(c) > 127 for c in host))
        flags['punycode_hostname'] = int(any(x.lower().startswith('xn--') for x in host.split('.')))
        try:
            ip = ipaddress.ip_address(host)
            flags['ipv4'] = int(ip.version == 4)
            flags['ipv6'] = int(ip.version == 6)
        except ValueError:
            if host:
                try:
                    ascii_host = host.encode('idna').decode('ascii').rstrip('.')
                    if len(ascii_host) > 253:
                        issues.add('hostname_too_long')
                    for label in ascii_host.split('.'):
                        if not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label):
                            issues.add('non_dns_hostname_syntax')
                        if label.lower().startswith('xn--'):
                            label.encode('ascii').decode('idna')
                    if re.fullmatch(r'[0-9.]+', host):
                        issues.add('ambiguous_or_invalid_numeric_host')
                except UnicodeError:
                    issues.add('invalid_idna_hostname')
    except ValueError:
        issues.add('url_parse_error')
    flags['syntax_screen_pass'] = int(not issues)
    return flags, issues, scheme, host, param_count


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    dbpath = OUT / 'audit.sqlite3'
    if dbpath.exists():
        raise SystemExit('Audit database already exists: preserve this run; choose a new output folder.')
    db = sqlite3.connect(dbpath)
    db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
        PRAGMA temp_store=FILE; PRAGMA cache_size=-32768;
        CREATE TABLE records(file_id INTEGER,row_number INTEGER,raw_url TEXT,label TEXT,
        row_hash TEXT,host TEXT,quarantine_reason TEXT,syntax_issues TEXT);
        CREATE TABLE files(file_id INTEGER PRIMARY KEY,name TEXT);''')
    report = {'created_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'STAGE_1_ONLY_OFFLINE_NO_TRAINING', 'files': [],
              'long_url_threshold_exclusive': LONG}
    for fid, name in enumerate(FILES):
        path = ROOT / name
        print('Auditing ' + name, flush=True)
        before = digest(path)
        stat = path.stat()
        info = {'file_id': fid, 'name': name, 'bytes': stat.st_size,
                'sha256_before': before, 'rows': 0, 'labels': Counter(),
                'url_flags': Counter(), 'syntax_issues': Counter(), 'schemes': Counter(),
                'quarantine_reasons': Counter(), 'url_length_histogram': Counter(),
                'query_parameter_count_histogram': Counter(), 'max_url_length': 0,
                'total_url_length': 0, 'date_fields': {}, 'malformed_rows': 0}
        db.execute('INSERT INTO files VALUES (?,?)', (fid, name))
        batch = []
        with path.open('r', encoding='utf-8-sig', errors='strict', newline='') as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames
            if not cols or len(set(cols)) != len(cols):
                raise ValueError('Missing or duplicate column names')
            info['columns'] = cols
            profiles = {c: {'empty': 0, 'nonempty': 0, 'max_length': 0} for c in cols}
            # Exact categorical counts only for metadata, not large identifiers/URLs.
            cats = {c: Counter() for c in cols if c not in {
                'url', 'raw_url', 'source_record_id', 'audit_stage1_source_csv_row',
                'audit_stage1_matches_json', 'audit_stage1_observed_at_utc', 'date', 'source_date'}}
            dates = {c: {'empty': 0, 'parsed': 0, 'unparsed': 0, 'min': None, 'max': None}
                     for c in cols if c in ('date', 'source_date', 'audit_stage1_observed_at_utc')}
            for rownum, row in enumerate(reader, 2):
                info['rows'] += 1
                malformed = None in row or any(row.get(c) is None for c in cols)
                info['malformed_rows'] += int(malformed)
                for c in cols:
                    v = row.get(c) or ''
                    profiles[c]['empty' if v == '' else 'nonempty'] += 1
                    profiles[c]['max_length'] = max(profiles[c]['max_length'], len(v))
                    if c in cats:
                        cats[c][v] += 1
                    if c in dates:
                        d = dates[c]
                        if not v:
                            d['empty'] += 1
                        else:
                            try:
                                parsed = datetime.fromisoformat(v.replace('Z', '+00:00'))
                                normalized = parsed.isoformat()
                                d['parsed'] += 1
                                d['min'] = min(d['min'], normalized) if d['min'] else normalized
                                d['max'] = max(d['max'], normalized) if d['max'] else normalized
                            except ValueError:
                                d['unparsed'] += 1
                raw = row.get('raw_url', row.get('url', '')) or ''
                label = row.get('label', '') or ''
                info['labels'][label or '(missing)'] += 1
                flags, issues, scheme, host, params = inspect_url(raw)
                info['url_flags'].update(flags)
                info['syntax_issues'].update(issues)
                info['schemes'][scheme] += 1
                n = len(raw)
                info['max_url_length'] = max(info['max_url_length'], n)
                info['total_url_length'] += n
                bucket = next((f'<= {b}' for b in (100, 200, 500, 1000, 2048, 4096, 8192) if n <= b), '> 8192')
                info['url_length_histogram'][bucket] += 1
                info['query_parameter_count_histogram'][str(params) if params < 10 else '10+'] += 1
                reasons = []
                if fid == 2:
                    reasons.append('UNVERIFIED_EXTRACTED_CANDIDATE')
                elif fid == 1:
                    reasons.append('CANDIDATE_INVENTORY_REQUIRES_INDEPENDENT_VERIFICATION')
                else:
                    reasons.append('SOURCE_LABEL_ONLY_INDEPENDENT_EVIDENCE_NOT_PROVIDED')
                if label not in ('0', '1'):
                    reasons.append('MISSING_OR_NON_BINARY_LABEL')
                if issues:
                    reasons.append('SYNTAX_REVIEW_REQUIRED')
                if malformed:
                    reasons.append('MALFORMED_CSV_ROW')
                info['quarantine_reasons'].update(reasons)
                rh = hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
                batch.append((fid, rownum, raw, label, rh, host, '|'.join(reasons), '|'.join(sorted(issues))))
                if len(batch) >= 10000:
                    db.executemany('INSERT INTO records VALUES (?,?,?,?,?,?,?,?)', batch)
                    db.commit()
                    batch.clear()
                if info['rows'] % 200000 == 0:
                    print(f'  {info["rows"]:,} rows', flush=True)
        db.executemany('INSERT INTO records VALUES (?,?,?,?,?,?,?,?)', batch)
        db.commit()
        info['column_profiles'] = profiles
        info['categorical_values'] = cats
        info['date_fields'] = dates
        info['sha256_after'] = digest(path)
        info['original_unchanged'] = info['sha256_after'] == before
        report['files'].append(info)
        (OUT / f'file_{fid}_checkpoint.json').write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Building disk indexes and comparing raw URLs', flush=True)
    db.executescript('''CREATE INDEX ix_raw ON records(raw_url, file_id, label);
      CREATE INDEX IF NOT EXISTS ix_file_audit_cover ON records(file_id,raw_url,label,host);
      CREATE INDEX ix_row ON records(file_id,row_hash);
      CREATE TABLE url_groups AS SELECT raw_url,COUNT(*) AS n,COUNT(DISTINCT file_id) AS files,
      MAX(label='0') AS has0, MAX(label='1') AS has1 FROM records GROUP BY raw_url;
      CREATE INDEX ix_groups ON url_groups(raw_url);''')
    def scalar(sql, args=()):
        return db.execute(sql, args).fetchone()[0]
    for f in report['files']:
        fid = f['file_id']
        f['unique_raw_urls'] = scalar('SELECT COUNT(DISTINCT raw_url) FROM records WHERE file_id=?', (fid,))
        f['duplicate_url_excess_rows'] = f['rows'] - f['unique_raw_urls']
        f['duplicate_url_groups'] = scalar('SELECT COUNT(*) FROM (SELECT raw_url FROM records WHERE file_id=? GROUP BY raw_url HAVING COUNT(*)>1)', (fid,))
        f['duplicate_full_row_excess'] = f['rows'] - scalar('SELECT COUNT(DISTINCT row_hash) FROM records WHERE file_id=?', (fid,))
        f['conflicting_raw_urls'] = scalar("SELECT COUNT(*) FROM (SELECT raw_url FROM records WHERE file_id=? AND label IN ('0','1') GROUP BY raw_url HAVING COUNT(DISTINCT label)=2)", (fid,))
        f['unique_hosts'] = scalar("SELECT COUNT(DISTINCT host) FROM records WHERE file_id=? AND host<>''", (fid,))
        print(f'  Comparison complete: {f["name"]}', flush=True)
    report['global'] = dict(zip(['rows', 'unique_raw_urls', 'duplicate_url_groups', 'duplicate_url_excess_rows', 'cross_file_url_groups', 'conflicting_raw_urls'], db.execute('SELECT SUM(n),COUNT(*),SUM(n>1),SUM(n-1),SUM(files>1),SUM(has0 AND has1) FROM url_groups').fetchone()))
    report['global']['conflict_affected_rows'] = scalar('SELECT SUM(n) FROM url_groups WHERE has0 AND has1') or 0
    report['pairwise_overlap'] = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        overlap = scalar('SELECT COUNT(*) FROM (SELECT raw_url FROM records WHERE file_id=? INTERSECT SELECT raw_url FROM records WHERE file_id=?)', (a, b))
        conflict = scalar("SELECT COUNT(DISTINCT a.raw_url) FROM records a JOIN records b ON a.raw_url=b.raw_url WHERE a.file_id=? AND b.file_id=? AND a.label IN ('0','1') AND b.label IN ('0','1') AND a.label<>b.label", (a,b))
        report['pairwise_overlap'].append({'files': [FILES[a], FILES[b]], 'shared_unique_raw_urls': overlap, 'opposite_label_urls': conflict})
    exports = {
        'label_conflicts.csv': "SELECT r.* FROM records r JOIN url_groups g ON r.raw_url=g.raw_url WHERE g.has0 AND g.has1",
        'duplicate_urls.csv': 'SELECT * FROM url_groups WHERE n>1',
        'syntax_review.csv': "SELECT file_id,row_number,raw_url,syntax_issues FROM records WHERE syntax_issues<>''",
        'quarantine_manifest.csv': 'SELECT file_id,row_number,quarantine_reason FROM records',
    }
    for name, query in exports.items():
        cur = db.execute(query)
        with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow([x[0] for x in cur.description])
            w.writerows(cur)
    db.commit()
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    db.close()
    report['elapsed_seconds'] = round(time.perf_counter() - started, 2)
    (OUT / 'audit_results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'global': report['global'], 'elapsed_seconds': report['elapsed_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
