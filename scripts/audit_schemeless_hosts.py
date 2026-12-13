"""Supplementary, explicitly hypothetical authority parsing; never rewrite Raw URLs."""
import ipaddress
import json
import re
import sqlite3
from collections import Counter
from urllib.parse import urlsplit
from audit_stage1 import OUT, FILES

conn = sqlite3.connect(f'file:{(OUT / "audit.sqlite3").as_posix()}?mode=ro', uri=True)
result = {}
for fid, name in enumerate(FILES):
    counts = Counter()
    for (raw,) in conn.execute('SELECT raw_url FROM records WHERE file_id=?', (fid,)):
        if re.match(r'^[A-Za-z][A-Za-z0-9+.-]*://', raw):
            continue
        counts['no_explicit_scheme_separator_rows'] += 1
        # This is only a diagnostic interpretation of a schemeless candidate.
        # It does not invent HTTP or HTTPS, or replace the raw stored value.
        try:
            p = urlsplit(raw if raw.startswith('//') else '//' + raw)
            host = p.hostname or ''
            counts['hypothetical_host_present'] += bool(host)
            counts['userinfo'] += '@' in p.netloc
            authority = p.netloc.rsplit('@', 1)[-1]
            counts['explicit_port'] += (']:' in authority) if authority.startswith('[') else (':' in authority)
            counts['punycode_hostname'] += any(x.lower().startswith('xn--') for x in host.split('.'))
            counts['unicode_hostname'] += any(ord(x) > 127 for x in host)
            try:
                addr = ipaddress.ip_address(host)
                counts['ipv4' if addr.version == 4 else 'ipv6'] += 1
            except ValueError:
                pass
        except ValueError:
            counts['hypothetical_parse_error'] += 1
    result[name] = dict(counts)
conn.close()
(OUT / 'schemeless_host_diagnostics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding='utf-8')
print(json.dumps(result, indent=2))
