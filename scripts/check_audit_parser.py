"""Local regression checks only; these strings never enter any dataset."""
from audit_stage1 import inspect_url

cases = [
    ('https://example.com', 'syntax_screen_pass', 1),
    ('http://192.0.2.1:8080/?a=1#x', 'ipv4', 1),
    ('https://[2001:db8::1]/', 'ipv6', 1),
    ('https://u:p@example.com/', 'userinfo', 1),
    ('https://xn--bcher-kva.example/', 'punycode_hostname', 1),
    ('https://bücher.example/', 'unicode_hostname', 1),
    ('https://example.com:99999', 'syntax_screen_pass', 0),
    ('https://example.com/%ZZ', 'syntax_screen_pass', 0),
    (' https://example.com', 'syntax_screen_pass', 0),
    ('example.com', 'syntax_screen_pass', 0),
    ('https://[broken/', 'syntax_screen_pass', 0),
]
for raw, key, expected in cases:
    flags, *_ = inspect_url(raw)
    assert flags[key] == expected, (key, raw)
print('11 local parser checks passed; no network calls.')
