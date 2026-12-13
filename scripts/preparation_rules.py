"""Model B data preparation keys only; not model features or URL rewriting."""
import hashlib
import ipaddress
import json
import re
from urllib.parse import urlsplit


def sha(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


class PublicSuffixList:
    def __init__(self, path):
        self.rules = {False: (set(), set(), set()), True: (set(), set(), set())}
        private = False
        for line in path.read_text(encoding='utf-8').splitlines():
            if 'BEGIN PRIVATE DOMAINS' in line:
                private = True
            if not line or line.startswith('//'):
                continue
            rule = line.split()[0]
            kind = 2 if rule.startswith('!') else 1 if rule.startswith('*.') else 0
            value = rule[1:] if kind == 2 else rule[2:] if kind == 1 else rule
            value = value.encode('idna').decode('ascii').lower()
            self.rules[True][kind].add(value)
            if not private:
                self.rules[False][kind].add(value)

    def registered(self, host, include_private=True):
        host = host.rstrip('.').lower()
        parts = host.split('.')
        exact, wildcard, exception = self.rules[include_private]
        best, recognized = 1, False
        for i in range(len(parts)):
            suffix = '.'.join(parts[i:])
            if suffix in exception:
                length = len(parts) - i - 1
                return '.'.join(parts[-length-1:]), True
            if suffix in exact:
                best, recognized = max(best, len(parts)-i), True
            if i > 0 and suffix in wildcard:
                best, recognized = max(best, len(parts)-i+1), True
        return ('.'.join(parts[-best-1:]) if len(parts) > best else ''), recognized


def url_keys(raw, psl):
    """Keep raw untouched. Missing scheme remains missing in every stored field."""
    explicit = bool(re.match(r'^https?://', raw, re.I))
    status = 'EXPLICIT_HTTP_S' if explicit else 'MISSING_OR_UNSUPPORTED_SCHEME'
    empty = (status, '', '', '', '', sha('RAW\0'+raw), 'UNRESOLVED')
    try:
        p = urlsplit(raw if explicit or raw.startswith('//') else '//'+raw)
        host = p.hostname or ''
        if not host or any(c.isspace() or ord(c) < 32 for c in raw) or '\\' in raw:
            return empty
        try:
            ip = ipaddress.ip_address(host)
            ascii_host = ip.compressed
            registered = icann = ''
            group = f'ip{ip.version}:'+ascii_host
        except ValueError:
            ascii_host = host.encode('idna').decode('ascii').lower()
            # Reject lossy IDNA2003 mappings, rather than merge distinct hostnames.
            if any(ord(c)>127 for c in host) and ascii_host.encode('ascii').decode('idna').lower() != host.lower():
                return empty[:-1] + ('LOSSY_IDNA_MAPPING',)
            if not all(re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', x) for x in ascii_host.rstrip('.').split('.')):
                return empty
            registered, known = psl.registered(ascii_host, True)
            icann, root_known = psl.registered(ascii_host, False)
            if not registered or not icann or not known or not root_known:
                return (status, ascii_host, registered, icann, '', sha('RAW\0'+raw), 'UNKNOWN_OR_BARE_PUBLIC_SUFFIX')
            # Coarser ICANN grouping also prevents related PRIVATE tenants leaking.
            group = 'dns:'+icann
        port = p.port
        scheme = p.scheme.lower() if explicit else '<missing>'
        if (scheme == 'http' and port == 80) or (scheme == 'https' and port == 443):
            port = None
        userinfo = p.netloc.rsplit('@',1)[0] if '@' in p.netloc else None
        # Query order, percent encoding, path case, fragment and empty delimiters stay.
        payload = [scheme,userinfo,ascii_host,port,p.path or ('/' if explicit else ''),
                   '?' in raw.split('#',1)[0],p.query,'#' in raw,p.fragment]
        key = sha(json.dumps(payload,ensure_ascii=False,separators=(',',':')))
        return status, ascii_host, registered, icann, group, key, 'RESOLVED'
    except (ValueError, UnicodeError):
        return empty


SPLITS = ['Training','Validation','Sigmoid Calibration','Mondrian Conformal Calibration','Testing']
SEED = 'PhishGuard-B3-ACI-QD-ModelB-stage2-v1'


def split_for(group):
    bucket = int(sha(SEED+'\0'+group)[:16],16) % 10000
    return SPLITS[0 if bucket<6000 else 1 if bucket<7000 else 2 if bucket<8000 else 3 if bucket<9000 else 4]
