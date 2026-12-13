"""Raw-only URL features. Pure lexical code: never resolves or requests a URL."""
import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit
from preparation_rules import PublicSuffixList

BRANDS=['adobe','amazon','apple','bankofamerica','binance','chase','coinbase','discord',
        'docusign','dropbox','facebook','github','google','instagram','linkedin','microsoft',
        'netflix','office365','outlook','paypal','steam','telegram','wellsfargo','whatsapp','yahoo']
WORD_PATTERN=re.compile(r'%[0-9A-Fa-f]{2}|[^\W_]+',re.UNICODE)
ASCII_LOWER=str.maketrans('ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz')


def safe_normalize(raw):
    """Only ASCII scheme/hostname case. All other characters stay verbatim."""
    match=re.match(r'(?i)^(https?://)',raw)
    prefix=match.group(0) if match else '//' if raw.startswith('//') else ''
    start=len(prefix)
    end=min((raw.find(c,start) for c in '/?#' if raw.find(c,start)>=0),default=len(raw))
    authority=raw[start:end]
    at=authority.rfind('@');userinfo=authority[:at+1] if at>=0 else ''
    hostport=authority[at+1:]
    if hostport.startswith('['):
        closing=hostport.find(']')
        host=hostport[:closing+1] if closing>=0 else hostport
        port=hostport[closing+1:] if closing>=0 else ''
        # Scoped IPv6 zone identifiers can be case-sensitive; leave them intact.
        if '%' in host: normalized=host
        else:normalized=host.translate(ASCII_LOWER)
    else:
        host,sep,port=hostport.partition(':')
        port=sep+port
        normalized=re.sub(r'%[0-9A-Fa-f]{2}|[^%]+',
            lambda m:m.group(0) if m.group(0).startswith('%') else m.group(0).translate(ASCII_LOWER),host)
    return prefix.lower()+userinfo+normalized+port+raw[end:]


def word_counts(text):return Counter(WORD_PATTERN.findall(text))


def char_counts(text):
    return Counter(text[i:i+n] for n in (3,4,5) for i in range(max(0,len(text)-n+1)))


def entropy(text):
    n=len(text)
    return -sum((v/n)*math.log2(v/n) for v in Counter(text).values()) if n else 0.0


def edit_one(a,b):
    """Exactly one insertion, deletion or substitution; not an ownership test."""
    if a==b or abs(len(a)-len(b))>1:return False
    if len(a)==len(b):return sum(x!=y for x,y in zip(a,b))==1
    if len(a)>len(b):a,b=b,a
    i=j=errors=0
    while i<len(a) and j<len(b):
        if a[i]==b[j]:i+=1;j+=1
        else:errors+=1;j+=1
        if errors>1:return False
    return True


STRUCTURAL_DEFINITIONS={
 'url_length_chars':'Number of Unicode code points in original Raw URL.',
 'url_length_utf8_bytes':'Length of original Raw URL encoded as UTF-8.',
 'scheme_http':'Raw URL begins with http://, ASCII case-insensitive.',
 'scheme_https':'Raw URL begins with https://, ASCII case-insensitive.',
 'missing_explicit_scheme':'Neither explicit HTTP nor HTTPS prefix; no scheme is invented.',
 'ipv4_host':'Parsed hostname is an IPv4 address according to ipaddress.',
 'ipv6_host':'Parsed hostname is an IPv6 address according to ipaddress.',
 'explicit_port':'Authority explicitly contains a port delimiter after hostname.',
 'port_value':'Integer explicit port, or zero when absent/invalid.',
 'nondefault_port':'Explicit valid port differs from HTTP 80 / HTTPS 443; always 1 for a schemeless explicit valid port.',
 'userinfo_present':'Authority contains @; text before the last @ is userinfo.',
 'userinfo_length':'Raw userinfo character length, excluding the separating @.',
 'at_symbol_count':'Count of @ anywhere in original URL.',
 'fragment_present':'Presence of # delimiter, including empty fragment.',
 'fragment_length':'Parsed fragment length; not removed from text features.',
 'punycode_host':'Any hostname label begins with xn--, case-insensitive.',
 'unicode_any':'Any code point above 127 anywhere in original URL.',
 'unicode_host':'Any code point above 127 in parsed hostname.',
 'unicode_char_count':'Number of code points above 127 in Raw URL.',
 'query_present':'Presence of ? before the first #, including empty query.',
 'query_length':'Character length of raw parsed query.',
 'query_parameter_count':'Number of nonempty &-separated query fields; no decoding.',
 'query_distinct_key_count':'Distinct raw text before first = per nonempty query field.',
 'query_empty_value_count':'Fields with no = or with empty text after first =.',
 'percent_escape_count':'Count of valid %HH triplets anywhere in Raw URL.',
 'percent_escape_ratio':'3 * valid triplet count / raw character length.',
 'invalid_percent_count':'Percent characters not followed by two hex digits.',
 'host_length':'Parsed hostname character length.',
 'registered_domain_length':'Length of eTLD+1 from frozen PSL including PRIVATE, or zero for IP/unknown.',
 'public_suffix_length':'Character length of suffix within the PSL registered domain.',
 'hostname_label_count':'Nonempty dot-separated DNS hostname labels; zero for IP.',
 'subdomain_count':'Labels left of the PSL registered domain, including www; zero for IP/unresolved.',
 'host_max_label_length':'Maximum raw DNS label length; zero for IP.',
 'host_trailing_dot':'Hostname ends with a dot.',
 'has_www_prefix':'Hostname begins with www., case-insensitive.',
 'path_length':'Raw parsed path character length.',
 'path_depth':'Number of nonempty slash-separated path segments.',
 'path_longest_segment':'Maximum raw path segment length.',
 'path_extension_length':'Characters after last dot in final path segment, or zero.',
 'digit_count':'Count of ASCII 0–9 characters in Raw URL.',
 'digit_ratio':'ASCII digit count / raw character length.',
 'host_digit_ratio':'ASCII hostname digits / hostname length.',
 'path_digit_ratio':'ASCII path digits / path length.',
 'special_char_count':'Characters that are not Unicode alphanumeric and not . _ ~ -; includes URL delimiters.',
 'special_char_ratio':'Special-character count / Raw URL length.',
 'dot_count':'Raw count of .', 'hyphen_count':'Raw count of -',
 'underscore_count':'Raw count of _','slash_count':'Raw count of /',
 'question_count':'Raw count of ?','ampersand_count':'Raw count of &',
 'equals_count':'Raw count of =','colon_count':'Raw count of :',
 'uppercase_count':'Count of ASCII A–Z in original URL; path case preserved.',
 'uppercase_ratio':'ASCII uppercase count / raw character length.',
 'max_identical_character_run':'Longest consecutive run of the same raw character.',
 'raw_parser_error':'Failure of local urlsplit or port parsing on Raw URL; not inherited audit metadata.'}
ENTROPY_DEFINITIONS={
 'url_shannon':'Shannon entropy of Raw URL code points in bits/character.',
 'host_shannon':'Shannon entropy of raw parsed hostname.',
 'path_shannon':'Shannon entropy of raw parsed path.',
 'query_shannon':'Shannon entropy of raw parsed query.',
 'fragment_shannon':'Shannon entropy of raw parsed fragment.',
 'url_normalized_shannon':'URL entropy / log2(number of distinct characters), or zero for <=1 distinct.',
 'max_host_label_shannon':'Maximum Shannon entropy among DNS hostname labels.',
 'max_path_segment_shannon':'Maximum Shannon entropy among nonempty path segments.'}
BRAND_KINDS={
 'host_contains':'ASCII-insensitive substring in hostname; lexical occurrence only.',
 'registered_label_exact':'ASCII-insensitive equality with the eTLD+1 registrant label; not ownership verification.',
 'host_outside_registered_label':'Term in hostname but not in registered label; possible subdomain impersonation indicator.',
 'path_query_contains':'ASCII-insensitive substring in raw path or query, with no percent decoding.',
 'registered_label_edit_one':'Registrable label has exactly one edit from the brand term, excluding exact match.'}


class URLFeatures:
    def __init__(self,psl_path):self.psl=PublicSuffixList(psl_path)

    def numeric(self,raw):
        n=len(raw);ratio=lambda a,b:a/b if b else 0.0
        http=bool(re.match(r'^http://',raw,re.I));https=bool(re.match(r'^https://',raw,re.I))
        missing=not(http or https);error=0
        try:p=urlsplit(raw if not missing or raw.startswith('//') else '//'+raw)
        except ValueError:p=urlsplit('');error=1
        host=p.hostname or '';authority=p.netloc.rsplit('@',1)[-1]
        userinfo=p.netloc.rsplit('@',1)[0] if '@' in p.netloc else ''
        explicit=(']:' in authority) if authority.startswith('[') else ':' in authority
        try:port=p.port or 0
        except ValueError:port=0;error=1
        ip4=ip6=False
        try:
            ip=ipaddress.ip_address(host);ip4=ip.version==4;ip6=ip.version==6
        except ValueError:pass
        labels=host.rstrip('.').split('.') if host and not(ip4 or ip6) else []
        registered=''
        if labels:
            try:
                ascii_host=host.encode('idna').decode('ascii')
                registered,known=self.psl.registered(ascii_host,True)
                if not known:registered=''
            except UnicodeError:pass
        reglabel=registered.split('.')[0] if registered else ''
        suffix='.'.join(registered.split('.')[1:])
        sub=max(0,len(labels)-len(registered.split('.'))) if registered else 0
        segments=[x for x in p.path.split('/') if x]
        params=[x for x in p.query.split('&') if x]
        escapes=len(re.findall(r'%[0-9A-Fa-f]{2}',raw))
        digits=sum('0'<=c<='9' for c in raw);upper=sum('A'<=c<='Z' for c in raw)
        special=sum(not c.isalnum() and c not in '._~-' for c in raw)
        maxrun=run=0;previous=None
        for ch in raw:
            run=run+1 if ch==previous else 1;maxrun=max(maxrun,run);previous=ch
        structural=[n,len(raw.encode('utf-8')),http,https,missing,ip4,ip6,explicit,port,
           bool(explicit and port and ((http and port!=80) or (https and port!=443) or missing)),
           '@' in p.netloc,len(userinfo),raw.count('@'),'#' in raw,len(p.fragment),
           any(x.lower().startswith('xn--') for x in labels),any(ord(c)>127 for c in raw),
           any(ord(c)>127 for c in host),sum(ord(c)>127 for c in raw),
           '?' in raw.split('#',1)[0],len(p.query),len(params),len({x.split('=',1)[0] for x in params}),
           sum('=' not in x or x.split('=',1)[1]=='' for x in params),escapes,ratio(3*escapes,n),
           len(re.findall(r'%(?![0-9A-Fa-f]{2})',raw)),len(host),len(registered),len(suffix),len(labels),sub,
           max(map(len,labels),default=0),host.endswith('.'),host.lower().startswith('www.'),len(p.path),len(segments),
           max(map(len,segments),default=0),len(segments[-1].rsplit('.',1)[1]) if segments and '.' in segments[-1] else 0,
           digits,ratio(digits,n),ratio(sum('0'<=c<='9' for c in host),len(host)),
           ratio(sum('0'<=c<='9' for c in p.path),len(p.path)),special,ratio(special,n),
           *[raw.count(x) for x in '.-_/ ?&=:'.replace(' ','')],upper,ratio(upper,n),maxrun,error]
        h=entropy(raw);distinct=len(set(raw))
        entropies=[h,entropy(host),entropy(p.path),entropy(p.query),entropy(p.fragment),
           h/math.log2(distinct) if distinct>1 else 0,max((entropy(x) for x in labels),default=0),
           max((entropy(x) for x in segments),default=0)]
        brand=[];lh=host.translate(ASCII_LOWER);lr=reglabel.translate(ASCII_LOWER)
        pq=(p.path+'?'+p.query).translate(ASCII_LOWER)
        for term in BRANDS:
            brand.extend([term in lh,term==lr,term in lh and term not in lr,term in pq,edit_one(lr,term)])
        assert len(structural)==len(STRUCTURAL_DEFINITIONS),(len(structural),len(STRUCTURAL_DEFINITIONS))
        return [float(x) for x in structural],[float(x) for x in entropies],[float(x) for x in brand]


def numeric_schema():
    return {'structural':dict(STRUCTURAL_DEFINITIONS),'entropy':dict(ENTROPY_DEFINITIONS),
      'brand':{f'{term}__{kind}':definition for term in BRANDS for kind,definition in BRAND_KINDS.items()}}
