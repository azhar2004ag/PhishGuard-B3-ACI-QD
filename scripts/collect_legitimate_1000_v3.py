import sys
import csv
import ast
import json
import time
import gzip
import io
import random
import hashlib
import tempfile

from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import (
    Request,
    build_opener,
    HTTPRedirectHandler
)
from urllib.robotparser import RobotFileParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

sys.dont_write_bytecode = True

PROJECT = Path(__file__).resolve().parents[1]

PREP = (
    PROJECT /
    "artifacts/data_preparation/model_b_v3"
)

OUT = (
    PROJECT /
    "artifacts/evaluation/model_b_v3/"
    "benign_1000_collection"
)

PREVIOUS = (
    PROJECT /
    "scripts/legitimate_100_test_v3.py"
)

SEED = 42

PER_CATEGORY = 100
PER_SITE = 20

MAX_REQUESTS_PER_SITE = 8

MAX_DOWNLOAD = 12 * 1024 * 1024

MAX_XML = 24 * 1024 * 1024

USER_AGENT = "PhishGuard-Academic-Research/1.0"

rng = random.Random(SEED)

print("=" * 65)
print("PHISHGUARD B3-ACI-QD V3")
print("1000 BENIGN URL COLLECTION")
print("=" * 65)

# ==========================================
# 1. OFFICIAL WEBSITE SOURCES
# ==========================================

sources = {

    "Technology": [
        "www.ibm.com",
        "www.intel.com",
        "www.nvidia.com",
        "www.oracle.com",
        "www.mozilla.org",
        "www.python.org",
        "www.adobe.com",
        "www.cisco.com",
        "www.microsoft.com"
    ],

    "Internet_and_Cloud": [
        "www.cloudflare.com",
        "aws.amazon.com",
        "www.digitalocean.com",
        "ubuntu.com",
        "www.dropbox.com",
        "www.redhat.com",
        "cloud.google.com",
        "www.akamai.com",
        "www.linode.com"
    ],

    "Social_Media": [
        "blog.youtube",
        "about.fb.com",
        "blog.linkedin.com",
        "newsroom.tiktok.com",
        "blog.twitch.tv",
        "discord.com",
        "newsroom.pinterest.com",
        "redditinc.com",
        "newsroom.snap.com"
    ],

    "E_Commerce": [
        "www.walmart.com",
        "www.target.com",
        "www.ikea.com",
        "www.bestbuy.com",
        "www.costco.com",
        "www.adidas.com",
        "www.nike.com",
        "www.shopify.com",
        "www.etsy.com"
    ],

    "News_and_Media": [
        "www.bbc.com",
        "www.reuters.com",
        "apnews.com",
        "www.cnn.com",
        "www.theguardian.com",
        "www.nytimes.com",
        "www.aljazeera.com",
        "www.npr.org",
        "www.france24.com"
    ],

    "Education": [
        "www.mit.edu",
        "www.stanford.edu",
        "www.harvard.edu",
        "www.ox.ac.uk",
        "www.cam.ac.uk",
        "www.khanacademy.org",
        "www.coursera.org",
        "www.edx.org",
        "www.ucl.ac.uk"
    ],

    "Government_and_Organizations": [
        "www.un.org",
        "www.who.int",
        "www.unesco.org",
        "www.worldbank.org",
        "www.imf.org",
        "www.nasa.gov",
        "www.usa.gov",
        "www.gov.uk",
        "www.unicef.org"
    ],

    "Banking_and_Finance": [
        "www.visa.com",
        "www.mastercard.com",
        "www.paypal.com",
        "stripe.com",
        "wise.com",
        "www.chase.com",
        "www.hsbc.com",
        "www.bankofamerica.com",
        "www.fidelity.com"
    ],

    "Travel_and_Tourism": [
        "www.expedia.com",
        "www.airbnb.com",
        "www.marriott.com",
        "www.hilton.com",
        "www.emirates.com",
        "www.qatarairways.com",
        "www.visitbritain.com",
        "www.australia.com",
        "www.newzealand.com"
    ],

    "Health_and_Science": [
        "www.nih.gov",
        "www.cdc.gov",
        "www.mayoclinic.org",
        "medlineplus.gov",
        "www.nhs.uk",
        "www.nature.com",
        "www.science.org",
        "www.nationalgeographic.com",
        "www.noaa.gov"
    ]
}

assert len(sources) == 10

assert not OUT.exists(), (
    "Collection output already exists. "
    "Review it before running again."
)

# ==========================================
# 2. HASH PROTECTED INPUTS
# ==========================================

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()

split_files = [

    PREP / "training.csv",

    PREP / "validation.csv",

    PREP / "sigmoid_calibration.csv",

    PREP / "mondrian_conformal_calibration.csv",

    PREP / "testing.csv"
]

protected = split_files + [PREVIOUS]

before = {

    str(path.resolve()): sha256(path)

    for path in protected
}

# ==========================================
# 3. URL COMPARISON KEYS
# ==========================================

def url_key(url):

    try:

        p = urlsplit(url)

        scheme = p.scheme.lower()

        host = (p.hostname or "").lower()

        if scheme not in {"http", "https"}:

            return None

        if not host:

            return None

        if p.username or p.password:

            return None

        port = p.port

        if (

            (scheme == "https" and port == 443)

            or

            (scheme == "http" and port == 80)

        ):

            port = None

        return (

            scheme,

            host,

            port,

            p.path or "/",

            p.query
        )

    except ValueError:

        return None

official_hosts = {

    host

    for values in sources.values()

    for host in values
}

# ==========================================
# 4. EXCLUDE PREVIOUS 100 URLS
# ==========================================

tree = ast.parse(

    PREVIOUS.read_text(
        encoding="utf-8-sig"
    )
)

previous_groups = None

for node in tree.body:

    if isinstance(node, ast.Assign):

        if any(

            isinstance(target, ast.Name)

            and target.id == "groups"

            for target in node.targets

        ):

            previous_groups = ast.literal_eval(
                node.value
            )

            break

assert isinstance(
    previous_groups,
    dict
)

previous_urls = {

    url

    for values in previous_groups.values()

    for url in values
}

assert len(previous_urls) == 100

excluded_keys = {

    url_key(url)

    for url in previous_urls
}

excluded_keys.discard(None)

print("Previous test URLs excluded: 100")

# ==========================================
# 5. SCREEN FIVE ORIGINAL SPLITS
# ==========================================

print("\nChecking original data splits...")

known_keys = set()

host_splits = defaultdict(set)

split_counts = {}

for path in split_files:

    count = 0

    with path.open(

        encoding="utf-8-sig",

        newline=""

    ) as f:

        reader = csv.DictReader(f)

        assert "raw_url" in reader.fieldnames

        for row in reader:

            count += 1

            key = url_key(
                row["raw_url"]
            )

            if key is None:

                continue

            if key[1] not in official_hosts:

                continue

            known_keys.add(key)

            host_splits[key[1]].add(
                path.stem
            )

    split_counts[path.stem] = count

    print(

        path.stem,

        "CHECKED",

        count
    )

print(

    "Reference URL keys:",

    len(known_keys)
)

# ==========================================
# 6. RESTRICT NETWORK TO PUBLIC METADATA
# ==========================================

class NoRedirect(HTTPRedirectHandler):

    def redirect_request(
        self,
        req,
        fp,
        code,
        msg,
        headers,
        newurl
    ):

        return None

opener = build_opener(
    NoRedirect()
)

def same_official_host(url, host):

    key = url_key(url)

    return (

        key is not None

        and key[0] == "https"

        and key[1] == host

        and key[2] is None
    )

def sitemap_endpoint(url, host):

    if not same_official_host(url, host):

        return False

    path = urlsplit(url).path.lower()

    return (

        "sitemap" in path

        and not urlsplit(url).query

        and not urlsplit(url).fragment
    )

def fetch_metadata(
    url,
    host,
    robots=False
):

    if not same_official_host(url, host):

        raise ValueError(
            "Outside approved host"
        )

    if robots:

        if urlsplit(url).path != "/robots.txt":

            raise ValueError(
                "Invalid robots endpoint"
            )

    elif not sitemap_endpoint(url, host):

        raise ValueError(
            "Not an approved sitemap endpoint"
        )

    time.sleep(1)

    request = Request(

        url,

        headers={

            "User-Agent": USER_AGENT,

            "Accept-Encoding": "identity",

            "Accept": (
                "application/xml,text/xml,"
                "text/plain,application/gzip"
            )
        }
    )

    with opener.open(

        request,

        timeout=12

    ) as response:

        limit = (

            1024 * 1024

            if robots

            else MAX_DOWNLOAD
        )

        data = response.read(
            limit + 1
        )

        encoding = response.headers.get(
            "Content-Encoding",
            ""
        ).lower()

    if len(data) > limit:

        raise ValueError(
            "Download limit exceeded"
        )

    if (

        data.startswith(b"\x1f\x8b")

        or encoding == "gzip"

    ):

        with gzip.GzipFile(

            fileobj=io.BytesIO(data)

        ) as stream:

            data = stream.read(
                MAX_XML + 1
            )

    if len(data) > MAX_XML:

        raise ValueError(
            "Decoded size limit exceeded"
        )

    return data

# ==========================================
# 7. PARSE SITEMAPS WITHOUT EXECUTION
# ==========================================

def local_name(tag):

    return tag.rsplit("}", 1)[-1]

def parse_sitemap(data):

    text = data.decode(
        "utf-8-sig"
    )

    upper = text.upper()

    if (

        "<!DOCTYPE" in upper

        or "<!ENTITY" in upper

    ):

        raise ValueError(
            "Unsupported XML declarations"
        )

    root = ET.fromstring(text)

    kind = local_name(root.tag)

    if kind not in {

        "urlset",

        "sitemapindex"

    }:

        raise ValueError(
            "Unsupported sitemap document"
        )

    entries = []

    expected = (

        "url"

        if kind == "urlset"

        else "sitemap"
    )

    for child in root:

        if local_name(child.tag) != expected:

            continue

        for item in child:

            if (

                local_name(item.tag) == "loc"

                and item.text

            ):

                entries.append(
                    item.text.strip()
                )

                break

    return kind, entries

# ==========================================
# 8. ACCEPT ONLY PUBLISHED PAGE URLS
# ==========================================

def suitable_candidate(
    url,
    host
):

    if not same_official_host(url, host):

        return False

    if not url or len(url) > 2048:

        return False

    if any(char.isspace() for char in url):

        return False

    p = urlsplit(url)

    if p.path in {"", "/"}:

        return False

    if p.fragment:

        return False

    if p.path.lower().endswith((

        ".xml",

        ".gz",

        ".zip",

        ".exe",

        ".js",

        ".css",

        ".jpg",

        ".png",

        ".svg"

    )):

        return False

    key = url_key(url)

    if key in known_keys:

        return False

    if key in excluded_keys:

        return False

    return True

# ==========================================
# 9. COLLECT BOUNDED SITEMAP SAMPLE
# ==========================================

collection_log = []

metadata_log = []

all_used_keys = set()

def collect_site(
    category,
    host
):

    robots_url = (
        f"https://{host}/robots.txt"
    )

    log = {

        "category": category,

        "host": host,

        "status": "",

        "sitemap_requests": 0,

        "eligible_candidates": 0,

        "selected": 0
    }

    candidates = {}

    try:

        data = fetch_metadata(

            robots_url,

            host,

            robots=True
        )

        text = data.decode(
            "utf-8-sig",
            errors="replace"
        )

        rp = RobotFileParser()

        rp.set_url(robots_url)

        rp.parse(
            text.splitlines()
        )

        queue = [

            url

            for url in (rp.site_maps() or [])

            if sitemap_endpoint(url, host)
        ]

        queue = sorted(set(queue))

        rng.shuffle(queue)

        if not queue:

            log["status"] = "NO_DECLARED_SITEMAP"

            collection_log.append(log)

            return []

    except Exception as exc:

        log["status"] = (

            "ROBOTS_UNAVAILABLE: "

            + type(exc).__name__
        )

        collection_log.append(log)

        return []

    visited = set()

    while (

        queue

        and log["sitemap_requests"]
        < MAX_REQUESTS_PER_SITE

        and len(candidates) < 200

    ):

        sitemap = queue.pop(0)

        if sitemap in visited:

            continue

        visited.add(sitemap)

        if not rp.can_fetch(

            USER_AGENT,

            sitemap

        ):

            continue

        log["sitemap_requests"] += 1

        try:

            data = fetch_metadata(

                sitemap,

                host
            )

            digest = hashlib.sha256(
                data
            ).hexdigest()

            kind, entries = parse_sitemap(
                data
            )

            metadata_log.append({

                "host": host,

                "sitemap": sitemap,

                "sha256": digest,

                "bytes": len(data),

                "document_type": kind,

                "entries": len(entries),

                "collected_utc": datetime.now(
                    timezone.utc
                ).isoformat()
            })

            if kind == "sitemapindex":

                nested = [

                    url for url in entries

                    if sitemap_endpoint(
                        url,
                        host
                    )

                    and url not in visited
                ]

                nested = sorted(set(nested))

                rng.shuffle(nested)

                queue.extend(nested)

                continue

            rng.shuffle(entries)

            for url in entries:

                if not suitable_candidate(

                    url,

                    host

                ):

                    continue

                key = url_key(url)

                if key in all_used_keys:

                    continue

                if key in candidates:

                    continue

                candidates[key] = {

                    "raw_url": url,

                    "expected_label": 0,

                    "label_status":
                        "OFFICIAL_SITEMAP_CANDIDATE",

                    "category": category,

                    "source_host": host,

                    "source_sitemap": sitemap,

                    "source_sitemap_sha256":
                        digest,

                    "hostname_seen_in_splits":

                        ";".join(sorted(
                            host_splits[host]
                        ))
                }

                if len(candidates) >= 200:

                    break

        except Exception as exc:

            print(

                "Metadata skipped:",

                type(exc).__name__,

                flush=True
            )

    log["eligible_candidates"] = len(
        candidates
    )

    if len(candidates) < PER_SITE:

        log["status"] = "INSUFFICIENT_CANDIDATES"

        collection_log.append(log)

        return []

    selected_keys = rng.sample(

        sorted(
            candidates,
            key=str
        ),

        PER_SITE
    )

    selected = [

        candidates[key]

        for key in selected_keys
    ]

    all_used_keys.update(
        selected_keys
    )

    log["selected"] = len(selected)

    log["status"] = "COLLECTED"

    collection_log.append(log)

    return selected

# ==========================================
# 10. BALANCED COLLECTION
# ==========================================

records = []

category_counts = Counter()

for category, hosts in sources.items():

    print("\nCategory:", category)

    for host in hosts:

        if category_counts[category] >= PER_CATEGORY:

            break

        print(

            "Checking official source:",

            host,

            flush=True
        )

        result = collect_site(

            category,

            host
        )

        records.extend(result)

        category_counts[category] += len(
            result
        )

        print(

            "Collected from source:",

            len(result),

            "| Category total:",

            category_counts[category],

            "/ 100",

            flush=True
        )

# ==========================================
# 11. FINAL INTEGRITY CHECKS
# ==========================================

assert len(records) <= 1000

keys = [

    url_key(row["raw_url"])

    for row in records
]

assert len(keys) == len(set(keys))

assert not set(keys).intersection(
    known_keys
)

assert not set(keys).intersection(
    excluded_keys
)

assert all(

    count <= PER_CATEGORY

    for count in category_counts.values()
)

after = {

    str(path.resolve()): sha256(path)

    for path in protected
}

assert before == after

for number, row in enumerate(

    records,

    start=1

):

    row["candidate_id"] = (

        f"BENIGN1000_{number:04d}"
    )

    row["raw_sha256"] = hashlib.sha256(

        row["raw_url"].encode("utf-8")

    ).hexdigest()

complete = (

    len(records) == 1000

    and all(

        category_counts[name] == PER_CATEGORY

        for name in sources
    )
)

# ==========================================
# 12. SAVE NEW COLLECTION
# ==========================================

def save_json(path, value):

    path.write_text(

        json.dumps(

            value,

            indent=2,

            ensure_ascii=False

        ),

        encoding="utf-8"
    )

OUT.parent.mkdir(

    parents=True,

    exist_ok=True
)

with tempfile.TemporaryDirectory(

    dir=OUT.parent

) as temporary:

    result = Path(temporary) / "result"

    result.mkdir()

    columns = [

        "candidate_id",

        "raw_url",

        "expected_label",

        "label_status",

        "category",

        "source_host",

        "source_sitemap",

        "source_sitemap_sha256",

        "hostname_seen_in_splits",

        "raw_sha256"
    ]

    csv_path = result / "benign_candidates.csv"

    with csv_path.open(

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=columns
        )

        writer.writeheader()

        writer.writerows(records)

    save_json(

        result / "collection_log.json",

        collection_log
    )

    save_json(

        result / "sitemap_metadata.json",

        metadata_log
    )

    save_json(

        result / "protected_hashes_before.json",

        before
    )

    save_json(

        result / "protected_hashes_after.json",

        after
    )

    report = {

        "project": "PhishGuard B3-ACI-QD",

        "model": "Model B V3",

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": (

            "COLLECTION_COMPLETED"

            if complete

            else "COLLECTION_PARTIAL"
        ),

        "target": 1000,

        "collected": len(records),

        "remaining": 1000 - len(records),

        "category_counts": {

            name: category_counts[name]

            for name in sources
        },

        "unique_source_hosts": len({

            row["source_host"]

            for row in records
        }),

        "previous_100_excluded": True,

        "five_splits_screened": True,

        "split_rows_checked": split_counts,

        "comparison_key_overlap": 0,

        "synthetic_urls": 0,

        "independently_verified_labels": False,

        "domain_independence_established": False,

        "candidate_pages_visited": False,

        "model_inference_performed": False,

        "training_performed": False,

        "gsb_used": False,

        "protected_inputs_unchanged": True,

        "candidate_csv_sha256": sha256(csv_path),

        "limitations": [

            "Official sitemap inclusion does not "
            "guarantee URL safety.",

            "Collection is restricted to accessible "
            "declared same-host HTTPS sitemaps.",

            "Sampling is not representative "
            "of the entire web.",

            "Hostname overlap may remain.",

            "The URL comparison key is not a "
            "complete semantic equivalence test."
        ]
    }

    save_json(

        result / "collection_report.json",

        report
    )

    manifest = {}

    for path in sorted(result.iterdir()):

        manifest[path.name] = {

            "sha256": sha256(path),

            "bytes": path.stat().st_size
        }

    save_json(

        result / "manifest.json",

        manifest
    )

    result.rename(OUT)

# ==========================================
# 13. SUMMARY
# ==========================================

print("\n" + "=" * 65)

print("BENIGN COLLECTION SUMMARY")

print("=" * 65)

for category in sources:

    print(

        category,

        ":",

        category_counts[category],

        "/ 100"
    )

print("\nTarget: 1000")

print("Collected:", len(records))

print("Remaining:", 1000 - len(records))

print("Duplicates: 0")

print("Reference comparison-key overlap: 0")

print("Synthetic URLs: 0")

print("Previous 100 URLs excluded: YES")

print("Candidate pages visited: NO")

print("Model inference: NOT PERFORMED")

print("Training: NOT PERFORMED")

print("GSB: NOT USED")

print("Protected inputs: UNCHANGED")

print("\nOutput directory:")

print(OUT)

if complete:

    print("\nBENIGN_1000_COLLECTION_COMPLETED")

    print("READY_FOR_EVALUATION")

else:

    print("\nBENIGN_1000_COLLECTION_PARTIAL")

    print("REVIEW_SHORTFALL_BEFORE_EVALUATION")