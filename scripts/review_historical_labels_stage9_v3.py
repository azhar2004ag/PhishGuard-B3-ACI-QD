import sys
import csv
import re
import hashlib
import zipfile
import tempfile
import unicodedata

from pathlib import Path
from html.parser import HTMLParser
from collections import Counter
from urllib.parse import urlsplit
from datetime import datetime, timezone

sys.dont_write_bytecode = True

import evaluate_final_stage9_v3 as ev

PROJECT = Path(__file__).resolve().parents[1]

EVAL = (
    PROJECT /
    "artifacts/evaluation/model_b_v3"
)

EXTERNAL = EVAL / "external_gold"

ADMISSION = EXTERNAL / "admission"

INVESTIGATION = EXTERNAL / "error_investigation"

HISTORICAL = EXTERNAL / "historical_evidence_audit"

OUT = EXTERNAL / "historical_label_review_packets"

ARCHIVE = (
    Path.home()
    / "Desktop"
    / "CompPhish_V4_Evidence"
    / "All_HTML.zip"
)

COHORT = (
    ADMISSION /
    "eligible_strict_domain_independent.csv"
)

PRIVATE_KEY = (
    HISTORICAL /
    "private_review_key.json"
)

TEMPLATE = (
    HISTORICAL /
    "blinded_review_template.csv"
)

EXPECTED_COHORT_HASH = (
    "9962ec464c9ddb5f463e011d7579448ac"
    "2a1c47ecd82c797f16320d54d77965a"
)

MAX_MEMBER_BYTES = 64 * 1024 * 1024

MAX_PARSE_BYTES = 4 * 1024 * 1024

MAX_TEXT_CHARS = 6000

sha256 = ev.sha256
read_json = ev.read_json
save_json = ev.save_json

print("PhishGuard B3-ACI-QD")
print("Stage 9F-E - Blinded Historical Label Review")

# ==================================================
# 1. VERIFY FROZEN PROJECT
# ==================================================

print("\n[1/7] Verifying frozen project...", flush=True)

ev.verify_all()

folders = [
    EVAL / "final_test",
    EVAL / "subgroup_analysis",
    EVAL / "domain_bootstrap",
    EVAL / "shortcut_audit",
    EVAL / "structural_verification",
    EVAL / "aci_shift_simulation",
    EVAL / "final_evaluation_report",
    EXTERNAL / "external_evaluation",
    INVESTIGATION,
    HISTORICAL
]

for folder in folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

assert sha256(COHORT) == EXPECTED_COHORT_HASH

if (OUT / "manifest.json").is_file():

    ev.verify_manifest(
        OUT,
        "manifest.json"
    )

    print("Existing review packets verified.")

    raise SystemExit(0)

assert not OUT.exists()

print("FROZEN_PROJECT_VERIFIED")

# ==================================================
# 2. VERIFY HISTORICAL EVIDENCE
# ==================================================

print("\n[2/7] Verifying historical evidence...")

historical_report = read_json(
    HISTORICAL /
    "stage9fd_historical_audit.json"
)

assert historical_report[
    "mapping_records_matched"
] == 5370

assert historical_report[
    "review_sample_size"
] == 200

assert historical_report[
    "selected_review_members_crc_verified"
] == 200

historical_hashes = read_json(
    HISTORICAL /
    "evidence_hashes_before.json"
)

protected = [
    ARCHIVE,
    COHORT,
    PRIVATE_KEY,
    TEMPLATE,
    HISTORICAL /
    "stage9fd_historical_audit.json"
]

before = {
    str(path.resolve()): sha256(path)
    for path in protected
}

archive_key = str(
    ARCHIVE.resolve()
)

assert archive_key in historical_hashes

assert before[archive_key] == (
    historical_hashes[archive_key]
)

print("HISTORICAL_ARCHIVE_HASH_VERIFIED")

# ==================================================
# 3. LOAD BLINDED REVIEW IDENTITIES
# ==================================================

print("\n[3/7] Loading blinded review identities...")

private_records = read_json(
    PRIVATE_KEY
)

assert len(private_records) == 200

assert len({
    row["review_id"]
    for row in private_records
}) == 200

assert len({
    row["candidate_id"]
    for row in private_records
}) == 200

with COHORT.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    cohort = {
        row["candidate_id"]: row
        for row in csv.DictReader(f)
    }

assert len(cohort) == 5370

with TEMPLATE.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    template_rows = list(
        csv.DictReader(f)
    )

assert len(template_rows) == 200

assert {
    row["review_id"]
    for row in template_rows
} == {
    row["review_id"]
    for row in private_records
}

print("BLINDED_SAMPLE_ALIGNMENT_PASSED")

# ==================================================
# 4. SAFE PLAIN-TEXT PARSER
# ==================================================

print("\n[4/7] Preparing plain-text parser...")

def sanitize(value):

    value = unicodedata.normalize(
        "NFKC",
        str(value)
    )

    value = re.sub(
        r"(?i)(?:https?://|ftp://|www\.)\S+",
        "[URL REDACTED]",
        value
    )

    value = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL REDACTED]",
        value
    )

    value = re.sub(
        r"\b[A-Za-z0-9_+/=-]{40,}\b",
        "[LONG TOKEN REDACTED]",
        value
    )

    value = re.sub(
        r"\b\d{12,}\b",
        "[LONG NUMBER REDACTED]",
        value
    )

    value = "".join(
        char
        for char in value
        if (
            char in "\n\t "
            or not unicodedata.category(
                char
            ).startswith("C")
        )
    )

    value = value.replace("<", "[")
    value = value.replace(">", "]")

    value = re.sub(
        r"(?<=\w)\.(?=\w)",
        "[.]",
        value
    )

    return value.strip()


class HistoricalTextParser(HTMLParser):

    IGNORE = {
        "script",
        "style",
        "template",
        "iframe",
        "object",
        "svg",
        "noscript"
    }

    def __init__(self):

        super().__init__(
            convert_charrefs=True
        )

        self.ignored = []

        self.in_title = False

        self.title = []

        self.text = []

        self.text_chars = 0

        self.forms = 0

        self.password_fields = 0

        self.input_fields = 0

    def handle_starttag(self, tag, attrs):

        tag = tag.lower()

        if tag in self.IGNORE:

            self.ignored.append(tag)

            return

        if self.ignored:

            return

        if tag == "title":

            self.in_title = True

        if tag == "form":

            self.forms += 1

        if tag == "input":

            self.input_fields += 1

            attr = dict(attrs)

            if str(
                attr.get("type", "")
            ).lower() == "password":

                self.password_fields += 1

    def handle_endtag(self, tag):

        tag = tag.lower()

        if self.ignored:

            if tag == self.ignored[-1]:

                self.ignored.pop()

            return

        if tag == "title":

            self.in_title = False

    def handle_data(self, data):

        if self.ignored:

            return

        value = data.strip()

        if not value:

            return

        if self.in_title:

            if len(self.title) < 20:

                self.title.append(
                    value[:500]
                )

            return

        if self.text_chars < 15000:

            remaining = (
                15000 - self.text_chars
            )

            value = value[:remaining]

            self.text.append(value)

            self.text_chars += len(value)


def defanged_hostname(raw_url):

    try:

        parsed = urlsplit(raw_url)

        if not parsed.hostname:

            parsed = urlsplit(
                "//" + raw_url
            )

        host = parsed.hostname or ""

        if not host:

            return "[UNAVAILABLE]"

        return sanitize(
            host[:300]
        )

    except ValueError:

        return "[UNAVAILABLE]"


def analyze_text(raw, raw_url):

    truncated = (
        len(raw) > MAX_PARSE_BYTES
    )

    selected = raw[:MAX_PARSE_BYTES]

    if selected.startswith(
        (b"\xff\xfe", b"\xfe\xff")
    ):

        text = selected.decode(
            "utf-16",
            errors="replace"
        )

    else:

        text = selected.decode(
            "utf-8-sig",
            errors="replace"
        )

    parser = HistoricalTextParser()

    parser.feed(text)

    parser.close()

    title = sanitize(
        " ".join(parser.title)
    )[:500]

    visible = sanitize(
        "\n".join(parser.text)
    )[:MAX_TEXT_CHARS]

    status = "TEXT_PREPARED"

    if not title and not visible:

        status = "LIMITED_VISIBLE_TEXT"

    return {
        "status": status,
        "hostname": defanged_hostname(
            raw_url
        ),
        "title": title,
        "visible_text": visible,
        "form_count": parser.forms,
        "input_field_count":
            parser.input_fields,
        "password_field_count":
            parser.password_fields,
        "parse_prefix_truncated":
            truncated
    }

print("PLAIN_TEXT_PARSER_READY")

# ==================================================
# 5. PREPARE 200 REVIEW PACKETS
# ==================================================

print("\n[5/7] Preparing review packets...", flush=True)

status_counts = Counter()

packet_inventory = []

OUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

with tempfile.TemporaryDirectory(
    dir=OUT.parent
) as temporary:

    result = Path(temporary) / "result"

    result.mkdir()

    with zipfile.ZipFile(
        ARCHIVE,
        "r"
    ) as archive:

        for number, row in enumerate(
            private_records,
            start=1
        ):

            rid = row["review_id"]

            sid = row["candidate_id"]

            assert re.fullmatch(
                r"REVIEW_\d{3}",
                rid
            )

            assert sid in cohort

            assert row["archive_member"]

            assert row["sha256"]

            member = archive.getinfo(
                row["archive_member"]
            )

            assert member.file_size > 0

            assert member.file_size <= (
                MAX_MEMBER_BYTES
            )

            with archive.open(
                member,
                "r"
            ) as stream:

                raw = stream.read(
                    MAX_MEMBER_BYTES + 1
                )

            assert len(raw) == (
                member.file_size
            )

            assert hashlib.sha256(
                raw
            ).hexdigest() == row["sha256"]

            try:

                evidence = analyze_text(
                    raw,
                    cohort[sid]["raw_url"]
                )

            except (
                ValueError,
                AssertionError,
                RecursionError
            ):

                evidence = {
                    "status": "PARSE_FAILED",
                    "hostname": "[UNAVAILABLE]",
                    "title": "",
                    "visible_text": "",
                    "form_count": None,
                    "input_field_count": None,
                    "password_field_count": None,
                    "parse_prefix_truncated": None
                }

            status_counts[
                evidence["status"]
            ] += 1

            content = [

                "PHISHGUARD HISTORICAL REVIEW",

                "Review ID: " + rid,

                "",

                "Evidence status: "
                + evidence["status"],

                "",

                "Defanged hostname: "
                + evidence["hostname"],

                "",

                "Historical page title:",

                evidence["title"]
                or "[NOT AVAILABLE]",

                "",

                "Sanitized historical text:",

                evidence["visible_text"]
                or "[NOT AVAILABLE]",

                "",

                "Static observations:",

                "Forms: "
                + str(evidence["form_count"]),

                "Input fields: "
                + str(
                    evidence["input_field_count"]
                ),

                "Password fields: "
                + str(
                    evidence["password_field_count"]
                ),

                "Parsing truncated: "
                + str(
                    evidence["parse_prefix_truncated"]
                ),

                "",

                "REVIEW INSTRUCTIONS",

                "Do not visit the original website.",

                "A password field or login form "
                "does not prove phishing.",

                "An ordinary page appearance "
                "does not prove legitimacy.",

                "Do not infer a label without "
                "adequate evidence.",

                "Allowed labels:",

                "LEGITIMATE",

                "PHISHING",

                "INCONCLUSIVE",

                "UNAVAILABLE",

                "",

                "Record the evidence supporting "
                "your judgment in the review sheet.",

                "",

                "END OF REVIEW PACKET"
            ]

            packet_path = (
                result / f"{rid}.txt"
            )

            packet_path.write_text(
                "\n".join(content),
                encoding="utf-8"
            )

            packet_inventory.append({
                "review_id": rid,
                "status": evidence["status"],
                "packet": packet_path.name
            })

            del raw

            if number % 25 == 0:

                print(
                    f"Review packets: {number}/200",
                    flush=True
                )

    assert len(packet_inventory) == 200

    # ==============================================
    # 6. GENERATE REVIEW TEMPLATE
    # ==============================================

    print("\n[6/7] Generating review template...")

    review_sheet = []

    for row in packet_inventory:

        review_sheet.append({
            "review_id": row["review_id"],
            "evidence_status": row["status"],
            "independent_label": "",
            "confidence": "",
            "evidence_reference": "",
            "review_notes": ""
        })

    with (
        result / "REVIEW_TEMPLATE.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                review_sheet[0]
            )
        )

        writer.writeheader()

        writer.writerows(
            review_sheet
        )

    instructions = [

        "BLINDED HISTORICAL LABEL REVIEW",

        "",

        "Review all 200 cases.",

        "Do not consult original dataset labels "
        "or model predictions.",

        "",

        "LEGITIMATE:",

        "Historical evidence and corroboration "
        "support a legitimate page.",

        "",

        "PHISHING:",

        "Evidence supports deceptive impersonation "
        "or fraudulent information collection.",

        "",

        "INCONCLUSIVE:",

        "Available evidence is insufficient "
        "to establish a reliable label.",

        "",

        "UNAVAILABLE:",

        "Evidence cannot be meaningfully reviewed.",

        "",

        "Confidence: HIGH, MEDIUM or LOW.",

        "",

        "Record supporting evidence references.",

        "Do not visit live URLs.",

        "Do not execute archived content.",

        "Do not automatically change dataset labels.",

        "",

        "The sanitized packets are partial summaries, "
        "not complete representations of historical pages.",

        "A review based solely on the original "
        "dataset archive is not fully independent "
        "ground-truth verification."
    ]

    (
        result / "REVIEW_INSTRUCTIONS.txt"
    ).write_text(
        "\n".join(instructions),
        encoding="utf-8"
    )

    save_json(
        result / "review_packet_inventory.json",
        packet_inventory
    )

    # ==============================================
    # 7. FINAL INTEGRITY CHECK
    # ==============================================

    print("\n[7/7] Verifying protected inputs...")

    ev.verify_all()

    for folder in folders:

        ev.verify_manifest(
            folder,
            "manifest.json"
        )

    after = {
        str(path.resolve()): sha256(path)
        for path in protected
    }

    assert before == after

    report = {

        "project": "PhishGuard B3-ACI-QD",

        "stage": "9F-E",

        "status":
            "BLINDED_REVIEW_PACKETS_PREPARED",

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "review_samples": 200,

        "sampling_design":
            "50 cases per original confusion stratum",

        "packet_status":
            dict(status_counts),

        "original_labels_visible": False,

        "model_predictions_visible": False,

        "model_scores_visible": False,

        "raw_html_exported": False,

        "live_urls_accessed": False,

        "html_executed": False,

        "review_completed": False,

        "confirmed_label_errors": None,

        "independent_ground_truth_established":
            False,

        "model_changed": False,

        "training_performed": False,

        "labels_changed": False,

        "thresholds_changed": False,

        "aci_updates": 0,

        "gsb_used": False,

        "protected_inputs_unchanged": True,

        "limitations": [
            "Packets contain partial sanitized text.",
            "Scripts and active page elements omitted.",
            "Text redaction is best-effort.",
            "Visual impersonation may not be visible.",
            "Form presence alone is not phishing evidence.",
            "Source archive is not independent ground truth.",
            "Human review remains pending.",
            "Insufficient evidence must remain inconclusive."
        ]
    }

    save_json(
        result / "stage9fe_review_report.json",
        report
    )

    save_json(
        result / "protected_hashes_before.json",
        before
    )

    save_json(
        result / "protected_hashes_after.json",
        after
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

    ev.verify_manifest(
        result,
        "manifest.json"
    )

    result.rename(OUT)

ev.verify_manifest(
    OUT,
    "manifest.json"
)

print("\n========================================")

print("BLINDED HISTORICAL REVIEW SUMMARY")

print("========================================")

print("Review samples: 200")

print("Packets generated: 200")

print("Packet status:", dict(status_counts))

print("Original labels hidden: True")

print("Model predictions hidden: True")

print("Confirmed label errors: NOT ESTABLISHED")

print("Human review: PENDING")

print("MODEL_UNCHANGED")

print("LABELS_UNCHANGED")

print("PROTECTED_INPUTS_UNCHANGED")

print("NO_HTML_EXECUTION")

print("NO_LIVE_URL_ACCESS")

print("GSB_NOT_USED")

print("\nSTAGE_9FE_REVIEW_PACKETS_PREPARED")

print("READY_FOR_HUMAN_REVIEW")

print("\nOutput directory:")

print(OUT)