import sys
import csv
import json
import re
import hashlib
import zipfile
import tempfile

from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

sys.dont_write_bytecode = True

import numpy as np
from openpyxl import load_workbook

import evaluate_final_stage9_v3 as ev

PROJECT = Path(__file__).resolve().parents[1]

DESKTOP = Path.home() / "Desktop"

EVIDENCE = DESKTOP / "CompPhish_V4_Evidence"

MAPPING = (
    DESKTOP
    / "PhishGuard_Stage9F_A"
    / "data"
    / "external_gold"
    / "Mapping_File(1).xlsx"
)

HTML = EVIDENCE / "All_HTML.zip"

FEATURES = (
    EVIDENCE
    / "All_Features_threshold90.xlsx"
)

DICTIONARY = EVIDENCE / "Data_Dictionary.xlsx"

README = EVIDENCE / "Readme.docx"

EVAL = (
    PROJECT
    / "artifacts/evaluation/model_b_v3"
)

ADMISSION = EVAL / "external_gold/admission"

EXTERNAL = (
    EVAL / "external_gold/external_evaluation"
)

INVESTIGATION = (
    EVAL / "external_gold/error_investigation"
)

OUT = (
    EVAL / "external_gold/historical_evidence_audit"
)

COHORT = (
    ADMISSION
    / "eligible_strict_domain_independent.csv"
)

REVIEW = (
    INVESTIGATION
    / "independent_label_review_queue.csv"
)

EXPECTED_COHORT_HASH = (
    "9962ec464c9ddb5f463e011d7579448ac"
    "2a1c47ecd82c797f16320d54d77965a"
)

EXPECTED_MAPPING_HASH = (
    "e6dda6a21d925f8aba36090f295b08e9"
    "808a5dfe8dd3276bf8cd82022855f14a"
)

EXPECTED_SIZES = {
    "All_HTML.zip": 725995327,
    "All_Features_threshold90.xlsx": 4726765,
    "Data_Dictionary.xlsx": 18182,
    "Readme.docx": 18710,
    "Mapping_File(1).xlsx": 635936
}

MAX_MEMBER_BYTES = 64 * 1024 * 1024

sha256 = ev.sha256
save_json = ev.save_json

print("PhishGuard B3-ACI-QD")

print("Stage 9F-D - Historical Evidence Audit")

# ==================================================
# 1. VERIFY FROZEN PROJECT
# ==================================================

print("\n[1/10] Verifying frozen project...", flush=True)

ev.verify_all()

previous_folders = [
    EVAL / "final_test",
    EVAL / "subgroup_analysis",
    EVAL / "domain_bootstrap",
    EVAL / "shortcut_audit",
    EVAL / "structural_verification",
    EVAL / "aci_shift_simulation",
    EVAL / "final_evaluation_report",
    EXTERNAL,
    INVESTIGATION
]

for folder in previous_folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

assert sha256(COHORT) == EXPECTED_COHORT_HASH

assert sha256(MAPPING) == EXPECTED_MAPPING_HASH

if (OUT / "manifest.json").is_file():

    ev.verify_manifest(
        OUT,
        "manifest.json"
    )

    print("Existing audit verified.")

    raise SystemExit(0)

assert not OUT.exists(), (
    "Output directory already exists"
)

print("FROZEN_PROJECT_VERIFIED")

# ==================================================
# 2. VERIFY EVIDENCE FILES
# ==================================================

print("\n[2/10] Verifying evidence files...", flush=True)

evidence_files = [
    MAPPING,
    HTML,
    FEATURES,
    DICTIONARY,
    README
]

protected = {
    COHORT.resolve(),
    REVIEW.resolve()
}

for path in evidence_files:

    assert path.is_file(), path.name

    assert path.stat().st_size == (
        EXPECTED_SIZES[path.name]
    ), "Unexpected file size: " + path.name

    protected.add(path.resolve())

for folder in previous_folders + [ADMISSION]:

    for path in folder.rglob("*"):

        if path.is_file():

            if not path.name.endswith("-shm"):

                protected.add(path.resolve())

before = {}

for path in sorted(protected):

    before[str(path)] = sha256(path)

for path in evidence_files:

    print(
        path.name,
        "VERIFIED",
        path.stat().st_size
    )

print("EVIDENCE_FILE_HASHES_RECORDED")

# ==================================================
# 3. LOAD COHORT AND BLINDED REVIEW SAMPLE
# ==================================================

print("\n[3/10] Loading evaluation records...")

with COHORT.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    rows = list(csv.DictReader(f))

assert len(rows) == 5370

by_id = {
    row["candidate_id"]: row
    for row in rows
}

assert len(by_id) == 5370

labels = Counter(
    int(row["source_label"])
    for row in rows
)

assert labels == {0: 3521, 1: 1849}

with REVIEW.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    review_rows = list(csv.DictReader(f))

review_ids = [
    row["candidate_id"]
    for row in review_rows
]

assert len(review_ids) == 200

assert len(set(review_ids)) == 200

assert set(review_ids).issubset(by_id)

for row in rows:

    actual = hashlib.sha256(
        row["raw_url"].encode("utf-8")
    ).hexdigest()

    assert actual == row["raw_sha256"].lower()

print("External records:", len(rows))

print("Review sample:", len(review_ids))

print("COHORT_ALIGNMENT_VERIFIED")

# ==================================================
# 4. RECONCILE ORIGINAL MAPPING WORKBOOK
# ==================================================

print("\n[4/10] Checking original Excel mapping...")

def normalize(value):

    if value is None:

        return ""

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).strip().lower()
    )

def serial_key(value):

    if value is None:

        return ""

    text = str(value).strip()

    if re.fullmatch(r"\d+(?:\.0+)?", text):

        return str(int(text.split(".")[0]))

    return text

def label_value(value):

    text = normalize(value)

    if text in {
        "0", "00", "legitimate", "benign"
    }:

        return 0

    if text in {
        "1", "10", "phishing", "phish"
    }:

        return 1

    raise ValueError(
        "Unsupported label encoding"
    )

SERIAL_ALIASES = {
    "serialnumber",
    "serialno",
    "serial",
    "sno",
    "srno"
}

URL_ALIASES = {
    "url",
    "urls",
    "rawurl",
    "websiteurl",
    "webpageurl"
}

LABEL_ALIASES = {
    "label",
    "labels",
    "class",
    "target",
    "status",
    "classification",
    "classlabel"
}

def find_column(values, aliases):

    found = [

        i for i, value in enumerate(values)

        if normalize(value) in aliases
    ]

    if len(found) == 1:

        return found[0]

    return None

workbook = load_workbook(
    MAPPING,
    read_only=True,
    data_only=True,
    keep_links=False
)

matched = 0

mapping_issues = Counter()

sheet_headers = []

try:

    for sheet_name in sorted({
        row["sheet"]
        for row in rows
    }):

        assert sheet_name in workbook.sheetnames

        ws = workbook[sheet_name]

        header = None

        for number, values in enumerate(
            ws.iter_rows(
                min_row=1,
                max_row=10,
                values_only=True
            ),
            start=1
        ):

            serial_col = find_column(
                values,
                SERIAL_ALIASES
            )

            url_col = find_column(
                values,
                URL_ALIASES
            )

            label_col = find_column(
                values,
                LABEL_ALIASES
            )

            if None not in (
                serial_col,
                url_col,
                label_col
            ):

                header = (
                    number,
                    serial_col,
                    url_col,
                    label_col
                )

                break

        assert header is not None, (
            "Could not identify mapping headers"
        )

        header_row, sc, uc, lc = header

        sheet_headers.append({
            "sheet": sheet_name,
            "header_row": header_row,
            "serial_column": sc + 1,
            "url_column": uc + 1,
            "label_column": lc + 1
        })

        selected = defaultdict(list)

        for row in rows:

            if row["sheet"] == sheet_name:

                selected[int(
                    row["sheet_row"]
                )].append(row)

        visited = set()

        for number, values in enumerate(
            ws.iter_rows(values_only=True),
            start=1
        ):

            if number not in selected:

                continue

            visited.add(number)

            for original in selected[number]:

                if len(values) <= max(sc, uc, lc):

                    mapping_issues[
                        "missing_columns"
                    ] += 1

                    continue

                same_serial = (
                    serial_key(values[sc])
                    == serial_key(
                        original["serial_number"]
                    )
                )

                same_url = (
                    values[uc]
                    == original["raw_url"]
                )

                try:

                    same_label = (
                        label_value(values[lc])
                        == int(
                            original["source_label"]
                        )
                    )

                except ValueError:

                    same_label = False

                if not same_serial:

                    mapping_issues[
                        "serial_mismatch"
                    ] += 1

                if not same_url:

                    mapping_issues[
                        "url_mismatch"
                    ] += 1

                if not same_label:

                    mapping_issues[
                        "label_mismatch"
                    ] += 1

                if (
                    same_serial
                    and same_url
                    and same_label
                ):

                    matched += 1

        missing_rows = (
            set(selected) - visited
        )

        mapping_issues["missing_rows"] += sum(
            len(selected[i])
            for i in missing_rows
        )

finally:

    workbook.close()

print("Excel records matched:", matched)

print("Mapping issues:", dict(mapping_issues))

assert matched == 5370, (
    "Original workbook reconciliation failed"
)

print("ORIGINAL_WORKBOOK_ALIGNMENT_PASSED")

# ==================================================
# 5. INDEX HISTORICAL HTML ARCHIVE
# ==================================================

print("\n[5/10] Indexing historical HTML archive...")

archive_index = defaultdict(list)

archive_stats = Counter()

evidence_index = {}

review_evidence = {}

with zipfile.ZipFile(HTML, "r") as archive:

    members = archive.infolist()

    print("Archive entries:", len(members))

    for member in members:

        if member.is_dir():

            continue

        archive_stats["files"] += 1

        path = PurePosixPath(
            member.filename.replace("\\", "/")
        )

        if path.suffix.lower() not in {
            ".txt", ".html", ".htm"
        }:

            continue

        archive_stats["text_entries"] += 1

        key = serial_key(path.stem)

        archive_index[key].append(member)

    for row in rows:

        sid = row["candidate_id"]

        serial = serial_key(
            row["serial_number"]
        )

        matches = archive_index.get(
            serial, []
        )

        if len(matches) == 0:

            status = "MISSING"

        elif len(matches) > 1:

            status = "AMBIGUOUS"

        elif matches[0].file_size == 0:

            status = "EMPTY"

        else:

            status = "UNIQUE_NONEMPTY"

        evidence_index[sid] = status

    counts = Counter(
        evidence_index.values()
    )

    print("Historical member matches:")

    for name, count in counts.items():

        print(name, count)

    # ==============================================
    # 6. VERIFY SELECTED HISTORICAL TEXT FILES
    # ==============================================

    print(
        "\n[6/10] Checking 200 review files...",
        flush=True
    )

    for number, sid in enumerate(
        review_ids,
        start=1
    ):

        row = by_id[sid]

        serial = serial_key(
            row["serial_number"]
        )

        status = evidence_index[sid]

        record = {
            "candidate_id": sid,
            "status": status,
            "member": None,
            "bytes": None,
            "sha256": None,
            "crc_verified": False
        }

        if status == "UNIQUE_NONEMPTY":

            member = archive_index[serial][0]

            record["member"] = member.filename

            record["bytes"] = member.file_size

            if member.file_size > MAX_MEMBER_BYTES:

                record["status"] = (
                    "SIZE_LIMIT_EXCEEDED"
                )

            else:

                try:

                    digest = hashlib.sha256()

                    total = 0

                    with archive.open(
                        member,
                        "r"
                    ) as stream:

                        while True:

                            chunk = stream.read(
                                1024 * 1024
                            )

                            if not chunk:

                                break

                            total += len(chunk)

                            if total > MAX_MEMBER_BYTES:

                                raise ValueError(
                                    "Size limit"
                                )

                            digest.update(chunk)

                    assert total == member.file_size

                    record["sha256"] = (
                        digest.hexdigest()
                    )

                    record["crc_verified"] = True

                    record["status"] = "TEXT_READ_VERIFIED"

                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    AssertionError,
                    zipfile.BadZipFile
                ):

                    record["status"] = "READ_FAILED"

        review_evidence[sid] = record

        if number % 25 == 0:

            print(
                f"Review evidence: {number}/200",
                flush=True
            )

review_counts = Counter(
    record["status"]
    for record in review_evidence.values()
)

print("Review evidence status:", dict(review_counts))

print("ARCHIVE_AUDIT_COMPLETED")

# ==================================================
# 7. INVENTORY ORIGINAL FEATURE WORKBOOK
# ==================================================

print("\n[7/10] Checking original features...")

feature_inventory = []

feature_label_matches = 0

feature_label_mismatches = 0

feature_serials = Counter()

feature_labels = {}

workbook = load_workbook(
    FEATURES,
    read_only=True,
    data_only=True,
    keep_links=False
)

try:

    for ws in workbook.worksheets:

        iterator = ws.iter_rows(
            values_only=True
        )

        header = next(iterator, ())

        sc = find_column(
            header,
            SERIAL_ALIASES
        )

        lc = find_column(
            header,
            LABEL_ALIASES
        )

        row_count = 0

        for values in iterator:

            if not any(
                item is not None
                for item in values
            ):

                continue

            row_count += 1

            if sc is None or sc >= len(values):

                continue

            key = serial_key(values[sc])

            if not key:

                continue

            feature_serials[key] += 1

            if lc is not None and lc < len(values):

                try:

                    feature_labels[key] = (
                        label_value(values[lc])
                    )

                except ValueError:

                    pass

        feature_inventory.append({
            "sheet": ws.title,
            "columns": len(header),
            "data_rows": row_count,
            "serial_column_detected": sc is not None,
            "label_column_detected": lc is not None
        })

finally:

    workbook.close()

feature_joined = 0

for row in rows:

    key = serial_key(
        row["serial_number"]
    )

    if feature_serials[key] != 1:

        continue

    feature_joined += 1

    if key in feature_labels:

        if feature_labels[key] == int(
            row["source_label"]
        ):

            feature_label_matches += 1

        else:

            feature_label_mismatches += 1

print("Feature workbook inventory:", feature_inventory)

print("Unique serial joins:", feature_joined)

print("Matching feature labels:", feature_label_matches)

print("Different feature labels:", feature_label_mismatches)

# ==================================================
# 8. READ DATA DICTIONARY AND README
# ==================================================

print("\n[8/10] Reading source documentation...")

dictionary_inventory = []

workbook = load_workbook(
    DICTIONARY,
    read_only=True,
    data_only=True,
    keep_links=False
)

try:

    for ws in workbook.worksheets:

        count = sum(
            1
            for values in ws.iter_rows(
                values_only=True
            )
            if any(
                v is not None
                for v in values
            )
        )

        dictionary_inventory.append({
            "sheet": ws.title,
            "nonempty_rows": count
        })

finally:

    workbook.close()

with zipfile.ZipFile(
    README,
    "r"
) as document:

    member = document.getinfo(
        "word/document.xml"
    )

    assert member.file_size <= (
        5 * 1024 * 1024
    )

    xml = document.read(member)

root = ET.fromstring(xml)

ns = {
    "w":
        "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
}

paragraphs = []

for paragraph in root.findall(
    ".//w:p",
    ns
):

    text = "".join(
        node.text or ""
        for node in paragraph.findall(
            ".//w:t",
            ns
        )
    )

    if text.strip():

        paragraphs.append(text)

readme_text = "\n".join(paragraphs)

print("README paragraphs:", len(paragraphs))

print("Dictionary inventory:", dictionary_inventory)

print("SOURCE_DOCUMENTATION_READ")

# ==================================================
# 9. VERIFY PROTECTED FILES AGAIN
# ==================================================

print("\n[9/10] Verifying protected files...", flush=True)

ev.verify_all()

for folder in previous_folders:

    ev.verify_manifest(
        folder,
        "manifest.json"
    )

after = {
    str(path): sha256(path)
    for path in sorted(protected)
}

assert before == after, (
    "Protected input changed"
)

assert sha256(COHORT) == EXPECTED_COHORT_HASH

assert sha256(MAPPING) == EXPECTED_MAPPING_HASH

print("PROTECTED_FILES_UNCHANGED")

# ==================================================
# 10. SAVE HISTORICAL AUDIT
# ==================================================

print("\n[10/10] Saving historical audit...")

OUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

def write_csv(path, records):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0])
        )

        writer.writeheader()

        writer.writerows(records)

rng = np.random.default_rng(43)

shuffled_ids = list(review_ids)

rng.shuffle(shuffled_ids)

review_queue = []

private_key = []

for i, sid in enumerate(
    shuffled_ids,
    start=1
):

    code = f"REVIEW_{i:03d}"

    evidence = review_evidence[sid]

    review_queue.append({
        "review_id": code,
        "evidence_status": evidence["status"],
        "independent_label": "",
        "confidence": "",
        "evidence_reference": "",
        "review_notes": ""
    })

    private_key.append({
        "review_id": code,
        "candidate_id": sid,
        "archive_member": evidence["member"],
        "sha256": evidence["sha256"]
    })

report = {
    "project": "PhishGuard B3-ACI-QD",
    "stage": "9F-D",
    "status": "HISTORICAL_EVIDENCE_AUDIT_COMPLETED",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "dataset": "CompPhish V4",
    "dataset_doi": "10.17632/fmbs4kp9wz.4",

    "external_samples": len(rows),
    "mapping_records_matched": matched,

    "mapping_issues": dict(mapping_issues),
    "mapping_headers": sheet_headers,

    "archive_inventory": dict(archive_stats),
    "archive_match_counts": dict(counts),

    "review_sample_size": len(review_ids),
    "review_evidence_counts": dict(review_counts),

    "feature_workbook_inventory": feature_inventory,
    "feature_unique_serial_matches": feature_joined,

    "feature_label_matches": feature_label_matches,

    "feature_label_mismatches":
        feature_label_mismatches,

    "dictionary_inventory": dictionary_inventory,
    "readme_paragraphs": len(paragraphs),

    "confirmed_semantic_label_errors": None,

    "independent_label_review_completed": False,

    "all_archive_members_crc_verified": False,

    "selected_review_members_crc_verified": sum(
        record["crc_verified"]
        for record in review_evidence.values()
    ),

    "publisher_hashes_independently_verified": False,

    "protected_files": len(before),
    "protected_files_unchanged": True,

    "model_changed": False,
    "training_performed": False,
    "thresholds_changed": False,
    "calibration_changed": False,
    "new_predictions_performed": False,
    "labels_changed": False,

    "live_urls_accessed": False,
    "html_executed": False,
    "html_extracted_to_disk": False,

    "gsb_used": False,
    "aci_updates": 0,

    "limitations": [
        "Mapping consistency does not establish label truth.",
        "Archive membership does not establish page authenticity.",
        "Historical HTML belongs to the original dataset source.",
        "Independent corroborating evidence is still required.",
        "Only selected review files undergo full content CRC checks.",
        "Feature workbook labels are not independent ground truth.",
        "No automatic relabeling is performed.",
        "Reviewer blinding requires withholding the private key.",
        "Historical HTML may be incomplete or ambiguous."
    ]
}

with tempfile.TemporaryDirectory(
    dir=OUT.parent
) as temporary:

    temp = Path(temporary)

    result = temp / "result"

    result.mkdir()

    save_json(
        result / "stage9fd_historical_audit.json",
        report
    )

    save_json(
        result / "evidence_hashes_before.json",
        before
    )

    save_json(
        result / "evidence_hashes_after.json",
        after
    )

    save_json(
        result / "historical_archive_match_counts.json",
        dict(counts)
    )

    save_json(
        result / "review_evidence_counts.json",
        dict(review_counts)
    )

    save_json(
        result / "private_review_evidence.json",
        list(review_evidence.values())
    )

    save_json(
        result / "private_review_key.json",
        private_key
    )

    save_json(
        result / "feature_workbook_inventory.json",
        feature_inventory
    )

    save_json(
        result / "dictionary_inventory.json",
        dictionary_inventory
    )

    write_csv(
        result / "blinded_review_template.csv",
        review_queue
    )

    (
        result / "readme_plain_text.txt"
    ).write_text(
        readme_text,
        encoding="utf-8"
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

print("HISTORICAL EVIDENCE AUDIT SUMMARY")

print("========================================")

print("External samples:", len(rows))

print("Original Excel matches:", matched)

print("Archive matching results:", dict(counts))

print("Review sample:", len(review_ids))

print("Review evidence:", dict(review_counts))

print("Feature workbook matches:", feature_joined)

print("Feature label matches:", feature_label_matches)

print("Feature label differences:", feature_label_mismatches)

print("Confirmed label errors: NOT ESTABLISHED")

print("Protected files:", len(before))

print("\nMODEL_UNCHANGED")

print("PROTECTED_FILES_UNCHANGED")

print("LABELS_UNCHANGED")

print("NO_LIVE_URL_ACCESS")

print("NO_HTML_EXECUTION")

print("TRAINING_NOT_PERFORMED")

print("GSB_NOT_USED")

print("\nSTAGE_9FD_HISTORICAL_AUDIT_COMPLETED")

print("INDEPENDENT_LABEL_REVIEW_PENDING")

print("READY_FOR_REVIEW")