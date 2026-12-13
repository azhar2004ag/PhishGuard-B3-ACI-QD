import json
import time
import hmac
import hashlib
import secrets
import sqlite3
import tempfile

from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor

PROJECT = Path(__file__).resolve().parents[1]

CALIBRATION = (
    PROJECT / "artifacts/calibration/model_b_v3"
)

FINAL = (
    PROJECT /
    "artifacts/model_training/model_b_v3/final_model"
)

OUT = (
    PROJECT /
    "artifacts/query_defense/model_b_v3"
)

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_MODEL_HASH = (
    "a1df4167e5d4d31e765bd9691ac7a7373"
    "7559b7700d400bb91bf4ce3928d9952"
)

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )

def save_json(path, data):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    tmp.replace(path)

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def verify_manifest(folder, filename):

    manifest = read_json(folder / filename)

    assert manifest

    for name, info in manifest.items():

        path = folder / name

        assert path.is_file(), name

        assert sha256(path) == info["sha256"], (
            f"Hash mismatch: {name}"
        )

    return True

@dataclass(frozen=True)
class DefenseConfig:

    requests_per_minute: int = 30
    requests_per_hour: int = 300
    distinct_queries_per_hour: int = 100
    repetition_warning: int = 5
    max_query_bytes: int = 16384
    audit_retention_days: int = 7

    def __post_init__(self):

        for value in asdict(self).values():

            if type(value) is not int or value <= 0:

                raise ValueError(
                    "Invalid defense configuration"
                )

class QueryDefense:

    def __init__(
        self,
        db_path,
        secret_key,
        config=None,
        clock=time.time
    ):

        if not isinstance(secret_key, bytes):

            raise ValueError("Invalid HMAC key")

        if len(secret_key) < 32:

            raise ValueError(
                "HMAC key must contain at least 32 bytes"
            )

        self.db_path = Path(db_path)
        self.key = secret_key
        self.config = config or DefenseConfig()
        self.clock = clock

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize()

    def connect(self):

        conn = sqlite3.connect(
            self.db_path,
            timeout=15
        )

        conn.execute(
            "PRAGMA busy_timeout = 15000"
        )

        return conn

    def initialize(self):

        conn = self.connect()

        try:

            conn.execute(
                "PRAGMA journal_mode = WAL"
            )

            conn.executescript("""
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY,
                    principal TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    ts REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_requests
                ON requests(principal, ts);

                CREATE INDEX IF NOT EXISTS idx_request_ts
                ON requests(ts);

                CREATE TABLE IF NOT EXISTS audit (
                    event_id TEXT PRIMARY KEY,
                    principal TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    repeated INTEGER NOT NULL,
                    ts REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audit_ts
                ON audit(ts);
            """)

            conn.commit()

        finally:

            conn.close()

    def digest(self, data):

        return hmac.new(
            self.key,
            data,
            hashlib.sha256
        ).hexdigest()

    def principal_hash(self, principal):

        if not isinstance(principal, str):

            raise ValueError("Invalid principal")

        if not principal.strip():

            raise ValueError("Missing principal")

        data = principal.encode("utf-8")

        if len(data) > 256:

            raise ValueError("Principal too long")

        return self.digest(
            b"principal\x00" + data
        )

    def fingerprint(self, principal_hash, query):

        if not isinstance(query, str):

            raise ValueError("Invalid query")

        if not query.strip():

            raise ValueError("Empty query")

        raw = query.encode("utf-8")

        if len(raw) > self.config.max_query_bytes:

            raise ValueError("Query too long")

        return self.digest(
            b"query\x00"
            + principal_hash.encode("ascii")
            + b"\x00"
            + raw
        )

    def check(self, principal, query):

        # Principal must come from trusted
        # server-side authentication.

        ph = self.principal_hash(principal)

        fp = self.fingerprint(ph, query)

        now = float(self.clock())

        event_id = secrets.token_hex(16)

        conn = self.connect()

        try:

            # Atomic quota check and update.

            conn.execute("BEGIN IMMEDIATE")

            conn.execute(
                "DELETE FROM requests WHERE ts <= ?",
                (now - 3600,)
            )

            conn.execute(
                "DELETE FROM audit WHERE ts <= ?",
                (
                    now
                    - self.config.audit_retention_days
                    * 86400,
                )
            )

            minute_count = conn.execute(
                """
                SELECT COUNT(*) FROM requests
                WHERE principal = ? AND ts > ?
                """,
                (ph, now - 60)
            ).fetchone()[0]

            hour_count = conn.execute(
                """
                SELECT COUNT(*) FROM requests
                WHERE principal = ? AND ts > ?
                """,
                (ph, now - 3600)
            ).fetchone()[0]

            distinct_count = conn.execute(
                """
                SELECT COUNT(DISTINCT fingerprint)
                FROM requests
                WHERE principal = ? AND ts > ?
                """,
                (ph, now - 3600)
            ).fetchone()[0]

            seen = conn.execute(
                """
                SELECT COUNT(*) FROM requests
                WHERE principal = ?
                AND fingerprint = ?
                AND ts > ?
                """,
                (ph, fp, now - 3600)
            ).fetchone()[0]

            repetitions = conn.execute(
                """
                SELECT COUNT(*) FROM requests
                WHERE principal = ?
                AND fingerprint = ?
                AND ts > ?
                """,
                (ph, fp, now - 60)
            ).fetchone()[0]

            repeated = (
                repetitions + 1
                >= self.config.repetition_warning
            )

            decision = "ADMIT"
            reason = "WITHIN_BUDGET"

            if (
                minute_count
                >= self.config.requests_per_minute
            ):

                decision = "REJECT"
                reason = "MINUTE_RATE_LIMIT"

            elif (
                hour_count
                >= self.config.requests_per_hour
            ):

                decision = "REJECT"
                reason = "HOURLY_RATE_LIMIT"

            elif (
                seen == 0
                and distinct_count
                >= self.config.distinct_queries_per_hour
            ):

                decision = "REJECT"
                reason = "DISTINCT_QUERY_BUDGET"

            if decision == "ADMIT":

                conn.execute(
                    """
                    INSERT INTO requests
                    (principal, fingerprint, ts)
                    VALUES (?, ?, ?)
                    """,
                    (ph, fp, now)
                )

            conn.execute(
                """
                INSERT INTO audit (
                    event_id,
                    principal,
                    fingerprint,
                    decision,
                    reason,
                    repeated,
                    ts
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    ph,
                    fp,
                    decision,
                    reason,
                    int(repeated),
                    now
                )
            )

            conn.commit()

            return {
                "event_id": event_id,
                "admitted": decision == "ADMIT",
                "decision": decision,
                "reason": reason,
                "repeated_query": bool(repeated),
                "fingerprint": fp
            }

        except Exception:

            conn.rollback()
            raise

        finally:

            conn.close()

def expect_rejection(exception, function):

    try:

        function()

    except exception:

        return

    raise AssertionError(
        "Expected rejection did not occur"
    )

def main():

    print("PhishGuard B3-ACI-QD")

    print(
        "Stage 7 - Query Defense V3"
    )

    # 1. Verify frozen previous stages

    print("\n[1/8] Verifying frozen artifacts...")

    verify_manifest(
        FINAL,
        "final_manifest.json"
    )

    for stage in [
        "sigmoid",
        "mondrian",
        "aci"
    ]:

        verify_manifest(
            CALIBRATION / stage,
            "manifest.json"
        )

    model_path = FINAL / "final_linear_svm.joblib"

    assert sha256(model_path) == EXPECTED_MODEL_HASH

    aci_config = read_json(
        CALIBRATION / "aci/aci_config.json"
    )

    assert (
        aci_config["svm_model_sha256"]
        == EXPECTED_MODEL_HASH
    )

    assert (
        aci_config["implementation_sha256"]
        == sha256(
            PROJECT /
            "scripts/build_aci_stage6_v3.py"
        )
    )

    print("FROZEN_ARTIFACTS_VERIFIED")

    # Test configuration only.
    # All test values are opaque strings.
    # No URLs or external network requests.

    key = secrets.token_bytes(32)

    test_config = DefenseConfig(
        requests_per_minute=3,
        requests_per_hour=5,
        distinct_queries_per_hour=2,
        repetition_warning=2,
        max_query_bytes=16384,
        audit_retention_days=7
    )

    clock = [10000.0]

    def test_clock():

        return clock[0]

    tests = {}

    with tempfile.TemporaryDirectory() as folder:

        db = Path(folder) / "query_defense_test.db"

        defense = QueryDefense(
            db,
            key,
            test_config,
            clock=test_clock
        )

        # 2. Fingerprinting tests

        print("\n[2/8] Testing query fingerprints...")

        ph = defense.principal_hash("principal_A")

        fp1 = defense.fingerprint(
            ph,
            "test_query_A"
        )

        fp2 = defense.fingerprint(
            ph,
            "test_query_A"
        )

        fp3 = defense.fingerprint(
            ph,
            "test_query_B"
        )

        assert fp1 == fp2
        assert fp1 != fp3
        assert len(fp1) == 64

        assert defense.fingerprint(
            defense.principal_hash("principal_B"),
            "test_query_A"
        ) != fp1

        tests["fingerprinting"] = True

        print("FINGERPRINT_TESTS_PASSED")

        # 3. Query monitoring and rate limiting

        print("\n[3/8] Testing monitoring and rate limits...")

        first = defense.check(
            "principal_A",
            "test_query_A"
        )

        second = defense.check(
            "principal_A",
            "test_query_A"
        )

        third = defense.check(
            "principal_A",
            "test_query_A"
        )

        assert first["admitted"] is True
        assert first["repeated_query"] is False

        assert second["admitted"] is True
        assert second["repeated_query"] is True

        assert third["admitted"] is True

        blocked = defense.check(
            "principal_A",
            "test_query_A"
        )

        assert blocked["admitted"] is False

        assert (
            blocked["reason"]
            == "MINUTE_RATE_LIMIT"
        )

        clock[0] += 61

        for _ in range(2):

            assert defense.check(
                "principal_A",
                "test_query_A"
            )["admitted"]

        blocked = defense.check(
            "principal_A",
            "test_query_A"
        )

        assert (
            blocked["reason"]
            == "HOURLY_RATE_LIMIT"
        )

        tests["repetition_monitoring"] = True
        tests["minute_rate_limit"] = True
        tests["hourly_rate_limit"] = True

        print("MONITORING_TESTS_PASSED")
        print("RATE_LIMIT_TESTS_PASSED")

        # 4. Distinct query budget

        print("\n[4/8] Testing distinct query budgets...")

        assert defense.check(
            "principal_B",
            "test_query_A"
        )["admitted"]

        assert defense.check(
            "principal_B",
            "test_query_B"
        )["admitted"]

        blocked = defense.check(
            "principal_B",
            "test_query_C"
        )

        assert not blocked["admitted"]

        assert (
            blocked["reason"]
            == "DISTINCT_QUERY_BUDGET"
        )

        assert defense.check(
            "principal_B",
            "test_query_A"
        )["admitted"]

        tests["distinct_query_budget"] = True
        tests["principal_isolation"] = True

        print("QUERY_BUDGET_TESTS_PASSED")
        print("PRINCIPAL_ISOLATION_PASSED")

        # 5. Persistence and window expiration

        print("\n[5/8] Testing persistence and expiration...")

        restarted = QueryDefense(
            db,
            key,
            test_config,
            clock=test_clock
        )

        assert (
            restarted.check(
                "principal_A",
                "test_query_A"
            )["reason"]
            == "HOURLY_RATE_LIMIT"
        )

        clock[0] += 3601

        assert restarted.check(
            "principal_A",
            "test_query_A"
        )["admitted"]

        assert restarted.check(
            "principal_B",
            "test_query_C"
        )["admitted"]

        tests["restart_persistence"] = True
        tests["window_expiration"] = True

        print("PERSISTENCE_TESTS_PASSED")
        print("WINDOW_EXPIRATION_PASSED")

        # 6. Input validation and concurrency

        print("\n[6/8] Testing validation and concurrency...")

        expect_rejection(
            ValueError,
            lambda: defense.check("", "test")
        )

        expect_rejection(
            ValueError,
            lambda: defense.check("principal_A", "")
        )

        expect_rejection(
            ValueError,
            lambda: defense.check(
                "principal_A",
                "x" * 16385
            )
        )

        expect_rejection(
            ValueError,
            lambda: QueryDefense(
                db,
                b"short_key",
                test_config
            )
        )

        def concurrent_check(_):

            return defense.check(
                "principal_C",
                "test_query_A"
            )["admitted"]

        with ThreadPoolExecutor(
            max_workers=8
        ) as pool:

            outcomes = list(
                pool.map(
                    concurrent_check,
                    range(8)
                )
            )

        assert sum(outcomes) == 3

        tests["input_validation"] = True
        tests["atomic_concurrent_budget"] = True

        print("INPUT_VALIDATION_PASSED")
        print("CONCURRENT_BUDGET_TEST_PASSED")

        # 7. Audit verification

        print("\n[7/8] Testing audit records...")

        conn = defense.connect()

        try:

            rows = conn.execute(
                "SELECT * FROM audit"
            ).fetchall()

            assert len(rows) > 0

            for row in rows:

                content = str(row)

                assert "test_query_" not in content
                assert "principal_A" not in content
                assert "principal_B" not in content
                assert "principal_C" not in content

            rejected_count = conn.execute(
                """
                SELECT COUNT(*) FROM audit
                WHERE decision = 'REJECT'
                """
            ).fetchone()[0]

            assert rejected_count > 0

        finally:

            conn.close()

        # Verify audit retention.

        clock[0] += (
            8 * 86400
        )

        defense.check(
            "principal_A",
            "test_query_A"
        )

        conn = defense.connect()

        try:

            remaining = conn.execute(
                "SELECT COUNT(*) FROM audit"
            ).fetchone()[0]

            assert remaining == 1

        finally:

            conn.close()

        tests["audit_logging"] = True
        tests["no_raw_query_in_audit"] = True
        tests["audit_retention"] = True

        print("AUDIT_TESTS_PASSED")
        print("AUDIT_RETENTION_PASSED")

    # 8. Save configuration and report

    print("\n[8/8] Saving Query Defense artifacts...")

    config = {
        "project": "PhishGuard B3-ACI-QD",
        "architecture": "Model B V3",
        "stage": 7,
        "fingerprint_algorithm": "HMAC-SHA256",
        "fingerprint_scope": "per_principal",
        "fingerprint_input": "exact_raw_query",
        "rate_limit": "rolling_window",
        "storage": "SQLite",
        "settings": asdict(DefenseConfig()),
        "limits_provisional": True,
        "trusted_identity_required": True,
        "runtime_secret_required": True,
        "raw_query_logging": False,
        "external_network_requests": False,
        "operational_enabled": False,
        "outside_onnx": True,
        "implementation_sha256": sha256(
            Path(__file__)
        ),
        "svm_model_sha256": EXPECTED_MODEL_HASH
    }

    config_path = OUT / "query_defense_config.json"

    if config_path.exists():

        assert read_json(config_path) == config

    else:

        save_json(config_path, config)

    verify_manifest(
        FINAL,
        "final_manifest.json"
    )

    for stage in [
        "sigmoid",
        "mondrian",
        "aci"
    ]:

        verify_manifest(
            CALIBRATION / stage,
            "manifest.json"
        )

    assert sha256(model_path) == EXPECTED_MODEL_HASH

    report = {
        "project": "PhishGuard B3-ACI-QD",
        "architecture": "Model B V3",
        "stage": 7,
        "status": "QUERY_DEFENSE_PROTOTYPE_READY",
        "created_utc": utc_now(),
        "tests": tests,
        "tests_passed": sum(tests.values()),
        "all_tests_passed": all(tests.values()),
        "test_events_only": True,
        "real_urls_used": False,
        "external_requests_sent": False,
        "testing_dataset_used": False,
        "previous_artifacts_unchanged": True,
        "operational_enabled": False,
        "limitations": [
            "Production authentication is pending",
            "Limits are provisional",
            "Fingerprinting detects exact repetitions only",
            "Model extraction resistance is not proven",
            "Output disclosure controls are pending",
            "Distributed rate limiting is pending",
            "Production storage safeguards are pending",
            "Runtime secret management is pending"
        ],
        "next_stage": "Stage 8 - Decision System"
    }

    save_json(
        OUT / "stage7_report.json",
        report
    )

    manifest = {}

    for path in sorted(OUT.iterdir()):

        if (
            path.is_file()
            and path.name != "manifest.json"
        ):

            manifest[path.name] = {
                "sha256": sha256(path),
                "bytes": path.stat().st_size
            }

    save_json(
        OUT / "manifest.json",
        manifest
    )

    print("\nTests passed:", sum(tests.values()))
    print("ALL_PREVIOUS_ARTIFACTS_UNCHANGED")
    print("Testing dataset used: False")
    print("Operational defense enabled: False")

    print("\nSTAGE_7_QUERY_DEFENSE_PROTOTYPE_COMPLETED")
    print("READY_FOR_REVIEW")

if __name__ == "__main__":

    main()