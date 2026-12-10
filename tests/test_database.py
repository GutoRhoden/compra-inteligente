"""Testes unitários offline para `DatabaseManager` e schema SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.repositories.database import SCHEMA_VERSION, DatabaseManager, SchemaVersionError


def test_initialize_schema_creates_tables_indexes_and_parent_dir(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "dir" / "test.db"
    manager = DatabaseManager(db_file)

    version = manager.initialize_schema()

    assert version == SCHEMA_VERSION
    assert db_file.is_file()

    with manager.connection() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"issuers", "nfce_documents", "nfce_items", "nfce_payments"}.issubset(tables)

        user_version = conn.execute("PRAGMA user_version").fetchone()[0]
        assert user_version == SCHEMA_VERSION


def test_initialize_schema_is_idempotent(tmp_path: Path) -> None:
    manager = DatabaseManager(tmp_path / "idempotent.db")
    assert manager.initialize_schema() == SCHEMA_VERSION
    assert manager.initialize_schema() == SCHEMA_VERSION


def test_foreign_keys_and_wal_enabled_on_disk(tmp_path: Path) -> None:
    manager = DatabaseManager(tmp_path / "wal.db")
    manager.initialize_schema()

    with manager.connection() as conn:
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert fk == 1
        assert jm.lower() == "wal"


def test_in_memory_database_works_and_enables_foreign_keys() -> None:
    manager = DatabaseManager(":memory:")
    assert manager.is_memory is True

    with manager.transaction() as conn:
        manager.apply_schema(conn)
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"issuers", "nfce_documents", "nfce_items", "nfce_payments"}.issubset(tables)


def test_database_path_reads_env_when_omitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_db = tmp_path / "env_configured.db"
    monkeypatch.setenv("DATABASE_PATH", str(env_db))

    manager = DatabaseManager()
    assert manager.db_path == str(env_db)
    manager.initialize_schema()
    assert env_db.is_file()


def test_transaction_commits_on_success_and_closes_connection(tmp_path: Path) -> None:
    manager = DatabaseManager(tmp_path / "commit.db")
    manager.initialize_schema()

    captured_conn: sqlite3.Connection | None = None
    with manager.transaction() as conn:
        captured_conn = conn
        conn.execute(
            """
            INSERT INTO issuers (cnpj, name, ie, address, field_provenance_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ("00000000000100", "EMITENTE TESTE", None, "RUA A", "{}", "2026-12-09T00:00:00", "2026-12-09T00:00:00"),
        )

    assert captured_conn is not None
    with pytest.raises(sqlite3.ProgrammingError):
        captured_conn.execute("SELECT 1")

    with manager.connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM issuers").fetchone()[0]
        assert count == 1


def test_transaction_rolls_back_on_exception_and_closes_connection(tmp_path: Path) -> None:
    manager = DatabaseManager(tmp_path / "rollback.db")
    manager.initialize_schema()

    captured_conn: sqlite3.Connection | None = None
    with pytest.raises(RuntimeError, match="falha simulada"):
        with manager.transaction() as conn:
            captured_conn = conn
            conn.execute(
                """
                INSERT INTO issuers (cnpj, name, ie, address, field_provenance_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("00000000000100", "EMITENTE ROLLBACK", None, "RUA B", "{}", "2026-12-09T00:00:00", "2026-12-09T00:00:00"),
            )
            raise RuntimeError("falha simulada")

    assert captured_conn is not None
    with pytest.raises(sqlite3.ProgrammingError):
        captured_conn.execute("SELECT 1")

    with manager.connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM issuers").fetchone()[0]
        assert count == 0


def test_referential_integrity_cascade_and_restrict(tmp_path: Path) -> None:
    manager = DatabaseManager(tmp_path / "fk.db")
    manager.initialize_schema()

    # Inserção de item para document_id inexistente deve falhar
    with pytest.raises(sqlite3.IntegrityError):
        with manager.transaction() as conn:
            conn.execute(
                """
                INSERT INTO nfce_items (document_id, description, field_provenance_json)
                VALUES (?, ?, ?)
                """,
                (999, "ITEM ORFAO", "{}"),
            )

    # Inserir emitente, documento, item e pagamento
    with manager.transaction() as conn:
        cur = conn.execute(
            """
            INSERT INTO issuers (cnpj, name, ie, address, field_provenance_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ("00000000000100", "MERCADO", None, "RUA C", "{}", "2026-12-09T00:00:00", "2026-12-09T00:00:00"),
        )
        issuer_id = cur.lastrowid

        doc_cur = conn.execute(
            """
            INSERT INTO nfce_documents (
                access_key, issuer_id, consultation_status,
                field_provenance_json, missing_fields_json, warnings_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ("4" * 44, issuer_id, "success", "{}", "[]", "[]", "2026-12-09T00:00:00"),
        )
        doc_id = doc_cur.lastrowid

        conn.execute(
            "INSERT INTO nfce_items (document_id, description, field_provenance_json) VALUES (?, ?, ?)",
            (doc_id, "ARROZ", "{}"),
        )
        conn.execute(
            "INSERT INTO nfce_payments (document_id, method, amount, field_provenance_json) VALUES (?, ?, ?, ?)",
            (doc_id, "PIX", "10.00", "{}"),
        )

    # ON DELETE RESTRICT bloqueia exclusão de emitente referenciado
    with pytest.raises(sqlite3.IntegrityError):
        with manager.transaction() as conn:
            conn.execute("DELETE FROM issuers WHERE id = ?", (issuer_id,))

    # ON DELETE CASCADE remove itens e pagamentos ao excluir o documento
    with manager.transaction() as conn:
        conn.execute("DELETE FROM nfce_documents WHERE id = ?", (doc_id,))

    with manager.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM nfce_items").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM nfce_payments").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM issuers").fetchone()[0] == 1


def test_successive_connections_work_reliably(tmp_path: Path) -> None:
    manager = DatabaseManager(tmp_path / "reuse.db")
    manager.initialize_schema()

    for i in range(5):
        with manager.transaction() as conn:
            conn.execute(
                """
                INSERT INTO nfce_documents (
                    access_key, consultation_status,
                    field_provenance_json, missing_fields_json, warnings_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (f"{i:044d}", "success", "{}", "[]", "[]", "2026-12-09T00:00:00"),
            )

    with manager.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM nfce_documents").fetchone()[0] == 5


@pytest.mark.parametrize(
    "bad_timeout",
    [0, -1, -0.5, True, False, "10", float("nan"), float("inf"), float("-inf")],
)
def test_invalid_timeout_is_rejected(tmp_path: Path, bad_timeout: object) -> None:
    with pytest.raises(ValueError):
        DatabaseManager(tmp_path / "t.db", timeout=bad_timeout)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_version", [2, 99])
def test_schema_version_higher_than_supported_raises_without_downgrading(
    tmp_path: Path,
    bad_version: int,
) -> None:
    db_file = tmp_path / "future.db"
    manager = DatabaseManager(db_file)
    with manager.transaction() as conn:
        conn.execute(f"PRAGMA user_version = {bad_version}")

    with pytest.raises(SchemaVersionError):
        manager.initialize_schema()

    with manager.connection() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == bad_version


def test_schema_version_lower_nonzero_raises_without_overwriting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "old.db"
    manager = DatabaseManager(db_file)
    with manager.transaction() as conn:
        conn.execute("PRAGMA user_version = 1")

    monkeypatch.setattr("src.repositories.database.SCHEMA_VERSION", 2)
    with pytest.raises(SchemaVersionError):
        manager.initialize_schema()

    with manager.connection() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1


def test_open_connection_closes_conn_when_pragma_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_conn = MagicMock()
    fake_conn.execute.side_effect = sqlite3.OperationalError("pragma failed")
    monkeypatch.setattr("src.repositories.database.sqlite3.connect", lambda *a, **kw: fake_conn)

    manager = DatabaseManager(tmp_path / "fail_open.db")
    with pytest.raises(sqlite3.OperationalError, match="pragma failed"):
        with manager.connection():
            pass

    fake_conn.close.assert_called_once()


def test_transaction_rollback_failure_preserves_original_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_conn = MagicMock()
    fake_conn.in_transaction = True

    def execute_side_effect(sql: str, *args: object) -> MagicMock:
        if sql == "ROLLBACK":
            raise sqlite3.OperationalError("rollback failed")
        return MagicMock()

    fake_conn.execute.side_effect = execute_side_effect
    monkeypatch.setattr("src.repositories.database.sqlite3.connect", lambda *a, **kw: fake_conn)

    manager = DatabaseManager(tmp_path / "fail_rb.db")
    with pytest.raises(ValueError, match="erro original"):
        with manager.transaction():
            raise ValueError("erro original")

    fake_conn.close.assert_called_once()


def test_nested_transaction_is_rejected(tmp_path: Path) -> None:
    manager = DatabaseManager(tmp_path / "nested_tx.db")
    manager.initialize_schema()

    with pytest.raises(sqlite3.OperationalError):
        with manager.transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")


def test_schema_indexes_and_text_columns_for_monetary_values(tmp_path: Path) -> None:
    manager = DatabaseManager(tmp_path / "schema_meta.db")
    manager.initialize_schema()

    with manager.connection() as conn:
        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert {
            "idx_nfce_documents_issued_at",
            "idx_nfce_documents_issuer_id",
            "idx_nfce_items_document_id",
            "idx_nfce_items_description",
            "idx_nfce_payments_document_id",
        }.issubset(indexes)

        for table, cols in (
            ("nfce_documents", ("subtotal_amount", "discount_amount", "total_amount")),
            ("nfce_items", ("quantity", "unit_price", "total_price", "discount_amount")),
            ("nfce_payments", ("amount",)),
        ):
            info = {
                row["name"]: row["type"].upper()
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col in cols:
                assert info[col] == "TEXT"


def test_concurrent_write_respects_busy_timeout_without_corruption(tmp_path: Path) -> None:
    db_file = tmp_path / "concurrent.db"
    manager_fast = DatabaseManager(db_file, timeout=0.05)
    manager_fast.initialize_schema()

    with manager_fast.transaction() as conn1:
        conn1.execute(
            """
            INSERT INTO nfce_documents (
                access_key, consultation_status,
                field_provenance_json, missing_fields_json, warnings_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("1" * 44, "success", "{}", "[]", "[]", "2026-12-09T00:00:00"),
        )
        with pytest.raises(sqlite3.OperationalError):
            with manager_fast.transaction() as conn2:
                conn2.execute("SELECT 1")

    with manager_fast.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM nfce_documents").fetchone()[0] == 1
