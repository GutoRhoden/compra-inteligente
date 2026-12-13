"""Infraestrutura SQLite, gerenciamento de conexões, transações e schema do projeto."""

from __future__ import annotations

import math
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DEFAULT_DATABASE_PATH = "data/compra_inteligente.db"
DEFAULT_SQLITE_TIMEOUT: float = 30.0
SCHEMA_VERSION = 4


class SchemaVersionError(RuntimeError):
    """Erro lançado quando o banco possui versão de schema incompatível."""

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS issuers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cnpj TEXT UNIQUE,
        name TEXT,
        ie TEXT,
        address TEXT,
        field_provenance_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS nfce_documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        access_key TEXT NOT NULL UNIQUE CHECK(length(access_key) = 44),
        issuer_id INTEGER REFERENCES issuers(id) ON DELETE RESTRICT,
        environment TEXT,
        qr_version TEXT,
        number TEXT,
        series TEXT,
        issued_at TEXT,
        authorization_protocol TEXT,
        declared_items_count INTEGER CHECK(declared_items_count IS NULL OR declared_items_count >= 0),
        subtotal_amount TEXT,
        discount_amount TEXT,
        total_amount TEXT,
        consultation_status TEXT NOT NULL,
        source_url TEXT,
        field_provenance_json TEXT NOT NULL,
        missing_fields_json TEXT NOT NULL,
        warnings_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS nfce_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL REFERENCES nfce_documents(id) ON DELETE CASCADE,
        item_number INTEGER,
        description TEXT NOT NULL,
        code TEXT,
        ean TEXT,
        quantity TEXT,
        unit TEXT,
        unit_price TEXT,
        total_price TEXT,
        discount_amount TEXT,
        field_provenance_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS nfce_payments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL REFERENCES nfce_documents(id) ON DELETE CASCADE,
        method TEXT NOT NULL,
        amount TEXT,
        field_provenance_json TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_nfce_documents_issued_at ON nfce_documents(issued_at)",
    "CREATE INDEX IF NOT EXISTS idx_nfce_documents_issuer_id ON nfce_documents(issuer_id)",
    "CREATE INDEX IF NOT EXISTS idx_nfce_items_document_id ON nfce_items(document_id)",
    "CREATE INDEX IF NOT EXISTS idx_nfce_items_description ON nfce_items(description)",
    "CREATE INDEX IF NOT EXISTS idx_nfce_payments_document_id ON nfce_payments(document_id)",
)

_MIGRATION_2_TO_3_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS budgets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        year INTEGER NOT NULL CHECK (year BETWEEN 2000 AND 2100),
        month INTEGER NOT NULL CHECK (month BETWEEN 1 AND 12),
        category TEXT CHECK (
            category IS NULL OR category IN (
                'Hortifruti',
                'Carnes e proteínas',
                'Laticínios',
                'Cereais e grãos',
                'Bebidas',
                'Produtos industrializados',
                'Limpeza',
                'Higiene pessoal',
                'Outros'
            )
        ),
        amount_limit TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_budgets_general_unique ON budgets(year, month) WHERE category IS NULL",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_budgets_category_unique ON budgets(year, month, category) WHERE category IS NOT NULL",
)

_MIGRATION_3_TO_4_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS product_nutrition_cache (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        canonical_key TEXT NOT NULL CHECK (length(trim(canonical_key)) > 0),
        source TEXT NOT NULL CHECK (source IN ('open_food_facts', 'taco')),
        source_product_id TEXT,
        match_method TEXT NOT NULL CHECK (length(trim(match_method)) > 0),
        status TEXT NOT NULL CHECK (
            status IN ('matched', 'partial_data', 'ambiguous', 'not_found', 'unavailable')
        ),
        source_version TEXT,
        nova_group INTEGER CHECK (nova_group IS NULL OR (nova_group BETWEEN 1 AND 4)),
        nutriscore_grade TEXT CHECK (
            nutriscore_grade IS NULL OR nutriscore_grade IN ('A', 'B', 'C', 'D', 'E')
        ),
        nutriments_json TEXT NOT NULL,
        reference_basis TEXT CHECK (
            reference_basis IS NULL OR reference_basis IN ('100g', '100ml')
        ),
        fetched_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_nutrition_cache_key_source ON product_nutrition_cache(canonical_key, source)",
    "CREATE INDEX IF NOT EXISTS idx_nutrition_cache_status ON product_nutrition_cache(status)",
)

_MIGRATION_1_TO_2_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS item_categorizations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        item_id INTEGER NOT NULL UNIQUE REFERENCES nfce_items(id) ON DELETE CASCADE,
        category TEXT CHECK (
            category IS NULL OR category IN (
                'Hortifruti',
                'Carnes e proteínas',
                'Laticínios',
                'Cereais e grãos',
                'Bebidas',
                'Produtos industrializados',
                'Limpeza',
                'Higiene pessoal',
                'Outros'
            )
        ),
        status TEXT NOT NULL CHECK (
            status IN ('classified', 'ambiguous', 'unclassified', 'fallback_unavailable')
        ),
        method TEXT NOT NULL CHECK (
            method IN ('deterministic_rule', 'gemini_semantic', 'none')
        ),
        confidence TEXT NOT NULL CHECK (
            confidence IN ('high', 'medium', 'low')
        ),
        justification TEXT CHECK (
            justification IS NULL OR length(trim(justification)) > 0
        ),
        classifier_version TEXT NOT NULL CHECK (length(trim(classifier_version)) > 0),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        CHECK (
            (
                status = 'classified'
                AND category IS NOT NULL
                AND method IN ('deterministic_rule', 'gemini_semantic')
                AND confidence IN ('high', 'medium')
                AND justification IS NOT NULL
                AND length(trim(justification)) > 0
            )
            OR (
                status = 'ambiguous'
                AND category IS NULL
                AND method IN ('deterministic_rule', 'gemini_semantic')
                AND confidence = 'low'
                AND justification IS NOT NULL
                AND length(trim(justification)) > 0
            )
            OR (
                status = 'unclassified'
                AND category IS NULL
                AND method IN ('none', 'gemini_semantic')
                AND confidence = 'low'
            )
            OR (
                status = 'fallback_unavailable'
                AND category IS NULL
                AND method = 'none'
                AND confidence = 'low'
            )
        )
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_item_categorizations_category ON item_categorizations(category)",
    "CREATE INDEX IF NOT EXISTS idx_item_categorizations_status ON item_categorizations(status)",
)


class DatabaseManager:
    """Gerenciador de conexões, transações explícitas e schema SQLite."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        timeout: float = DEFAULT_SQLITE_TIMEOUT,
    ) -> None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("O timeout do SQLite deve ser um número finito e positivo.")

        resolved = db_path if db_path is not None else os.getenv("DATABASE_PATH", DEFAULT_DATABASE_PATH)
        if isinstance(resolved, Path):
            self._is_memory = False
            self._db_target = str(resolved)
            self._path: Path | None = resolved
        elif isinstance(resolved, str):
            stripped = resolved.strip()
            if not stripped:
                raise ValueError("O caminho do banco de dados não pode ser vazio.")
            self._is_memory = stripped == ":memory:"
            self._db_target = stripped
            self._path = None if self._is_memory else Path(stripped)
        else:
            raise TypeError("db_path deve ser str, Path ou None.")

        self._timeout = float(timeout)

    @property
    def db_path(self) -> str:
        """Retorna o destino configurado do banco (`:memory:` ou caminho em disco)."""
        return self._db_target

    @property
    def is_memory(self) -> bool:
        """Indica se o banco está configurado em memória."""
        return self._is_memory

    @property
    def timeout(self) -> float:
        """Timeout de espera por lock em segundos."""
        return self._timeout

    def _open_connection(self) -> sqlite3.Connection:
        if not self._is_memory and self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(
            self._db_target,
            timeout=self._timeout,
            isolation_level=None,
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            busy_ms = max(1, int(self._timeout * 1000))
            conn.execute(f"PRAGMA busy_timeout = {busy_ms}")
            if not self._is_memory:
                conn.execute("PRAGMA journal_mode = WAL")
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Fornece uma conexão SQLite configurada e garante seu fechamento ao sair."""
        conn = self._open_connection()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Abre conexão, inicia transação `BEGIN IMMEDIATE`, faz commit/rollback e fecha."""
        conn = self._open_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> int:
        """Cria tabelas e índices de forma idempotente e retorna `SCHEMA_VERSION`.

        Nota: com `:memory:`, cada conexão abre um banco em memória independente;
        use `apply_schema(conn)` dentro de `transaction()` ou `tmp_path` em testes.
        """
        with self.transaction() as conn:
            self.apply_schema(conn)
        return SCHEMA_VERSION

    @staticmethod
    def apply_schema(conn: sqlite3.Connection) -> None:
        """Aplica o schema v4 ou migra incrementalmente de v1/v2/v3 para v4."""
        current_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if current_version == SCHEMA_VERSION:
            return
        if current_version == 0:
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            for statement in _MIGRATION_1_TO_2_STATEMENTS:
                conn.execute(statement)
            for statement in _MIGRATION_2_TO_3_STATEMENTS:
                conn.execute(statement)
            for statement in _MIGRATION_3_TO_4_STATEMENTS:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return
        if current_version == 1:
            for statement in _MIGRATION_1_TO_2_STATEMENTS:
                conn.execute(statement)
            for statement in _MIGRATION_2_TO_3_STATEMENTS:
                conn.execute(statement)
            for statement in _MIGRATION_3_TO_4_STATEMENTS:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return
        if current_version == 2:
            for statement in _MIGRATION_2_TO_3_STATEMENTS:
                conn.execute(statement)
            for statement in _MIGRATION_3_TO_4_STATEMENTS:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return
        if current_version == 3:
            for statement in _MIGRATION_3_TO_4_STATEMENTS:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return
        raise SchemaVersionError(
            f"Versão de schema incompatível: encontrada {current_version}, "
            f"esperada 0, 1, 2, 3 ou {SCHEMA_VERSION}."
        )
