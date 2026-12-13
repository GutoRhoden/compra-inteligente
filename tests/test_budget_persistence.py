from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from src.models.product_categorization import ProductCategory
from src.repositories.budget_repository import BudgetRepository
from src.repositories.database import SCHEMA_VERSION, DatabaseManager, SchemaVersionError


def test_schema_v3_migration_from_v2_and_unique_constraints(tmp_path: Path) -> None:
    db_path = tmp_path / "budget_migration.db"
    mgr = DatabaseManager(db_path)

    # Simula banco v2 existente
    with mgr.transaction() as conn:
        conn.execute("PRAGMA user_version = 0")
    mgr.initialize_schema()
    assert SCHEMA_VERSION == 4

    with mgr.connection() as conn:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 4

    # Upsert geral e por categoria
    with mgr.transaction() as conn:
        repo = BudgetRepository(conn)
        b_gen = repo.upsert_budget(year=2026, month=12, amount_limit=Decimal("1500.00"))
        assert b_gen.category is None
        assert b_gen.amount_limit == Decimal("1500.00")

        # Atualiza mesmo mês geral sem duplicar
        b_gen_2 = repo.upsert_budget(year=2026, month=12, amount_limit=Decimal("1800.00"))
        assert b_gen_2.budget_id == b_gen.budget_id
        assert b_gen_2.amount_limit == Decimal("1800.00")

        # Por categoria
        b_cat = repo.upsert_budget(
            year=2026,
            month=12,
            amount_limit=Decimal("400.00"),
            category=ProductCategory.HORTIFRUTI,
        )
        assert b_cat.category is ProductCategory.HORTIFRUTI

        listed = repo.list_budgets_for_month(year=2026, month=12)
        assert len(listed) == 2

        # Garante índice único parcial impedindo duplicidade via SQL direto
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO budgets (year, month, category, amount_limit, created_at, updated_at)
                VALUES (2026, 12, NULL, '500.00', '2026-12-01T00:00:00', '2026-12-01T00:00:00')
                """
            )


def test_budget_transaction_rollback_on_error(tmp_path: Path) -> None:
    db_path = tmp_path / "budget_rollback.db"
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    with pytest.raises(RuntimeError, match="rollback"):
        with mgr.transaction() as conn:
            repo = BudgetRepository(conn)
            repo.upsert_budget(year=2026, month=12, amount_limit=Decimal("1000.00"))
            raise RuntimeError("rollback")

    with mgr.connection() as conn:
        repo = BudgetRepository(conn)
        assert repo.get_budget(year=2026, month=12) is None
