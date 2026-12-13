"""Repositório SQLite para persistência e consulta de orçamentos mensais."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

from src.models.budget import (
    BudgetDefinition,
    validate_positive_decimal,
    validate_year_month,
)
from src.models.product_categorization import ProductCategory


class BudgetRepository:
    """Opera exclusivamente sobre uma `sqlite3.Connection` aberta externamente."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        if not isinstance(conn, sqlite3.Connection):
            raise TypeError("conn deve ser uma instância de sqlite3.Connection.")
        self._conn = conn

    @staticmethod
    def _row_to_budget(row: sqlite3.Row) -> BudgetDefinition:
        raw_cat = row["category"]
        category = ProductCategory(raw_cat) if raw_cat is not None else None
        try:
            limit_dec = Decimal(row["amount_limit"])
        except (InvalidOperation, TypeError) as exc:
            raise ValueError("Valor de amount_limit corrompido no banco.") from exc

        return BudgetDefinition(
            budget_id=int(row["id"]),
            year=int(row["year"]),
            month=int(row["month"]),
            category=category,
            amount_limit=limit_dec,
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def upsert_budget(
        self,
        *,
        year: int,
        month: int,
        amount_limit: Decimal,
        category: ProductCategory | None = None,
    ) -> BudgetDefinition:
        validate_year_month(year, month)
        if category is not None and not isinstance(category, ProductCategory):
            raise TypeError("category deve ser ProductCategory ou None.")
        validated_limit = validate_positive_decimal(amount_limit, field_name="amount_limit")

        now_iso = datetime.now(timezone.utc).isoformat()
        cat_value = category.value if category is not None else None

        existing = self.get_budget(year=year, month=month, category=category)
        if existing is None:
            cursor = self._conn.execute(
                """
                INSERT INTO budgets (year, month, category, amount_limit, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (year, month, cat_value, str(validated_limit), now_iso, now_iso),
            )
            row = self._conn.execute(
                "SELECT * FROM budgets WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        else:
            self._conn.execute(
                """
                UPDATE budgets
                SET amount_limit = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(validated_limit), now_iso, existing.budget_id),
            )
            row = self._conn.execute(
                "SELECT * FROM budgets WHERE id = ?",
                (existing.budget_id,),
            ).fetchone()

        assert row is not None
        return self._row_to_budget(row)

    def get_budget(
        self,
        *,
        year: int,
        month: int,
        category: ProductCategory | None = None,
    ) -> BudgetDefinition | None:
        validate_year_month(year, month)
        if category is not None and not isinstance(category, ProductCategory):
            raise TypeError("category deve ser ProductCategory ou None.")

        if category is None:
            row = self._conn.execute(
                "SELECT * FROM budgets WHERE year = ? AND month = ? AND category IS NULL",
                (year, month),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM budgets WHERE year = ? AND month = ? AND category = ?",
                (year, month, category.value),
            ).fetchone()

        return self._row_to_budget(row) if row is not None else None

    def list_budgets_for_month(self, *, year: int, month: int) -> list[BudgetDefinition]:
        validate_year_month(year, month)
        rows = self._conn.execute(
            """
            SELECT * FROM budgets
            WHERE year = ? AND month = ?
            ORDER BY CASE WHEN category IS NULL THEN 0 ELSE 1 END ASC, category ASC
            """,
            (year, month),
        ).fetchall()
        return [self._row_to_budget(r) for r in rows]
