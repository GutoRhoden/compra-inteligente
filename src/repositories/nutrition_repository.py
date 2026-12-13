"""Repositório SQLite para cache e procedência de perfis nutricionais."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from decimal import Decimal, InvalidOperation

from src.models.nutrition import (
    NutritionMatchStatus,
    NutritionProfile,
    NutritionReferenceBasis,
    NutritionSource,
)


class NutritionRepository:
    """Opera exclusivamente sobre uma `sqlite3.Connection` aberta externamente."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        if not isinstance(conn, sqlite3.Connection):
            raise TypeError("conn deve ser uma instância de sqlite3.Connection.")
        self._conn = conn

    @staticmethod
    def _serialize_nutriments(nutriments: tuple[tuple[str, Decimal], ...]) -> str:
        return json.dumps({k: str(v) for k, v in nutriments}, ensure_ascii=False)

    @staticmethod
    def _deserialize_nutriments(raw_json: str) -> tuple[tuple[str, Decimal], ...]:
        parsed = json.loads(raw_json)
        if not isinstance(parsed, dict):
            raise ValueError("nutriments_json corrompido no banco.")
        items: list[tuple[str, Decimal]] = []
        for k, v in parsed.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("nutriments_json deve mapear str para str Decimal.")
            try:
                items.append((k, Decimal(v)))
            except InvalidOperation as exc:
                raise ValueError(f"Valor Decimal inválido em nutriments_json: {v!r}") from exc
        return tuple(items)

    @classmethod
    def _row_to_profile(cls, row: sqlite3.Row) -> NutritionProfile:
        raw_basis = row["reference_basis"]
        return NutritionProfile(
            canonical_key=row["canonical_key"],
            source=NutritionSource(row["source"]),
            source_product_id=row["source_product_id"],
            match_method=row["match_method"],
            status=NutritionMatchStatus(row["status"]),
            source_version=row["source_version"],
            nova_group=row["nova_group"],
            nutriscore_grade=row["nutriscore_grade"],
            reference_basis=(
                NutritionReferenceBasis(raw_basis) if raw_basis is not None else None
            ),
            nutriments=cls._deserialize_nutriments(row["nutriments_json"]),
            fetched_at=datetime.fromisoformat(row["fetched_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def upsert(self, profile: NutritionProfile) -> NutritionProfile:
        if not isinstance(profile, NutritionProfile):
            raise TypeError("profile deve ser uma instância de NutritionProfile.")

        nutriments_json = self._serialize_nutriments(profile.nutriments)
        basis_val = (
            profile.reference_basis.value if profile.reference_basis is not None else None
        )

        self._conn.execute(
            """
            INSERT INTO product_nutrition_cache (
                canonical_key,
                source,
                source_product_id,
                match_method,
                status,
                source_version,
                nova_group,
                nutriscore_grade,
                nutriments_json,
                reference_basis,
                fetched_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(canonical_key, source) DO UPDATE SET
                source_product_id = excluded.source_product_id,
                match_method = excluded.match_method,
                status = excluded.status,
                source_version = excluded.source_version,
                nova_group = excluded.nova_group,
                nutriscore_grade = excluded.nutriscore_grade,
                nutriments_json = excluded.nutriments_json,
                reference_basis = excluded.reference_basis,
                fetched_at = excluded.fetched_at,
                updated_at = excluded.updated_at
            """,
            (
                profile.canonical_key,
                profile.source.value,
                profile.source_product_id,
                profile.match_method,
                profile.status.value,
                profile.source_version,
                profile.nova_group,
                profile.nutriscore_grade,
                nutriments_json,
                basis_val,
                profile.fetched_at.isoformat(),
                profile.updated_at.isoformat(),
            ),
        )
        saved = self.get_by_key_and_source(
            canonical_key=profile.canonical_key,
            source=profile.source,
        )
        assert saved is not None
        return saved

    def get_by_key_and_source(
        self,
        *,
        canonical_key: str,
        source: NutritionSource,
    ) -> NutritionProfile | None:
        if not isinstance(canonical_key, str) or not canonical_key.strip():
            raise ValueError("canonical_key deve ser string não vazia.")
        if not isinstance(source, NutritionSource):
            raise TypeError("source deve ser NutritionSource.")

        row = self._conn.execute(
            """
            SELECT * FROM product_nutrition_cache
            WHERE canonical_key = ? AND source = ?
            """,
            (canonical_key, source.value),
        ).fetchone()
        return self._row_to_profile(row) if row is not None else None

    def list_by_canonical_key(self, canonical_key: str) -> list[NutritionProfile]:
        if not isinstance(canonical_key, str) or not canonical_key.strip():
            raise ValueError("canonical_key deve ser string não vazia.")
        rows = self._conn.execute(
            """
            SELECT * FROM product_nutrition_cache
            WHERE canonical_key = ?
            ORDER BY source ASC
            """,
            (canonical_key,),
        ).fetchall()
        return [self._row_to_profile(r) for r in rows]

    def list_all(self, *, limit: int = 100, offset: int = 0) -> list[NutritionProfile]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit deve ser inteiro positivo.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset deve ser inteiro não negativo.")
        rows = self._conn.execute(
            """
            SELECT * FROM product_nutrition_cache
            ORDER BY id ASC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        return [self._row_to_profile(r) for r in rows]
