from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from src.models.nutrition import (
    NutritionMatchStatus,
    NutritionOverview,
    NutritionProfile,
    NutritionReferenceBasis,
    NutritionSource,
)
from src.repositories.database import SCHEMA_VERSION, DatabaseManager
from src.repositories.nutrition_repository import NutritionRepository


def _make_profile(
    *,
    canonical_key: str = "gtin:7891000100103",
    source: NutritionSource = NutritionSource.OPEN_FOOD_FACTS,
    status: NutritionMatchStatus = NutritionMatchStatus.MATCHED,
    nova_group: int | None = 4,
    nutriscore_grade: str | None = "D",
    reference_basis: NutritionReferenceBasis | None = NutritionReferenceBasis.PER_100G,
    nutriments: tuple[tuple[str, Decimal], ...] = (
        ("energy_kcal", Decimal("450.5")),
        ("sugars_g", Decimal("12.34")),
        ("sodium_mg", Decimal("320")),
    ),
) -> NutritionProfile:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    return NutritionProfile(
        canonical_key=canonical_key,
        source=source,
        source_product_id="7891000100103",
        match_method="gtin_exact",
        status=status,
        source_version="off-v2",
        nova_group=nova_group,
        nutriscore_grade=nutriscore_grade,
        reference_basis=reference_basis,
        nutriments=nutriments,
        fetched_at=now,
        updated_at=now,
    )


def test_nutrition_models_immutability_and_invariants() -> None:
    prof = _make_profile()
    with pytest.raises(AttributeError):
        prof.nova_group = 1  # type: ignore[misc]

    assert prof.nutriments_dict["sugars_g"] == Decimal("12.34")

    # NOVA inválido (0, 5, bool)
    for bad_nova in (0, 5, True):
        with pytest.raises((ValueError, TypeError)):
            _make_profile(nova_group=bad_nova)  # type: ignore[arg-type]

    # Nutri-Score inválido
    with pytest.raises(ValueError):
        _make_profile(nutriscore_grade="F")

    # Float rejeitado em nutriments
    with pytest.raises(TypeError):
        _make_profile(nutriments=(("sugars_g", 12.34),))  # type: ignore[arg-type]

    # Distinção 100g vs 100ml e TACO sem NOVA/Nutri-Score
    taco_prof = _make_profile(
        canonical_key="taco:v4:banana_prata",
        source=NutritionSource.TACO,
        nova_group=None,
        nutriscore_grade=None,
        reference_basis=NutritionReferenceBasis.PER_100ML,
        nutriments=(),
    )
    assert taco_prof.reference_basis is NutritionReferenceBasis.PER_100ML
    assert taco_prof.nova_group is None
    assert taco_prof.nutriscore_grade is None

    # NutritionOverview invariante
    with pytest.raises(ValueError):
        NutritionOverview(
            total_food_items_count=5,
            matched_items_count=1,
            partial_data_items_count=1,
            ambiguous_items_count=1,
            not_found_items_count=1,
            unavailable_items_count=0,  # soma 4 != 5
        )


def test_schema_v4_migration_and_constraints(tmp_path: Path) -> None:
    db_path = tmp_path / "nutrition_v4.db"
    mgr = DatabaseManager(db_path)
    assert SCHEMA_VERSION == 4
    assert mgr.initialize_schema() == 4
    # Idempotente
    assert mgr.initialize_schema() == 4

    with mgr.connection() as conn:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 4
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO product_nutrition_cache (
                    canonical_key, source, match_method, status, nutriments_json, fetched_at, updated_at
                ) VALUES ('gtin:1', 'invalid_source', 'gtin', 'matched', '{}', '2026-12-13', '2026-12-13')
                """
            )


def test_nutrition_repository_upsert_isolation_decimal_and_rollback(tmp_path: Path) -> None:
    db_path = tmp_path / "nutrition_repo.db"
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    p_off = _make_profile(source=NutritionSource.OPEN_FOOD_FACTS)
    p_taco = _make_profile(
        source=NutritionSource.TACO,
        nova_group=None,
        nutriscore_grade=None,
        nutriments=(("fiber_g", Decimal("2.6")),),
    )

    with mgr.transaction() as conn:
        repo = NutritionRepository(conn)
        repo.upsert(p_off)
        repo.upsert(p_taco)

        # Atualiza OFF sem afetar TACO
        p_off_updated = _make_profile(
            source=NutritionSource.OPEN_FOOD_FACTS,
            nova_group=3,
            nutriscore_grade="C",
            nutriments=(("sugars_g", Decimal("5.125")),),
        )
        repo.upsert(p_off_updated)

        loaded_off = repo.get_by_key_and_source(
            canonical_key="gtin:7891000100103",
            source=NutritionSource.OPEN_FOOD_FACTS,
        )
        loaded_taco = repo.get_by_key_and_source(
            canonical_key="gtin:7891000100103",
            source=NutritionSource.TACO,
        )
        assert loaded_off is not None
        assert loaded_off.nova_group == 3
        assert loaded_off.nutriments_dict["sugars_g"] == Decimal("5.125")
        assert loaded_taco is not None
        assert loaded_taco.nutriments_dict["fiber_g"] == Decimal("2.6")
        assert len(repo.list_by_canonical_key("gtin:7891000100103")) == 2

    # Rollback em falha transacional
    with pytest.raises(RuntimeError, match="abort"):
        with mgr.transaction() as conn:
            repo = NutritionRepository(conn)
            repo.upsert(_make_profile(canonical_key="gtin:99999999"))
            raise RuntimeError("abort")

    with mgr.connection() as conn:
        assert (
            NutritionRepository(conn).get_by_key_and_source(
                canonical_key="gtin:99999999",
                source=NutritionSource.OPEN_FOOD_FACTS,
            )
            is None
        )
