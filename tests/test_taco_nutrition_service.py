from __future__ import annotations

from decimal import Decimal

from src.models.nutrition import (
    NutritionMatchStatus,
    NutritionReferenceBasis,
    NutritionSource,
)
from src.services.taco_nutrition_service import TacoNutritionService


def test_taco_exact_alias_and_normalization_and_absent_nutrients() -> None:
    service = TacoNutritionService()

    res = service.lookup("Banana Prata!!")
    assert res.source is NutritionSource.TACO
    assert res.status is NutritionMatchStatus.MATCHED
    assert res.source_product_id == "taco-182"
    assert res.nova_group is None
    assert res.nutriscore_grade is None
    assert res.reference_basis is NutritionReferenceBasis.PER_100G
    assert res.nutriments_dict["energy_kcal"] == Decimal("98")
    assert res.nutriments_dict["fiber_g"] == Decimal("2.0")
    assert "sodium_mg" not in res.nutriments_dict

    leite = service.lookup("LEITE INTEGRAL")
    assert leite.status is NutritionMatchStatus.MATCHED
    assert leite.reference_basis is NutritionReferenceBasis.PER_100ML


def test_taco_ambiguous_and_not_found() -> None:
    service = TacoNutritionService()

    # "MACA" casa tanto com "MACA FUJI" quanto com "MACA GALA" -> AMBIGUOUS
    amb = service.lookup("MACA")
    assert amb.status is NutritionMatchStatus.AMBIGUOUS
    assert amb.nutriments == ()

    nf = service.lookup("DETERGENTE LIQUIDO 500ML")
    assert nf.status is NutritionMatchStatus.NOT_FOUND
    assert nf.nutriments == ()

    empty = service.lookup("---")
    assert empty.status is NutritionMatchStatus.NOT_FOUND
