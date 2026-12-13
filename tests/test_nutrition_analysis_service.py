from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from src.models.nfce_document import NFCeItem
from src.models.nutrition import (
    NutritionMatchStatus,
    NutritionProfile,
    NutritionReferenceBasis,
    NutritionSource,
)
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
    ProductCategory,
)
from src.services.nutrition_analysis_service import NutritionAnalysisService


def _cat(category: ProductCategory, status: CategorizationStatus = CategorizationStatus.CLASSIFIED) -> ProductCategorizationResult:
    if status is CategorizationStatus.CLASSIFIED:
        return ProductCategorizationResult(
            category=category,
            status=status,
            method=CategorizationMethod.DETERMINISTIC_RULE,
            confidence=ConfidenceLevel.HIGH,
            justification="Regra",
            classifier_version="1.0.0",
        )
    return ProductCategorizationResult(
        category=None,
        status=status,
        method=CategorizationMethod.NONE,
        confidence=ConfidenceLevel.LOW,
        justification=None,
        classifier_version="1.0.0",
    )


def _profile(
    *,
    key: str = "gtin:7891000100103",
    source: NutritionSource = NutritionSource.OPEN_FOOD_FACTS,
    status: NutritionMatchStatus = NutritionMatchStatus.MATCHED,
    nova: int | None = 4,
    score: str | None = "D",
    basis: NutritionReferenceBasis | None = NutritionReferenceBasis.PER_100G,
    nutriments: tuple[tuple[str, Decimal], ...] = (("sugars_g", Decimal("10.0")),),
) -> NutritionProfile:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    return NutritionProfile(
        canonical_key=key,
        source=source,
        source_product_id="123",
        match_method="gtin_exact",
        status=status,
        source_version="v3",
        nova_group=nova,
        nutriscore_grade=score,
        reference_basis=basis,
        nutriments=nutriments,
        fetched_at=now,
        updated_at=now,
    )


def test_empty_and_non_food_items_excluded_from_denominator() -> None:
    service = NutritionAnalysisService()
    entries = [
        (NFCeItem(description="DETERGENTE", total_price=Decimal("5.00")), _cat(ProductCategory.LIMPEZA)),
        (NFCeItem(description="SHAMPOO", total_price=Decimal("15.00")), _cat(ProductCategory.HIGIENE_PESSOAL)),
        (NFCeItem(description="SEM CATEGORIA", total_price=Decimal("10.00")), None),
    ]
    res = service.analyze_items(entries, {})
    assert res.overview.total_food_items_count == 0
    assert res.coverage_percentage == Decimal("0.00")
    assert res.nova_distribution == ()
    assert res.nutriscore_distribution == ()


def test_coverage_nova_nutriscore_and_deduplication_across_sources() -> None:
    service = NutritionAnalysisService()
    i1 = NFCeItem(description="BISCOITO", ean="7891000100103", quantity=Decimal("200"), unit="G", total_price=Decimal("8.00"))
    i2 = NFCeItem(description="BANANA", quantity=Decimal("1.5"), unit="KG", total_price=Decimal("9.00"))
    i3 = NFCeItem(description="ITEM AMBIGUO", total_price=Decimal("4.00"))

    entries = [
        (i1, _cat(ProductCategory.PRODUTOS_INDUSTRIALIZADOS)),
        (i2, _cat(ProductCategory.HORTIFRUTI)),
        (i3, _cat(ProductCategory.OUTROS)),  # OUTROS não entra
    ]
    # i1 possui 2 perfis (OFF MATCHED e TACO PARTIAL_DATA): deve escolher apenas 1 (sem dupla contagem)
    profiles = {
        "gtin:7891000100103": [
            _profile(source=NutritionSource.TACO, status=NutritionMatchStatus.PARTIAL_DATA, nova=None, score=None),
            _profile(source=NutritionSource.OPEN_FOOD_FACTS, status=NutritionMatchStatus.MATCHED, nova=4, score="D"),
        ],
        "desc:BANANA": [
            _profile(key="desc:BANANA", source=NutritionSource.TACO, status=NutritionMatchStatus.MATCHED, nova=1, score="A", nutriments=(("fiber_g", Decimal("2.0")),)),
        ],
    }

    res = service.analyze_items(entries, profiles)
    assert res.overview.total_food_items_count == 2
    assert res.overview.matched_items_count == 2
    assert res.coverage_percentage == Decimal("100.00")
    assert len(res.nova_distribution) == 2
    assert res.nova_distribution[0].nova_group == 1
    assert res.nova_distribution[0].confirmed_spend_amount == Decimal("9.00")
    assert res.nova_distribution[1].nova_group == 4
    assert res.nova_distribution[1].confirmed_spend_amount == Decimal("8.00")
    assert [s.grade for s in res.nutriscore_distribution] == ["A", "D"]


def test_unit_conversion_100g_100ml_and_un_exclusion() -> None:
    service = NutritionAnalysisService()
    i_kg = NFCeItem(description="ACUCAR", ean="7891000100103", quantity=Decimal("2"), unit="KG", total_price=Decimal("10.00"))
    i_l = NFCeItem(description="SUCO", ean="78910003", quantity=Decimal("1.5"), unit="L", total_price=Decimal("12.00"))
    i_un = NFCeItem(description="IOGURTE", quantity=Decimal("3"), unit="UN", total_price=Decimal("9.00"))

    entries = [
        (i_kg, _cat(ProductCategory.CEREAIS_E_GRAOS)),
        (i_l, _cat(ProductCategory.BEBIDAS)),
        (i_un, _cat(ProductCategory.LATICINIOS)),
    ]
    profiles = {
        "gtin:7891000100103": [_profile(basis=NutritionReferenceBasis.PER_100G, nutriments=(("sugars_g", Decimal("50.0")),))],
        "gtin:78910003": [_profile(key="gtin:78910003", basis=NutritionReferenceBasis.PER_100ML, nutriments=(("sugars_g", Decimal("10.0")),))],
        "desc:IOGURTE": [_profile(key="desc:IOGURTE", basis=NutritionReferenceBasis.PER_100G, nutriments=(("sugars_g", Decimal("5.0")),))],
    }

    res = service.analyze_items(entries, profiles)
    by_basis = {(e.nutrient_key, e.reference_basis): e for e in res.nutrient_estimates}

    # 2 KG = 2000g -> 20 * 50.0 = 1000.0g de açúcar; IOGURTE (UN) excluído da soma
    est_100g = by_basis[("sugars_g", NutritionReferenceBasis.PER_100G)]
    assert est_100g.estimated_total_amount == Decimal("1000.0")
    assert est_100g.included_items_count == 1
    assert est_100g.excluded_incompatible_unit_count == 1

    # 1.5 L = 1500ml -> 15 * 10.0 = 150.0g de açúcar
    est_100ml = by_basis[("sugars_g", NutritionReferenceBasis.PER_100ML)]
    assert est_100ml.estimated_total_amount == Decimal("150.0")
    assert est_100ml.included_items_count == 1
