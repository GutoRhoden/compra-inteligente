"""Serviço determinístico de análise nutricional e qualidade alimentar em `Decimal` puro.

Consome exclusivamente itens fiscais, categorizações e perfis nutricionais já
persistidos/fornecidos, sem chamadas HTTP, sem Gemini e sem estimativas de peso
para produtos vendidos por unidade (`UN`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from src.models.nfce_document import NFCeItem
from src.models.nutrition import (
    NutritionMatchStatus,
    NutritionOverview,
    NutritionProfile,
    NutritionReferenceBasis,
)
from src.models.product_analysis import validate_gtin
from src.models.product_categorization import (
    CategorizationStatus,
    ProductCategorizationResult,
    ProductCategory,
)
from src.services.deterministic_categorizer import normalize_fiscal_description

_PERCENT_QUANT = Decimal("0.01")
_ZERO_MONEY = Decimal("0.00")
_ZERO_PERCENT = Decimal("0.00")

FOOD_CATEGORIES: frozenset[ProductCategory] = frozenset(
    {
        ProductCategory.HORTIFRUTI,
        ProductCategory.CARNES_E_PROTEINAS,
        ProductCategory.LATICINIOS,
        ProductCategory.CEREAIS_E_GRAOS,
        ProductCategory.BEBIDAS,
        ProductCategory.PRODUTOS_INDUSTRIALIZADOS,
    }
)

_STATUS_PRIORITY: dict[NutritionMatchStatus, int] = {
    NutritionMatchStatus.MATCHED: 0,
    NutritionMatchStatus.PARTIAL_DATA: 1,
    NutritionMatchStatus.AMBIGUOUS: 2,
    NutritionMatchStatus.NOT_FOUND: 3,
    NutritionMatchStatus.UNAVAILABLE: 4,
}


@dataclass(frozen=True, slots=True)
class NovaGroupSummary:
    """Distribuição de itens e gastos confirmados por grupo NOVA (1 a 4)."""

    nova_group: int
    items_count: int
    percentage_of_nova_classified: Decimal
    confirmed_spend_amount: Decimal
    confirmed_spend_items_count: int


@dataclass(frozen=True, slots=True)
class NutriScoreSummary:
    """Distribuição de itens e gastos confirmados por Nutri-Score (A a E)."""

    grade: str
    items_count: int
    percentage_of_scored: Decimal
    confirmed_spend_amount: Decimal
    confirmed_spend_items_count: int


@dataclass(frozen=True, slots=True)
class NutrientAcquisitionEstimate:
    """Estimativa de composição nutricional adquirida em base compatível (`100g` ou `100ml`)."""

    nutrient_key: str
    reference_basis: NutritionReferenceBasis
    estimated_total_amount: Decimal
    included_items_count: int
    excluded_incompatible_unit_count: int
    excluded_missing_nutrient_count: int


@dataclass(frozen=True, slots=True)
class NutritionAnalysisResult:
    """Resultado consolidado e rastreável da análise nutricional determinística."""

    overview: NutritionOverview
    coverage_percentage: Decimal
    nova_distribution: tuple[NovaGroupSummary, ...]
    nutriscore_distribution: tuple[NutriScoreSummary, ...]
    nutrient_estimates: tuple[NutrientAcquisitionEstimate, ...]


def _convert_to_base_units(
    *,
    quantity: Decimal | None,
    unit: str | None,
    basis: NutritionReferenceBasis | None,
) -> Decimal | None:
    """Converte quantidade fiscal para gramas (`100g`) ou mililitros (`100ml`) quando compatível."""
    if quantity is None or basis is None or not isinstance(unit, str):
        return None
    norm_unit = unit.strip().upper()
    if basis is NutritionReferenceBasis.PER_100G:
        if norm_unit == "KG":
            return quantity * Decimal("1000")
        if norm_unit == "G":
            return quantity
        return None
    if basis is NutritionReferenceBasis.PER_100ML:
        if norm_unit == "L":
            return quantity * Decimal("1000")
        if norm_unit == "ML":
            return quantity
        return None
    return None


def _select_best_profile(profiles: Sequence[NutritionProfile]) -> NutritionProfile | None:
    if not profiles:
        return None
    return min(
        profiles,
        key=lambda p: (_STATUS_PRIORITY.get(p.status, 99), p.source.value),
    )


class NutritionAnalysisService:
    """Calcula indicadores nutricionais determinísticos sem chamadas externas."""

    def analyze_items(
        self,
        entries: Sequence[tuple[NFCeItem, ProductCategorizationResult | None]],
        profiles_by_key: Mapping[str, Sequence[NutritionProfile]],
    ) -> NutritionAnalysisResult:
        """Analisa itens alimentícios elegíveis usando perfis nutricionais em cache."""
        total_food = 0
        matched_cnt = 0
        partial_cnt = 0
        ambiguous_cnt = 0
        not_found_cnt = 0
        unavailable_cnt = 0

        nova_counts: dict[int, int] = {}
        nova_spend: dict[int, Decimal] = {}
        nova_spend_cnt: dict[int, int] = {}

        score_counts: dict[str, int] = {}
        score_spend: dict[str, Decimal] = {}
        score_spend_cnt: dict[str, int] = {}

        # (nutrient_key, basis) -> [total, included, excl_unit, excl_missing]
        nutrient_acc: dict[tuple[str, NutritionReferenceBasis], list[Decimal | int]] = {}
        observed_bases: set[NutritionReferenceBasis] = set()
        observed_nutrients: set[str] = set()
        eligible_profiles: list[tuple[NFCeItem, NutritionProfile]] = []

        for item, cat_res in entries:
            if (
                cat_res is None
                or cat_res.status is not CategorizationStatus.CLASSIFIED
                or cat_res.category not in FOOD_CATEGORIES
            ):
                continue

            total_food += 1

            candidates: list[NutritionProfile] = []
            valid_gtin = validate_gtin(item.ean)
            if valid_gtin is not None:
                candidates.extend(profiles_by_key.get(f"gtin:{valid_gtin}", ()))
            norm_desc = normalize_fiscal_description(item.description).normalized
            if norm_desc:
                candidates.extend(profiles_by_key.get(f"desc:{norm_desc}", ()))

            profile = _select_best_profile(candidates)
            if profile is None:
                not_found_cnt += 1
                continue

            if profile.status is NutritionMatchStatus.MATCHED:
                matched_cnt += 1
            elif profile.status is NutritionMatchStatus.PARTIAL_DATA:
                partial_cnt += 1
            elif profile.status is NutritionMatchStatus.AMBIGUOUS:
                ambiguous_cnt += 1
                continue
            elif profile.status is NutritionMatchStatus.UNAVAILABLE:
                unavailable_cnt += 1
                continue
            else:
                not_found_cnt += 1
                continue

            if profile.nova_group is not None:
                g = profile.nova_group
                nova_counts[g] = nova_counts.get(g, 0) + 1
                if item.total_price is not None:
                    nova_spend[g] = nova_spend.get(g, _ZERO_MONEY) + item.total_price
                    nova_spend_cnt[g] = nova_spend_cnt.get(g, 0) + 1

            if profile.nutriscore_grade is not None:
                s = profile.nutriscore_grade
                score_counts[s] = score_counts.get(s, 0) + 1
                if item.total_price is not None:
                    score_spend[s] = score_spend.get(s, _ZERO_MONEY) + item.total_price
                    score_spend_cnt[s] = score_spend_cnt.get(s, 0) + 1

            if profile.reference_basis is not None:
                observed_bases.add(profile.reference_basis)
                for n_key, _ in profile.nutriments:
                    observed_nutrients.add(n_key)
                eligible_profiles.append((item, profile))

        for item, profile in eligible_profiles:
            basis = profile.reference_basis
            assert basis is not None
            base_qty = _convert_to_base_units(
                quantity=item.quantity,
                unit=item.unit,
                basis=basis,
            )
            nutriments_map = profile.nutriments_dict
            for n_key in observed_nutrients:
                acc_key = (n_key, basis)
                if acc_key not in nutrient_acc:
                    nutrient_acc[acc_key] = [Decimal("0"), 0, 0, 0]
                bucket = nutrient_acc[acc_key]
                if base_qty is None:
                    bucket[2] = int(bucket[2]) + 1
                elif n_key not in nutriments_map:
                    bucket[3] = int(bucket[3]) + 1
                else:
                    factor = base_qty / Decimal("100")
                    bucket[0] = Decimal(bucket[0]) + (nutriments_map[n_key] * factor)
                    bucket[1] = int(bucket[1]) + 1

        covered = matched_cnt + partial_cnt
        coverage_pct = (
            (Decimal(covered) * Decimal("100") / Decimal(total_food)).quantize(
                _PERCENT_QUANT, rounding=ROUND_HALF_UP
            )
            if total_food > 0
            else _ZERO_PERCENT
        )

        total_nova = sum(nova_counts.values())
        nova_dist = tuple(
            NovaGroupSummary(
                nova_group=g,
                items_count=nova_counts[g],
                percentage_of_nova_classified=(
                    (Decimal(nova_counts[g]) * Decimal("100") / Decimal(total_nova)).quantize(
                        _PERCENT_QUANT, rounding=ROUND_HALF_UP
                    )
                    if total_nova > 0
                    else _ZERO_PERCENT
                ),
                confirmed_spend_amount=nova_spend.get(g, _ZERO_MONEY),
                confirmed_spend_items_count=nova_spend_cnt.get(g, 0),
            )
            for g in sorted(nova_counts.keys())
        )

        total_scored = sum(score_counts.values())
        score_dist = tuple(
            NutriScoreSummary(
                grade=s,
                items_count=score_counts[s],
                percentage_of_scored=(
                    (Decimal(score_counts[s]) * Decimal("100") / Decimal(total_scored)).quantize(
                        _PERCENT_QUANT, rounding=ROUND_HALF_UP
                    )
                    if total_scored > 0
                    else _ZERO_PERCENT
                ),
                confirmed_spend_amount=score_spend.get(s, _ZERO_MONEY),
                confirmed_spend_items_count=score_spend_cnt.get(s, 0),
            )
            for s in sorted(score_counts.keys())
        )

        estimates = tuple(
            NutrientAcquisitionEstimate(
                nutrient_key=n_key,
                reference_basis=basis,
                estimated_total_amount=Decimal(vals[0]),
                included_items_count=int(vals[1]),
                excluded_incompatible_unit_count=int(vals[2]),
                excluded_missing_nutrient_count=int(vals[3]),
            )
            for (n_key, basis), vals in sorted(
                nutrient_acc.items(), key=lambda kv: (kv[0][1].value, kv[0][0])
            )
            if int(vals[1]) > 0 or int(vals[2]) > 0
        )

        overview = NutritionOverview(
            total_food_items_count=total_food,
            matched_items_count=matched_cnt,
            partial_data_items_count=partial_cnt,
            ambiguous_items_count=ambiguous_cnt,
            not_found_items_count=not_found_cnt,
            unavailable_items_count=unavailable_cnt,
            nova_counts=tuple(sorted(nova_counts.items())),
            nutriscore_counts=tuple(sorted(score_counts.items())),
        )

        return NutritionAnalysisResult(
            overview=overview,
            coverage_percentage=coverage_pct,
            nova_distribution=nova_dist,
            nutriscore_distribution=score_dist,
            nutrient_estimates=estimates,
        )
