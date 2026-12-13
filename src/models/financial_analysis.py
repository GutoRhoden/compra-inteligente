"""Modelos de domínio imutáveis para análise financeira determinística de NFC-e.

Todos os valores monetários e percentuais utilizam exclusivamente `Decimal`
(sem `float`), com validação estrita de invariantes entre contagens e valores.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from src.models.product_categorization import ProductCategory


def _validate_non_negative_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"'{field_name}' deve ser int, recebeu {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


def _validate_non_negative_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    if value < Decimal("0"):
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


@dataclass(frozen=True, slots=True)
class FinancialOverview:
    """Visão geral fiscal de compras no período analisado."""

    documents_count: int
    confirmed_documents_count: int
    unconfirmed_documents_count: int
    total_confirmed_amount: Decimal
    average_ticket: Decimal | None

    def __post_init__(self) -> None:
        _validate_non_negative_int(self.documents_count, field_name="documents_count")
        _validate_non_negative_int(
            self.confirmed_documents_count,
            field_name="confirmed_documents_count",
        )
        _validate_non_negative_int(
            self.unconfirmed_documents_count,
            field_name="unconfirmed_documents_count",
        )
        if (
            self.confirmed_documents_count + self.unconfirmed_documents_count
            != self.documents_count
        ):
            raise ValueError(
                "confirmed_documents_count + unconfirmed_documents_count deve igualar documents_count."
            )

        _validate_non_negative_decimal(
            self.total_confirmed_amount,
            field_name="total_confirmed_amount",
        )

        if self.confirmed_documents_count == 0:
            if self.average_ticket is not None:
                raise ValueError(
                    "average_ticket deve ser None quando confirmed_documents_count == 0."
                )
            if self.total_confirmed_amount != Decimal("0"):
                raise ValueError(
                    "total_confirmed_amount deve ser zero quando confirmed_documents_count == 0."
                )
        else:
            if self.average_ticket is None:
                raise ValueError(
                    "average_ticket é obrigatório quando confirmed_documents_count > 0."
                )
            _validate_non_negative_decimal(
                self.average_ticket,
                field_name="average_ticket",
            )


@dataclass(frozen=True, slots=True)
class CategoryShare:
    """Participação financeira e quantitativa de uma categoria classificada."""

    category: ProductCategory
    total_amount: Decimal
    percentage_of_classified: Decimal
    confirmed_price_items_count: int
    unconfirmed_price_items_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.category, ProductCategory):
            raise TypeError("category deve ser uma instância de ProductCategory.")
        _validate_non_negative_decimal(self.total_amount, field_name="total_amount")
        pct = _validate_non_negative_decimal(
            self.percentage_of_classified,
            field_name="percentage_of_classified",
        )
        if pct > Decimal("100"):
            raise ValueError("percentage_of_classified não pode exceder 100.")
        _validate_non_negative_int(
            self.confirmed_price_items_count,
            field_name="confirmed_price_items_count",
        )
        _validate_non_negative_int(
            self.unconfirmed_price_items_count,
            field_name="unconfirmed_price_items_count",
        )
        if self.confirmed_price_items_count == 0 and self.total_amount != Decimal("0"):
            raise ValueError(
                "total_amount deve ser zero quando confirmed_price_items_count == 0."
            )


@dataclass(frozen=True, slots=True)
class FinancialAnalysisResult:
    """Resultado consolidado da análise financeira básica de um período."""

    overview: FinancialOverview
    total_classified_amount: Decimal
    category_shares: tuple[CategoryShare, ...]
    ambiguous_amount: Decimal
    unclassified_amount: Decimal
    fallback_unavailable_amount: Decimal
    uncategorized_amount: Decimal
    classified_confirmed_price_count: int
    classified_unconfirmed_price_count: int
    ambiguous_confirmed_price_count: int
    ambiguous_unconfirmed_price_count: int
    unclassified_confirmed_price_count: int
    unclassified_unconfirmed_price_count: int
    fallback_unavailable_confirmed_price_count: int
    fallback_unavailable_unconfirmed_price_count: int
    uncategorized_confirmed_price_count: int
    uncategorized_unconfirmed_price_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.overview, FinancialOverview):
            raise TypeError("overview deve ser uma instância de FinancialOverview.")
        _validate_non_negative_decimal(
            self.total_classified_amount,
            field_name="total_classified_amount",
        )
        if not isinstance(self.category_shares, tuple):
            raise TypeError("category_shares deve ser uma tupla de CategoryShare.")
        for share in self.category_shares:
            if not isinstance(share, CategoryShare):
                raise TypeError("Todos os elementos de category_shares devem ser CategoryShare.")

        _validate_non_negative_decimal(self.ambiguous_amount, field_name="ambiguous_amount")
        _validate_non_negative_decimal(
            self.unclassified_amount,
            field_name="unclassified_amount",
        )
        _validate_non_negative_decimal(
            self.fallback_unavailable_amount,
            field_name="fallback_unavailable_amount",
        )
        _validate_non_negative_decimal(
            self.uncategorized_amount,
            field_name="uncategorized_amount",
        )

        _validate_non_negative_int(
            self.classified_confirmed_price_count,
            field_name="classified_confirmed_price_count",
        )
        _validate_non_negative_int(
            self.classified_unconfirmed_price_count,
            field_name="classified_unconfirmed_price_count",
        )
        _validate_non_negative_int(
            self.ambiguous_confirmed_price_count,
            field_name="ambiguous_confirmed_price_count",
        )
        _validate_non_negative_int(
            self.ambiguous_unconfirmed_price_count,
            field_name="ambiguous_unconfirmed_price_count",
        )
        _validate_non_negative_int(
            self.unclassified_confirmed_price_count,
            field_name="unclassified_confirmed_price_count",
        )
        _validate_non_negative_int(
            self.unclassified_unconfirmed_price_count,
            field_name="unclassified_unconfirmed_price_count",
        )
        _validate_non_negative_int(
            self.fallback_unavailable_confirmed_price_count,
            field_name="fallback_unavailable_confirmed_price_count",
        )
        _validate_non_negative_int(
            self.fallback_unavailable_unconfirmed_price_count,
            field_name="fallback_unavailable_unconfirmed_price_count",
        )
        _validate_non_negative_int(
            self.uncategorized_confirmed_price_count,
            field_name="uncategorized_confirmed_price_count",
        )
        _validate_non_negative_int(
            self.uncategorized_unconfirmed_price_count,
            field_name="uncategorized_unconfirmed_price_count",
        )
