"""Modelos de domínio imutáveis para análise de produtos adquiridos em NFC-e.

Todos os valores monetários, percentuais e quantitativos utilizam exclusivamente
`Decimal` (sem `float`), com validação estrita de invariantes e identidade
canônica sem colisão entre GTIN/EAN e descrição normalizada.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum

_GTIN_ALLOWED_LENGTHS: frozenset[int] = frozenset({8, 12, 13, 14})
_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$")


def validate_gtin(raw_ean: str | None) -> str | None:
    """Valida um código GTIN/EAN (8, 12, 13 ou 14 dígitos ASCII) com dígito verificador.

    Preserva zeros à esquerda, rejeita códigos compostos apenas por zeros e
    não corrige nem completa códigos inválidos.
    """
    if not isinstance(raw_ean, str):
        return None
    cleaned = raw_ean.strip()
    if len(cleaned) not in _GTIN_ALLOWED_LENGTHS:
        return None
    if not _ASCII_DIGITS_RE.fullmatch(cleaned):
        return None
    if set(cleaned) == {"0"}:
        return None

    body = cleaned[:-1]
    expected_check = int(cleaned[-1])

    total = 0
    for idx, ch in enumerate(reversed(body)):
        weight = 3 if idx % 2 == 0 else 1
        total += int(ch) * weight

    computed_check = (10 - (total % 10)) % 10
    if computed_check != expected_check:
        return None
    return cleaned


def _validate_non_negative_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"'{field_name}' deve ser int, recebeu {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


def _validate_positive_int(value: object, *, field_name: str) -> int:
    val = _validate_non_negative_int(value, field_name=field_name)
    if val <= 0:
        raise ValueError(f"'{field_name}' deve ser positivo.")
    return val


def _validate_non_negative_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    if value < Decimal("0"):
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


class ProductIdentityMethod(str, Enum):
    """Método utilizado para determinar a identidade canônica de um produto."""

    GTIN = "gtin"
    NORMALIZED_DESCRIPTION = "normalized_description"


@dataclass(frozen=True, slots=True)
class ProductIdentity:
    """Identidade canônica imutável de um produto sem colisão entre métodos."""

    method: ProductIdentityMethod
    canonical_key: str
    gtin: str | None = None
    normalized_description: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.method, ProductIdentityMethod):
            raise TypeError("method deve ser ProductIdentityMethod.")
        if not isinstance(self.canonical_key, str) or not self.canonical_key.strip():
            raise ValueError("canonical_key deve ser uma string não vazia.")

        if self.method is ProductIdentityMethod.GTIN:
            if not isinstance(self.gtin, str) or validate_gtin(self.gtin) != self.gtin:
                raise ValueError("gtin deve ser um GTIN válido quando method == GTIN.")
            if self.normalized_description is not None:
                raise ValueError("normalized_description deve ser None quando method == GTIN.")
            if self.canonical_key != f"gtin:{self.gtin}":
                raise ValueError("canonical_key deve seguir o prefixo 'gtin:<codigo>'.")
        else:
            if (
                not isinstance(self.normalized_description, str)
                or not self.normalized_description.strip()
            ):
                raise ValueError(
                    "normalized_description deve ser não vazio quando method == NORMALIZED_DESCRIPTION."
                )
            if self.gtin is not None:
                raise ValueError("gtin deve ser None quando method == NORMALIZED_DESCRIPTION.")
            if self.canonical_key != f"desc:{self.normalized_description}":
                raise ValueError("canonical_key deve seguir o prefixo 'desc:<descricao>'.")


@dataclass(frozen=True, slots=True)
class ProductQuantityByUnit:
    """Agregação quantitativa de um produto para uma unidade de medida específica."""

    unit: str
    confirmed_quantity: Decimal
    confirmed_quantity_count: int
    unconfirmed_quantity_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("unit deve ser uma string não vazia.")
        qty = _validate_non_negative_decimal(
            self.confirmed_quantity,
            field_name="confirmed_quantity",
        )
        conf_cnt = _validate_non_negative_int(
            self.confirmed_quantity_count,
            field_name="confirmed_quantity_count",
        )
        _validate_non_negative_int(
            self.unconfirmed_quantity_count,
            field_name="unconfirmed_quantity_count",
        )
        if conf_cnt == 0 and qty != Decimal("0"):
            raise ValueError(
                "confirmed_quantity deve ser zero quando confirmed_quantity_count == 0."
            )


@dataclass(frozen=True, slots=True)
class ProductPriceSummary:
    """Resumo de preços unitários declarados de um produto para uma unidade específica."""

    unit: str
    min_unit_price: Decimal | None
    avg_unit_price: Decimal | None
    max_unit_price: Decimal | None
    observations_count: int
    unconfirmed_price_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("unit deve ser uma string não vazia.")

        obs = _validate_non_negative_int(
            self.observations_count,
            field_name="observations_count",
        )
        _validate_non_negative_int(
            self.unconfirmed_price_count,
            field_name="unconfirmed_price_count",
        )

        if obs == 0:
            if (
                self.min_unit_price is not None
                or self.avg_unit_price is not None
                or self.max_unit_price is not None
            ):
                raise ValueError(
                    "min_unit_price, avg_unit_price e max_unit_price devem ser None "
                    "quando observations_count == 0."
                )
        else:
            if (
                self.min_unit_price is None
                or self.avg_unit_price is None
                or self.max_unit_price is None
            ):
                raise ValueError(
                    "min_unit_price, avg_unit_price e max_unit_price são obrigatórios "
                    "quando observations_count > 0."
                )
            p_min = _validate_non_negative_decimal(
                self.min_unit_price,
                field_name="min_unit_price",
            )
            p_avg = _validate_non_negative_decimal(
                self.avg_unit_price,
                field_name="avg_unit_price",
            )
            p_max = _validate_non_negative_decimal(
                self.max_unit_price,
                field_name="max_unit_price",
            )
            if not (p_min <= p_avg <= p_max):
                raise ValueError(
                    "Deve valer min_unit_price <= avg_unit_price <= max_unit_price."
                )


@dataclass(frozen=True, slots=True)
class ProductSpendSummary:
    """Resumo financeiro e quantitativo imutável de um produto identificado."""

    identity: ProductIdentity
    representative_description: str
    occurrences_count: int
    distinct_documents_count: int
    total_confirmed_amount: Decimal
    confirmed_price_count: int
    unconfirmed_price_count: int
    percentage_of_total_spend: Decimal
    quantities_by_unit: tuple[ProductQuantityByUnit, ...]
    is_recurring: bool = False
    last_purchased_at: datetime | None = None
    average_days_between_purchases: Decimal | None = None
    price_summary_by_unit: tuple[ProductPriceSummary, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProductIdentity):
            raise TypeError("identity deve ser ProductIdentity.")
        if (
            not isinstance(self.representative_description, str)
            or not self.representative_description.strip()
        ):
            raise ValueError("representative_description deve ser string não vazia.")

        occ = _validate_positive_int(self.occurrences_count, field_name="occurrences_count")
        dist_docs = _validate_positive_int(
            self.distinct_documents_count,
            field_name="distinct_documents_count",
        )
        if dist_docs > occ:
            raise ValueError(
                "distinct_documents_count não pode exceder occurrences_count."
            )

        total_amt = _validate_non_negative_decimal(
            self.total_confirmed_amount,
            field_name="total_confirmed_amount",
        )
        conf_price = _validate_non_negative_int(
            self.confirmed_price_count,
            field_name="confirmed_price_count",
        )
        unconf_price = _validate_non_negative_int(
            self.unconfirmed_price_count,
            field_name="unconfirmed_price_count",
        )
        if conf_price + unconf_price != occ:
            raise ValueError(
                "confirmed_price_count + unconfirmed_price_count deve igualar occurrences_count."
            )
        if conf_price == 0 and total_amt != Decimal("0"):
            raise ValueError(
                "total_confirmed_amount deve ser zero quando confirmed_price_count == 0."
            )

        pct = _validate_non_negative_decimal(
            self.percentage_of_total_spend,
            field_name="percentage_of_total_spend",
        )
        if pct > Decimal("100"):
            raise ValueError("percentage_of_total_spend não pode exceder 100.")

        if not isinstance(self.quantities_by_unit, tuple):
            raise TypeError("quantities_by_unit deve ser uma tupla de ProductQuantityByUnit.")
        for q in self.quantities_by_unit:
            if not isinstance(q, ProductQuantityByUnit):
                raise TypeError(
                    "Todos os elementos de quantities_by_unit devem ser ProductQuantityByUnit."
                )

        if not isinstance(self.is_recurring, bool):
            raise TypeError("is_recurring deve ser bool.")
        if self.last_purchased_at is not None and not isinstance(
            self.last_purchased_at, datetime
        ):
            raise TypeError("last_purchased_at deve ser datetime ou None.")
        if self.average_days_between_purchases is not None:
            _validate_non_negative_decimal(
                self.average_days_between_purchases,
                field_name="average_days_between_purchases",
            )
            if self.last_purchased_at is None:
                raise ValueError(
                    "average_days_between_purchases exige last_purchased_at válido."
                )
        if not isinstance(self.price_summary_by_unit, tuple):
            raise TypeError(
                "price_summary_by_unit deve ser uma tupla de ProductPriceSummary."
            )
        for ps in self.price_summary_by_unit:
            if not isinstance(ps, ProductPriceSummary):
                raise TypeError(
                    "Todos os elementos de price_summary_by_unit devem ser ProductPriceSummary."
                )


@dataclass(frozen=True, slots=True)
class ProductAnalysisResult:
    """Resultado consolidado da análise de produtos para um período."""

    products: tuple[ProductSpendSummary, ...]
    total_confirmed_items_amount: Decimal
    total_occurrences_count: int
    confirmed_price_items_count: int
    unconfirmed_price_items_count: int
    unidentified_items_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.products, tuple):
            raise TypeError("products deve ser uma tupla de ProductSpendSummary.")
        for prod in self.products:
            if not isinstance(prod, ProductSpendSummary):
                raise TypeError("Todos os elementos de products devem ser ProductSpendSummary.")

        _validate_non_negative_decimal(
            self.total_confirmed_items_amount,
            field_name="total_confirmed_items_amount",
        )
        total_occ = _validate_non_negative_int(
            self.total_occurrences_count,
            field_name="total_occurrences_count",
        )
        conf_items = _validate_non_negative_int(
            self.confirmed_price_items_count,
            field_name="confirmed_price_items_count",
        )
        unconf_items = _validate_non_negative_int(
            self.unconfirmed_price_items_count,
            field_name="unconfirmed_price_items_count",
        )
        unidentified = _validate_non_negative_int(
            self.unidentified_items_count,
            field_name="unidentified_items_count",
        )
        if conf_items + unconf_items != total_occ:
            raise ValueError(
                "confirmed_price_items_count + unconfirmed_price_items_count deve igualar total_occurrences_count."
            )
        if unidentified > total_occ:
            raise ValueError("unidentified_items_count não pode exceder total_occurrences_count.")
