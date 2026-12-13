"""Modelos de domínio imutáveis para orçamento financeiro mensal."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from src.models.product_categorization import ProductCategory


def validate_year_month(year: object, month: object) -> tuple[int, int]:
    if isinstance(year, bool) or not isinstance(year, int):
        raise TypeError(f"'year' deve ser int, recebeu {type(year).__name__}.")
    if isinstance(month, bool) or not isinstance(month, int):
        raise TypeError(f"'month' deve ser int, recebeu {type(month).__name__}.")
    if not (2000 <= year <= 2100):
        raise ValueError("'year' deve estar entre 2000 e 2100.")
    if not (1 <= month <= 12):
        raise ValueError("'month' deve estar entre 1 e 12.")
    return year, month


def validate_positive_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    if value <= Decimal("0"):
        raise ValueError(f"'{field_name}' deve ser estritamente positivo.")
    return value


def _validate_finite_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    return value


def _validate_non_negative_decimal(value: object, *, field_name: str) -> Decimal:
    dec = _validate_finite_decimal(value, field_name=field_name)
    if dec < Decimal("0"):
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return dec


def _validate_non_negative_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"'{field_name}' deve ser int, recebeu {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


@dataclass(frozen=True, slots=True)
class BudgetDefinition:
    """Definição imutável de um orçamento mensal (geral ou por categoria)."""

    budget_id: int
    year: int
    month: int
    category: ProductCategory | None
    amount_limit: Decimal
    created_at: datetime
    updated_at: datetime

    def __post_init__(self) -> None:
        if isinstance(self.budget_id, bool) or not isinstance(self.budget_id, int) or self.budget_id <= 0:
            raise ValueError("budget_id deve ser um inteiro positivo.")
        validate_year_month(self.year, self.month)
        if self.category is not None and not isinstance(self.category, ProductCategory):
            raise TypeError("category deve ser ProductCategory ou None.")
        validate_positive_decimal(self.amount_limit, field_name="amount_limit")
        if not isinstance(self.created_at, datetime) or not isinstance(self.updated_at, datetime):
            raise TypeError("created_at e updated_at devem ser instâncias de datetime.")


@dataclass(frozen=True, slots=True)
class BudgetStatus:
    """Acompanhamento imutável do orçamento mensal frente aos gastos confirmados."""

    budget: BudgetDefinition
    spent_amount: Decimal
    remaining_amount: Decimal
    consumed_percentage: Decimal
    is_exceeded: bool
    confirmed_documents_count: int
    unconfirmed_documents_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.budget, BudgetDefinition):
            raise TypeError("budget deve ser BudgetDefinition.")
        spent = _validate_non_negative_decimal(self.spent_amount, field_name="spent_amount")
        remaining = _validate_finite_decimal(
            self.remaining_amount,
            field_name="remaining_amount",
        )
        if remaining != (self.budget.amount_limit - spent):
            raise ValueError("remaining_amount inconsistente com amount_limit - spent_amount.")
        _validate_non_negative_decimal(
            self.consumed_percentage,
            field_name="consumed_percentage",
        )
        if not isinstance(self.is_exceeded, bool):
            raise TypeError("is_exceeded deve ser bool.")
        if self.is_exceeded != (spent > self.budget.amount_limit):
            raise ValueError("is_exceeded inconsistente com spent_amount > amount_limit.")
        _validate_non_negative_int(
            self.confirmed_documents_count,
            field_name="confirmed_documents_count",
        )
        _validate_non_negative_int(
            self.unconfirmed_documents_count,
            field_name="unconfirmed_documents_count",
        )
