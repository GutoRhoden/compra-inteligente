"""Modelos de domínio imutáveis para análise temporal e por estabelecimento de NFC-e.

Todos os valores monetários e percentuais utilizam exclusivamente `Decimal`
(sem `float`), com validação rigorosa de invariantes, ordenação cronológica e
consistência cruzada entre séries temporais, documentos sem data e estabelecimentos.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from src.models.financial_analysis import FinancialOverview

_DAILY_KEY_RE = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})$")
_WEEKLY_KEY_RE = re.compile(r"^([0-9]{4})-W([0-9]{2})$")
_MONTHLY_KEY_RE = re.compile(r"^([0-9]{4})-([0-9]{2})$")

UNIDENTIFIED_ISSUER_KEY = "unidentified_issuer"
UNIDENTIFIED_ISSUER_NAME = "Estabelecimento não identificado"
UNNAMED_ISSUER_FALLBACK = "Estabelecimento sem nome"


class TimeGranularity(str, Enum):
    """Granularidade de agrupamento temporal das compras."""

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class TrendDirection(str, Enum):
    """Direção descritiva (não preditiva) entre o primeiro e o último ponto observado."""

    UP = "up"
    DOWN = "down"
    STABLE = "stable"
    INSUFFICIENT_DATA = "insufficient_data"


def _validate_non_negative_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"'{field_name}' deve ser int, recebeu {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


def _validate_positive_int(value: object, *, field_name: str) -> int:
    validated = _validate_non_negative_int(value, field_name=field_name)
    if validated <= 0:
        raise ValueError(f"'{field_name}' deve ser maior que zero.")
    return validated


def _validate_non_negative_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    if value < Decimal("0"):
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


def _validate_non_empty_str(value: object, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"'{field_name}' deve ser str, recebeu {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"'{field_name}' não pode ser vazio.")
    return value


def _validate_period_key_for_granularity(
    period_key: str,
    granularity: TimeGranularity,
) -> None:
    if granularity is TimeGranularity.DAILY:
        match = _DAILY_KEY_RE.fullmatch(period_key)
        if match is None:
            raise ValueError(
                f"period_key {period_key!r} inválido para granularidade DAILY (esperado YYYY-MM-DD)."
            )
        year, month, day = (int(part) for part in match.groups())
        try:
            date(year, month, day)
        except ValueError as exc:
            raise ValueError(
                f"period_key {period_key!r} não representa uma data calendário válida."
            ) from exc
        return

    if granularity is TimeGranularity.WEEKLY:
        match = _WEEKLY_KEY_RE.fullmatch(period_key)
        if match is None:
            raise ValueError(
                f"period_key {period_key!r} inválido para granularidade WEEKLY (esperado YYYY-Www)."
            )
        iso_year, iso_week = (int(part) for part in match.groups())
        try:
            date.fromisocalendar(iso_year, iso_week, 1)
        except ValueError as exc:
            raise ValueError(
                f"period_key {period_key!r} não representa uma semana ISO válida."
            ) from exc
        return

    match = _MONTHLY_KEY_RE.fullmatch(period_key)
    if match is None:
        raise ValueError(
            f"period_key {period_key!r} inválido para granularidade MONTHLY (esperado YYYY-MM)."
        )
    year, month = (int(part) for part in match.groups())
    if not (1 <= year <= 9999 and 1 <= month <= 12):
        raise ValueError(
            f"period_key {period_key!r} não representa um mês calendário válido."
        )


def compute_descriptive_trend(points: tuple[TimeSeriesPoint, ...]) -> TrendDirection:
    """Calcula a direção descritiva entre o primeiro e o último ponto observado.

    Importante: trata-se exclusivamente de um indicador descritivo sobre os
    períodos com movimentação observada (mínimo de 3 pontos), não devendo ser
    interpretado como previsão ou tendência estatística futura.
    """
    if len(points) < 3:
        return TrendDirection.INSUFFICIENT_DATA
    first_amount = points[0].total_confirmed_amount
    last_amount = points[-1].total_confirmed_amount
    if first_amount < last_amount:
        return TrendDirection.UP
    if first_amount > last_amount:
        return TrendDirection.DOWN
    return TrendDirection.STABLE


@dataclass(frozen=True, slots=True)
class TimeSeriesPoint:
    """Ponto agregado imutável de uma série temporal fiscal."""

    period_key: str
    documents_count: int
    confirmed_documents_count: int
    unconfirmed_documents_count: int
    total_confirmed_amount: Decimal
    average_ticket: Decimal | None

    def __post_init__(self) -> None:
        key = _validate_non_empty_str(self.period_key, field_name="period_key")
        if key != key.strip():
            raise ValueError("'period_key' não pode conter espaços nas extremidades.")

        docs = _validate_positive_int(self.documents_count, field_name="documents_count")
        confirmed = _validate_non_negative_int(
            self.confirmed_documents_count,
            field_name="confirmed_documents_count",
        )
        unconfirmed = _validate_non_negative_int(
            self.unconfirmed_documents_count,
            field_name="unconfirmed_documents_count",
        )
        if confirmed + unconfirmed != docs:
            raise ValueError(
                "confirmed_documents_count + unconfirmed_documents_count deve igualar documents_count."
            )

        total = _validate_non_negative_decimal(
            self.total_confirmed_amount,
            field_name="total_confirmed_amount",
        )

        if confirmed == 0:
            if self.average_ticket is not None:
                raise ValueError(
                    "average_ticket deve ser None quando confirmed_documents_count == 0."
                )
            if total != Decimal("0"):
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
class IssuerSpendSummary:
    """Resumo fiscal agregado de gastos por estabelecimento emitente."""

    issuer_key: str
    issuer_name: str
    is_identified: bool
    documents_count: int
    confirmed_documents_count: int
    unconfirmed_documents_count: int
    total_confirmed_amount: Decimal
    percentage_of_total_fiscal: Decimal

    def __post_init__(self) -> None:
        key = _validate_non_empty_str(self.issuer_key, field_name="issuer_key")
        name = _validate_non_empty_str(self.issuer_name, field_name="issuer_name")
        if key != key.strip():
            raise ValueError("'issuer_key' não pode conter espaços nas extremidades.")

        if not isinstance(self.is_identified, bool):
            raise TypeError(
                f"'is_identified' deve ser bool, recebeu {type(self.is_identified).__name__}."
            )

        if not self.is_identified:
            if key != UNIDENTIFIED_ISSUER_KEY:
                raise ValueError(
                    f"Bucket não identificado exige issuer_key={UNIDENTIFIED_ISSUER_KEY!r}."
                )
            if name != UNIDENTIFIED_ISSUER_NAME:
                raise ValueError(
                    f"Bucket não identificado exige issuer_name={UNIDENTIFIED_ISSUER_NAME!r}."
                )
        elif key == UNIDENTIFIED_ISSUER_KEY:
            raise ValueError(
                f"Estabelecimento identificado não pode usar issuer_key={UNIDENTIFIED_ISSUER_KEY!r}."
            )

        docs = _validate_positive_int(self.documents_count, field_name="documents_count")
        confirmed = _validate_non_negative_int(
            self.confirmed_documents_count,
            field_name="confirmed_documents_count",
        )
        unconfirmed = _validate_non_negative_int(
            self.unconfirmed_documents_count,
            field_name="unconfirmed_documents_count",
        )
        if confirmed + unconfirmed != docs:
            raise ValueError(
                "confirmed_documents_count + unconfirmed_documents_count deve igualar documents_count."
            )

        total = _validate_non_negative_decimal(
            self.total_confirmed_amount,
            field_name="total_confirmed_amount",
        )
        if confirmed == 0 and total != Decimal("0"):
            raise ValueError(
                "total_confirmed_amount deve ser zero quando confirmed_documents_count == 0."
            )

        pct = _validate_non_negative_decimal(
            self.percentage_of_total_fiscal,
            field_name="percentage_of_total_fiscal",
        )
        if pct > Decimal("100"):
            raise ValueError("percentage_of_total_fiscal não pode exceder 100.")
        if total == Decimal("0") and pct != Decimal("0"):
            raise ValueError(
                "percentage_of_total_fiscal deve ser zero quando total_confirmed_amount == 0."
            )


@dataclass(frozen=True, slots=True)
class TemporalAnalysisResult:
    """Resultado consolidado da análise temporal e por estabelecimento."""

    granularity: TimeGranularity
    points: tuple[TimeSeriesPoint, ...]
    trend: TrendDirection
    documents_without_date_count: int
    without_date_confirmed_amount: Decimal
    without_date_unconfirmed_amount_count: int
    issuers_breakdown: tuple[IssuerSpendSummary, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.granularity, TimeGranularity):
            raise TypeError("granularity deve ser uma instância de TimeGranularity.")
        if not isinstance(self.trend, TrendDirection):
            raise TypeError("trend deve ser uma instância de TrendDirection.")

        if not isinstance(self.points, tuple):
            raise TypeError("points deve ser uma tupla de TimeSeriesPoint.")
        prev_key: str | None = None
        for pt in self.points:
            if not isinstance(pt, TimeSeriesPoint):
                raise TypeError("Todos os elementos de points devem ser TimeSeriesPoint.")
            _validate_period_key_for_granularity(pt.period_key, self.granularity)
            if prev_key is not None:
                if pt.period_key == prev_key:
                    raise ValueError(
                        f"points não pode conter period_key duplicado ({pt.period_key!r})."
                    )
                if pt.period_key < prev_key:
                    raise ValueError(
                        "points deve preservar ordenação cronológica estritamente crescente."
                    )
            prev_key = pt.period_key

        expected_trend = compute_descriptive_trend(self.points)
        if self.trend is not expected_trend:
            raise ValueError(
                f"trend={self.trend.value!r} inconsistente com points (esperado {expected_trend.value!r})."
            )

        without_date_docs = _validate_non_negative_int(
            self.documents_without_date_count,
            field_name="documents_without_date_count",
        )
        without_date_amt = _validate_non_negative_decimal(
            self.without_date_confirmed_amount,
            field_name="without_date_confirmed_amount",
        )
        without_date_unconf = _validate_non_negative_int(
            self.without_date_unconfirmed_amount_count,
            field_name="without_date_unconfirmed_amount_count",
        )
        if without_date_unconf > without_date_docs:
            raise ValueError(
                "without_date_unconfirmed_amount_count não pode exceder documents_without_date_count."
            )
        without_date_conf = without_date_docs - without_date_unconf
        if without_date_conf == 0 and without_date_amt != Decimal("0"):
            raise ValueError(
                "without_date_confirmed_amount deve ser zero quando não há documentos sem data com valor confirmado."
            )

        if not isinstance(self.issuers_breakdown, tuple):
            raise TypeError("issuers_breakdown deve ser uma tupla de IssuerSpendSummary.")
        seen_issuers: set[str] = set()
        for iss in self.issuers_breakdown:
            if not isinstance(iss, IssuerSpendSummary):
                raise TypeError(
                    "Todos os elementos de issuers_breakdown devem ser IssuerSpendSummary."
                )
            if iss.issuer_key in seen_issuers:
                raise ValueError(
                    f"issuers_breakdown não pode conter issuer_key duplicado ({iss.issuer_key!r})."
                )
            seen_issuers.add(iss.issuer_key)

        total_docs = sum(p.documents_count for p in self.points) + without_date_docs
        issuer_docs = sum(i.documents_count for i in self.issuers_breakdown)
        if issuer_docs != total_docs:
            raise ValueError(
                "A soma de documents_count em issuers_breakdown deve igualar o total de documentos analisados."
            )

        total_conf_docs = (
            sum(p.confirmed_documents_count for p in self.points) + without_date_conf
        )
        issuer_conf_docs = sum(i.confirmed_documents_count for i in self.issuers_breakdown)
        if issuer_conf_docs != total_conf_docs:
            raise ValueError(
                "A soma de confirmed_documents_count em issuers_breakdown deve igualar o total de documentos confirmados."
            )

        total_conf_amt = (
            sum((p.total_confirmed_amount for p in self.points), Decimal("0"))
            + without_date_amt
        )
        issuer_conf_amt = sum(
            (i.total_confirmed_amount for i in self.issuers_breakdown),
            Decimal("0"),
        )
        if issuer_conf_amt != total_conf_amt:
            raise ValueError(
                "A soma de total_confirmed_amount em issuers_breakdown deve igualar o total fiscal confirmado."
            )


def _validate_finite_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    return value


@dataclass(frozen=True, slots=True)
class PeriodComparison:
    """Comparação financeira imutável entre período atual e período anterior."""

    current_overview: FinancialOverview
    previous_overview: FinancialOverview
    amount_delta: Decimal
    amount_delta_percentage: Decimal | None
    documents_delta: int
    average_ticket_delta: Decimal | None
    average_ticket_delta_percentage: Decimal | None
    is_current_incomplete: bool

    def __post_init__(self) -> None:
        if not isinstance(self.current_overview, FinancialOverview):
            raise TypeError("current_overview deve ser uma instância de FinancialOverview.")
        if not isinstance(self.previous_overview, FinancialOverview):
            raise TypeError("previous_overview deve ser uma instância de FinancialOverview.")
        if not isinstance(self.is_current_incomplete, bool):
            raise TypeError("is_current_incomplete deve ser bool.")

        if isinstance(self.documents_delta, bool) or not isinstance(self.documents_delta, int):
            raise TypeError(
                f"'documents_delta' deve ser int, recebeu {type(self.documents_delta).__name__}."
            )
        expected_docs_delta = (
            self.current_overview.documents_count - self.previous_overview.documents_count
        )
        if self.documents_delta != expected_docs_delta:
            raise ValueError(
                f"documents_delta={self.documents_delta} inconsistente com os overviews "
                f"(esperado {expected_docs_delta})."
            )

        amt_delta = _validate_finite_decimal(self.amount_delta, field_name="amount_delta")
        expected_amt_delta = (
            self.current_overview.total_confirmed_amount
            - self.previous_overview.total_confirmed_amount
        )
        if amt_delta != expected_amt_delta:
            raise ValueError(
                f"amount_delta={amt_delta} inconsistente com os totais dos overviews "
                f"(esperado {expected_amt_delta})."
            )

        prev_total = self.previous_overview.total_confirmed_amount
        if prev_total == Decimal("0"):
            if self.amount_delta_percentage is not None:
                raise ValueError(
                    "amount_delta_percentage deve ser None quando previous_overview.total_confirmed_amount == 0."
                )
        else:
            if self.amount_delta_percentage is None:
                raise ValueError(
                    "amount_delta_percentage é obrigatório quando previous_overview.total_confirmed_amount > 0."
                )
            _validate_finite_decimal(
                self.amount_delta_percentage,
                field_name="amount_delta_percentage",
            )

        curr_ticket = self.current_overview.average_ticket
        prev_ticket = self.previous_overview.average_ticket
        if curr_ticket is None or prev_ticket is None:
            if self.average_ticket_delta is not None:
                raise ValueError(
                    "average_ticket_delta deve ser None quando algum ticket médio é indisponível."
                )
            if self.average_ticket_delta_percentage is not None:
                raise ValueError(
                    "average_ticket_delta_percentage deve ser None quando algum ticket médio é indisponível."
                )
        else:
            if self.average_ticket_delta is None:
                raise ValueError(
                    "average_ticket_delta é obrigatório quando ambos os tickets médios existem."
                )
            t_delta = _validate_finite_decimal(
                self.average_ticket_delta,
                field_name="average_ticket_delta",
            )
            if t_delta != (curr_ticket - prev_ticket):
                raise ValueError(
                    "average_ticket_delta inconsistente com os tickets médios dos overviews."
                )
            if prev_ticket == Decimal("0"):
                if self.average_ticket_delta_percentage is not None:
                    raise ValueError(
                        "average_ticket_delta_percentage deve ser None quando o ticket anterior é zero."
                    )
            else:
                if self.average_ticket_delta_percentage is None:
                    raise ValueError(
                        "average_ticket_delta_percentage é obrigatório quando o ticket anterior > 0."
                    )
                _validate_finite_decimal(
                    self.average_ticket_delta_percentage,
                    field_name="average_ticket_delta_percentage",
                )
