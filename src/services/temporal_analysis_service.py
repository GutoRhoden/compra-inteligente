"""Serviço determinístico de análise temporal e por estabelecimento de NFC-e.

Consome exclusivamente `NFCeWorkflowService.list_history()` em modo somente
leitura com paginação controlada e deduplicação por `document_id`, operando
integralmente em `Decimal` (sem `float` e sem acesso direto ao SQLite).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

from src.models.financial_analysis import FinancialOverview
from src.models.temporal_analysis import (
    UNIDENTIFIED_ISSUER_KEY,
    UNIDENTIFIED_ISSUER_NAME,
    UNNAMED_ISSUER_FALLBACK,
    IssuerSpendSummary,
    PeriodComparison,
    TemporalAnalysisResult,
    TimeGranularity,
    TimeSeriesPoint,
    compute_descriptive_trend,
)
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.nfce_workflow_service import NFCeWorkflowService

_MONEY_QUANT = Decimal("0.01")
_PERCENT_QUANT = Decimal("0.01")
_ZERO_MONEY = Decimal("0.00")
_ZERO_PERCENT = Decimal("0.00")
_DEFAULT_PAGE_SIZE = 500

_CNPJ_CANONICAL_RE = re.compile(r"^[0-9]{14}$")
_CNPJ_MASKED_RE = re.compile(r"^[0-9]{2}\.[0-9]{3}\.[0-9]{3}/[0-9]{4}-[0-9]{2}$")


def _validate_finite_non_negative_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    if value < Decimal("0"):
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


def _is_aware_datetime(dt: datetime) -> bool:
    return dt.tzinfo is not None and dt.tzinfo.utcoffset(dt) is not None


def _extract_reference_date(dt: datetime) -> date:
    """Extrai a data de referência sem inventar timezone para datetimes naive."""
    if _is_aware_datetime(dt):
        return dt.astimezone(timezone.utc).date()
    return dt.date()


def _format_period_key(ref_date: date, granularity: TimeGranularity) -> str:
    if granularity is TimeGranularity.DAILY:
        return f"{ref_date.year:04d}-{ref_date.month:02d}-{ref_date.day:02d}"
    if granularity is TimeGranularity.WEEKLY:
        iso = ref_date.isocalendar()
        return f"{iso.year:04d}-W{iso.week:02d}"
    return f"{ref_date.year:04d}-{ref_date.month:02d}"


def _extract_canonical_cnpj(raw_cnpj: object) -> str | None:
    if not isinstance(raw_cnpj, str):
        return None
    stripped = raw_cnpj.strip()
    if _CNPJ_CANONICAL_RE.fullmatch(stripped):
        return stripped
    if _CNPJ_MASKED_RE.fullmatch(stripped):
        return (
            stripped[:2]
            + stripped[3:6]
            + stripped[7:10]
            + stripped[11:15]
            + stripped[16:18]
        )
    return None


def _resolve_issuer_bucket_key(record: StoredNFCeRecord) -> tuple[str, bool]:
    if record.issuer_id is not None:
        if (
            isinstance(record.issuer_id, bool)
            or not isinstance(record.issuer_id, int)
            or record.issuer_id <= 0
        ):
            raise ValueError("record.issuer_id deve ser um inteiro positivo ou None.")
        return f"issuer_id:{record.issuer_id}", True

    canonical_cnpj = _extract_canonical_cnpj(record.document.issuer.cnpj)
    if canonical_cnpj is not None:
        return f"cnpj:{canonical_cnpj}", True

    return UNIDENTIFIED_ISSUER_KEY, False


@dataclass(slots=True)
class _PeriodAccumulator:
    documents_count: int = 0
    confirmed_documents_count: int = 0
    unconfirmed_documents_count: int = 0
    total_confirmed_amount: Decimal = _ZERO_MONEY


@dataclass(slots=True)
class _IssuerAccumulator:
    issuer_key: str
    is_identified: bool
    name_counts: Counter[str] = field(default_factory=Counter)
    documents_count: int = 0
    confirmed_documents_count: int = 0
    unconfirmed_documents_count: int = 0
    total_confirmed_amount: Decimal = _ZERO_MONEY


class TemporalAnalysisService:
    """Produz séries temporais fiscais, direção descritiva e breakdown por estabelecimento."""

    def __init__(
        self,
        workflow_service: NFCeWorkflowService,
        *,
        page_size: int = _DEFAULT_PAGE_SIZE,
    ) -> None:
        if not isinstance(workflow_service, NFCeWorkflowService):
            raise TypeError(
                "workflow_service deve ser uma instância válida de NFCeWorkflowService."
            )
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
            raise ValueError("page_size deve ser um inteiro positivo.")

        self._workflow = workflow_service
        self._page_size = page_size

    def _fetch_all_records_in_period(
        self,
        *,
        issuer_id: int | None,
        issued_from: datetime | None,
        issued_to: datetime | None,
    ) -> list[StoredNFCeRecord]:
        unique_records: list[StoredNFCeRecord] = []
        seen_doc_ids: set[int] = set()
        offset = 0

        while True:
            batch = self._workflow.list_history(
                issuer_id=issuer_id,
                issued_from=issued_from,
                issued_to=issued_to,
                limit=self._page_size,
                offset=offset,
            )
            for rec in batch:
                if not isinstance(rec, StoredNFCeRecord):
                    raise TypeError(
                        "Todos os registros retornados por list_history devem ser StoredNFCeRecord."
                    )
                if (
                    isinstance(rec.document_id, bool)
                    or not isinstance(rec.document_id, int)
                    or rec.document_id <= 0
                ):
                    raise ValueError("record.document_id deve ser um inteiro positivo.")
                if rec.document_id not in seen_doc_ids:
                    seen_doc_ids.add(rec.document_id)
                    unique_records.append(rec)

            if len(batch) < self._page_size:
                break
            offset += self._page_size

        return unique_records

    def analyze_series(
        self,
        *,
        granularity: TimeGranularity,
        issuer_id: int | None = None,
        issued_from: datetime | None = None,
        issued_to: datetime | None = None,
    ) -> TemporalAnalysisResult:
        """Agrupa documentos por período e estabelecimento em `Decimal` puro.

        Períodos intermediários sem documentos são omitidos (não são criados
        pontos artificiais com zero). A direção `trend` é estritamente
        descritiva sobre os pontos observados e não constitui previsão.
        """
        if not isinstance(granularity, TimeGranularity):
            raise TypeError("granularity deve ser uma instância de TimeGranularity.")
        if issuer_id is not None:
            if isinstance(issuer_id, bool) or not isinstance(issuer_id, int):
                raise TypeError("issuer_id deve ser int positivo ou None.")
            if issuer_id <= 0:
                raise ValueError("issuer_id deve ser um inteiro positivo.")
        if issued_from is not None and not isinstance(issued_from, datetime):
            raise TypeError("issued_from deve ser datetime ou None.")
        if issued_to is not None and not isinstance(issued_to, datetime):
            raise TypeError("issued_to deve ser datetime ou None.")

        records = self._fetch_all_records_in_period(
            issuer_id=issuer_id,
            issued_from=issued_from,
            issued_to=issued_to,
        )

        period_accumulators: dict[str, _PeriodAccumulator] = {}
        issuer_accumulators: dict[str, _IssuerAccumulator] = {}

        documents_without_date_count = 0
        without_date_confirmed_amount = _ZERO_MONEY
        without_date_unconfirmed_amount_count = 0
        total_fiscal_confirmed_amount = _ZERO_MONEY

        for rec in records:
            doc = rec.document
            confirmed_amount: Decimal | None = None
            if doc.total_amount is not None:
                confirmed_amount = _validate_finite_non_negative_decimal(
                    doc.total_amount,
                    field_name="document.total_amount",
                )
                total_fiscal_confirmed_amount += confirmed_amount

            if doc.issued_at is None:
                documents_without_date_count += 1
                if confirmed_amount is None:
                    without_date_unconfirmed_amount_count += 1
                else:
                    without_date_confirmed_amount += confirmed_amount
            else:
                if not isinstance(doc.issued_at, datetime):
                    raise TypeError("document.issued_at deve ser datetime ou None.")
                ref_date = _extract_reference_date(doc.issued_at)
                p_key = _format_period_key(ref_date, granularity)
                p_acc = period_accumulators.get(p_key)
                if p_acc is None:
                    p_acc = _PeriodAccumulator()
                    period_accumulators[p_key] = p_acc

                p_acc.documents_count += 1
                if confirmed_amount is None:
                    p_acc.unconfirmed_documents_count += 1
                else:
                    p_acc.confirmed_documents_count += 1
                    p_acc.total_confirmed_amount += confirmed_amount

            issuer_key, is_identified = _resolve_issuer_bucket_key(rec)
            i_acc = issuer_accumulators.get(issuer_key)
            if i_acc is None:
                i_acc = _IssuerAccumulator(
                    issuer_key=issuer_key,
                    is_identified=is_identified,
                )
                issuer_accumulators[issuer_key] = i_acc

            i_acc.documents_count += 1
            if confirmed_amount is None:
                i_acc.unconfirmed_documents_count += 1
            else:
                i_acc.confirmed_documents_count += 1
                i_acc.total_confirmed_amount += confirmed_amount

            if is_identified and isinstance(doc.issuer.name, str):
                cleaned_name = doc.issuer.name.strip()
                if cleaned_name:
                    i_acc.name_counts[cleaned_name] += 1

        ordered_points = tuple(
            TimeSeriesPoint(
                period_key=p_key,
                documents_count=p_acc.documents_count,
                confirmed_documents_count=p_acc.confirmed_documents_count,
                unconfirmed_documents_count=p_acc.unconfirmed_documents_count,
                total_confirmed_amount=p_acc.total_confirmed_amount,
                average_ticket=(
                    (
                        p_acc.total_confirmed_amount
                        / Decimal(p_acc.confirmed_documents_count)
                    ).quantize(_MONEY_QUANT, rounding=ROUND_HALF_UP)
                    if p_acc.confirmed_documents_count > 0
                    else None
                ),
            )
            for p_key, p_acc in sorted(period_accumulators.items(), key=lambda kv: kv[0])
        )

        trend = compute_descriptive_trend(ordered_points)

        issuer_summaries: list[IssuerSpendSummary] = []
        for i_acc in issuer_accumulators.values():
            if not i_acc.is_identified:
                rep_name = UNIDENTIFIED_ISSUER_NAME
            elif i_acc.name_counts:
                rep_name = min(
                    i_acc.name_counts.items(),
                    key=lambda kv: (-kv[1], kv[0]),
                )[0]
            else:
                rep_name = UNNAMED_ISSUER_FALLBACK

            pct = (
                (
                    i_acc.total_confirmed_amount
                    * Decimal("100")
                    / total_fiscal_confirmed_amount
                ).quantize(_PERCENT_QUANT, rounding=ROUND_HALF_UP)
                if total_fiscal_confirmed_amount > _ZERO_MONEY
                else _ZERO_PERCENT
            )

            issuer_summaries.append(
                IssuerSpendSummary(
                    issuer_key=i_acc.issuer_key,
                    issuer_name=rep_name,
                    is_identified=i_acc.is_identified,
                    documents_count=i_acc.documents_count,
                    confirmed_documents_count=i_acc.confirmed_documents_count,
                    unconfirmed_documents_count=i_acc.unconfirmed_documents_count,
                    total_confirmed_amount=i_acc.total_confirmed_amount,
                    percentage_of_total_fiscal=pct,
                )
            )

        issuer_summaries.sort(
            key=lambda s: (
                -s.total_confirmed_amount,
                -s.documents_count,
                s.issuer_key,
            )
        )

        return TemporalAnalysisResult(
            granularity=granularity,
            points=ordered_points,
            trend=trend,
            documents_without_date_count=documents_without_date_count,
            without_date_confirmed_amount=without_date_confirmed_amount,
            without_date_unconfirmed_amount_count=without_date_unconfirmed_amount_count,
            issuers_breakdown=tuple(issuer_summaries),
        )

    @staticmethod
    def _validate_interval(
        start: datetime,
        end: datetime,
        *,
        label: str,
    ) -> tuple[bool, datetime]:
        if not isinstance(start, datetime) or not isinstance(end, datetime):
            raise TypeError(f"Limites de '{label}' devem ser instâncias de datetime.")
        start_aware = _is_aware_datetime(start)
        end_aware = _is_aware_datetime(end)
        if start_aware != end_aware:
            raise ValueError(
                f"Limites de '{label}' devem pertencer ao mesmo domínio temporal (ambos aware ou ambos naive)."
            )
        cmp_start = start.astimezone(timezone.utc) if start_aware else start
        cmp_end = end.astimezone(timezone.utc) if end_aware else end
        if cmp_start > cmp_end:
            raise ValueError(f"Início de '{label}' não pode ser posterior ao fim.")
        return start_aware, cmp_start

    @staticmethod
    def _build_overview(records: list[StoredNFCeRecord]) -> FinancialOverview:
        confirmed_docs = 0
        unconfirmed_docs = 0
        total_confirmed_amount = _ZERO_MONEY

        for rec in records:
            doc_total = rec.document.total_amount
            if doc_total is None:
                unconfirmed_docs += 1
            else:
                dec_total = _validate_finite_non_negative_decimal(
                    doc_total,
                    field_name="document.total_amount",
                )
                total_confirmed_amount += dec_total
                confirmed_docs += 1

        average_ticket: Decimal | None = None
        if confirmed_docs > 0:
            average_ticket = (
                total_confirmed_amount / Decimal(confirmed_docs)
            ).quantize(_MONEY_QUANT, rounding=ROUND_HALF_UP)

        return FinancialOverview(
            documents_count=len(records),
            confirmed_documents_count=confirmed_docs,
            unconfirmed_documents_count=unconfirmed_docs,
            total_confirmed_amount=total_confirmed_amount,
            average_ticket=average_ticket,
        )

    def compare_periods(
        self,
        *,
        current_from: datetime,
        current_to: datetime,
        previous_from: datetime,
        previous_to: datetime,
        issuer_id: int | None = None,
        is_current_incomplete: bool = False,
    ) -> PeriodComparison:
        """Compara dois intervalos inclusivos sem sobreposição em `Decimal` puro."""
        if not isinstance(is_current_incomplete, bool):
            raise TypeError("is_current_incomplete deve ser bool.")
        if issuer_id is not None:
            if isinstance(issuer_id, bool) or not isinstance(issuer_id, int):
                raise TypeError("issuer_id deve ser int positivo ou None.")
            if issuer_id <= 0:
                raise ValueError("issuer_id deve ser um inteiro positivo.")

        curr_aware, cmp_c_start = self._validate_interval(
            current_from, current_to, label="current"
        )
        prev_aware, cmp_p_start = self._validate_interval(
            previous_from, previous_to, label="previous"
        )
        if curr_aware == prev_aware:
            cmp_c_end = current_to.astimezone(timezone.utc) if curr_aware else current_to
            cmp_p_end = previous_to.astimezone(timezone.utc) if prev_aware else previous_to
            if max(cmp_c_start, cmp_p_start) <= min(cmp_c_end, cmp_p_end):
                raise ValueError("Os intervalos current e previous não podem se sobrepor.")

        current_records = self._fetch_all_records_in_period(
            issuer_id=issuer_id,
            issued_from=current_from,
            issued_to=current_to,
        )
        current_doc_ids = {rec.document_id for rec in current_records}

        previous_records_raw = self._fetch_all_records_in_period(
            issuer_id=issuer_id,
            issued_from=previous_from,
            issued_to=previous_to,
        )
        previous_records = [
            rec for rec in previous_records_raw if rec.document_id not in current_doc_ids
        ]

        current_overview = self._build_overview(current_records)
        previous_overview = self._build_overview(previous_records)

        amount_delta = (
            current_overview.total_confirmed_amount
            - previous_overview.total_confirmed_amount
        )
        amount_delta_percentage: Decimal | None = None
        if previous_overview.total_confirmed_amount > Decimal("0"):
            amount_delta_percentage = (
                (amount_delta * Decimal("100"))
                / previous_overview.total_confirmed_amount
            ).quantize(_PERCENT_QUANT, rounding=ROUND_HALF_UP)

        documents_delta = (
            current_overview.documents_count - previous_overview.documents_count
        )

        average_ticket_delta: Decimal | None = None
        average_ticket_delta_percentage: Decimal | None = None
        if (
            current_overview.average_ticket is not None
            and previous_overview.average_ticket is not None
        ):
            average_ticket_delta = (
                current_overview.average_ticket - previous_overview.average_ticket
            )
            if previous_overview.average_ticket > Decimal("0"):
                average_ticket_delta_percentage = (
                    (average_ticket_delta * Decimal("100"))
                    / previous_overview.average_ticket
                ).quantize(_PERCENT_QUANT, rounding=ROUND_HALF_UP)

        return PeriodComparison(
            current_overview=current_overview,
            previous_overview=previous_overview,
            amount_delta=amount_delta,
            amount_delta_percentage=amount_delta_percentage,
            documents_delta=documents_delta,
            average_ticket_delta=average_ticket_delta,
            average_ticket_delta_percentage=average_ticket_delta_percentage,
            is_current_incomplete=is_current_incomplete,
        )
