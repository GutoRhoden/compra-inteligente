"""Serviço determinístico de análise de produtos adquiridos em NFC-e (Subetapa 4.4.2-A).

Agrupa produtos por GTIN/EAN validado (prioritário) ou descrição normalizada via
`normalize_fiscal_description()`, agrega gastos confirmados exclusivamente por
`NFCeItem.total_price` e separa quantidades por unidade comercial normalizada.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

from src.models.nfce_document import NFCeItem
from src.models.product_analysis import (
    ProductAnalysisResult,
    ProductIdentity,
    ProductIdentityMethod,
    ProductPriceSummary,
    ProductQuantityByUnit,
    ProductSpendSummary,
    validate_gtin,
)
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.deterministic_categorizer import normalize_fiscal_description
from src.services.nfce_workflow_service import NFCeWorkflowService

_PERCENT_QUANT = Decimal("0.01")
_DAYS_QUANT = Decimal("0.01")
_MICROSECONDS_PER_DAY = Decimal("86400000000")
_ZERO_MONEY = Decimal("0.00")
_ZERO_QTY = Decimal("0")
_ZERO_PERCENT = Decimal("0.00")
_DEFAULT_PAGE_SIZE = 500
_UNSPECIFIED_UNIT = "UNIDADE_NAO_INFORMADA"
_DISCRETE_UNIT_SYNONYMS: frozenset[str] = frozenset({"UN", "UND", "UNID"})


def _normalize_unit(raw_unit: str | None) -> str:
    if not isinstance(raw_unit, str):
        return _UNSPECIFIED_UNIT
    cleaned = raw_unit.strip().upper()
    if not cleaned:
        return _UNSPECIFIED_UNIT
    if cleaned in _DISCRETE_UNIT_SYNONYMS:
        return "UN"
    return cleaned


def _validate_finite_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    return value


def _resolve_product_identity(item: NFCeItem) -> ProductIdentity | None:
    valid_gtin = validate_gtin(item.ean)
    if valid_gtin is not None:
        return ProductIdentity(
            method=ProductIdentityMethod.GTIN,
            canonical_key=f"gtin:{valid_gtin}",
            gtin=valid_gtin,
            normalized_description=None,
        )

    norm = normalize_fiscal_description(item.description).normalized
    if not norm:
        return None

    return ProductIdentity(
        method=ProductIdentityMethod.NORMALIZED_DESCRIPTION,
        canonical_key=f"desc:{norm}",
        gtin=None,
        normalized_description=norm,
    )


@dataclass(slots=True)
class _UnitAccumulator:
    confirmed_quantity: Decimal = _ZERO_QTY
    confirmed_count: int = 0
    unconfirmed_count: int = 0
    unit_prices: list[Decimal] = field(default_factory=list)
    unconfirmed_unit_price_count: int = 0


@dataclass(slots=True)
class _ProductAccumulator:
    identity: ProductIdentity
    description_counts: Counter[str] = field(default_factory=Counter)
    occurrences_count: int = 0
    distinct_document_ids: set[int] = field(default_factory=set)
    document_dates: dict[int, datetime] = field(default_factory=dict)
    total_confirmed_amount: Decimal = _ZERO_MONEY
    confirmed_price_count: int = 0
    unconfirmed_price_count: int = 0
    units: dict[str, _UnitAccumulator] = field(default_factory=dict)


def _is_aware_datetime(dt: datetime) -> bool:
    return dt.tzinfo is not None and dt.utcoffset() is not None


def _compute_temporal_metrics(
    document_dates: dict[int, datetime],
) -> tuple[datetime | None, Decimal | None]:
    if not document_dates:
        return None, None

    dates = list(document_dates.values())
    aware_flags = {_is_aware_datetime(dt) for dt in dates}
    if len(aware_flags) > 1:
        # Mistura de datas aware e naive: não comparar nem atribuir fuso artificial
        return None, None

    is_aware = next(iter(aware_flags))
    normalized_dates = (
        [dt.astimezone(timezone.utc) for dt in dates] if is_aware else dates
    )
    sorted_dates = sorted(normalized_dates)
    last_purchased_at = sorted_dates[-1]

    if len(sorted_dates) < 2:
        return last_purchased_at, None

    total_delta = sorted_dates[-1] - sorted_dates[0]
    total_micros = Decimal(
        (total_delta.days * 86_400 + total_delta.seconds) * 1_000_000
        + total_delta.microseconds
    )
    avg_days = (
        total_micros / _MICROSECONDS_PER_DAY / Decimal(len(sorted_dates) - 1)
    ).quantize(_DAYS_QUANT, rounding=ROUND_HALF_UP)
    return last_purchased_at, avg_days


class ProductAnalysisService:
    """Agrega gastos e quantidades por produto em `Decimal` puro, sem acesso direto ao SQLite."""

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
                if rec.document_id not in seen_doc_ids:
                    seen_doc_ids.add(rec.document_id)
                    unique_records.append(rec)

            if len(batch) < self._page_size:
                break
            offset += self._page_size

        return unique_records

    def analyze_products(
        self,
        *,
        issuer_id: int | None = None,
        issued_from: datetime | None = None,
        issued_to: datetime | None = None,
    ) -> ProductAnalysisResult:
        """Analisa produtos adquiridos no período, agrupando por identidade e unidade."""
        records = self._fetch_all_records_in_period(
            issuer_id=issuer_id,
            issued_from=issued_from,
            issued_to=issued_to,
        )

        accumulators: dict[str, _ProductAccumulator] = {}
        total_confirmed_items_amount = _ZERO_MONEY
        total_occurrences_count = 0
        confirmed_price_items_count = 0
        unconfirmed_price_items_count = 0
        unidentified_items_count = 0

        for rec in records:
            for item in rec.document.items:
                total_occurrences_count += 1

                item_price: Decimal | None = None
                if item.total_price is not None:
                    item_price = _validate_finite_decimal(
                        item.total_price,
                        field_name="item.total_price",
                    )
                    total_confirmed_items_amount += item_price
                    confirmed_price_items_count += 1
                else:
                    unconfirmed_price_items_count += 1

                identity = _resolve_product_identity(item)
                if identity is None:
                    unidentified_items_count += 1
                    continue

                acc = accumulators.get(identity.canonical_key)
                if acc is None:
                    acc = _ProductAccumulator(identity=identity)
                    accumulators[identity.canonical_key] = acc

                acc.occurrences_count += 1
                acc.distinct_document_ids.add(rec.document_id)
                if rec.document.issued_at is not None and rec.document_id not in acc.document_dates:
                    acc.document_dates[rec.document_id] = rec.document.issued_at
                acc.description_counts[item.description.strip()] += 1

                if item_price is not None:
                    acc.total_confirmed_amount += item_price
                    acc.confirmed_price_count += 1
                else:
                    acc.unconfirmed_price_count += 1

                norm_unit = _normalize_unit(item.unit)
                unit_acc = acc.units.get(norm_unit)
                if unit_acc is None:
                    unit_acc = _UnitAccumulator()
                    acc.units[norm_unit] = unit_acc

                if item.quantity is not None:
                    qty = _validate_finite_decimal(
                        item.quantity,
                        field_name="item.quantity",
                    )
                    unit_acc.confirmed_quantity += qty
                    unit_acc.confirmed_count += 1
                else:
                    unit_acc.unconfirmed_count += 1

                if item.unit_price is not None:
                    u_price = _validate_finite_decimal(
                        item.unit_price,
                        field_name="item.unit_price",
                    )
                    unit_acc.unit_prices.append(u_price)
                else:
                    unit_acc.unconfirmed_unit_price_count += 1

        summaries: list[ProductSpendSummary] = []
        for acc in accumulators.values():
            rep_desc = min(
                acc.description_counts.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )[0]

            pct = (
                (acc.total_confirmed_amount * Decimal("100") / total_confirmed_items_amount).quantize(
                    _PERCENT_QUANT,
                    rounding=ROUND_HALF_UP,
                )
                if total_confirmed_items_amount > _ZERO_MONEY
                else _ZERO_PERCENT
            )

            quantities_by_unit = tuple(
                ProductQuantityByUnit(
                    unit=u_name,
                    confirmed_quantity=u_acc.confirmed_quantity,
                    confirmed_quantity_count=u_acc.confirmed_count,
                    unconfirmed_quantity_count=u_acc.unconfirmed_count,
                )
                for u_name, u_acc in sorted(acc.units.items(), key=lambda kv: kv[0])
            )

            price_summary_by_unit = tuple(
                ProductPriceSummary(
                    unit=u_name,
                    min_unit_price=min(u_acc.unit_prices) if u_acc.unit_prices else None,
                    avg_unit_price=(
                        sum(u_acc.unit_prices, Decimal("0")) / Decimal(len(u_acc.unit_prices))
                        if u_acc.unit_prices
                        else None
                    ),
                    max_unit_price=max(u_acc.unit_prices) if u_acc.unit_prices else None,
                    observations_count=len(u_acc.unit_prices),
                    unconfirmed_price_count=u_acc.unconfirmed_unit_price_count,
                )
                for u_name, u_acc in sorted(acc.units.items(), key=lambda kv: kv[0])
            )

            last_purchased_at, avg_days = _compute_temporal_metrics(acc.document_dates)
            distinct_docs_count = len(acc.distinct_document_ids)

            summaries.append(
                ProductSpendSummary(
                    identity=acc.identity,
                    representative_description=rep_desc,
                    occurrences_count=acc.occurrences_count,
                    distinct_documents_count=distinct_docs_count,
                    total_confirmed_amount=acc.total_confirmed_amount,
                    confirmed_price_count=acc.confirmed_price_count,
                    unconfirmed_price_count=acc.unconfirmed_price_count,
                    percentage_of_total_spend=pct,
                    quantities_by_unit=quantities_by_unit,
                    is_recurring=distinct_docs_count >= 2,
                    last_purchased_at=last_purchased_at,
                    average_days_between_purchases=avg_days,
                    price_summary_by_unit=price_summary_by_unit,
                )
            )

        summaries.sort(
            key=lambda s: (
                -s.total_confirmed_amount,
                -s.distinct_documents_count,
                s.identity.canonical_key,
            )
        )

        return ProductAnalysisResult(
            products=tuple(summaries),
            total_confirmed_items_amount=total_confirmed_items_amount,
            total_occurrences_count=total_occurrences_count,
            confirmed_price_items_count=confirmed_price_items_count,
            unconfirmed_price_items_count=unconfirmed_price_items_count,
            unidentified_items_count=unidentified_items_count,
        )
