"""Serviço de análise financeira determinística para documentos NFC-e.

Consome exclusivamente `NFCeWorkflowService` e `NFCeCategorizationWorkflowService`
em modo somente leitura, operando exclusivamente com `Decimal` e preservando a
distinção entre total fiscal dos documentos e valores atribuídos a itens.
"""

from __future__ import annotations

from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

from src.models.financial_analysis import (
    CategoryShare,
    FinancialAnalysisResult,
    FinancialOverview,
)
from src.models.nfce_document import NFCeItem
from src.models.product_categorization import (
    CategorizationStatus,
    ProductCategorizationResult,
    ProductCategory,
)
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.categorization_workflow_service import NFCeCategorizationWorkflowService
from src.services.nfce_workflow_service import NFCeWorkflowService

_MONEY_QUANT = Decimal("0.01")
_PERCENT_QUANT = Decimal("0.01")
_ZERO_MONEY = Decimal("0.00")
_ZERO_PERCENT = Decimal("0.00")
_DEFAULT_PAGE_SIZE = 500


def _validate_finite_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    return value


class FinancialAnalysisService:
    """Calcula indicadores financeiros básicos e participação por categoria em `Decimal`."""

    def __init__(
        self,
        workflow_service: NFCeWorkflowService,
        categorization_workflow_service: NFCeCategorizationWorkflowService,
        *,
        page_size: int = _DEFAULT_PAGE_SIZE,
    ) -> None:
        if not isinstance(workflow_service, NFCeWorkflowService):
            raise TypeError(
                "workflow_service deve ser uma instância válida de NFCeWorkflowService."
            )
        if not isinstance(
            categorization_workflow_service,
            NFCeCategorizationWorkflowService,
        ):
            raise TypeError(
                "categorization_workflow_service deve ser uma instância válida de "
                "NFCeCategorizationWorkflowService."
            )
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
            raise ValueError("page_size deve ser um inteiro positivo.")

        self._workflow = workflow_service
        self._categorization_workflow = categorization_workflow_service
        self._page_size = page_size

    def _fetch_all_records_in_period(
        self,
        *,
        issuer_id: int | None,
        issued_from: datetime | None,
        issued_to: datetime | None,
    ) -> list[StoredNFCeRecord]:
        """Recupera todos os registros do período via paginação controlada e deduplicada."""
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

    def analyze_period(
        self,
        *,
        issuer_id: int | None = None,
        issued_from: datetime | None = None,
        issued_to: datetime | None = None,
    ) -> FinancialAnalysisResult:
        """Executa análise financeira determinística para o período e filtro informados."""
        records = self._fetch_all_records_in_period(
            issuer_id=issuer_id,
            issued_from=issued_from,
            issued_to=issued_to,
        )

        confirmed_docs = 0
        unconfirmed_docs = 0
        total_confirmed_amount = _ZERO_MONEY

        for rec in records:
            doc_total = rec.document.total_amount
            if doc_total is None:
                unconfirmed_docs += 1
            else:
                dec_total = _validate_finite_decimal(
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

        overview = FinancialOverview(
            documents_count=len(records),
            confirmed_documents_count=confirmed_docs,
            unconfirmed_documents_count=unconfirmed_docs,
            total_confirmed_amount=total_confirmed_amount,
            average_ticket=average_ticket,
        )

        if not records:
            return FinancialAnalysisResult(
                overview=overview,
                total_classified_amount=_ZERO_MONEY,
                category_shares=(),
                ambiguous_amount=_ZERO_MONEY,
                unclassified_amount=_ZERO_MONEY,
                fallback_unavailable_amount=_ZERO_MONEY,
                uncategorized_amount=_ZERO_MONEY,
                classified_confirmed_price_count=0,
                classified_unconfirmed_price_count=0,
                ambiguous_confirmed_price_count=0,
                ambiguous_unconfirmed_price_count=0,
                unclassified_confirmed_price_count=0,
                unclassified_unconfirmed_price_count=0,
                fallback_unavailable_confirmed_price_count=0,
                fallback_unavailable_unconfirmed_price_count=0,
                uncategorized_confirmed_price_count=0,
                uncategorized_unconfirmed_price_count=0,
            )

        document_ids = [rec.document_id for rec in records]
        entries: list[tuple[NFCeItem, ProductCategorizationResult | None]] = (
            self._categorization_workflow.list_entries_for_aggregation(document_ids)
        )

        totals_by_cat: dict[ProductCategory, Decimal] = {}
        confirmed_by_cat: dict[ProductCategory, int] = {}
        unconfirmed_by_cat: dict[ProductCategory, int] = {}

        total_classified_amount = _ZERO_MONEY
        classified_confirmed_count = 0
        classified_unconfirmed_count = 0

        ambiguous_amount = _ZERO_MONEY
        ambiguous_confirmed_count = 0
        ambiguous_unconfirmed_count = 0

        unclassified_amount = _ZERO_MONEY
        unclassified_confirmed_count = 0
        unclassified_unconfirmed_count = 0

        fallback_amount = _ZERO_MONEY
        fallback_confirmed_count = 0
        fallback_unconfirmed_count = 0

        uncategorized_amount = _ZERO_MONEY
        uncategorized_confirmed_count = 0
        uncategorized_unconfirmed_count = 0

        for item, cat_result in entries:
            item_price: Decimal | None = None
            if item.total_price is not None:
                item_price = _validate_finite_decimal(
                    item.total_price,
                    field_name="item.total_price",
                )

            if cat_result is None:
                if item_price is None:
                    uncategorized_unconfirmed_count += 1
                else:
                    uncategorized_amount += item_price
                    uncategorized_confirmed_count += 1
                continue

            status = cat_result.status
            if status is CategorizationStatus.AMBIGUOUS:
                if item_price is None:
                    ambiguous_unconfirmed_count += 1
                else:
                    ambiguous_amount += item_price
                    ambiguous_confirmed_count += 1
                continue

            if status is CategorizationStatus.UNCLASSIFIED:
                if item_price is None:
                    unclassified_unconfirmed_count += 1
                else:
                    unclassified_amount += item_price
                    unclassified_confirmed_count += 1
                continue

            if status is CategorizationStatus.FALLBACK_UNAVAILABLE:
                if item_price is None:
                    fallback_unconfirmed_count += 1
                else:
                    fallback_amount += item_price
                    fallback_confirmed_count += 1
                continue

            category = cat_result.category
            if category is None:
                if item_price is None:
                    unclassified_unconfirmed_count += 1
                else:
                    unclassified_amount += item_price
                    unclassified_confirmed_count += 1
                continue

            if category not in totals_by_cat:
                totals_by_cat[category] = _ZERO_MONEY
                confirmed_by_cat[category] = 0
                unconfirmed_by_cat[category] = 0

            if item_price is None:
                classified_unconfirmed_count += 1
                unconfirmed_by_cat[category] += 1
            else:
                totals_by_cat[category] += item_price
                total_classified_amount += item_price
                classified_confirmed_count += 1
                confirmed_by_cat[category] += 1

        category_shares = tuple(
            CategoryShare(
                category=cat,
                total_amount=totals_by_cat[cat],
                percentage_of_classified=(
                    (totals_by_cat[cat] * Decimal("100") / total_classified_amount).quantize(
                        _PERCENT_QUANT,
                        rounding=ROUND_HALF_UP,
                    )
                    if total_classified_amount > _ZERO_MONEY
                    else _ZERO_PERCENT
                ),
                confirmed_price_items_count=confirmed_by_cat[cat],
                unconfirmed_price_items_count=unconfirmed_by_cat[cat],
            )
            for cat in sorted(
                totals_by_cat.keys(),
                key=lambda c: (-totals_by_cat[c], c.value),
            )
        )

        return FinancialAnalysisResult(
            overview=overview,
            total_classified_amount=total_classified_amount,
            category_shares=category_shares,
            ambiguous_amount=ambiguous_amount,
            unclassified_amount=unclassified_amount,
            fallback_unavailable_amount=fallback_amount,
            uncategorized_amount=uncategorized_amount,
            classified_confirmed_price_count=classified_confirmed_count,
            classified_unconfirmed_price_count=classified_unconfirmed_count,
            ambiguous_confirmed_price_count=ambiguous_confirmed_count,
            ambiguous_unconfirmed_price_count=ambiguous_unconfirmed_count,
            unclassified_confirmed_price_count=unclassified_confirmed_count,
            unclassified_unconfirmed_price_count=unclassified_unconfirmed_count,
            fallback_unavailable_confirmed_price_count=fallback_confirmed_count,
            fallback_unavailable_unconfirmed_price_count=fallback_unconfirmed_count,
            uncategorized_confirmed_price_count=uncategorized_confirmed_count,
            uncategorized_unconfirmed_price_count=uncategorized_unconfirmed_count,
        )
