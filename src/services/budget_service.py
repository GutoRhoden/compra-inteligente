"""Serviço de aplicação para definição e acompanhamento de orçamento mensal."""

from __future__ import annotations

from calendar import monthrange
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

from src.models.budget import (
    BudgetDefinition,
    BudgetStatus,
    validate_positive_decimal,
    validate_year_month,
)
from src.models.product_categorization import CategorizationStatus, ProductCategory
from src.repositories.budget_repository import BudgetRepository
from src.repositories.database import DatabaseManager
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.categorization_workflow_service import NFCeCategorizationWorkflowService
from src.services.nfce_workflow_service import NFCeWorkflowService

_PERCENT_QUANT = Decimal("0.01")
_ZERO_MONEY = Decimal("0.00")
_DEFAULT_PAGE_SIZE = 500


class BudgetService:
    """Gerencia orçamentos mensais (geral ou por categoria) e calcula consumo em `Decimal`."""

    def __init__(
        self,
        database_manager: DatabaseManager,
        workflow_service: NFCeWorkflowService,
        *,
        categorization_workflow_service: NFCeCategorizationWorkflowService | None = None,
        page_size: int = _DEFAULT_PAGE_SIZE,
    ) -> None:
        if not isinstance(database_manager, DatabaseManager):
            raise TypeError("database_manager deve ser DatabaseManager.")
        if not isinstance(workflow_service, NFCeWorkflowService):
            raise TypeError("workflow_service deve ser NFCeWorkflowService.")
        if categorization_workflow_service is not None and not isinstance(
            categorization_workflow_service, NFCeCategorizationWorkflowService
        ):
            raise TypeError(
                "categorization_workflow_service deve ser NFCeCategorizationWorkflowService ou None."
            )
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
            raise ValueError("page_size deve ser um inteiro positivo.")

        self._db = database_manager
        self._workflow = workflow_service
        self._categorization_workflow = categorization_workflow_service
        self._page_size = page_size

    def set_budget(
        self,
        *,
        year: int,
        month: int,
        amount_limit: Decimal,
        category: ProductCategory | None = None,
    ) -> BudgetDefinition:
        validate_year_month(year, month)
        validate_positive_decimal(amount_limit, field_name="amount_limit")
        if category is not None and not isinstance(category, ProductCategory):
            raise TypeError("category deve ser ProductCategory ou None.")

        with self._db.transaction() as conn:
            repo = BudgetRepository(conn)
            return repo.upsert_budget(
                year=year,
                month=month,
                amount_limit=amount_limit,
                category=category,
            )

    def get_budget(
        self,
        *,
        year: int,
        month: int,
        category: ProductCategory | None = None,
    ) -> BudgetDefinition | None:
        validate_year_month(year, month)
        if category is not None and not isinstance(category, ProductCategory):
            raise TypeError("category deve ser ProductCategory ou None.")

        with self._db.connection() as conn:
            repo = BudgetRepository(conn)
            return repo.get_budget(year=year, month=month, category=category)

    def _fetch_month_records(self, *, year: int, month: int) -> list[StoredNFCeRecord]:
        last_day = monthrange(year, month)[1]
        issued_from = datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc)
        issued_to = datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc)

        unique_records: list[StoredNFCeRecord] = []
        seen_ids: set[int] = set()
        offset = 0
        while True:
            batch = self._workflow.list_history(
                issued_from=issued_from,
                issued_to=issued_to,
                limit=self._page_size,
                offset=offset,
            )
            for rec in batch:
                if rec.document_id not in seen_ids:
                    seen_ids.add(rec.document_id)
                    unique_records.append(rec)
            if len(batch) < self._page_size:
                break
            offset += self._page_size
        return unique_records

    def get_budget_status(
        self,
        *,
        year: int,
        month: int,
        category: ProductCategory | None = None,
    ) -> BudgetStatus | None:
        budget = self.get_budget(year=year, month=month, category=category)
        if budget is None:
            return None

        records = self._fetch_month_records(year=year, month=month)
        confirmed_docs = 0
        unconfirmed_docs = 0

        if category is None:
            spent_amount = _ZERO_MONEY
            for rec in records:
                if rec.document.total_amount is None:
                    unconfirmed_docs += 1
                else:
                    spent_amount += rec.document.total_amount
                    confirmed_docs += 1
        else:
            if self._categorization_workflow is None:
                raise RuntimeError(
                    "categorization_workflow_service é obrigatório para acompanhar orçamento por categoria."
                )
            doc_ids = [rec.document_id for rec in records]
            spent_amount = _ZERO_MONEY
            if doc_ids:
                entries = self._categorization_workflow.list_entries_for_aggregation(doc_ids)
                for item, cat_res in entries:
                    if (
                        cat_res is not None
                        and cat_res.status is CategorizationStatus.CLASSIFIED
                        and cat_res.category is category
                    ):
                        if item.total_price is not None:
                            spent_amount += item.total_price
                            confirmed_docs += 1
                        else:
                            unconfirmed_docs += 1

        remaining_amount = budget.amount_limit - spent_amount
        consumed_percentage = (
            (spent_amount * Decimal("100") / budget.amount_limit).quantize(
                _PERCENT_QUANT,
                rounding=ROUND_HALF_UP,
            )
        )
        return BudgetStatus(
            budget=budget,
            spent_amount=spent_amount,
            remaining_amount=remaining_amount,
            consumed_percentage=consumed_percentage,
            is_exceeded=spent_amount > budget.amount_limit,
            confirmed_documents_count=confirmed_docs,
            unconfirmed_documents_count=unconfirmed_docs,
        )
