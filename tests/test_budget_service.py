from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.models.nfce_document import (
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeIssuer,
    NFCeItem,
)
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
    ProductCategory,
)
from src.repositories.database import DatabaseManager
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.budget_service import BudgetService
from src.services.categorization_workflow_service import NFCeCategorizationWorkflowService
from src.services.nfce_workflow_service import NFCeWorkflowService


def _make_record(
    *,
    document_id: int,
    total_amount: Decimal | None,
) -> StoredNFCeRecord:
    doc = NFCeDocument(
        access_key=f"{document_id:044d}",
        issuer=NFCeIssuer(name="MERCADO", cnpj="00000000000100"),
        environment=NFCeEnvironment.PRODUCAO,
        issued_at=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc),
        total_amount=total_amount,
    )
    return StoredNFCeRecord(
        document_id=document_id,
        issuer_id=1,
        consultation_status=NFCeConsultationStatus.SUCCESS,
        source_url="https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx",
        created_at=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc),
        document=doc,
    )


def test_budget_service_general_within_limit_and_exceeded(tmp_path: Path) -> None:
    mgr = DatabaseManager(tmp_path / "budget.db")
    mgr.initialize_schema()
    wf = MagicMock(spec=NFCeWorkflowService)
    service = BudgetService(mgr, wf)

    assert service.get_budget_status(year=2026, month=12) is None

    service.set_budget(year=2026, month=12, amount_limit=Decimal("300.00"))
    wf.list_history.return_value = [
        _make_record(document_id=1, total_amount=Decimal("100.00")),
        _make_record(document_id=2, total_amount=None),  # não confirmado
    ]
    status = service.get_budget_status(year=2026, month=12)
    assert status is not None
    assert status.spent_amount == Decimal("100.00")
    assert status.remaining_amount == Decimal("200.00")
    assert status.consumed_percentage == Decimal("33.33")
    assert status.is_exceeded is False
    assert status.confirmed_documents_count == 1
    assert status.unconfirmed_documents_count == 1

    # Excedido -> saldo negativo
    wf.list_history.return_value = [
        _make_record(document_id=1, total_amount=Decimal("350.00")),
    ]
    exceeded = service.get_budget_status(year=2026, month=12)
    assert exceeded is not None
    assert exceeded.remaining_amount == Decimal("-50.00")
    assert exceeded.consumed_percentage == Decimal("116.67")
    assert exceeded.is_exceeded is True


def test_budget_service_by_category(tmp_path: Path) -> None:
    mgr = DatabaseManager(tmp_path / "budget_cat.db")
    mgr.initialize_schema()
    wf = MagicMock(spec=NFCeWorkflowService)
    cwf = MagicMock(spec=NFCeCategorizationWorkflowService)
    service = BudgetService(mgr, wf, categorization_workflow_service=cwf)

    service.set_budget(
        year=2026,
        month=12,
        amount_limit=Decimal("100.00"),
        category=ProductCategory.HORTIFRUTI,
    )
    wf.list_history.return_value = [_make_record(document_id=1, total_amount=Decimal("200.00"))]
    cwf.list_entries_for_aggregation.return_value = [
        (
            NFCeItem(description="BANANA", total_price=Decimal("45.00")),
            ProductCategorizationResult(
                category=ProductCategory.HORTIFRUTI,
                status=CategorizationStatus.CLASSIFIED,
                method=CategorizationMethod.DETERMINISTIC_RULE,
                confidence=ConfidenceLevel.HIGH,
                justification="Regra",
                classifier_version="1.0.0",
            ),
        ),
        (
            NFCeItem(description="REFRIGERANTE", total_price=Decimal("15.00")),
            ProductCategorizationResult(
                category=ProductCategory.BEBIDAS,
                status=CategorizationStatus.CLASSIFIED,
                method=CategorizationMethod.DETERMINISTIC_RULE,
                confidence=ConfidenceLevel.HIGH,
                justification="Regra",
                classifier_version="1.0.0",
            ),
        ),
    ]

    status = service.get_budget_status(
        year=2026,
        month=12,
        category=ProductCategory.HORTIFRUTI,
    )
    assert status is not None
    assert status.spent_amount == Decimal("45.00")
    assert status.remaining_amount == Decimal("55.00")
    assert status.consumed_percentage == Decimal("45.00")
    assert status.is_exceeded is False


def test_budget_validation_rejects_invalid_limits_types_and_months(tmp_path: Path) -> None:
    mgr = DatabaseManager(tmp_path / "budget_val.db")
    mgr.initialize_schema()
    wf = MagicMock(spec=NFCeWorkflowService)
    service = BudgetService(mgr, wf)

    for bad_limit in (Decimal("0"), Decimal("-10.00"), Decimal("NaN"), 100.0, True):
        with pytest.raises((ValueError, TypeError)):
            service.set_budget(year=2026, month=12, amount_limit=bad_limit)  # type: ignore[arg-type]

    for bad_month in (0, 13, True):
        with pytest.raises((ValueError, TypeError)):
            service.set_budget(year=2026, month=bad_month, amount_limit=Decimal("100.00"))  # type: ignore[arg-type]
