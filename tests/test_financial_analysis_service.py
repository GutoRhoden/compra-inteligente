from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from src.models.financial_analysis import (
    CategoryShare,
    FinancialAnalysisResult,
    FinancialOverview,
)
from src.models.nfce_document import (
    DataProvenance,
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
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.categorization_workflow_service import NFCeCategorizationWorkflowService
from src.services.financial_analysis_service import FinancialAnalysisService
from src.services.nfce_workflow_service import NFCeWorkflowService


def _make_item(
    *,
    item_number: int = 1,
    description: str = "PRODUTO TESTE",
    total_price: Decimal | None = Decimal("10.00"),
) -> NFCeItem:
    return NFCeItem(
        item_number=item_number,
        description=description,
        quantity=Decimal("1"),
        unit="UN",
        unit_price=total_price,
        total_price=total_price,
    )


def _make_record(
    *,
    document_id: int,
    total_amount: Decimal | None,
    items: tuple[NFCeItem, ...] = (),
    issued_at: datetime | None = None,
) -> StoredNFCeRecord:
    access_key = f"{document_id:044d}"
    doc = NFCeDocument(
        access_key=access_key,
        issuer=NFCeIssuer(name="SUPERMERCADO TESTE", cnpj="00000000000100"),
        environment=NFCeEnvironment.PRODUCAO,
        issued_at=issued_at or datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        total_amount=total_amount,
        items=items,
    )
    return StoredNFCeRecord(
        document_id=document_id,
        issuer_id=1,
        consultation_status=NFCeConsultationStatus.SUCCESS,
        source_url="https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx",
        created_at="2026-12-01T12:00:00+00:00",
        document=doc,
    )


def _make_cat_result(
    *,
    category: ProductCategory | None,
    status: CategorizationStatus,
) -> ProductCategorizationResult:
    if status is CategorizationStatus.CLASSIFIED:
        return ProductCategorizationResult(
            category=category,
            status=status,
            method=CategorizationMethod.DETERMINISTIC_RULE,
            confidence=ConfidenceLevel.HIGH,
            justification="Regra determinística",
            classifier_version="1.0.0",
        )
    if status is CategorizationStatus.AMBIGUOUS:
        return ProductCategorizationResult(
            category=None,
            status=status,
            method=CategorizationMethod.DETERMINISTIC_RULE,
            confidence=ConfidenceLevel.LOW,
            justification="Descrição ambígua",
            classifier_version="1.0.0",
        )
    return ProductCategorizationResult(
        category=None,
        status=status,
        method=CategorizationMethod.NONE,
        confidence=ConfidenceLevel.LOW,
        justification=None,
        classifier_version="1.0.0",
    )


def _build_service(
    *,
    workflow: MagicMock | None = None,
    cat_workflow: MagicMock | None = None,
    page_size: int = 500,
) -> tuple[FinancialAnalysisService, MagicMock, MagicMock]:
    wf = workflow or MagicMock(spec=NFCeWorkflowService)
    cwf = cat_workflow or MagicMock(spec=NFCeCategorizationWorkflowService)
    service = FinancialAnalysisService(wf, cwf, page_size=page_size)
    return service, wf, cwf


def test_empty_period_returns_zeroed_overview_and_none_ticket() -> None:
    service, wf, cwf = _build_service()
    wf.list_history.return_value = []

    result = service.analyze_period()

    assert result.overview == FinancialOverview(
        documents_count=0,
        confirmed_documents_count=0,
        unconfirmed_documents_count=0,
        total_confirmed_amount=Decimal("0.00"),
        average_ticket=None,
    )
    assert result.total_classified_amount == Decimal("0.00")
    assert result.category_shares == ()
    cwf.list_entries_for_aggregation.assert_not_called()


def test_single_purchase_with_confirmed_total_and_single_category() -> None:
    service, wf, cwf = _build_service()
    item = _make_item(description="BANANA PRATA", total_price=Decimal("12.34"))
    rec = _make_record(document_id=1, total_amount=Decimal("12.34"), items=(item,))
    wf.list_history.return_value = [rec]
    cwf.list_entries_for_aggregation.return_value = [
        (item, _make_cat_result(category=ProductCategory.HORTIFRUTI, status=CategorizationStatus.CLASSIFIED))
    ]

    result = service.analyze_period()

    assert result.overview.documents_count == 1
    assert result.overview.confirmed_documents_count == 1
    assert result.overview.unconfirmed_documents_count == 0
    assert result.overview.total_confirmed_amount == Decimal("12.34")
    assert result.overview.average_ticket == Decimal("12.34")
    assert len(result.category_shares) == 1
    assert result.category_shares[0] == CategoryShare(
        category=ProductCategory.HORTIFRUTI,
        total_amount=Decimal("12.34"),
        percentage_of_classified=Decimal("100.00"),
        confirmed_price_items_count=1,
        unconfirmed_price_items_count=0,
    )


def test_multiple_purchases_with_unconfirmed_totals_and_average_ticket() -> None:
    service, wf, cwf = _build_service()
    r1 = _make_record(document_id=1, total_amount=Decimal("100.00"))
    r2 = _make_record(document_id=2, total_amount=Decimal("50.01"))
    r3 = _make_record(document_id=3, total_amount=None)
    wf.list_history.return_value = [r1, r2, r3]
    cwf.list_entries_for_aggregation.return_value = []

    result = service.analyze_period()

    assert result.overview.documents_count == 3
    assert result.overview.confirmed_documents_count == 2
    assert result.overview.unconfirmed_documents_count == 1
    assert result.overview.total_confirmed_amount == Decimal("150.01")
    # 150.01 / 2 = 75.005 -> ROUND_HALF_UP -> 75.01
    assert result.overview.average_ticket == Decimal("75.01")
    assert isinstance(result.overview.average_ticket, Decimal)


def test_only_unconfirmed_documents_returns_none_average_ticket() -> None:
    service, wf, cwf = _build_service()
    wf.list_history.return_value = [
        _make_record(document_id=1, total_amount=None),
        _make_record(document_id=2, total_amount=None),
    ]
    cwf.list_entries_for_aggregation.return_value = []

    result = service.analyze_period()

    assert result.overview.documents_count == 2
    assert result.overview.confirmed_documents_count == 0
    assert result.overview.unconfirmed_documents_count == 2
    assert result.overview.total_confirmed_amount == Decimal("0.00")
    assert result.overview.average_ticket is None


def test_multiple_categories_percentages_and_zero_classified_total() -> None:
    service, wf, cwf = _build_service()
    rec = _make_record(document_id=1, total_amount=Decimal("100.00"))
    wf.list_history.return_value = [rec]

    i1 = _make_item(item_number=1, total_price=Decimal("75.00"))
    i2 = _make_item(item_number=2, total_price=Decimal("25.00"))
    i3 = _make_item(item_number=3, total_price=None)
    cwf.list_entries_for_aggregation.return_value = [
        (i1, _make_cat_result(category=ProductCategory.CARNES_E_PROTEINAS, status=CategorizationStatus.CLASSIFIED)),
        (i2, _make_cat_result(category=ProductCategory.BEBIDAS, status=CategorizationStatus.CLASSIFIED)),
        (i3, _make_cat_result(category=ProductCategory.BEBIDAS, status=CategorizationStatus.CLASSIFIED)),
    ]

    result = service.analyze_period()

    assert result.total_classified_amount == Decimal("100.00")
    assert result.classified_confirmed_price_count == 2
    assert result.classified_unconfirmed_price_count == 1
    assert result.category_shares[0].category is ProductCategory.CARNES_E_PROTEINAS
    assert result.category_shares[0].percentage_of_classified == Decimal("75.00")
    assert result.category_shares[1].category is ProductCategory.BEBIDAS
    assert result.category_shares[1].percentage_of_classified == Decimal("25.00")
    assert result.category_shares[1].unconfirmed_price_items_count == 1

    # Caso total classificado == 0 (apenas itens classificados sem preço)
    cwf.list_entries_for_aggregation.return_value = [
        (i3, _make_cat_result(category=ProductCategory.LIMPEZA, status=CategorizationStatus.CLASSIFIED)),
    ]
    zero_result = service.analyze_period()
    assert zero_result.total_classified_amount == Decimal("0.00")
    assert zero_result.category_shares[0].percentage_of_classified == Decimal("0.00")


def test_non_classified_states_and_uncategorized_are_separated_without_contaminating_categories() -> None:
    service, wf, cwf = _build_service()
    rec = _make_record(document_id=1, total_amount=Decimal("200.00"))
    wf.list_history.return_value = [rec]

    entries = [
        (_make_item(item_number=1, total_price=Decimal("10.00")), _make_cat_result(category=None, status=CategorizationStatus.AMBIGUOUS)),
        (_make_item(item_number=2, total_price=None), _make_cat_result(category=None, status=CategorizationStatus.AMBIGUOUS)),
        (_make_item(item_number=3, total_price=Decimal("20.00")), _make_cat_result(category=None, status=CategorizationStatus.UNCLASSIFIED)),
        (_make_item(item_number=4, total_price=None), _make_cat_result(category=None, status=CategorizationStatus.UNCLASSIFIED)),
        (_make_item(item_number=5, total_price=Decimal("30.00")), _make_cat_result(category=None, status=CategorizationStatus.FALLBACK_UNAVAILABLE)),
        (_make_item(item_number=6, total_price=None), _make_cat_result(category=None, status=CategorizationStatus.FALLBACK_UNAVAILABLE)),
        (_make_item(item_number=7, total_price=Decimal("40.00")), None),
        (_make_item(item_number=8, total_price=None), None),
    ]
    cwf.list_entries_for_aggregation.return_value = entries

    result = service.analyze_period()

    assert result.total_classified_amount == Decimal("0.00")
    assert result.category_shares == ()
    assert result.ambiguous_amount == Decimal("10.00")
    assert result.ambiguous_confirmed_price_count == 1
    assert result.ambiguous_unconfirmed_price_count == 1
    assert result.unclassified_amount == Decimal("20.00")
    assert result.unclassified_confirmed_price_count == 1
    assert result.unclassified_unconfirmed_price_count == 1
    assert result.fallback_unavailable_amount == Decimal("30.00")
    assert result.fallback_unavailable_confirmed_price_count == 1
    assert result.fallback_unavailable_unconfirmed_price_count == 1
    assert result.uncategorized_amount == Decimal("40.00")
    assert result.uncategorized_confirmed_price_count == 1
    assert result.uncategorized_unconfirmed_price_count == 1


def test_pagination_fetches_all_pages_and_deduplicates_documents() -> None:
    service, wf, cwf = _build_service(page_size=2)
    r1 = _make_record(document_id=1, total_amount=Decimal("10.00"))
    r2 = _make_record(document_id=2, total_amount=Decimal("20.00"))
    r3 = _make_record(document_id=3, total_amount=Decimal("30.00"))

    # r2 aparece duplicado entre páginas; não deve inflar o total
    wf.list_history.side_effect = [
        [r1, r2],
        [r2, r3],
        [],
    ]
    cwf.list_entries_for_aggregation.return_value = []

    result = service.analyze_period()

    assert result.overview.documents_count == 3
    assert result.overview.total_confirmed_amount == Decimal("60.00")
    assert result.overview.average_ticket == Decimal("20.00")
    cwf.list_entries_for_aggregation.assert_called_once_with([1, 2, 3])
    cwf.categorize_document.assert_not_called()


def test_no_double_counting_between_document_total_and_items() -> None:
    service, wf, cwf = _build_service()
    item = _make_item(total_price=Decimal("45.00"))
    rec = _make_record(document_id=1, total_amount=Decimal("40.00"), items=(item,))
    wf.list_history.return_value = [rec]
    cwf.list_entries_for_aggregation.return_value = [
        (item, _make_cat_result(category=ProductCategory.OUTROS, status=CategorizationStatus.CLASSIFIED))
    ]

    result = service.analyze_period()

    assert result.overview.total_confirmed_amount == Decimal("40.00")
    assert result.total_classified_amount == Decimal("45.00")


def test_model_invariants_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        FinancialOverview(
            documents_count=1,
            confirmed_documents_count=0,
            unconfirmed_documents_count=1,
            total_confirmed_amount=Decimal("0.00"),
            average_ticket=Decimal("10.00"),
        )

    with pytest.raises(TypeError):
        FinancialOverview(
            documents_count=True,  # type: ignore[arg-type]
            confirmed_documents_count=1,
            unconfirmed_documents_count=0,
            total_confirmed_amount=Decimal("10.00"),
            average_ticket=Decimal("10.00"),
        )

    with pytest.raises(ValueError):
        CategoryShare(
            category=ProductCategory.OUTROS,
            total_amount=Decimal("10.00"),
            percentage_of_classified=Decimal("101.00"),
            confirmed_price_items_count=1,
            unconfirmed_price_items_count=0,
        )


def test_analyze_period_forwards_temporal_and_issuer_filters_unmodified() -> None:
    service, wf, cwf = _build_service(page_size=100)
    wf.list_history.return_value = []

    aware_from = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    naive_to = datetime(2026, 12, 31, 23, 59, 59)

    service.analyze_period(
        issuer_id=42,
        issued_from=aware_from,
        issued_to=naive_to,
    )

    wf.list_history.assert_called_once_with(
        issuer_id=42,
        issued_from=aware_from,
        issued_to=naive_to,
        limit=100,
        offset=0,
    )
    cwf.list_entries_for_aggregation.assert_not_called()


def test_percentage_rounding_with_repeating_decimals() -> None:
    service, wf, cwf = _build_service()
    rec = _make_record(document_id=1, total_amount=Decimal("1.00"))
    wf.list_history.return_value = [rec]

    # 3 categorias com valores iguais (total = 1.00 -> 33.33% cada em ROUND_HALF_UP)
    cwf.list_entries_for_aggregation.return_value = [
        (_make_item(item_number=1, total_price=Decimal("0.34")), _make_cat_result(category=ProductCategory.HORTIFRUTI, status=CategorizationStatus.CLASSIFIED)),
        (_make_item(item_number=2, total_price=Decimal("0.33")), _make_cat_result(category=ProductCategory.BEBIDAS, status=CategorizationStatus.CLASSIFIED)),
        (_make_item(item_number=3, total_price=Decimal("0.33")), _make_cat_result(category=ProductCategory.LIMPEZA, status=CategorizationStatus.CLASSIFIED)),
    ]

    result = service.analyze_period()

    assert result.total_classified_amount == Decimal("1.00")
    assert [s.percentage_of_classified for s in result.category_shares] == [
        Decimal("34.00"),
        Decimal("33.00"),
        Decimal("33.00"),
    ]

    # 3 categorias com valores exatamente iguais (0.33 cada -> total 0.99 -> 33.33% cada)
    cwf.list_entries_for_aggregation.return_value = [
        (_make_item(item_number=1, total_price=Decimal("0.33")), _make_cat_result(category=ProductCategory.HORTIFRUTI, status=CategorizationStatus.CLASSIFIED)),
        (_make_item(item_number=2, total_price=Decimal("0.33")), _make_cat_result(category=ProductCategory.BEBIDAS, status=CategorizationStatus.CLASSIFIED)),
        (_make_item(item_number=3, total_price=Decimal("0.33")), _make_cat_result(category=ProductCategory.LIMPEZA, status=CategorizationStatus.CLASSIFIED)),
    ]

    equal_result = service.analyze_period()
    assert equal_result.total_classified_amount == Decimal("0.99")
    assert all(
        s.percentage_of_classified == Decimal("33.33")
        for s in equal_result.category_shares
    )


def test_pagination_exact_multiple_of_page_size() -> None:
    service, wf, cwf = _build_service(page_size=2)
    r1 = _make_record(document_id=1, total_amount=Decimal("10.00"))
    r2 = _make_record(document_id=2, total_amount=Decimal("20.00"))
    r3 = _make_record(document_id=3, total_amount=Decimal("30.00"))
    r4 = _make_record(document_id=4, total_amount=Decimal("40.00"))

    wf.list_history.side_effect = [
        [r1, r2],
        [r3, r4],
        [],
    ]
    cwf.list_entries_for_aggregation.return_value = []

    result = service.analyze_period()

    assert wf.list_history.call_count == 3
    assert result.overview.documents_count == 4
    assert result.overview.total_confirmed_amount == Decimal("100.00")
    assert result.overview.average_ticket == Decimal("25.00")
    cwf.list_entries_for_aggregation.assert_called_once_with([1, 2, 3, 4])


def test_documents_without_items_preserve_fiscal_metrics_and_zero_categorization() -> None:
    service, wf, cwf = _build_service()
    rec = _make_record(document_id=1, total_amount=Decimal("55.00"), items=())
    wf.list_history.return_value = [rec]
    cwf.list_entries_for_aggregation.return_value = []

    result = service.analyze_period()

    assert result.overview.documents_count == 1
    assert result.overview.confirmed_documents_count == 1
    assert result.overview.total_confirmed_amount == Decimal("55.00")
    assert result.overview.average_ticket == Decimal("55.00")
    assert result.total_classified_amount == Decimal("0.00")
    assert result.category_shares == ()
    assert result.uncategorized_confirmed_price_count == 0


def test_exceptions_from_dependent_workflows_are_propagated() -> None:
    service, wf, cwf = _build_service()
    wf.list_history.side_effect = RuntimeError("Falha simulada no histórico")

    with pytest.raises(RuntimeError, match="Falha simulada no histórico"):
        service.analyze_period()

    wf2, cwf2 = MagicMock(spec=NFCeWorkflowService), MagicMock(spec=NFCeCategorizationWorkflowService)
    wf2.list_history.return_value = [_make_record(document_id=1, total_amount=Decimal("10.00"))]
    cwf2.list_entries_for_aggregation.side_effect = RuntimeError("Falha simulada na categorização")
    service2 = FinancialAnalysisService(wf2, cwf2)

    with pytest.raises(RuntimeError, match="Falha simulada na categorização"):
        service2.analyze_period()
