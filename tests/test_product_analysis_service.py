from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from src.models.nfce_document import (
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeIssuer,
    NFCeItem,
)
from src.models.product_analysis import (
    ProductAnalysisResult,
    ProductIdentity,
    ProductIdentityMethod,
    ProductQuantityByUnit,
    validate_gtin,
)
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.nfce_workflow_service import NFCeWorkflowService
from src.services.product_analysis_service import ProductAnalysisService


def _make_item(
    *,
    description: str = "ARROZ TIPO 1",
    ean: str | None = None,
    quantity: Decimal | None = Decimal("1"),
    unit: str | None = "UN",
    total_price: Decimal | None = Decimal("10.00"),
) -> NFCeItem:
    return NFCeItem(
        description=description,
        ean=ean,
        quantity=quantity,
        unit=unit,
        unit_price=total_price,
        total_price=total_price,
    )


def _make_record(
    *,
    document_id: int,
    items: tuple[NFCeItem, ...] = (),
    total_amount: Decimal | None = Decimal("100.00"),
) -> StoredNFCeRecord:
    doc = NFCeDocument(
        access_key=f"{document_id:044d}",
        issuer=NFCeIssuer(name="MERCADO TESTE", cnpj="00000000000100"),
        environment=NFCeEnvironment.PRODUCAO,
        issued_at=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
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


def _build_service(*, page_size: int = 500) -> tuple[ProductAnalysisService, MagicMock]:
    wf = MagicMock(spec=NFCeWorkflowService)
    return ProductAnalysisService(wf, page_size=page_size), wf


def test_validate_gtin_supported_lengths_and_invalid_cases() -> None:
    # GTIN-8, GTIN-12, GTIN-13, GTIN-14 válidos
    assert validate_gtin("78910001") is None  # dígito inválido
    assert validate_gtin("78910003") == "78910003"  # GTIN-8 válido
    assert validate_gtin("012345678905") == "012345678905"  # GTIN-12 com zero à esquerda
    assert validate_gtin(" 7891000100103 ") == "7891000100103"  # GTIN-13 com espaços
    assert validate_gtin("07891000100103") == "07891000100103"  # GTIN-14 válido

    # Inválidos
    assert validate_gtin(None) is None
    assert validate_gtin("") is None
    assert validate_gtin("0000000000000") is None
    assert validate_gtin("789100010010A") is None
    assert validate_gtin("1234567") is None


def test_identity_gtin_groups_different_descriptions_and_distinguishes_same_name_different_gtin() -> None:
    service, wf = _build_service()
    r1 = _make_record(
        document_id=1,
        items=(
            _make_item(description="LEITE INTEGRAL 1L", ean="7891000100103", total_price=Decimal("5.00")),
            _make_item(description="CAFE TORRADO", ean="78910003", total_price=Decimal("15.00")),
        ),
    )
    r2 = _make_record(
        document_id=2,
        items=(
            _make_item(description="LEITE INT. 1L", ean="7891000100103", total_price=Decimal("6.00")),
            _make_item(description="CAFE TORRADO", ean="012345678905", total_price=Decimal("12.00")),
        ),
    )
    wf.list_history.return_value = [r1, r2]

    result = service.analyze_products()

    assert len(result.products) == 3
    by_key = {p.identity.canonical_key: p for p in result.products}
    assert by_key["gtin:7891000100103"].occurrences_count == 2
    assert by_key["gtin:7891000100103"].distinct_documents_count == 2
    assert by_key["gtin:7891000100103"].total_confirmed_amount == Decimal("11.00")
    assert "gtin:78910003" in by_key
    assert "gtin:012345678905" in by_key


def test_identity_fallback_by_normalized_description_and_no_fuzzy_grouping() -> None:
    service, wf = _build_service()
    r1 = _make_record(
        document_id=1,
        items=(
            _make_item(description="Maçã Gala Kg", ean="INVALIDO", total_price=Decimal("8.00")),
            _make_item(description="MACA FUJI KG", ean=None, total_price=Decimal("9.00")),
            _make_item(description="---", ean=None, total_price=Decimal("4.00")),  # normaliza para vazio
        ),
    )
    r2 = _make_record(
        document_id=2,
        items=(
            _make_item(description="MACA GALA KG!", ean=None, total_price=Decimal("7.00")),
        ),
    )
    wf.list_history.return_value = [r1, r2]

    result = service.analyze_products()

    assert result.unidentified_items_count == 1
    assert result.total_confirmed_items_amount == Decimal("28.00")
    assert len(result.products) == 2
    by_key = {p.identity.canonical_key: p for p in result.products}
    assert by_key["desc:MACA GALA KG"].total_confirmed_amount == Decimal("15.00")
    assert by_key["desc:MACA FUJI KG"].total_confirmed_amount == Decimal("9.00")


def test_repeated_product_in_same_document_and_missing_prices() -> None:
    service, wf = _build_service()
    rec = _make_record(
        document_id=1,
        total_amount=Decimal("50.00"),
        items=(
            _make_item(description="BANANA", quantity=Decimal("1"), total_price=Decimal("10.00")),
            _make_item(description="BANANA", quantity=Decimal("2"), total_price=None),
        ),
    )
    wf.list_history.return_value = [rec]

    result = service.analyze_products()

    assert result.total_confirmed_items_amount == Decimal("10.00")
    assert result.confirmed_price_items_count == 1
    assert result.unconfirmed_price_items_count == 1
    prod = result.products[0]
    assert prod.occurrences_count == 2
    assert prod.distinct_documents_count == 1
    assert prod.total_confirmed_amount == Decimal("10.00")
    assert prod.confirmed_price_count == 1
    assert prod.unconfirmed_price_count == 1
    assert prod.percentage_of_total_spend == Decimal("100.00")


def test_zero_spend_denominator_and_percentage_rounding() -> None:
    service, wf = _build_service()
    rec = _make_record(
        document_id=1,
        items=(
            _make_item(description="ITEM A", total_price=None),
        ),
    )
    wf.list_history.return_value = [rec]

    zero_res = service.analyze_products()
    assert zero_res.total_confirmed_items_amount == Decimal("0.00")
    assert zero_res.products[0].percentage_of_total_spend == Decimal("0.00")

    rec2 = _make_record(
        document_id=2,
        items=(
            _make_item(description="ITEM A", total_price=Decimal("0.33")),
            _make_item(description="ITEM B", total_price=Decimal("0.33")),
            _make_item(description="ITEM C", total_price=Decimal("0.33")),
        ),
    )
    wf.list_history.return_value = [rec2]
    round_res = service.analyze_products()
    assert all(p.percentage_of_total_spend == Decimal("33.33") for p in round_res.products)


def test_quantities_normalized_and_separated_by_unit() -> None:
    service, wf = _build_service()
    rec = _make_record(
        document_id=1,
        items=(
            _make_item(description="AGUA", ean="78910003", quantity=Decimal("2"), unit="un"),
            _make_item(description="AGUA", ean="78910003", quantity=Decimal("3"), unit="UND"),
            _make_item(description="AGUA", ean="78910003", quantity=Decimal("1"), unit="UNID"),
            _make_item(description="AGUA", ean="78910003", quantity=Decimal("1.5"), unit="L"),
            _make_item(description="AGUA", ean="78910003", quantity=Decimal("500"), unit="ML"),
            _make_item(description="AGUA", ean="78910003", quantity=None, unit=None),
        ),
    )
    wf.list_history.return_value = [rec]

    result = service.analyze_products()
    q_by_unit = {q.unit: q for q in result.products[0].quantities_by_unit}

    assert q_by_unit["UN"] == ProductQuantityByUnit("UN", Decimal("6"), 3, 0)
    assert q_by_unit["L"] == ProductQuantityByUnit("L", Decimal("1.5"), 1, 0)
    assert q_by_unit["ML"] == ProductQuantityByUnit("ML", Decimal("500"), 1, 0)
    assert q_by_unit["UNIDADE_NAO_INFORMADA"] == ProductQuantityByUnit(
        "UNIDADE_NAO_INFORMADA", Decimal("0"), 0, 1
    )


def test_pagination_exact_multiple_deduplication_and_exception_propagation() -> None:
    service, wf = _build_service(page_size=2)
    r1 = _make_record(document_id=1, items=(_make_item(description="P1", total_price=Decimal("10.00")),))
    r2 = _make_record(document_id=2, items=(_make_item(description="P2", total_price=Decimal("20.00")),))
    wf.list_history.side_effect = [[r1, r2], [r2], ]

    res = service.analyze_products()
    assert res.total_confirmed_items_amount == Decimal("30.00")
    assert wf.list_history.call_count == 2

    wf.list_history.side_effect = RuntimeError("Erro no banco")
    with pytest.raises(RuntimeError, match="Erro no banco"):
        service.analyze_products()


def test_model_invariants_and_immutability() -> None:
    ident = ProductIdentity(
        method=ProductIdentityMethod.GTIN,
        canonical_key="gtin:78910003",
        gtin="78910003",
    )
    with pytest.raises(AttributeError):
        ident.gtin = "00000000"  # type: ignore[misc]

    with pytest.raises(TypeError):
        ProductQuantityByUnit(
            unit="UN",
            confirmed_quantity=Decimal("1"),
            confirmed_quantity_count=True,  # type: ignore[arg-type]
            unconfirmed_quantity_count=0,
        )

    with pytest.raises(ValueError):
        ProductQuantityByUnit(
            unit="UN",
            confirmed_quantity=Decimal("-1"),
            confirmed_quantity_count=1,
            unconfirmed_quantity_count=0,
        )


def test_validate_gtin_rejects_unicode_non_ascii_digits() -> None:
    assert validate_gtin("٧٨٩١٠٠٠٣") is None


def test_analyze_products_empty_period_returns_empty_result() -> None:
    service, wf = _build_service()
    wf.list_history.return_value = []

    result = service.analyze_products()

    assert result == ProductAnalysisResult(
        products=(),
        total_confirmed_items_amount=Decimal("0.00"),
        total_occurrences_count=0,
        confirmed_price_items_count=0,
        unconfirmed_price_items_count=0,
        unidentified_items_count=0,
    )


def test_analyze_products_forwards_filters_to_list_history() -> None:
    service, wf = _build_service(page_size=250)
    wf.list_history.return_value = []

    dt_from = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    dt_to = datetime(2026, 12, 31, 23, 59, 59)

    service.analyze_products(
        issuer_id=7,
        issued_from=dt_from,
        issued_to=dt_to,
    )

    wf.list_history.assert_called_once_with(
        issuer_id=7,
        issued_from=dt_from,
        issued_to=dt_to,
        limit=250,
        offset=0,
    )


def test_quantities_kg_and_g_remain_separate_without_conversion() -> None:
    service, wf = _build_service()
    rec = _make_record(
        document_id=1,
        items=(
            _make_item(description="QUEIJO", ean="78910003", quantity=Decimal("1.250"), unit="KG"),
            _make_item(description="QUEIJO", ean="78910003", quantity=Decimal("500"), unit="g"),
        ),
    )
    wf.list_history.return_value = [rec]

    result = service.analyze_products()
    q_by_unit = {q.unit: q for q in result.products[0].quantities_by_unit}

    assert q_by_unit["KG"] == ProductQuantityByUnit("KG", Decimal("1.250"), 1, 0)
    assert q_by_unit["G"] == ProductQuantityByUnit("G", Decimal("500"), 1, 0)


def test_determinism_representative_description_and_sorting_independent_of_document_order() -> None:
    service, wf = _build_service()
    r1 = _make_record(
        document_id=1,
        items=(
            _make_item(description="LEITE BETA", ean="78910003", total_price=Decimal("10.00")),
            _make_item(description="PRODUTO B", ean=None, total_price=Decimal("10.00")),
        ),
    )
    r2 = _make_record(
        document_id=2,
        items=(
            _make_item(description="LEITE ALFA", ean="78910003", total_price=Decimal("10.00")),
            _make_item(description="PRODUTO A", ean=None, total_price=Decimal("20.00")),
        ),
    )

    wf.list_history.return_value = [r1, r2]
    res_order_1 = service.analyze_products()

    wf.list_history.return_value = [r2, r1]
    res_order_2 = service.analyze_products()

    assert res_order_1 == res_order_2
    assert res_order_1.products[0].representative_description == "LEITE ALFA"


def _make_record_with_date(
    *,
    document_id: int,
    issued_at: datetime | None,
    items: tuple[NFCeItem, ...] = (),
) -> StoredNFCeRecord:
    doc = NFCeDocument(
        access_key=f"{document_id:044d}",
        issuer=NFCeIssuer(name="MERCADO TESTE", cnpj="00000000000100"),
        environment=NFCeEnvironment.PRODUCAO,
        issued_at=issued_at,
        total_amount=Decimal("100.00"),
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


def test_recurrence_distinct_documents_vs_multiple_lines_same_document() -> None:
    service, wf = _build_service()
    # Produto A em 1 documento com 2 linhas -> is_recurring=False
    # Produto B em 2 documentos distintos -> is_recurring=True
    r1 = _make_record_with_date(
        document_id=1,
        issued_at=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
        items=(
            _make_item(description="PRODUTO A", total_price=Decimal("5.00")),
            _make_item(description="PRODUTO A", total_price=Decimal("5.00")),
            _make_item(description="PRODUTO B", total_price=Decimal("10.00")),
        ),
    )
    r2 = _make_record_with_date(
        document_id=2,
        issued_at=datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc),
        items=(
            _make_item(description="PRODUTO B", total_price=Decimal("10.00")),
        ),
    )
    wf.list_history.return_value = [r1, r2]

    res = service.analyze_products()
    by_key = {p.identity.canonical_key: p for p in res.products}
    assert by_key["desc:PRODUTO A"].is_recurring is False
    assert by_key["desc:PRODUTO B"].is_recurring is True


def test_temporal_metrics_aware_naive_mixed_and_same_day() -> None:
    from datetime import timedelta

    service, wf = _build_service()
    tz_minus_3 = timezone(timedelta(hours=-3))

    # Fusos diferentes convertidos para UTC + arredondamento de intervalo
    r1 = _make_record_with_date(
        document_id=1,
        issued_at=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        items=(
            _make_item(description="CAFE", total_price=Decimal("10.00")),
            _make_item(description="LEITE", total_price=Decimal("5.00")),
            _make_item(description="ARROZ", total_price=Decimal("20.00")),
        ),
    )
    r2 = _make_record_with_date(
        document_id=2,
        issued_at=datetime(2026, 12, 1, 9, 0, tzinfo=tz_minus_3),  # == 12:00 UTC (mesma data!)
        items=(
            _make_item(description="LEITE", total_price=Decimal("5.00")),
        ),
    )
    r3 = _make_record_with_date(
        document_id=3,
        issued_at=datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc),  # 3 dias depois de r1
        items=(
            _make_item(description="CAFE", total_price=Decimal("10.00")),
        ),
    )
    r4 = _make_record_with_date(
        document_id=4,
        issued_at=datetime(2026, 12, 5, 12, 0),  # naive -> mistura com r1 (aware) em ARROZ
        items=(
            _make_item(description="ARROZ", total_price=Decimal("20.00")),
            _make_item(description="FEIJAO", total_price=Decimal("8.00")),
        ),
    )
    r5 = _make_record_with_date(
        document_id=5,
        issued_at=datetime(2026, 12, 7, 12, 0),  # naive -> 2 dias depois de r4
        items=(
            _make_item(description="FEIJAO", total_price=Decimal("8.00")),
        ),
    )
    r6 = _make_record_with_date(
        document_id=6,
        issued_at=None,
        items=(
            _make_item(description="SAL", total_price=Decimal("3.00")),
        ),
    )
    wf.list_history.return_value = [r1, r2, r3, r4, r5, r6]

    res = service.analyze_products()
    by_key = {p.identity.canonical_key: p for p in res.products}

    # CAFE: 2 datas aware (1/12 e 4/12 -> 3.00 dias)
    assert by_key["desc:CAFE"].last_purchased_at == datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    assert by_key["desc:CAFE"].average_days_between_purchases == Decimal("3.00")

    # LEITE: 2 documentos na mesma data UTC -> 0.00 dias
    assert by_key["desc:LEITE"].last_purchased_at == datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    assert by_key["desc:LEITE"].average_days_between_purchases == Decimal("0.00")

    # ARROZ: mistura aware e naive -> None para ambos
    assert by_key["desc:ARROZ"].last_purchased_at is None
    assert by_key["desc:ARROZ"].average_days_between_purchases is None

    # FEIJAO: ambas naive -> preservadas sem timezone
    assert by_key["desc:FEIJAO"].last_purchased_at == datetime(2026, 12, 7, 12, 0)
    assert by_key["desc:FEIJAO"].last_purchased_at.tzinfo is None
    assert by_key["desc:FEIJAO"].average_days_between_purchases == Decimal("2.00")

    # SAL: data ausente -> None
    assert by_key["desc:SAL"].last_purchased_at is None
    assert by_key["desc:SAL"].average_days_between_purchases is None


def test_price_summary_by_unit_precision_zero_and_missing() -> None:
    from src.models.product_analysis import ProductPriceSummary

    service, wf = _build_service()
    rec = _make_record_with_date(
        document_id=1,
        issued_at=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        items=(
            NFCeItem(
                description="UVA",
                quantity=Decimal("2"),
                unit="KG",
                unit_price=Decimal("10.00"),
                total_price=Decimal("20.00"),
                discount_amount=Decimal("2.00"),  # não deve alterar unit_price
            ),
            NFCeItem(
                description="UVA",
                quantity=Decimal("1"),
                unit="KG",
                unit_price=Decimal("10.005"),  # preserva >2 casas decimais na média
                total_price=Decimal("10.01"),
            ),
            NFCeItem(
                description="UVA",
                quantity=Decimal("1"),
                unit="UN",
                unit_price=Decimal("0"),  # preço zero é válido
                total_price=Decimal("0"),
            ),
            NFCeItem(
                description="UVA",
                quantity=Decimal("1"),
                unit="G",
                unit_price=None,  # total_price não substitui unit_price
                total_price=Decimal("5.00"),
            ),
        ),
    )
    wf.list_history.return_value = [rec]

    res = service.analyze_products()
    prices_by_unit = {ps.unit: ps for ps in res.products[0].price_summary_by_unit}

    assert prices_by_unit["KG"] == ProductPriceSummary(
        unit="KG",
        min_unit_price=Decimal("10.00"),
        avg_unit_price=Decimal("10.0025"),
        max_unit_price=Decimal("10.005"),
        observations_count=2,
        unconfirmed_price_count=0,
    )
    assert prices_by_unit["UN"] == ProductPriceSummary(
        unit="UN",
        min_unit_price=Decimal("0"),
        avg_unit_price=Decimal("0"),
        max_unit_price=Decimal("0"),
        observations_count=1,
        unconfirmed_price_count=0,
    )
    assert prices_by_unit["G"] == ProductPriceSummary(
        unit="G",
        min_unit_price=None,
        avg_unit_price=None,
        max_unit_price=None,
        observations_count=0,
        unconfirmed_price_count=1,
    )


def test_product_price_summary_invariants() -> None:
    from src.models.product_analysis import ProductPriceSummary

    with pytest.raises(TypeError):
        ProductPriceSummary(
            unit="UN",
            min_unit_price=Decimal("1"),
            avg_unit_price=Decimal("1"),
            max_unit_price=Decimal("1"),
            observations_count=True,  # type: ignore[arg-type]
            unconfirmed_price_count=0,
        )

    with pytest.raises(ValueError):
        ProductPriceSummary(
            unit="UN",
            min_unit_price=Decimal("5"),
            avg_unit_price=Decimal("3"),  # avg < min inválido
            max_unit_price=Decimal("10"),
            observations_count=2,
            unconfirmed_price_count=0,
        )

    with pytest.raises(ValueError):
        ProductPriceSummary(
            unit="UN",
            min_unit_price=Decimal("1"),
            avg_unit_price=Decimal("1"),
            max_unit_price=Decimal("1"),
            observations_count=0,  # exige None nos preços
            unconfirmed_price_count=1,
        )
