"""Testes unitários para o parser HTML da NFC-e SEFAZ-RS / SVRS."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from pathlib import Path

import pytest

from src.models.nfce_document import (
    DataProvenance,
    NFCeConsultationStatus,
    NFCeEnvironment,
)
from src.services.nfce_parser_service import NFCeParserService

FIXTURE_HTML_PATH = Path("tests/fixtures/nfce/sefaz_rs_sample.html")


def test_parse_real_sanitized_fixture_returns_complete_success() -> None:
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8")
    service = NFCeParserService()

    result = service.parse_html(html)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.SUCCESS
    assert result.warnings == []
    assert result.document is not None

    doc = result.document
    assert doc.access_key == "43260100000000000000650010000000011000000010"
    assert doc.environment is NFCeEnvironment.PRODUCAO
    assert doc.number == "000001"
    assert doc.series == "1"
    assert doc.issued_at == datetime(2026, 12, 8, 10, 30, 0)
    assert doc.authorization_protocol == "143000000000001"

    assert doc.issuer.name == "SUPERMERCADO EXEMPLO LTDA."
    assert doc.issuer.cnpj == "00.000.000/0001-00"
    assert doc.issuer.ie is None
    assert doc.issuer.address == "RUA EXEMPLO, 100, CENTRO, PORTO ALEGRE, RS"
    assert doc.issuer.field_provenance["ie"] is DataProvenance.ABSENT

    assert doc.declared_items_count == 2
    assert doc.total_amount == Decimal("40.64")
    assert doc.subtotal_amount is None
    assert doc.discount_amount is None

    assert len(doc.items) == 2
    item1, item2 = doc.items
    assert item1.item_number == 1
    assert item1.description == "PAPEL HIG NEED 60M PREMIUM 16"
    assert item1.code == "32705"
    assert item1.quantity == Decimal("1")
    assert item1.unit == "UN"
    assert item1.unit_price == Decimal("24.98")
    assert item1.total_price == Decimal("24.98")
    assert item1.ean is None
    assert item1.field_provenance["ean"] is DataProvenance.ABSENT

    assert item2.item_number == 2
    assert item2.description == "COXA SOBRE COXA TEMPERADA KG"
    assert item2.code == "25501"
    assert item2.quantity == Decimal("1.046")
    assert item2.unit == "KG"
    assert item2.unit_price == Decimal("14.97")
    assert item2.total_price == Decimal("15.66")

    assert len(doc.payments) == 1
    assert doc.payments[0].method == "Cartão de Crédito"
    assert doc.payments[0].amount == Decimal("40.64")


@pytest.mark.parametrize("empty_html", ["", "   \n\t  "])
def test_empty_html_returns_empty_response(empty_html: str) -> None:
    result = NFCeParserService().parse_html(empty_html)
    assert result.success is False
    assert result.status is NFCeConsultationStatus.EMPTY_RESPONSE
    assert result.document is None


def test_unrecognized_html_layout_returns_layout_unrecognized() -> None:
    result = NFCeParserService().parse_html("<html><body><h1>Página Genérica</h1></body></html>")
    assert result.success is False
    assert result.status is NFCeConsultationStatus.LAYOUT_UNRECOGNIZED
    assert result.document is None


@pytest.mark.parametrize(
    ("html_snippet", "expected_status"),
    [
        (
            "<html><body><div class='g-recaptcha'></div></body></html>",
            NFCeConsultationStatus.CAPTCHA_OR_BOT_BLOCK,
        ),
        (
            "<html><body><p>NFC-e não encontrada na base da SEFAZ-RS.</p></body></html>",
            NFCeConsultationStatus.NOT_FOUND,
        ),
        (
            "<html><body><p>Nota emitida em contingência, aguardando transmissão.</p></body></html>",
            NFCeConsultationStatus.PENDING_CONTINGENCY,
        ),
    ],
)
def test_special_pages_are_classified_correctly(
    html_snippet: str,
    expected_status: NFCeConsultationStatus,
) -> None:
    result = NFCeParserService().parse_html(html_snippet)
    assert result.success is False
    assert result.status is expected_status
    assert result.document is None


def test_missing_or_invalid_access_key_returns_parse_error() -> None:
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "4326 0100 0000 0000 0000 6500 1000 0000 0110 0000 0010",
        "CHAVE-INVALIDA",
    )
    result = NFCeParserService().parse_html(html)
    assert result.success is False
    assert result.status is NFCeConsultationStatus.PARSE_ERROR
    assert result.document is None


def test_item_with_missing_description_is_discarded_preserving_valid_items() -> None:
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        '<span class="txtTit">PAPEL HIG NEED 60M PREMIUM 16</span>',
        '<span class="txtTit">   </span>',
    )
    result = NFCeParserService().parse_html(html)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert result.document is not None
    assert len(result.document.items) == 1
    assert result.document.items[0].description == "COXA SOBRE COXA TEMPERADA KG"
    assert "items[1]" in result.document.missing_fields
    assert any("Item 1 descartado" in w for w in result.warnings)


def test_item_with_invalid_optional_decimal_preserves_item_with_unconfirmed() -> None:
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "<strong>Qtde.:</strong>1,046",
        "<strong>Qtde.:</strong>0",
    )
    result = NFCeParserService().parse_html(html)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert result.document is not None
    assert len(result.document.items) == 2
    item2 = result.document.items[1]
    assert item2.quantity is None
    assert item2.field_provenance["quantity"] is DataProvenance.UNCONFIRMED
    assert any("quantity" in w for w in result.warnings)


def test_all_items_invalid_returns_partial_success_with_empty_items() -> None:
    html = (
        FIXTURE_HTML_PATH.read_text(encoding="utf-8")
        .replace('<span class="txtTit">PAPEL HIG NEED 60M PREMIUM 16</span>', "")
        .replace('<span class="txtTit">COXA SOBRE COXA TEMPERADA KG</span>', "")
    )
    result = NFCeParserService().parse_html(html)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert result.document is not None
    assert result.document.items == []
    assert any("Nenhum item válido" in w for w in result.warnings)


def test_invalid_or_absent_total_amount_returns_partial_success() -> None:
    html_invalid = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        '<span class="totalNumb txtMax">40,64</span>',
        '<span class="totalNumb txtMax">INVALIDO</span>',
    )
    res_invalid = NFCeParserService().parse_html(html_invalid)
    assert res_invalid.success is True
    assert res_invalid.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert res_invalid.document is not None
    assert res_invalid.document.total_amount is None
    assert res_invalid.document.field_provenance["total_amount"] is DataProvenance.UNCONFIRMED

    html_absent = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        '<label>Valor a pagar R$:</label><span class="totalNumb txtMax">40,64</span>',
        "",
    )
    res_absent = NFCeParserService().parse_html(html_absent)
    assert res_absent.success is True
    assert res_absent.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert res_absent.document is not None
    assert res_absent.document.total_amount is None
    assert res_absent.document.field_provenance["total_amount"] is DataProvenance.ABSENT


def test_payments_do_not_capture_total_or_taxes_despite_repeated_ids() -> None:
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8")
    result = NFCeParserService().parse_html(html)

    assert result.document is not None
    assert len(result.document.payments) == 1
    assert result.document.payments[0].method == "Cartão de Crédito"
    assert result.document.payments[0].amount == Decimal("40.64")
    assert result.document.total_amount != Decimal("7.73")


def test_valid_nfce_with_incidental_special_phrase_is_not_misclassified() -> None:
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "OBRIGADO PELA PREFERENCIAVOLTE SEMPRE",
        "OBRIGADO PELA PREFERENCIA - Nota não encontrada? Consulte em contingência.",
    )
    result = NFCeParserService().parse_html(html)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.SUCCESS
    assert result.document is not None
    assert len(result.document.items) == 2


def test_multiple_payments_are_extracted_in_order() -> None:
    extra_payment = (
        '<div id="linhaTotal"><label class="tx">Dinheiro</label>'
        '<span class="totalNumb">10,00</span></div>'
    )
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "Cartão de Crédito\n\n\t\t\t\t\t\t\t\t\t\t</label><span class=\"totalNumb\">40,64</span></div>",
        "Cartão de Crédito</label><span class=\"totalNumb\">30,64</span></div>" + extra_payment,
    )
    result = NFCeParserService().parse_html(html)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.SUCCESS
    assert result.document is not None
    assert len(result.document.payments) == 2
    assert result.document.payments[0].method == "Cartão de Crédito"
    assert result.document.payments[0].amount == Decimal("30.64")
    assert result.document.payments[1].method == "Dinheiro"
    assert result.document.payments[1].amount == Decimal("10.00")


def test_payment_with_invalid_amount_sets_unconfirmed_and_partial_success() -> None:
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "Cartão de Crédito\n\n\t\t\t\t\t\t\t\t\t\t</label><span class=\"totalNumb\">40,64</span>",
        "Cartão de Crédito</label><span class=\"totalNumb\">INVALIDO</span>",
    )
    result = NFCeParserService().parse_html(html)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert result.document is not None
    assert len(result.document.payments) == 1
    assert result.document.payments[0].method == "Cartão de Crédito"
    assert result.document.payments[0].amount is None
    assert result.document.payments[0].field_provenance["amount"] is DataProvenance.UNCONFIRMED


def test_declared_items_count_mismatch_sets_partial_success_and_warning() -> None:
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "<label>Qtd. total de itens:</label><span class=\"totalNumb\">2</span>",
        "<label>Qtd. total de itens:</label><span class=\"totalNumb\">5</span>",
    )
    result = NFCeParserService().parse_html(html)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert result.document is not None
    assert result.document.declared_items_count == 5
    assert len(result.document.items) == 2
    assert any("Divergência" in w for w in result.warnings)


def test_declared_items_count_invalid_sets_unconfirmed_and_partial_success() -> None:
    html = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "<label>Qtd. total de itens:</label><span class=\"totalNumb\">2</span>",
        "<label>Qtd. total de itens:</label><span class=\"totalNumb\">ABC</span>",
    )
    result = NFCeParserService().parse_html(html)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert result.document is not None
    assert result.document.declared_items_count is None
    assert result.document.field_provenance["declared_items_count"] is DataProvenance.UNCONFIRMED
    assert len(result.document.items) == 2
