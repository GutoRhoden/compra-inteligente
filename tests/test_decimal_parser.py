"""Testes unitários para o parser decimal brasileiro e consistência decimal dos modelos NFC-e."""

from __future__ import annotations

import ast
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import pytest

import src.utils.decimal_parser as decimal_parser_module
from src.models.nfce_document import (
    DataProvenance,
    NFCeConsultationResult,
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeIssuer,
    NFCeItem,
    NFCePayment,
)
from src.utils.decimal_parser import (
    DecimalParseError,
    parse_brl_money,
    parse_brl_quantity,
    parse_brl_unit_price,
)

SYNTHETIC_ACCESS_KEY = "43260100000000000000650010000000011000000010"


@pytest.mark.parametrize(
    ("raw", "expected_str", "expected_exp"),
    [
        ("1.234,56", "1234.56", -2),
        ("1234,56", "1234.56", -2),
        ("R$ 1.234,56", "1234.56", -2),
        ("R$1.234,56", "1234.56", -2),
        ("R$\xa01.234,56", "1234.56", -2),
        ("  R$  12.345.678,90  ", "12345678.90", -2),
        ("0,00", "0.00", -2),
        ("0,05", "0.05", -2),
    ],
)
def test_parse_brl_money_valid_cases(
    raw: str,
    expected_str: str,
    expected_exp: int,
) -> None:
    result = parse_brl_money(raw)

    assert isinstance(result, Decimal)
    assert result == Decimal(expected_str)
    assert str(result) == expected_str
    assert result.as_tuple().exponent == expected_exp


@pytest.mark.parametrize(
    ("raw", "expected_str", "expected_exp"),
    [
        ("4,98", "4.98", -2),
        ("5,899", "5.899", -3),
        ("R$ 0,0125", "0.0125", -4),
        ("12,1234567890", "12.1234567890", -10),
    ],
)
def test_parse_brl_unit_price_supports_extended_scale_without_rounding(
    raw: str,
    expected_str: str,
    expected_exp: int,
) -> None:
    result = parse_brl_unit_price(raw)

    assert result == Decimal(expected_str)
    assert str(result) == expected_str
    assert result.as_tuple().exponent == expected_exp


@pytest.mark.parametrize(
    ("raw", "expected_str", "expected_exp"),
    [
        ("0,450", "0.450", -3),
        ("2", "2", 0),
        ("15", "15", 0),
        ("1,25", "1.25", -2),
        ("2,0000", "2.0000", -4),
        ("1.250,500", "1250.500", -3),
    ],
)
def test_parse_brl_quantity_valid_cases_preserve_exact_scale(
    raw: str,
    expected_str: str,
    expected_exp: int,
) -> None:
    result = parse_brl_quantity(raw)

    assert isinstance(result, Decimal)
    assert result == Decimal(expected_str)
    assert str(result) == expected_str
    assert result.as_tuple().exponent == expected_exp


def test_monetary_vs_quantity_differentiation() -> None:
    # Símbolo monetário aceito em dinheiro, rejeitado em quantidade
    assert parse_brl_money("R$ 10,00") == Decimal("10.00")
    with pytest.raises(DecimalParseError):
        parse_brl_quantity("R$ 10,00")

    # Zero aceito por padrão em dinheiro (ex.: desconto 0,00), rejeitado por padrão em quantidade
    assert parse_brl_money("0,00") == Decimal("0.00")
    with pytest.raises(DecimalParseError):
        parse_brl_quantity("0,000")
    assert parse_brl_quantity("0,000", allow_zero=True) == Decimal("0.000")

    # Inteiro sem casas decimais aceito em quantidade, rejeitado por padrão em dinheiro
    assert parse_brl_quantity("3") == Decimal("3")
    with pytest.raises(DecimalParseError):
        parse_brl_money("3")

    # 3 casas decimais aceitas em quantidade (ex.: 0,450 kg), rejeitadas no total monetário padrão (2 casas)
    assert parse_brl_quantity("0,450") == Decimal("0.450")
    with pytest.raises(DecimalParseError):
        parse_brl_money("0,450")


def test_negative_values_controlled_by_context() -> None:
    for neg in ("-10,50", "-R$ 1.234,56", "R$ -1.234,56"):
        with pytest.raises(DecimalParseError):
            parse_brl_money(neg)

    assert parse_brl_money("-10,50", allow_negative=True) == Decimal("-10.50")
    assert parse_brl_money("-R$ 1.234,56", allow_negative=True) == Decimal("-1234.56")
    assert parse_brl_money("R$ -1.234,56", allow_negative=True) == Decimal("-1234.56")

    with pytest.raises(DecimalParseError):
        parse_brl_quantity("-0,450")
    assert parse_brl_quantity("-0,450", allow_negative=True) == Decimal("-0.450")

    # Zero negativo nunca é aceito
    with pytest.raises(DecimalParseError):
        parse_brl_money("-0,00", allow_negative=True)
    with pytest.raises(DecimalParseError):
        parse_brl_money("-R$ -10,00", allow_negative=True)


@pytest.mark.parametrize(
    "empty_or_blank",
    [
        "",
        "   ",
        "\t\n",
        "R$",
        "R$   ",
        "-",
        "-R$",
    ],
)
def test_empty_strings_raise_decimal_parse_error(empty_or_blank: str) -> None:
    with pytest.raises(DecimalParseError):
        parse_brl_money(empty_or_blank)
    with pytest.raises(DecimalParseError):
        parse_brl_quantity(empty_or_blank)


@pytest.mark.parametrize(
    "non_finite",
    [
        "NaN",
        "nan",
        "-NaN",
        "sNaN",
        "Infinity",
        "-Infinity",
        "+Infinity",
        "Inf",
        "-Inf",
        "+Inf",
        "∞",
        "-∞",
        "1,00e2",
        "1,5E3",
    ],
)
def test_non_finite_and_scientific_representations_are_rejected(non_finite: str) -> None:
    with pytest.raises(DecimalParseError):
        parse_brl_money(non_finite, allow_negative=True)
    with pytest.raises(DecimalParseError):
        parse_brl_quantity(non_finite, allow_negative=True)


@pytest.mark.parametrize(
    "ambiguous_or_invalid",
    [
        "1.234",          # Ambíguo: milhar BR (1234) vs decimal US (1.234)
        "0.450",          # Formato US com ponto decimal
        "12.34",          # Formato US com ponto decimal
        "1,234.56",       # Formato US completo
        "1,234,56",       # Vírgulas múltiplas
        "1..234,56",      # Pontos consecutivos
        "12.34,56",       # Grupo de milhar com 2 dígitos
        "1.2345,67",      # Grupo de milhar com 4 dígitos
        "0.123,45",       # Grupo de milhar iniciado por zero
        "01.234,56",      # Grupo de milhar com zero à esquerda
        "00,50",          # Zeros à esquerda não significativos
        ",56",            # Parte inteira ausente
        "12,",            # Parte decimal ausente
        "1.234,5.6",      # Ponto na parte fracionária
        "1 234,56",       # Espaço interno como separador
        "- 10,00",        # Espaço entre sinal e dígitos
        "+10,00",         # Sinal '+' explícito
        "US$ 10,00",      # Moeda estrangeira
        "10,00 kg",       # Unidade acoplada ao número
        "1²,00",          # Dígito Unicode sobrescrito
    ],
)
def test_ambiguous_and_invalid_separators_are_rejected(ambiguous_or_invalid: str) -> None:
    with pytest.raises(DecimalParseError):
        parse_brl_money(ambiguous_or_invalid, allow_negative=True)
    with pytest.raises(DecimalParseError):
        parse_brl_quantity(ambiguous_or_invalid, allow_negative=True)


def test_no_silent_rounding_and_max_precision_enforced() -> None:
    # Mais casas decimais que o permitido deve falhar, nunca arredondar silenciosamente
    with pytest.raises(DecimalParseError):
        parse_brl_money("10,555")
    with pytest.raises(DecimalParseError):
        parse_brl_money("10,5")
    with pytest.raises(DecimalParseError):
        parse_brl_unit_price("10,12345678901")
    with pytest.raises(DecimalParseError):
        parse_brl_quantity("0,12345")

    # Mais de 15 dígitos inteiros rejeitado
    with pytest.raises(DecimalParseError):
        parse_brl_money("1.000.000.000.000.000,00")


def test_no_intermediate_float_conversion() -> None:
    # 17 dígitos significativos: float("999999999999999.99") perderia precisão para 1000000000000000.0
    high_precision = parse_brl_money("999.999.999.999.999,99")
    assert high_precision == Decimal("999999999999999.99")
    assert str(high_precision) == "999999999999999.99"

    # Soma decimal exata sem erro binário IEEE-754
    assert parse_brl_money("0,10") + parse_brl_money("0,20") == Decimal("0.30")

    # Entradas não-string (especialmente float/int) são rejeitadas explicitamente
    for non_str in (12.34, 10, None, True, Decimal("12.34")):
        with pytest.raises(DecimalParseError):
            parse_brl_money(non_str)  # type: ignore[arg-type]
        with pytest.raises(DecimalParseError):
            parse_brl_quantity(non_str)  # type: ignore[arg-type]

    # Inspeção estática da AST: nenhuma chamada a float() ou constante float no módulo
    source = Path(decimal_parser_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "float"
        if isinstance(node, ast.Constant):
            assert not isinstance(node.value, float)


def test_nfce_domain_models_consistency_and_decimal_enforcement() -> None:
    item = NFCeItem(
        item_number=1,
        description="CAFE TORRADO E MOIDO 500G",
        code="78901",
        ean=None,
        quantity=parse_brl_quantity("0,450"),
        unit="KG",
        unit_price=parse_brl_unit_price("R$ 39,90"),
        total_price=parse_brl_money("R$ 17,96"),
        discount_amount=None,
        field_provenance={
            "description": DataProvenance.EXTRACTED_HTML,
            "ean": DataProvenance.ABSENT,
            "quantity": DataProvenance.EXTRACTED_HTML,
            "unit_price": DataProvenance.EXTRACTED_HTML,
            "total_price": DataProvenance.EXTRACTED_HTML,
            "discount_amount": DataProvenance.ABSENT,
        },
    )

    doc = NFCeDocument(
        access_key=SYNTHETIC_ACCESS_KEY,
        environment=NFCeEnvironment.PRODUCAO,
        qr_version="3.00",
        issued_at=datetime(2026, 12, 9, 18, 30, 0),
        issuer=NFCeIssuer(
            name="SUPERMERCADO EXEMPLO LTDA",
            cnpj="12345678000195",
            field_provenance={"name": DataProvenance.EXTRACTED_HTML},
        ),
        items=[item],
        declared_items_count=1,
        subtotal_amount=parse_brl_money("17,96"),
        discount_amount=parse_brl_money("0,00"),
        total_amount=parse_brl_money("17,96"),
        payments=[NFCePayment(method="Pix", amount=parse_brl_money("17,96"))],
        missing_fields=["items[0].ean"],
    )

    result = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        document=doc,
        source_url="https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=...",
        http_status_code=200,
    )

    assert result.success is True
    assert result.document is not None
    assert result.document.items[0].ean is None
    assert result.document.items[0].quantity == Decimal("0.450")
    assert result.document.total_amount == Decimal("17.96")

    # Modelos rejeitam float, NaN/Infinity e estados inconsistentes
    with pytest.raises(TypeError):
        NFCeItem(description="ITEM", total_price=17.96)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        NFCeItem(description="ITEM", total_price=Decimal("NaN"))

    with pytest.raises(ValueError):
        NFCeItem(description="ITEM", quantity=Decimal("0"))

    with pytest.raises(ValueError):
        NFCeConsultationResult(
            success=True,
            status=NFCeConsultationStatus.TIMEOUT,
            document=doc,
        )

    with pytest.raises(ValueError):
        NFCeConsultationResult(
            success=True,
            status=NFCeConsultationStatus.SUCCESS,
            document=None,
        )


def test_nfce_model_additional_validation_rules() -> None:
    with pytest.raises(ValueError):
        NFCeDocument(access_key="12345")

    with pytest.raises(ValueError):
        NFCeDocument(access_key=SYNTHETIC_ACCESS_KEY, declared_items_count=-1)

    with pytest.raises(TypeError):
        NFCeDocument(
            access_key=SYNTHETIC_ACCESS_KEY,
            items=["item-invalido"],  # type: ignore[list-item]
        )

    with pytest.raises(TypeError):
        NFCeDocument(
            access_key=SYNTHETIC_ACCESS_KEY,
            payments=["pagamento-invalido"],  # type: ignore[list-item]
        )

    for empty_method in ("", "   "):
        with pytest.raises(ValueError):
            NFCePayment(method=empty_method, amount=Decimal("10.00"))

    with pytest.raises(ValueError):
        NFCePayment(method="Pix", amount=Decimal("-1.00"))

    for out_of_range in (99, 600):
        with pytest.raises(ValueError):
            NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.HTTP_ERROR,
                http_status_code=out_of_range,
            )

    with pytest.raises(TypeError):
        NFCeConsultationResult(
            success=False,
            status=NFCeConsultationStatus.HTTP_ERROR,
            http_status_code=True,  # type: ignore[arg-type]
        )

    for invalid_success in (1, "true"):
        with pytest.raises(TypeError):
            NFCeConsultationResult(
                success=invalid_success,  # type: ignore[arg-type]
                status=NFCeConsultationStatus.SUCCESS,
            )

    with pytest.raises(TypeError):
        NFCeConsultationResult(
            success=True,
            status="success",  # type: ignore[arg-type]
        )

    with pytest.raises(TypeError):
        NFCeConsultationResult(
            success=True,
            status=NFCeConsultationStatus.SUCCESS,
            document="documento inválido",  # type: ignore[arg-type]
        )

    with pytest.raises(TypeError):
        NFCeConsultationResult(
            success=False,
            status=NFCeConsultationStatus.TIMEOUT,
            document="documento inválido",  # type: ignore[arg-type]
        )
