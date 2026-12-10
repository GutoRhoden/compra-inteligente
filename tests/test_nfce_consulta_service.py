"""Testes unitários e de integração controlada offline para `NFCeConsultaService`."""

from __future__ import annotations

import copy
import dataclasses
import logging
import socket
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import zxingcpp

from src.models.nfce_document import (
    DataProvenance,
    NFCeConsultationResult,
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeItem,
)
from src.models.qr_code_result import QRCodeResult
from src.services.nfce_consulta_service import NFCeConsultaService
from src.services.nfce_http_client import (
    NFCeConnectionError,
    NFCeConnectTimeoutError,
    NFCeEmptyResponseError,
    NFCeEncodingError,
    NFCeHttpClient,
    NFCeHttpError,
    NFCeHttpResponse,
    NFCeHttpStatusError,
    NFCeInvalidHtmlResponseError,
    NFCeReadTimeoutError,
    NFCeRedirectError,
    NFCeResponseTooLargeError,
    NFCeUnsupportedContentTypeError,
)
from src.services.nfce_parser_service import NFCeParserService
from src.services.qr_code_service import QRCodeService
from src.utils.url_validator import (
    UrlValidationResult,
    UrlValidationStatus,
    validate_nfce_url,
)

SYNTHETIC_CHAVE_RS = "43260100000000000000650010000000011000000010"
OTHER_VALID_CHAVE_RS = "43260100000000000000650010000000021000000020"
VALID_QR_URL = f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1"
VALID_REDIRECT_URL = (
    f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1"
)
SANITIZED_REDIRECT_SOURCE_URL = "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce"
SANITIZED_INITIAL_SOURCE_URL = "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
FIXTURE_HTML_PATH = Path("tests/fixtures/nfce/sefaz_rs_sample.html")


def _make_qr_png_bytes(payload: str, *, scale: int = 8) -> bytes:
    barcode = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.QRCode)
    image = zxingcpp.write_barcode_to_image(barcode, scale=scale, add_quiet_zones=True)
    matrix = np.asarray(image)
    ok, encoded = cv2.imencode(".png", matrix)
    assert ok is True
    return encoded.tobytes()


def _public_dns_resolver(host: str, port: int) -> list[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("200.198.130.10", port))]


def _make_mock_http_session_for_html(html_bytes: bytes) -> MagicMock:
    resp_302 = MagicMock()
    resp_302.status_code = 302
    resp_302.headers = {"Location": VALID_REDIRECT_URL}
    resp_302.iter_content.return_value = iter([])

    resp_200 = MagicMock()
    resp_200.status_code = 200
    resp_200.headers = {"Content-Type": "text/html; charset=utf-8"}
    resp_200.iter_content.return_value = iter([html_bytes[:1024], html_bytes[1024:]])

    session = MagicMock()
    session.cookies = MagicMock()
    session.get.side_effect = [resp_302, resp_200]
    return session


def _make_http_response(html: str, *, final_url: str = VALID_REDIRECT_URL) -> NFCeHttpResponse:
    return NFCeHttpResponse(
        html=html,
        final_url=final_url,
        status_code=200,
        content_type="text/html",
        charset="utf-8",
        redirect_count=1,
        bytes_received=len(html.encode("utf-8")),
    )


def test_full_offline_pipeline_from_qr_image_to_reconciled_document(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fixture_bytes = FIXTURE_HTML_PATH.read_bytes()
    session = _make_mock_http_session_for_html(fixture_bytes)
    http_client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )
    service = NFCeConsultaService(
        qr_code_service=QRCodeService(allow_legacy_http=False),
        http_client=http_client,
        parser_service=NFCeParserService(),
    )
    qr_png = _make_qr_png_bytes(VALID_QR_URL)

    with caplog.at_level(logging.DEBUG):
        result = service.consult_from_image(qr_png)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.SUCCESS
    assert result.http_status_code == 200
    assert result.source_url == SANITIZED_REDIRECT_SOURCE_URL
    assert "?" not in (result.source_url or "")
    assert "#" not in (result.source_url or "")
    assert ";" not in (result.source_url or "")
    assert SYNTHETIC_CHAVE_RS not in (result.source_url or "")
    assert "?p=" not in repr(result)
    assert "%7C" not in repr(result)
    assert result.warnings == []

    doc = result.document
    assert doc is not None
    assert doc.access_key == SYNTHETIC_CHAVE_RS
    assert doc.qr_version == "3.00"
    assert doc.field_provenance["qr_version"] is DataProvenance.EXTRACTED_QR
    assert doc.environment is NFCeEnvironment.PRODUCAO
    assert doc.field_provenance["environment"] is DataProvenance.EXTRACTED_HTML
    assert doc.total_amount == Decimal("40.64")
    assert len(doc.items) == 2
    assert doc.warnings == result.warnings

    # Zero vazamento em logs
    assert SYNTHETIC_CHAVE_RS not in caplog.text
    assert "SUPERMERCADO EXEMPLO" not in caplog.text
    assert "?p=" not in caplog.text


def test_consult_from_url_uses_validation_version_attribute_exclusively() -> None:
    fixture_html = FIXTURE_HTML_PATH.read_text(encoding="utf-8")
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.return_value = _make_http_response(fixture_html)

    # Validador customizado onde `version` é "2.00" e `structured_data` propositalmente
    # não possui "qr_version", comprovando o uso exclusivo de `validation.version`.
    def custom_validator(raw: str | None, *, allow_legacy_http: bool = False) -> UrlValidationResult:
        assert allow_legacy_http is False
        return UrlValidationResult(
            is_valid=True,
            status=UrlValidationStatus.VALID,
            url=VALID_QR_URL,
            version="2.00",
            emission_mode="online",
            structured_data={
                "chNFe": SYNTHETIC_CHAVE_RS,
                "environment": "producao",
            },
        )

    qr_spy = MagicMock(spec=QRCodeService)
    service = NFCeConsultaService(
        qr_code_service=qr_spy,
        http_client=http_mock,
        parser_service=NFCeParserService(),
        url_validator=custom_validator,
    )

    result = service.consult_from_url(VALID_QR_URL)

    qr_spy.read_qr_code.assert_not_called()
    assert result.success is True
    assert result.status is NFCeConsultationStatus.SUCCESS
    assert result.document is not None
    assert result.document.qr_version == "2.00"
    assert result.document.field_provenance["qr_version"] is DataProvenance.EXTRACTED_QR


def test_partial_success_preserves_and_synchronizes_warnings() -> None:
    partial_html = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "<label>Qtd. total de itens:</label><span class=\"totalNumb\">2</span>",
        "<label>Qtd. total de itens:</label><span class=\"totalNumb\">4</span>",
    )
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.return_value = _make_http_response(partial_html)

    service = NFCeConsultaService(
        http_client=http_mock,
        parser_service=NFCeParserService(),
    )

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert result.document is not None
    assert len(result.warnings) == 1
    assert result.document.warnings == result.warnings
    assert result.document.warnings is not result.warnings


def test_environment_absent_in_html_is_filled_from_qr_with_extracted_qr_provenance() -> None:
    html_without_env = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "Ambiente de Produção -",
        "Consulta Pública -",
    )
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.return_value = _make_http_response(html_without_env)

    service = NFCeConsultaService(
        http_client=http_mock,
        parser_service=NFCeParserService(),
    )

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.SUCCESS
    assert result.document is not None
    assert result.document.environment is NFCeEnvironment.PRODUCAO
    assert result.document.field_provenance["environment"] is DataProvenance.EXTRACTED_QR
    assert "environment" not in result.document.missing_fields


def test_environment_mismatch_between_qr_and_html_prevents_success_and_syncs_warnings() -> None:
    # HTML diz "Ambiente de Produção", mas QR Code informa tpAmb=2 (homologação)
    homolog_qr_url = (
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|2"
    )
    fixture_html = FIXTURE_HTML_PATH.read_text(encoding="utf-8")
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.return_value = _make_http_response(fixture_html)

    service = NFCeConsultaService(
        http_client=http_mock,
        parser_service=NFCeParserService(),
    )

    result = service.consult_from_url(homolog_qr_url)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert result.document is not None
    # Mantém o valor extraído do HTML, mas marca proveniência como UNCONFIRMED
    assert result.document.environment is NFCeEnvironment.PRODUCAO
    assert result.document.field_provenance["environment"] is DataProvenance.UNCONFIRMED
    assert any("ambiente" in w.lower() for w in result.warnings)
    assert result.document.warnings == result.warnings


def test_access_key_mismatch_between_qr_and_html_is_rejected_without_leaking_keys(
    caplog: pytest.LogCaptureFixture,
) -> None:
    other_qr_url = (
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={OTHER_VALID_CHAVE_RS}|3|1"
    )
    fixture_html = FIXTURE_HTML_PATH.read_text(encoding="utf-8")
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.return_value = _make_http_response(fixture_html)

    service = NFCeConsultaService(
        http_client=http_mock,
        parser_service=NFCeParserService(),
    )

    with caplog.at_level(logging.DEBUG):
        result = service.consult_from_url(other_qr_url)

    assert result.success is False
    assert result.status is NFCeConsultationStatus.PARSE_ERROR
    assert result.document is None
    assert result.http_status_code == 200
    assert result.source_url == SANITIZED_REDIRECT_SOURCE_URL
    assert result.error_message is not None
    assert SYNTHETIC_CHAVE_RS not in result.error_message
    assert OTHER_VALID_CHAVE_RS not in result.error_message
    assert SYNTHETIC_CHAVE_RS not in repr(result)
    assert OTHER_VALID_CHAVE_RS not in repr(result)
    assert SYNTHETIC_CHAVE_RS not in caplog.text
    assert OTHER_VALID_CHAVE_RS not in caplog.text


def test_missing_access_key_in_qr_metadata_or_html_is_rejected() -> None:
    http_mock = MagicMock(spec=NFCeHttpClient)

    def validator_without_key(
        raw: str | None, *, allow_legacy_http: bool = False
    ) -> UrlValidationResult:
        return UrlValidationResult(
            is_valid=True,
            status=UrlValidationStatus.VALID,
            url=VALID_QR_URL,
            version="3.00",
            structured_data={},
        )

    service_no_qr_key = NFCeConsultaService(
        http_client=http_mock,
        url_validator=validator_without_key,
    )
    res_qr = service_no_qr_key.consult_from_url(VALID_QR_URL)
    assert res_qr.success is False
    assert res_qr.status is NFCeConsultationStatus.INVALID_INPUT_URL
    assert res_qr.document is None
    http_mock.fetch_html.assert_not_called()

    # HTML sem chave de acesso
    html_no_key = FIXTURE_HTML_PATH.read_text(encoding="utf-8").replace(
        "4326 0100 0000 0000 0000 6500 1000 0000 0110 0000 0010",
        "",
    )
    http_mock.fetch_html.return_value = _make_http_response(html_no_key)
    service_no_html_key = NFCeConsultaService(
        http_client=http_mock,
        parser_service=NFCeParserService(),
    )
    res_html = service_no_html_key.consult_from_url(VALID_QR_URL)
    assert res_html.success is False
    assert res_html.status is NFCeConsultationStatus.PARSE_ERROR
    assert res_html.document is None


def test_qr_read_failures_and_legacy_http_never_invoke_network() -> None:
    http_mock = MagicMock(spec=NFCeHttpClient)

    # 1. Imagem sem QR Code / inválida com mensagem interna sensível simulada
    qr_fail_mock = MagicMock(spec=QRCodeService)
    qr_fail_mock.read_qr_code.return_value = QRCodeResult(
        success=False,
        error_message=f"Arquivo C:/segredo/{SYNTHETIC_CHAVE_RS}.png inválido",
        structured_data={"validation_status": "image_invalid"},
    )
    svc_fail = NFCeConsultaService(qr_code_service=qr_fail_mock, http_client=http_mock)
    res_fail = svc_fail.consult_from_image(b"invalid")
    assert res_fail.success is False
    assert res_fail.status is NFCeConsultationStatus.INVALID_INPUT_URL
    assert res_fail.document is None
    assert SYNTHETIC_CHAVE_RS not in (res_fail.error_message or "")
    assert "C:/segredo" not in (res_fail.error_message or "")
    http_mock.fetch_html.assert_not_called()

    # 2. QR Code apontando para domínio externo não autorizado
    qr_domain_mock = MagicMock(spec=QRCodeService)
    qr_domain_mock.read_qr_code.return_value = QRCodeResult(
        success=True,
        raw_content=f"https://evil.example.com/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1",
        url=f"https://evil.example.com/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1",
        is_valid_url=False,
        error_message="Domínio externo evil.example.com",
        structured_data={"validation_status": UrlValidationStatus.UNAUTHORIZED_DOMAIN.value},
    )
    svc_domain = NFCeConsultaService(qr_code_service=qr_domain_mock, http_client=http_mock)
    res_domain = svc_domain.consult_from_image(b"qr")
    assert res_domain.success is False
    assert res_domain.status is NFCeConsultationStatus.DOMAIN_NOT_ALLOWED
    http_mock.fetch_html.assert_not_called()

    # 3. QRCodeService configurado com allow_legacy_http=True ainda é barrado pelo HTTPS estrito do orquestrador
    legacy_http_url = (
        f"http://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1"
    )
    qr_legacy = QRCodeService(allow_legacy_http=True)
    svc_legacy = NFCeConsultaService(qr_code_service=qr_legacy, http_client=http_mock)
    res_legacy = svc_legacy.consult_from_image(_make_qr_png_bytes(legacy_http_url))
    assert res_legacy.success is False
    assert res_legacy.status is NFCeConsultationStatus.INVALID_INPUT_URL
    http_mock.fetch_html.assert_not_called()


@pytest.mark.parametrize(
    ("invalid_url", "expected_status"),
    [
        (
            f"https://evil.example.com/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1",
            NFCeConsultationStatus.DOMAIN_NOT_ALLOWED,
        ),
        (
            f"http://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1",
            NFCeConsultationStatus.INVALID_INPUT_URL,
        ),
        ("texto-sem-url", NFCeConsultationStatus.INVALID_INPUT_URL),
    ],
)
def test_consult_from_url_rejects_unauthorized_or_invalid_urls(
    invalid_url: str,
    expected_status: NFCeConsultationStatus,
) -> None:
    http_mock = MagicMock(spec=NFCeHttpClient)
    service = NFCeConsultaService(http_client=http_mock)

    result = service.consult_from_url(invalid_url)

    assert result.success is False
    assert result.status is expected_status
    assert result.document is None
    assert SYNTHETIC_CHAVE_RS not in (result.error_message or "")
    http_mock.fetch_html.assert_not_called()


@pytest.mark.parametrize(
    ("http_exc", "expected_status", "expected_code"),
    [
        (
            NFCeRedirectError(
                f"Redirect vazando {VALID_QR_URL}",
                status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                http_status_code=302,
            ),
            NFCeConsultationStatus.REDIRECT_BLOCKED,
            302,
        ),
        (
            NFCeConnectTimeoutError(
                "connect timeout",
                status=NFCeConsultationStatus.TIMEOUT,
            ),
            NFCeConsultationStatus.TIMEOUT,
            None,
        ),
        (
            NFCeReadTimeoutError(
                "read timeout",
                status=NFCeConsultationStatus.TIMEOUT,
            ),
            NFCeConsultationStatus.TIMEOUT,
            None,
        ),
        (
            NFCeConnectionError(
                "DNS / SSRF block",
                status=NFCeConsultationStatus.CONNECTION_ERROR,
            ),
            NFCeConsultationStatus.CONNECTION_ERROR,
            None,
        ),
        (
            NFCeHttpStatusError(
                "HTTP 503",
                status=NFCeConsultationStatus.SEFAZ_UNAVAILABLE,
                http_status_code=503,
            ),
            NFCeConsultationStatus.SEFAZ_UNAVAILABLE,
            503,
        ),
        (
            NFCeHttpStatusError(
                "HTTP 500",
                status=NFCeConsultationStatus.HTTP_ERROR,
                http_status_code=500,
            ),
            NFCeConsultationStatus.HTTP_ERROR,
            500,
        ),
        (
            NFCeUnsupportedContentTypeError(
                "application/json",
                status=NFCeConsultationStatus.UNSUPPORTED_CONTENT_TYPE,
                http_status_code=200,
            ),
            NFCeConsultationStatus.UNSUPPORTED_CONTENT_TYPE,
            200,
        ),
        (
            NFCeResponseTooLargeError(
                "too large",
                status=NFCeConsultationStatus.RESPONSE_TOO_LARGE,
                http_status_code=200,
            ),
            NFCeConsultationStatus.RESPONSE_TOO_LARGE,
            200,
        ),
        (
            NFCeEmptyResponseError(
                "empty",
                status=NFCeConsultationStatus.EMPTY_RESPONSE,
                http_status_code=200,
            ),
            NFCeConsultationStatus.EMPTY_RESPONSE,
            200,
        ),
        (
            NFCeEncodingError(
                "encoding",
                status=NFCeConsultationStatus.PARSE_ERROR,
                http_status_code=200,
            ),
            NFCeConsultationStatus.PARSE_ERROR,
            200,
        ),
        (
            NFCeInvalidHtmlResponseError(
                "no tags",
                status=NFCeConsultationStatus.LAYOUT_UNRECOGNIZED,
                http_status_code=200,
            ),
            NFCeConsultationStatus.LAYOUT_UNRECOGNIZED,
            200,
        ),
    ],
)
def test_typed_http_errors_map_cleanly_without_propagating_raw_exception_text(
    http_exc: NFCeHttpError,
    expected_status: NFCeConsultationStatus,
    expected_code: int | None,
) -> None:
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.side_effect = http_exc
    parser_spy = MagicMock(spec=NFCeParserService)

    service = NFCeConsultaService(http_client=http_mock, parser_service=parser_spy)
    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is False
    assert result.status is expected_status
    assert result.status is not NFCeConsultationStatus.PENDING_CONTINGENCY
    assert result.http_status_code == expected_code
    assert result.source_url == SANITIZED_INITIAL_SOURCE_URL
    assert result.document is None
    assert SYNTHETIC_CHAVE_RS not in (result.error_message or "")
    assert "NFCE-COM.aspx" not in (result.error_message or "")
    parser_spy.parse_html.assert_not_called()


@pytest.mark.parametrize(
    ("special_html", "expected_status"),
    [
        ("   ", NFCeConsultationStatus.EMPTY_RESPONSE),
        ("<html><body><h1>Portal Genérico</h1></body></html>", NFCeConsultationStatus.LAYOUT_UNRECOGNIZED),
        ("<html><body><div class='g-recaptcha'></div></body></html>", NFCeConsultationStatus.CAPTCHA_OR_BOT_BLOCK),
        ("<html><body><p>NFC-e não encontrada.</p></body></html>", NFCeConsultationStatus.NOT_FOUND),
        (
            "<html><body><p>Nota emitida em contingência, aguardando transmissão.</p></body></html>",
            NFCeConsultationStatus.PENDING_CONTINGENCY,
        ),
    ],
)
def test_special_parser_pages_preserve_status_and_sanitized_metadata(
    special_html: str,
    expected_status: NFCeConsultationStatus,
) -> None:
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.return_value = _make_http_response(special_html)

    service = NFCeConsultaService(
        http_client=http_mock,
        parser_service=NFCeParserService(),
    )
    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is False
    assert result.status is expected_status
    assert result.document is None
    assert result.http_status_code == 200
    assert result.source_url == SANITIZED_REDIRECT_SOURCE_URL


@pytest.mark.parametrize("failing_stage", ["qr", "validator", "http", "parser"])
def test_unexpected_exceptions_do_not_leak_sensitive_data_in_messages_or_logs(
    failing_stage: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sensitive_boom = RuntimeError(
        f"Falha interna com URL={VALID_QR_URL} e chave={SYNTHETIC_CHAVE_RS}"
    )

    qr_mock = MagicMock(spec=QRCodeService)
    qr_mock.read_qr_code.return_value = QRCodeResult(
        success=True,
        raw_content=VALID_QR_URL,
        url=VALID_QR_URL,
        is_valid_url=True,
        structured_data={"chNFe": SYNTHETIC_CHAVE_RS, "validation_status": "valid"},
    )
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.return_value = _make_http_response(
        FIXTURE_HTML_PATH.read_text(encoding="utf-8")
    )
    parser_mock = MagicMock(spec=NFCeParserService)
    validator_fn: Any = validate_nfce_url

    if failing_stage == "qr":
        qr_mock.read_qr_code.side_effect = sensitive_boom
        expected_status = NFCeConsultationStatus.PARSE_ERROR
    elif failing_stage == "validator":
        def broken_validator(*args: Any, **kwargs: Any) -> UrlValidationResult:
            raise sensitive_boom

        validator_fn = broken_validator
        expected_status = NFCeConsultationStatus.PARSE_ERROR
    elif failing_stage == "http":
        http_mock.fetch_html.side_effect = sensitive_boom
        expected_status = NFCeConsultationStatus.CONNECTION_ERROR
    else:
        parser_mock.parse_html.side_effect = sensitive_boom
        expected_status = NFCeConsultationStatus.PARSE_ERROR

    service = NFCeConsultaService(
        qr_code_service=qr_mock,
        http_client=http_mock,
        parser_service=parser_mock,
        url_validator=validator_fn,
    )

    with caplog.at_level(logging.DEBUG):
        result = service.consult_from_image(b"img")

    assert result.success is False
    assert result.status is expected_status
    assert result.status is not NFCeConsultationStatus.INVALID_INPUT_URL
    assert result.document is None
    assert SYNTHETIC_CHAVE_RS not in (result.error_message or "")
    assert "NFCE-COM.aspx" not in (result.error_message or "")
    assert SYNTHETIC_CHAVE_RS not in caplog.text
    assert "NFCE-COM.aspx" not in caplog.text
    assert "Traceback" not in caplog.text
    assert "RuntimeError" in caplog.text


# ---------------------------------------------------------------------------
# Rodada pós-auditoria: imutabilidade, warnings, reuso da instância e contratos
# ---------------------------------------------------------------------------

SPACED_KEY_A = "4326 0100 0000 0000 0000 6500 1000 0000 0110 0000 0010"
SPACED_KEY_B = "4326 0100 0000 0000 0000 6500 1000 0000 0210 0000 0020"
OTHER_QR_URL = f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={OTHER_VALID_CHAVE_RS}|3|1"
HOMOLOG_QR_URL = f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|2"


def _fixture_html() -> str:
    return FIXTURE_HTML_PATH.read_text(encoding="utf-8")


def _html_for_other_key() -> str:
    html = _fixture_html()
    assert SPACED_KEY_A in html
    return html.replace(SPACED_KEY_A, SPACED_KEY_B)


def _validator_returning(
    structured: dict[str, Any],
    *,
    version: str | None = "3.00",
) -> Any:
    def _validator(raw: Any, *, allow_legacy_http: bool = False) -> UrlValidationResult:
        assert allow_legacy_http is False
        return UrlValidationResult(
            is_valid=True,
            status=UrlValidationStatus.VALID,
            url=VALID_QR_URL,
            version=version,
            emission_mode="online",
            structured_data=dict(structured),
        )

    return _validator


def _make_stub_document(**overrides: Any) -> NFCeDocument:
    values: dict[str, Any] = {
        "access_key": SYNTHETIC_CHAVE_RS,
        "items": [
            NFCeItem(
                description="ITEM SINTETICO",
                quantity=Decimal("1"),
                unit_price=Decimal("1.00"),
                total_price=Decimal("1.00"),
            )
        ],
        "total_amount": Decimal("1.00"),
        "field_provenance": {"access_key": DataProvenance.EXTRACTED_HTML},
        "missing_fields": [],
        "warnings": [],
    }
    values.update(overrides)
    return NFCeDocument(**values)


def _parser_returning(result: Any) -> MagicMock:
    parser = MagicMock(spec=NFCeParserService)
    parser.parse_html.return_value = result
    return parser


def _http_returning(*responses: Any) -> MagicMock:
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.side_effect = list(responses)
    return http_mock


def test_reconciliation_does_not_mutate_document_returned_by_parser() -> None:
    html = _fixture_html().replace("Ambiente de Produção -", "Consulta Pública -")
    parse_result = NFCeParserService().parse_html(html)
    original = parse_result.document
    assert original is not None
    assert original.environment is None
    assert original.qr_version is None
    assert "environment" in original.missing_fields
    snapshot = copy.deepcopy(original)
    result_warnings_snapshot = list(parse_result.warnings)

    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response(html)),
        parser_service=_parser_returning(parse_result),
    )
    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is True
    reconciled = result.document
    assert reconciled is not None
    assert reconciled is not original
    assert reconciled.environment is NFCeEnvironment.PRODUCAO
    assert reconciled.qr_version == "3.00"
    assert "environment" not in reconciled.missing_fields

    # O documento do parser permanece exatamente igual ao snapshot
    assert original == snapshot
    assert original.environment is None
    assert original.qr_version is None
    assert "environment" in original.missing_fields
    assert parse_result.warnings == result_warnings_snapshot

    # Coleções do documento reconciliado são independentes das originais
    assert reconciled.items == original.items
    assert reconciled.items is not original.items
    assert reconciled.payments is not original.payments
    assert reconciled.field_provenance is not original.field_provenance
    assert reconciled.missing_fields is not original.missing_fields
    assert reconciled.warnings is not original.warnings
    assert reconciled.issuer is not original.issuer
    assert reconciled.issuer.field_provenance is not original.issuer.field_provenance
    assert reconciled.issuer == original.issuer


def test_exception_during_reconciliation_leaves_parser_document_untouched(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    html = _fixture_html().replace("Ambiente de Produção -", "Consulta Pública -")
    parse_result = NFCeParserService().parse_html(html)
    original = parse_result.document
    assert original is not None
    snapshot = copy.deepcopy(original)

    real_replace = dataclasses.replace

    def flaky_replace(obj: Any, /, **changes: Any) -> Any:
        # Falha somente ao materializar o documento final, depois do trabalho local.
        if isinstance(obj, NFCeDocument):
            raise RuntimeError(f"falha interna {VALID_QR_URL} {SYNTHETIC_CHAVE_RS}")
        return real_replace(obj, **changes)

    monkeypatch.setattr("src.services.nfce_consulta_service.replace", flaky_replace)
    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response(html)),
        parser_service=_parser_returning(parse_result),
    )

    with caplog.at_level(logging.DEBUG):
        result = service.consult_from_url(VALID_QR_URL)

    assert result.success is False
    assert result.status is NFCeConsultationStatus.PARSE_ERROR
    assert result.document is None
    assert SYNTHETIC_CHAVE_RS not in (result.error_message or "")
    assert original == snapshot
    assert original.environment is None
    assert original.qr_version is None
    assert SYNTHETIC_CHAVE_RS not in caplog.text
    assert "NFCE-COM.aspx" not in caplog.text
    assert "Traceback" not in caplog.text
    assert "RuntimeError" in caplog.text


def test_warnings_from_result_document_and_reconciliation_are_merged_in_order() -> None:
    document = _make_stub_document(
        environment=NFCeEnvironment.PRODUCAO,
        warnings=["aviso-do-documento", "aviso-comum"],
    )
    parse_result = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        document=document,
        warnings=["aviso-do-resultado", "aviso-comum"],
    )
    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response("<html></html>")),
        parser_service=_parser_returning(parse_result),
    )

    # QR informa homologação (tpAmb=2) e o documento indica produção
    result = service.consult_from_url(HOMOLOG_QR_URL)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert result.warnings[:3] == ["aviso-do-resultado", "aviso-comum", "aviso-do-documento"]
    assert len(result.warnings) == 4
    assert "ambiente" in result.warnings[3].lower()
    assert result.document is not None
    assert result.document.warnings == result.warnings
    assert result.document.warnings is not result.warnings

    # As listas originais não são modificadas
    assert parse_result.warnings == ["aviso-do-resultado", "aviso-comum"]
    assert document.warnings == ["aviso-do-documento", "aviso-comum"]


def test_document_only_warnings_are_not_discarded_and_keep_success_status() -> None:
    document = _make_stub_document(
        environment=NFCeEnvironment.PRODUCAO,
        warnings=["aviso-apenas-no-documento"],
    )
    parse_result = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=document,
        warnings=[],
    )
    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response("<html></html>")),
        parser_service=_parser_returning(parse_result),
    )

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.SUCCESS
    assert result.warnings == ["aviso-apenas-no-documento"]
    assert result.document is not None
    assert result.document.warnings == result.warnings
    assert result.document.warnings is not result.warnings


def test_existing_document_qr_version_is_preserved_over_validation_version() -> None:
    document = _make_stub_document(
        environment=NFCeEnvironment.PRODUCAO,
        qr_version="2.00",
        field_provenance={
            "access_key": DataProvenance.EXTRACTED_HTML,
            "qr_version": DataProvenance.EXTRACTED_HTML,
        },
    )
    parse_result = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=document,
    )
    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response("<html></html>")),
        parser_service=_parser_returning(parse_result),
    )

    result = service.consult_from_url(VALID_QR_URL)  # validação real informa versão 3.00

    assert result.success is True
    assert result.document is not None
    assert result.document.qr_version == "2.00"
    assert result.document.field_provenance["qr_version"] is DataProvenance.EXTRACTED_HTML


def test_missing_validation_version_does_not_invent_qr_version() -> None:
    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response(_fixture_html())),
        parser_service=NFCeParserService(),
        url_validator=_validator_returning(
            {"chNFe": SYNTHETIC_CHAVE_RS, "environment": "producao"},
            version=None,
        ),
    )

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.SUCCESS
    assert result.document is not None
    assert result.document.qr_version is None
    assert result.document.field_provenance["qr_version"] is DataProvenance.ABSENT


@pytest.mark.parametrize("raw_env", ["desconhecido", "", 2])
@pytest.mark.parametrize("html_has_environment", [True, False])
def test_unreadable_qr_environment_is_conservative_and_warns(
    raw_env: Any,
    html_has_environment: bool,
) -> None:
    html = _fixture_html()
    if not html_has_environment:
        html = html.replace("Ambiente de Produção -", "Consulta Pública -")
    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response(html)),
        parser_service=NFCeParserService(),
        url_validator=_validator_returning(
            {"chNFe": SYNTHETIC_CHAVE_RS, "environment": raw_env},
        ),
    )

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is True
    assert result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert any("ambiente" in w.lower() for w in result.warnings)
    document = result.document
    assert document is not None
    assert document.warnings == result.warnings
    if html_has_environment:
        # Informação extraída do HTML não é sobrescrita nem rebaixada
        assert document.environment is NFCeEnvironment.PRODUCAO
        assert document.field_provenance["environment"] is DataProvenance.EXTRACTED_HTML
    else:
        # Nada é inventado a partir de um valor não interpretável
        assert document.environment is None
        assert document.field_provenance["environment"] is DataProvenance.ABSENT
        assert "environment" in document.missing_fields


@pytest.mark.parametrize(
    ("html_has_environment", "raw_env", "expected_env", "expected_provenance", "expected_status"),
    [
        (
            True,
            "  PRODUCAO ",
            NFCeEnvironment.PRODUCAO,
            DataProvenance.EXTRACTED_HTML,
            NFCeConsultationStatus.SUCCESS,
        ),
        (
            False,
            " Homologacao\t",
            NFCeEnvironment.HOMOLOGACAO,
            DataProvenance.EXTRACTED_QR,
            NFCeConsultationStatus.SUCCESS,
        ),
    ],
)
def test_qr_environment_is_normalized_before_comparison(
    html_has_environment: bool,
    raw_env: str,
    expected_env: NFCeEnvironment,
    expected_provenance: DataProvenance,
    expected_status: NFCeConsultationStatus,
) -> None:
    html = _fixture_html()
    if not html_has_environment:
        html = html.replace("Ambiente de Produção -", "Consulta Pública -")
    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response(html)),
        parser_service=NFCeParserService(),
        url_validator=_validator_returning(
            {"chNFe": SYNTHETIC_CHAVE_RS, "environment": raw_env},
        ),
    )

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is True
    assert result.status is expected_status
    assert result.warnings == []
    assert result.document is not None
    assert result.document.environment is expected_env
    assert result.document.field_provenance["environment"] is expected_provenance


@pytest.mark.parametrize(
    "malformed_key",
    [
        SYNTHETIC_CHAVE_RS[:-1],  # 43 dígitos
        SYNTHETIC_CHAVE_RS + "0",  # 45 dígitos
        SYNTHETIC_CHAVE_RS[:-1] + "A",  # 44 caracteres com letra
        "٤٣" + SYNTHETIC_CHAVE_RS[2:],  # 44 dígitos Unicode (não ASCII)
        int(SYNTHETIC_CHAVE_RS),  # tipo incorreto
        "",
        None,
    ],
)
def test_malformed_access_key_from_custom_validator_is_rejected_before_network(
    malformed_key: Any,
) -> None:
    http_mock = MagicMock(spec=NFCeHttpClient)
    service = NFCeConsultaService(
        http_client=http_mock,
        url_validator=_validator_returning({"chNFe": malformed_key}),
    )

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is False
    assert result.status is NFCeConsultationStatus.INVALID_INPUT_URL
    assert result.document is None
    assert result.source_url is None
    http_mock.fetch_html.assert_not_called()


@pytest.mark.parametrize(
    "bad_value",
    [None, "texto-fora-do-contrato", SimpleNamespace(success=True)],
)
@pytest.mark.parametrize(
    ("stage", "expected_status"),
    [
        ("qr", NFCeConsultationStatus.PARSE_ERROR),
        ("validator", NFCeConsultationStatus.PARSE_ERROR),
        ("http", NFCeConsultationStatus.CONNECTION_ERROR),
        ("parser", NFCeConsultationStatus.PARSE_ERROR),
    ],
)
def test_dependencies_returning_contract_violations_fail_in_controlled_way(
    stage: str,
    expected_status: NFCeConsultationStatus,
    bad_value: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    qr_mock = MagicMock(spec=QRCodeService)
    qr_mock.read_qr_code.return_value = QRCodeResult(
        success=True,
        raw_content=VALID_QR_URL,
        url=VALID_QR_URL,
        is_valid_url=True,
        structured_data={"chNFe": SYNTHETIC_CHAVE_RS, "validation_status": "valid"},
    )
    http_mock = MagicMock(spec=NFCeHttpClient)
    http_mock.fetch_html.return_value = _make_http_response(_fixture_html())
    parser_mock = MagicMock(spec=NFCeParserService)
    parser_mock.parse_html.return_value = NFCeParserService().parse_html(_fixture_html())
    validator_fn: Any = validate_nfce_url

    if stage == "qr":
        qr_mock.read_qr_code.return_value = bad_value
    elif stage == "validator":
        validator_fn = lambda raw, *, allow_legacy_http=False: bad_value  # noqa: E731
    elif stage == "http":
        http_mock.fetch_html.return_value = bad_value
    else:
        parser_mock.parse_html.return_value = bad_value

    service = NFCeConsultaService(
        qr_code_service=qr_mock,
        http_client=http_mock,
        parser_service=parser_mock,
        url_validator=validator_fn,
    )

    with caplog.at_level(logging.DEBUG):
        result = service.consult_from_image(b"img")

    assert result.success is False
    assert result.status is expected_status
    assert result.document is None
    assert result.error_message
    assert SYNTHETIC_CHAVE_RS not in result.error_message
    assert SYNTHETIC_CHAVE_RS not in caplog.text


def test_parser_document_with_invalid_access_key_is_rejected() -> None:
    document = _make_stub_document()
    document.access_key = "chave-adulterada-apos-o-parse"  # parser fora do contrato
    parse_result = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=document,
    )
    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response("<html></html>")),
        parser_service=_parser_returning(parse_result),
    )

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is False
    assert result.status is NFCeConsultationStatus.PARSE_ERROR
    assert result.document is None
    assert result.http_status_code == 200
    assert "adulterada" not in (result.error_message or "")


@pytest.mark.parametrize(
    ("raw_status", "raw_code", "expected_status", "expected_code"),
    [
        (NFCeConsultationStatus.PENDING_CONTINGENCY, 503, NFCeConsultationStatus.HTTP_ERROR, 503),
        (NFCeConsultationStatus.SUCCESS, 200, NFCeConsultationStatus.HTTP_ERROR, 200),
        (NFCeConsultationStatus.PARTIAL_SUCCESS, None, NFCeConsultationStatus.HTTP_ERROR, None),
        ("timeout", None, NFCeConsultationStatus.HTTP_ERROR, None),  # str comum, não enum
        (NFCeConsultationStatus.TIMEOUT, 999, NFCeConsultationStatus.TIMEOUT, None),
        (NFCeConsultationStatus.TIMEOUT, 99, NFCeConsultationStatus.TIMEOUT, None),
        (NFCeConsultationStatus.TIMEOUT, True, NFCeConsultationStatus.TIMEOUT, None),
        (NFCeConsultationStatus.TIMEOUT, "503", NFCeConsultationStatus.TIMEOUT, None),
        (NFCeConsultationStatus.HTTP_ERROR, 600, NFCeConsultationStatus.HTTP_ERROR, None),
    ],
)
def test_http_error_with_invalid_status_or_code_is_normalized(
    raw_status: Any,
    raw_code: Any,
    expected_status: NFCeConsultationStatus,
    expected_code: int | None,
) -> None:
    http_mock = _http_returning(
        NFCeHttpError(
            f"falha com {VALID_QR_URL}",
            status=raw_status,
            http_status_code=raw_code,
        )
    )
    service = NFCeConsultaService(http_client=http_mock)

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is False
    assert result.status is expected_status
    assert result.status is not NFCeConsultationStatus.PENDING_CONTINGENCY
    assert result.http_status_code == expected_code
    assert result.document is None
    assert result.source_url == SANITIZED_INITIAL_SOURCE_URL
    assert SYNTHETIC_CHAVE_RS not in (result.error_message or "")
    assert "NFCE-COM.aspx" not in (result.error_message or "")


@pytest.mark.parametrize(
    "non_textual_input",
    [None, 123, b"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx", ["lista"], object()],
)
def test_consult_from_url_rejects_non_textual_input_without_network(
    non_textual_input: Any,
) -> None:
    http_mock = MagicMock(spec=NFCeHttpClient)
    service = NFCeConsultaService(http_client=http_mock)

    result = service.consult_from_url(non_textual_input)

    assert result.success is False
    assert result.status is NFCeConsultationStatus.INVALID_INPUT_URL
    assert result.document is None
    assert result.source_url is None
    http_mock.fetch_html.assert_not_called()


def test_consult_from_image_without_qr_code_never_reaches_network() -> None:
    ok, encoded = cv2.imencode(".png", np.full((120, 120), 255, dtype=np.uint8))
    assert ok is True
    http_mock = MagicMock(spec=NFCeHttpClient)
    service = NFCeConsultaService(
        qr_code_service=QRCodeService(),
        http_client=http_mock,
    )

    result = service.consult_from_image(encoded.tobytes())

    assert result.success is False
    assert result.status is NFCeConsultationStatus.INVALID_INPUT_URL
    assert result.document is None
    http_mock.fetch_html.assert_not_called()


def test_same_service_instance_handles_successive_consultations_with_different_keys() -> None:
    http_mock = _http_returning(
        _make_http_response(_fixture_html()),
        _make_http_response(_html_for_other_key()),
        _make_http_response(_html_for_other_key()),
    )
    service = NFCeConsultaService(
        http_client=http_mock,
        parser_service=NFCeParserService(),
    )

    first = service.consult_from_url(VALID_QR_URL)
    second = service.consult_from_url(OTHER_QR_URL)
    # HTML da chave B consultado com o QR da chave A: nenhum estado anterior pode mascarar a divergência
    third = service.consult_from_url(VALID_QR_URL)

    assert first.success is True and first.document is not None
    assert second.success is True and second.document is not None
    assert first.document.access_key == SYNTHETIC_CHAVE_RS
    assert second.document.access_key == OTHER_VALID_CHAVE_RS
    assert first.document is not second.document
    assert first.document.access_key == SYNTHETIC_CHAVE_RS  # primeiro resultado intacto
    assert third.success is False
    assert third.status is NFCeConsultationStatus.PARSE_ERROR
    assert third.document is None


def test_failure_followed_by_success_does_not_contaminate_state() -> None:
    http_mock = _http_returning(
        NFCeConnectionError(
            "queda de rede",
            status=NFCeConsultationStatus.CONNECTION_ERROR,
        ),
        _make_http_response(_html_for_other_key()),  # divergente para o QR da chave A
        _make_http_response(_fixture_html()),
    )
    service = NFCeConsultaService(
        http_client=http_mock,
        parser_service=NFCeParserService(),
    )

    failed_network = service.consult_from_url(VALID_QR_URL)
    failed_mismatch = service.consult_from_url(VALID_QR_URL)
    succeeded = service.consult_from_url(VALID_QR_URL)

    assert failed_network.success is False
    assert failed_network.status is NFCeConsultationStatus.CONNECTION_ERROR
    assert failed_mismatch.success is False
    assert failed_mismatch.status is NFCeConsultationStatus.PARSE_ERROR
    assert succeeded.success is True
    assert succeeded.status is NFCeConsultationStatus.SUCCESS
    assert succeeded.warnings == []
    assert succeeded.http_status_code == 200
    assert succeeded.document is not None
    assert succeeded.document.access_key == SYNTHETIC_CHAVE_RS
    assert succeeded.document.warnings == []


@pytest.mark.parametrize(
    ("final_url", "expected_source_url"),
    [
        (
            f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1#frag",
            SANITIZED_REDIRECT_SOURCE_URL,
        ),
        (
            f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce;jsessionid=abc?p={SYNTHETIC_CHAVE_RS}",
            SANITIZED_REDIRECT_SOURCE_URL,
        ),
        (
            f"https://usuario:senha@dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}",
            SANITIZED_INITIAL_SOURCE_URL,
        ),
        ("ftp://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce", SANITIZED_INITIAL_SOURCE_URL),
        ("", SANITIZED_INITIAL_SOURCE_URL),
    ],
)
def test_source_url_never_keeps_credentials_query_params_or_fragment(
    final_url: str,
    expected_source_url: str,
) -> None:
    service = NFCeConsultaService(
        http_client=_http_returning(_make_http_response(_fixture_html(), final_url=final_url)),
        parser_service=NFCeParserService(),
    )

    result = service.consult_from_url(VALID_QR_URL)

    assert result.success is True
    assert result.source_url == expected_source_url
    source_url = result.source_url or ""
    for forbidden in ("?", "#", ";", "@", "usuario", "senha", "jsessionid", SYNTHETIC_CHAVE_RS):
        assert forbidden not in source_url
    assert "usuario" not in repr(result)
    assert "jsessionid" not in repr(result)
