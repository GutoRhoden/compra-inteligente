"""Testes unitários offline com mocks para o cliente HTTP seguro da NFC-e RS."""

from __future__ import annotations

import logging
import socket
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from src.models.nfce_document import NFCeConsultationStatus
from src.services.nfce_http_client import (
    NFCeConnectionError,
    NFCeConnectTimeoutError,
    NFCeEmptyResponseError,
    NFCeEncodingError,
    NFCeHttpClient,
    NFCeHttpResponse,
    NFCeHttpStatusError,
    NFCeInvalidHtmlResponseError,
    NFCeInvalidUrlError,
    NFCeReadTimeoutError,
    NFCeRedirectError,
    NFCeResponseTooLargeError,
    NFCeUnsupportedContentTypeError,
)

SYNTHETIC_CHAVE_RS = "43260100000000000000650010000000011000000010"
VALID_INITIAL_URL = (
    f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1"
)
VALID_REDIRECT_URL = (
    f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1"
)
FIXTURE_HTML_PATH = Path("tests/fixtures/nfce/sefaz_rs_sample.html")


def _public_dns_resolver(host: str, port: int) -> list[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("200.198.130.10", port))]


def _make_mock_response(
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    chunks: list[bytes] | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers if headers is not None else {}
    data_chunks = chunks if chunks is not None else []
    resp.iter_content.return_value = iter(data_chunks)
    return resp


def _make_mock_session(side_effect: list[Any]) -> MagicMock:
    session = MagicMock()
    session.cookies = MagicMock()
    session.get.side_effect = side_effect
    return session


def test_valid_flow_with_official_302_redirect_and_fixture_html(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fixture_bytes = FIXTURE_HTML_PATH.read_bytes()
    resp_302 = _make_mock_response(
        status_code=302,
        headers={"Location": VALID_REDIRECT_URL},
    )
    resp_200 = _make_mock_response(
        status_code=200,
        headers={"Content-Type": "text/html; charset=utf-8"},
        chunks=[fixture_bytes[:1024], fixture_bytes[1024:]],
    )
    session = _make_mock_session([resp_302, resp_200])

    client = NFCeHttpClient(
        connect_timeout=4.0,
        read_timeout=10.0,
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    with caplog.at_level(logging.DEBUG):
        result = client.fetch_html(VALID_INITIAL_URL)

    assert result.status_code == 200
    assert result.final_url == VALID_REDIRECT_URL
    assert result.content_type == "text/html"
    assert result.charset == "utf-8"
    assert result.redirect_count == 1
    assert result.bytes_received == len(fixture_bytes)
    assert "SUPERMERCADO EXEMPLO LTDA." in result.html

    assert session.get.call_count == 2
    for call in session.get.call_args_list:
        kwargs = call.kwargs
        assert kwargs["allow_redirects"] is False
        assert kwargs["verify"] is True
        assert kwargs["stream"] is True
        assert kwargs["timeout"] == (4.0, 10.0)

    assert session.trust_env is False
    assert session.cookies.clear.call_count >= 3
    session.close.assert_called_once()
    resp_302.close.assert_called_once()
    resp_200.close.assert_called_once()

    # Nenhum vazamento de URL completa, chave de acesso ou HTML nos logs
    assert SYNTHETIC_CHAVE_RS not in caplog.text
    assert "SUPERMERCADO EXEMPLO" not in caplog.text
    assert "NFCE-COM.aspx" not in caplog.text


def test_valid_direct_200_with_iso_8859_1_and_xhtml() -> None:
    html_bytes = "<html><body><p>Ação Fiscal</p></body></html>".encode("iso-8859-1")
    resp_200 = _make_mock_response(
        status_code=200,
        headers={"Content-Type": "application/xhtml+xml; charset=ISO-8859-1"},
        chunks=[html_bytes],
    )
    session = _make_mock_session([resp_200])
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    result = client.fetch_html(VALID_INITIAL_URL)

    assert result.status_code == 200
    assert result.redirect_count == 0
    assert result.final_url == VALID_INITIAL_URL
    assert result.content_type == "application/xhtml+xml"
    assert result.charset == "iso-8859-1"
    assert "Ação Fiscal" in result.html


@pytest.mark.parametrize(
    "bad_location",
    [
        f"https://evil.example.com/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        f"https://other.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        f"https://10.0.0.1/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        f"https://127.0.0.1/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        f"https://dfe-portal.svrs.rs.gov.br:8443/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        f"http://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        f"https://dfe-portal.svrs.rs.gov.br/Dfe/OutroEndpoint?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce;x=1?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        f"/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C2",
        f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1&extra=1",
        f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1#secao",
        f"https://user:pass@dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1",
        "",
        None,
    ],
)
def test_malicious_or_invalid_redirects_are_blocked(bad_location: str | None) -> None:
    headers = {"Location": bad_location} if bad_location is not None else {}
    resp_302 = _make_mock_response(status_code=302, headers=headers)
    session = _make_mock_session([resp_302])
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    with pytest.raises(NFCeRedirectError) as exc_info:
        client.fetch_html(VALID_INITIAL_URL)

    assert exc_info.value.status is NFCeConsultationStatus.REDIRECT_BLOCKED
    assert SYNTHETIC_CHAVE_RS not in str(exc_info.value)
    assert session.get.call_count == 1


@pytest.mark.parametrize("redirect_status", [301, 303, 307, 308])
def test_unauthorized_redirect_status_codes_are_blocked(redirect_status: int) -> None:
    resp = _make_mock_response(
        status_code=redirect_status,
        headers={"Location": VALID_REDIRECT_URL},
    )
    session = _make_mock_session([resp])
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    with pytest.raises(NFCeRedirectError) as exc_info:
        client.fetch_html(VALID_INITIAL_URL)

    assert exc_info.value.status is NFCeConsultationStatus.REDIRECT_BLOCKED
    assert exc_info.value.http_status_code == redirect_status
    assert session.get.call_count == 1


def test_second_redirect_is_rejected() -> None:
    resp_1 = _make_mock_response(status_code=302, headers={"Location": VALID_REDIRECT_URL})
    resp_2 = _make_mock_response(status_code=302, headers={"Location": VALID_REDIRECT_URL})
    session = _make_mock_session([resp_1, resp_2])
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    with pytest.raises(NFCeRedirectError) as exc_info:
        client.fetch_html(VALID_INITIAL_URL)

    assert exc_info.value.status is NFCeConsultationStatus.REDIRECT_BLOCKED
    assert session.get.call_count == 2


@pytest.mark.parametrize(
    ("status_code", "expected_status"),
    [
        (400, NFCeConsultationStatus.HTTP_ERROR),
        (403, NFCeConsultationStatus.HTTP_ERROR),
        (404, NFCeConsultationStatus.HTTP_ERROR),
        (429, NFCeConsultationStatus.HTTP_ERROR),
        (500, NFCeConsultationStatus.HTTP_ERROR),
        (503, NFCeConsultationStatus.SEFAZ_UNAVAILABLE),
    ],
)
def test_unexpected_http_status_codes(
    status_code: int,
    expected_status: NFCeConsultationStatus,
) -> None:
    resp_302 = _make_mock_response(status_code=302, headers={"Location": VALID_REDIRECT_URL})
    resp_err = _make_mock_response(status_code=status_code)
    session = _make_mock_session([resp_302, resp_err])
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    with pytest.raises(NFCeHttpStatusError) as exc_info:
        client.fetch_html(VALID_INITIAL_URL)

    assert exc_info.value.status is expected_status
    assert exc_info.value.http_status_code == status_code
    assert SYNTHETIC_CHAVE_RS not in str(exc_info.value)


@pytest.mark.parametrize("bad_ct", ["application/json", "application/pdf", ""])
def test_incompatible_content_type_is_rejected(bad_ct: str) -> None:
    headers = {"Content-Type": bad_ct} if bad_ct else {}
    resp = _make_mock_response(status_code=200, headers=headers, chunks=[b"<html></html>"])
    session = _make_mock_session([resp])
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    with pytest.raises(NFCeUnsupportedContentTypeError) as exc_info:
        client.fetch_html(VALID_INITIAL_URL)

    assert exc_info.value.status is NFCeConsultationStatus.UNSUPPORTED_CONTENT_TYPE


@pytest.mark.parametrize("empty_chunks", [[], [b""], [b"   \n\t  "]])
def test_empty_response_body_is_rejected(empty_chunks: list[bytes]) -> None:
    resp = _make_mock_response(
        status_code=200,
        headers={"Content-Type": "text/html; charset=utf-8"},
        chunks=empty_chunks,
    )
    session = _make_mock_session([resp])
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    with pytest.raises(NFCeEmptyResponseError) as exc_info:
        client.fetch_html(VALID_INITIAL_URL)

    assert exc_info.value.status is NFCeConsultationStatus.EMPTY_RESPONSE


def test_response_larger_than_limit_is_rejected_by_header_and_stream() -> None:
    resp_header = _make_mock_response(
        status_code=200,
        headers={"Content-Type": "text/html", "Content-Length": "2048"},
        chunks=[b"<html></html>"],
    )
    session_h = _make_mock_session([resp_header])
    client_h = NFCeHttpClient(
        max_response_bytes=1024,
        session_factory=lambda: session_h,
        dns_resolver=_public_dns_resolver,
    )
    with pytest.raises(NFCeResponseTooLargeError) as exc_h:
        client_h.fetch_html(VALID_INITIAL_URL)
    assert exc_h.value.status is NFCeConsultationStatus.RESPONSE_TOO_LARGE

    resp_stream = _make_mock_response(
        status_code=200,
        headers={"Content-Type": "text/html"},
        chunks=[b"a" * 600, b"b" * 600],
    )
    session_s = _make_mock_session([resp_stream])
    client_s = NFCeHttpClient(
        max_response_bytes=1024,
        session_factory=lambda: session_s,
        dns_resolver=_public_dns_resolver,
    )
    with pytest.raises(NFCeResponseTooLargeError) as exc_s:
        client_s.fetch_html(VALID_INITIAL_URL)
    assert exc_s.value.status is NFCeConsultationStatus.RESPONSE_TOO_LARGE


def test_encoding_error_and_invalid_html_response() -> None:
    resp_enc = _make_mock_response(
        status_code=200,
        headers={"Content-Type": "text/html; charset=utf-8"},
        chunks=[b"\xff\xfe\xfd"],
    )
    session_e = _make_mock_session([resp_enc])
    client_e = NFCeHttpClient(
        session_factory=lambda: session_e,
        dns_resolver=_public_dns_resolver,
    )
    with pytest.raises(NFCeEncodingError) as exc_e:
        client_e.fetch_html(VALID_INITIAL_URL)
    assert exc_e.value.status is NFCeConsultationStatus.PARSE_ERROR

    resp_plain = _make_mock_response(
        status_code=200,
        headers={"Content-Type": "text/html; charset=utf-8"},
        chunks=[b"texto simples sem tags html"],
    )
    session_p = _make_mock_session([resp_plain])
    client_p = NFCeHttpClient(
        session_factory=lambda: session_p,
        dns_resolver=_public_dns_resolver,
    )
    with pytest.raises(NFCeInvalidHtmlResponseError) as exc_p:
        client_p.fetch_html(VALID_INITIAL_URL)
    assert exc_p.value.status is NFCeConsultationStatus.LAYOUT_UNRECOGNIZED


def test_transport_failures_timeouts_dns_and_tls() -> None:
    # ConnectTimeout
    session_ct = _make_mock_session([requests.exceptions.ConnectTimeout("timeout")])
    client_ct = NFCeHttpClient(
        session_factory=lambda: session_ct,
        dns_resolver=_public_dns_resolver,
    )
    with pytest.raises(NFCeConnectTimeoutError) as exc_ct:
        client_ct.fetch_html(VALID_INITIAL_URL)
    assert exc_ct.value.status is NFCeConsultationStatus.TIMEOUT

    # ReadTimeout
    session_rt = _make_mock_session([requests.exceptions.ReadTimeout("read timeout")])
    client_rt = NFCeHttpClient(
        session_factory=lambda: session_rt,
        dns_resolver=_public_dns_resolver,
    )
    with pytest.raises(NFCeReadTimeoutError) as exc_rt:
        client_rt.fetch_html(VALID_INITIAL_URL)
    assert exc_rt.value.status is NFCeConsultationStatus.TIMEOUT

    # SSL / TLS error
    session_tls = _make_mock_session([requests.exceptions.SSLError("tls fail")])
    client_tls = NFCeHttpClient(
        session_factory=lambda: session_tls,
        dns_resolver=_public_dns_resolver,
    )
    with pytest.raises(NFCeConnectionError) as exc_tls:
        client_tls.fetch_html(VALID_INITIAL_URL)
    assert exc_tls.value.status is NFCeConsultationStatus.CONNECTION_ERROR

    # DNS failure
    session_dns = _make_mock_session([])

    def failing_dns(host: str, port: int) -> list[Any]:
        raise socket.gaierror("DNS failed")

    client_dns = NFCeHttpClient(
        session_factory=lambda: session_dns,
        dns_resolver=failing_dns,
    )
    with pytest.raises(NFCeConnectionError) as exc_dns:
        client_dns.fetch_html(VALID_INITIAL_URL)
    assert exc_dns.value.status is NFCeConsultationStatus.CONNECTION_ERROR
    session_dns.get.assert_not_called()


@pytest.mark.parametrize(
    "non_public_ip",
    ["127.0.0.1", "10.0.0.5", "192.168.1.20", "169.254.169.254", "::1", "::ffff:127.0.0.1"],
)
def test_ssrf_non_public_dns_resolution_is_blocked(non_public_ip: str) -> None:
    session = _make_mock_session([])

    def internal_dns(host: str, port: int) -> list[Any]:
        family = socket.AF_INET6 if ":" in non_public_ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (non_public_ip, port))]

    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=internal_dns,
    )

    with pytest.raises(NFCeConnectionError) as exc_info:
        client.fetch_html(VALID_INITIAL_URL)

    assert exc_info.value.status is NFCeConsultationStatus.CONNECTION_ERROR
    session.get.assert_not_called()


@pytest.mark.parametrize(
    "invalid_url",
    [
        f"https://evil.example.com/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1",
        f"http://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1",
        f"https://user:pass@www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1",
        f"https://www.sefaz.rs.gov.br:8443/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1",
        "not-a-url",
    ],
)
def test_invalid_or_unauthorized_initial_url_never_makes_network_call(invalid_url: str) -> None:
    session = _make_mock_session([])
    dns_spy = MagicMock(side_effect=_public_dns_resolver)
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=dns_spy,
    )

    with pytest.raises(NFCeInvalidUrlError) as exc_info:
        client.fetch_html(invalid_url)

    assert SYNTHETIC_CHAVE_RS not in str(exc_info.value)
    session.get.assert_not_called()
    dns_spy.assert_not_called()


def test_nfce_http_response_repr_hides_html_and_final_url() -> None:
    response = NFCeHttpResponse(
        html="<html><body>CONTEUDO_SENSIVEL_TESTE</body></html>",
        final_url=f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}|3|1",
        status_code=200,
        content_type="text/html",
        charset="utf-8",
        redirect_count=1,
        bytes_received=52,
    )

    rendered = repr(response)

    assert "CONTEUDO_SENSIVEL_TESTE" not in rendered
    assert SYNTHETIC_CHAVE_RS not in rendered
    assert "QrCodeNFce" not in rendered
    assert "status_code=200" in rendered
    assert response.html == "<html><body>CONTEUDO_SENSIVEL_TESTE</body></html>"
    assert SYNTHETIC_CHAVE_RS in response.final_url


def test_dns_empty_list_and_mixed_ips_are_blocked() -> None:
    # Cenário A: lista DNS vazia
    session_empty = _make_mock_session([])
    client_empty = NFCeHttpClient(
        session_factory=lambda: session_empty,
        dns_resolver=lambda host, port: [],
    )
    with pytest.raises(NFCeConnectionError) as exc_empty:
        client_empty.fetch_html(VALID_INITIAL_URL)
    assert exc_empty.value.status is NFCeConsultationStatus.CONNECTION_ERROR
    session_empty.get.assert_not_called()

    # Cenário B: lista mista (IP público seguido de IP privado)
    session_mixed = _make_mock_session([])

    def mixed_dns(host: str, port: int) -> list[Any]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("200.198.130.10", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", port)),
        ]

    client_mixed = NFCeHttpClient(
        session_factory=lambda: session_mixed,
        dns_resolver=mixed_dns,
    )
    with pytest.raises(NFCeConnectionError) as exc_mixed:
        client_mixed.fetch_html(VALID_INITIAL_URL)
    assert exc_mixed.value.status is NFCeConsultationStatus.CONNECTION_ERROR
    session_mixed.get.assert_not_called()


def test_read_timeout_during_streaming_closes_response() -> None:
    resp = _make_mock_response(
        status_code=200,
        headers={"Content-Type": "text/html; charset=utf-8"},
    )
    resp.iter_content.side_effect = requests.exceptions.ReadTimeout("stream timeout")
    session = _make_mock_session([resp])
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    with pytest.raises(NFCeReadTimeoutError) as exc_info:
        client.fetch_html(VALID_INITIAL_URL)

    assert exc_info.value.status is NFCeConsultationStatus.TIMEOUT
    resp.close.assert_called_once()
    session.close.assert_called_once()


def test_request_exception_during_streaming_closes_response() -> None:
    resp = _make_mock_response(
        status_code=200,
        headers={"Content-Type": "text/html; charset=utf-8"},
    )
    resp.iter_content.side_effect = requests.exceptions.ChunkedEncodingError("stream broken")
    session = _make_mock_session([resp])
    client = NFCeHttpClient(
        session_factory=lambda: session,
        dns_resolver=_public_dns_resolver,
    )

    with pytest.raises(NFCeConnectionError) as exc_info:
        client.fetch_html(VALID_INITIAL_URL)

    assert exc_info.value.status is NFCeConsultationStatus.CONNECTION_ERROR
    resp.close.assert_called_once()
    session.close.assert_called_once()


def test_svrs_fallback_on_sefaz_rs_connection_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    import requests

    from src.services.nfce_http_client import NFCeConnectionError, NFCeHttpClient

    client = NFCeHttpClient()
    monkeypatch.setattr(client, "_validate_initial_url", lambda url: None)
    monkeypatch.setattr(client, "_verify_host_resolves_to_public_ips", lambda host: None)

    primary_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        "?p=43260100000000000000650010000000011000000010|2|1|1|ABCDEF123456"
    )
    expected_fallback = (
        "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce"
        "?p=43260100000000000000650010000000011000000010|2|1|1|ABCDEF123456"
    )

    ok_resp = MagicMock()
    ok_resp.status_code = 200

    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        requests.exceptions.ConnectionError("Connection aborted (10054)"),
        ok_resp,
    ]

    resp = client._perform_get(session, primary_url, "www.sefaz.rs.gov.br")
    assert resp is ok_resp
    assert session.get.call_count == 2
    assert session.get.call_args_list[0].args[0] == primary_url
    assert session.get.call_args_list[1].args[0] == expected_fallback
    assert session.get.call_args_list[1].kwargs["verify"] is True
    assert session.get.call_args_list[1].kwargs["allow_redirects"] is False

    # Falha também no fallback -> NFCeConnectionError
    session.get.side_effect = [
        requests.exceptions.ConnectionError("reset 1"),
        requests.exceptions.ConnectionError("reset 2"),
    ]
    with pytest.raises(NFCeConnectionError):
        client._perform_get(session, primary_url, "www.sefaz.rs.gov.br")

    # Não faz fallback para SSLError
    session.get.side_effect = requests.exceptions.SSLError("ssl fail")
    with pytest.raises(NFCeConnectionError):
        client._perform_get(session, primary_url, "www.sefaz.rs.gov.br")


def test_svrs_fallback_validates_dns_and_blocks_on_dns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    import requests

    from src.services.nfce_http_client import NFCeConnectionError, NFCeHttpClient

    client = NFCeHttpClient()
    monkeypatch.setattr(client, "_validate_initial_url", lambda url: None)

    checked_hosts: list[str] = []

    def _fake_dns_check(host: str) -> None:
        checked_hosts.append(host)
        if host == "dfe-portal.svrs.rs.gov.br":
            raise NFCeConnectionError(
                "IP não público bloqueado",
                status=NFCeConsultationStatus.CONNECTION_ERROR,
            )

    monkeypatch.setattr(client, "_verify_host_resolves_to_public_ips", _fake_dns_check)

    primary_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        "?p=43260100000000000000650010000000011000000010|2|1|1|ABCDEF123456"
    )
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = requests.exceptions.ConnectionError("reset 10054")

    with pytest.raises(NFCeConnectionError, match="IP não público bloqueado"):
        client._perform_get(session, primary_url, "www.sefaz.rs.gov.br")

    assert checked_hosts == ["www.sefaz.rs.gov.br", "dfe-portal.svrs.rs.gov.br"]
    # Apenas a tentativa primária ocorreu; nenhuma requisição SVRS foi feita
    assert session.get.call_count == 1


def test_svrs_fallback_passes_real_url_validation_without_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    import requests

    from src.services.nfce_http_client import NFCeHttpClient

    client = NFCeHttpClient()
    monkeypatch.setattr(client, "_verify_host_resolves_to_public_ips", lambda host: None)

    primary_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        "?p=43261203277101000100650010001405871553810120%7C3%7C1"
    )
    expected_fallback = (
        "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce"
        "?p=43261203277101000100650010001405871553810120%7C3%7C1"
    )

    ok_resp = MagicMock()
    ok_resp.status_code = 200

    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        requests.exceptions.ConnectionError("Connection aborted (10054)"),
        ok_resp,
    ]

    resp = client._perform_get(session, primary_url, "www.sefaz.rs.gov.br")
    assert resp is ok_resp
    assert session.get.call_count == 2
    assert session.get.call_args_list[1].args[0] == expected_fallback
