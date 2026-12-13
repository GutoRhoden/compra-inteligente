"""Cliente HTTP seguro para consulta pública de NFC-e do Rio Grande do Sul.

Responsável exclusivamente pelo transporte HTTP controlado:
- Valida a URL inicial reutilizando `validate_nfce_url` (HTTPS estrito).
- Desabilita redirecionamentos automáticos e permite no máximo 1 redirecionamento
  `302` exclusivamente para `https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce`
  com preservação exata dos parâmetros da consulta.
- Aplica verificação prévia de DNS contra IPs privados/loopback/link-local
  (defesa em profundidade; não substitui proteção de rede contra DNS rebinding).
- Impõe timeouts explícitos de conexão e leitura, verificação TLS obrigatória,
  limite máximo de bytes via streaming, validação de Content-Type, charset e
  sanidade mínima do HTML, sem persistir cookies ou expor dados fiscais em logs.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import ParseResult, parse_qs, unquote, urlparse

import requests

from src.models.nfce_document import NFCeConsultationStatus
from src.utils.url_validator import UrlValidationStatus, validate_nfce_url

logger = logging.getLogger(__name__)

ALLOWED_REDIRECT_HOST = "dfe-portal.svrs.rs.gov.br"
ALLOWED_REDIRECT_PATH = "/dfe/qrcodenfce"
ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
    }
)
REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
UNAVAILABLE_STATUS_CODES: frozenset[int] = frozenset({502, 503, 504})

DEFAULT_CONNECT_TIMEOUT: float = 5.0
DEFAULT_READ_TIMEOUT: float = 15.0
DEFAULT_MAX_RESPONSE_BYTES: int = 1 * 1024 * 1024  # 1 MiB
DEFAULT_CHUNK_SIZE: int = 8192
DEFAULT_USER_AGENT = "CompraInteligente/1.0 (+public-nfce-reader)"

_INVALID_PERCENT_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_CHARSET_RE = re.compile(r"charset\s*=\s*['\"]?([A-Za-z0-9._-]+)['\"]?", re.IGNORECASE)

DnsResolver = Callable[[str, int], list[Any]]


class NFCeHttpError(Exception):
    """Exceção base segura para falhas de consulta HTTP da NFC-e."""

    def __init__(
        self,
        message: str,
        *,
        status: NFCeConsultationStatus,
        http_status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.http_status_code = http_status_code


class NFCeInvalidUrlError(NFCeHttpError):
    """URL inicial inválida ou fora da allowlist oficial da SEFAZ-RS."""


class NFCeRedirectError(NFCeHttpError):
    """Redirecionamento HTTP não autorizado, malformado ou excedendo o limite."""


class NFCeConnectTimeoutError(NFCeHttpError):
    """Tempo limite de conexão TCP/TLS excedido."""


class NFCeReadTimeoutError(NFCeHttpError):
    """Tempo limite de leitura da resposta HTTP excedido."""


class NFCeConnectionError(NFCeHttpError):
    """Falha de DNS, rede, TLS ou endereço IP não público bloqueado."""


class NFCeHttpStatusError(NFCeHttpError):
    """Status HTTP inesperado retornado pelo servidor."""


class NFCeUnsupportedContentTypeError(NFCeHttpError):
    """Cabeçalho Content-Type incompatível com resposta HTML."""


class NFCeEmptyResponseError(NFCeHttpError):
    """Corpo da resposta HTTP vazio."""


class NFCeResponseTooLargeError(NFCeHttpError):
    """Resposta HTTP excedeu o limite máximo configurado de bytes."""


class NFCeEncodingError(NFCeHttpError):
    """Falha ao decodificar o corpo da resposta com o charset identificado."""


class NFCeInvalidHtmlResponseError(NFCeHttpError):
    """Corpo decodificado não apresenta estrutura mínima de documento HTML."""


@dataclass(frozen=True, slots=True)
class NFCeHttpResponse:
    """Resposta HTML validada e metadados não sensíveis da consulta pública."""

    html: str = field(repr=False)
    final_url: str = field(repr=False)
    status_code: int
    content_type: str
    charset: str
    redirect_count: int
    bytes_received: int


def _parse_query_exact(query: str) -> dict[str, list[str]] | None:
    """Analisa query string com decodificação única sem converter '+' em espaço."""
    if not query:
        return None
    params: dict[str, list[str]] = {}
    for segment in query.split("&"):
        if not segment or "=" not in segment:
            return None
        raw_key, raw_value = segment.split("=", 1)
        if not raw_key:
            return None
        if _INVALID_PERCENT_RE.search(raw_key) or _INVALID_PERCENT_RE.search(raw_value):
            return None
        try:
            key = unquote(raw_key, encoding="utf-8", errors="strict")
            value = unquote(raw_value, encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            return None
        if not key:
            return None
        params.setdefault(key, []).append(value)
    return params


def _extract_strict_https_host(parsed: ParseResult) -> str | None:
    """Valida esquema HTTPS estrito, ausência de credenciais e porta padrão."""
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.hostname is None:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is not None and port != 443:
        return None
    return parsed.hostname.lower()


def _is_public_ip(ip_str: str) -> bool:
    """Retorna True somente se o endereço IP for estritamente público/global."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def _extract_content_type_and_charset(header_value: str | None) -> tuple[str, str]:
    if not header_value:
        return "", "utf-8"
    media_type = header_value.split(";", 1)[0].strip().lower()
    match = _CHARSET_RE.search(header_value)
    charset = match.group(1).strip().lower() if match else "utf-8"
    return media_type, charset


def _default_dns_resolver(host: str, port: int) -> list[Any]:
    return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)


class NFCeHttpClient:
    """Cliente HTTP restrito à consulta pública autorizada de NFC-e do RS."""

    def __init__(
        self,
        *,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        user_agent: str = DEFAULT_USER_AGENT,
        session_factory: Callable[[], Any] | None = None,
        dns_resolver: DnsResolver | None = None,
    ) -> None:
        if connect_timeout <= 0 or read_timeout <= 0:
            raise ValueError("Timeouts de conexão e leitura devem ser positivos.")
        if max_response_bytes <= 0 or chunk_size <= 0:
            raise ValueError("Limites de resposta e chunk devem ser positivos.")

        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._max_response_bytes = max_response_bytes
        self._chunk_size = chunk_size
        self._user_agent = user_agent
        self._session_factory = session_factory
        self._dns_resolver = dns_resolver or _default_dns_resolver

    def fetch_html(self, url: str) -> NFCeHttpResponse:
        """Consulta a URL validada da NFC-e RS e retorna o HTML e metadados HTTP."""
        validated_url = self._validate_initial_url(url)
        initial_parsed = urlparse(validated_url)
        initial_params = _parse_query_exact(initial_parsed.query)
        if initial_params is None:
            raise NFCeInvalidUrlError(
                "Parâmetros de consulta da URL inicial inválidos.",
                status=NFCeConsultationStatus.INVALID_INPUT_URL,
            )

        session = self._create_ephemeral_session()
        try:
            first_response = self._perform_get(session, validated_url, initial_parsed.hostname or "")
            try:
                status_code = first_response.status_code

                if status_code == 200:
                    return self._process_html_response(
                        first_response,
                        final_url=validated_url,
                        redirect_count=0,
                    )

                if status_code == 302:
                    location = first_response.headers.get("Location")
                    redirect_url = self._validate_redirect_location(location, initial_params)
                elif status_code in REDIRECT_STATUS_CODES:
                    raise NFCeRedirectError(
                        f"Status de redirecionamento HTTP não autorizado ({status_code}).",
                        status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                        http_status_code=status_code,
                    )
                else:
                    self._raise_for_unexpected_status(status_code)
            finally:
                first_response.close()
                self._clear_cookies(session)

            redirect_parsed = urlparse(redirect_url)
            second_response = self._perform_get(session, redirect_url, redirect_parsed.hostname or "")
            try:
                second_status = second_response.status_code
                if second_status == 200:
                    return self._process_html_response(
                        second_response,
                        final_url=redirect_url,
                        redirect_count=1,
                    )
                if second_status in REDIRECT_STATUS_CODES:
                    raise NFCeRedirectError(
                        "Redirecionamento adicional não autorizado (máximo permitido: 1).",
                        status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                        http_status_code=second_status,
                    )
                self._raise_for_unexpected_status(second_status)
            finally:
                second_response.close()
                self._clear_cookies(session)
        finally:
            self._clear_cookies(session)
            close_method = getattr(session, "close", None)
            if callable(close_method):
                close_method()

        raise AssertionError("Fluxo inalcançável em fetch_html.")

    def _create_ephemeral_session(self) -> Any:
        if self._session_factory is not None:
            session = self._session_factory()
        else:
            session = requests.Session()
        if hasattr(session, "trust_env"):
            session.trust_env = False
        self._clear_cookies(session)
        return session

    @staticmethod
    def _clear_cookies(session: Any) -> None:
        cookies = getattr(session, "cookies", None)
        clear_method = getattr(cookies, "clear", None)
        if callable(clear_method):
            clear_method()

    def _validate_initial_url(self, url: str) -> str:
        validation = validate_nfce_url(url, allow_legacy_http=False)
        if not validation.is_valid or validation.url is None:
            status = (
                NFCeConsultationStatus.DOMAIN_NOT_ALLOWED
                if validation.status is UrlValidationStatus.UNAUTHORIZED_DOMAIN
                else NFCeConsultationStatus.INVALID_INPUT_URL
            )
            raise NFCeInvalidUrlError(
                f"URL inicial rejeitada pela política de segurança ({validation.status.value}).",
                status=status,
            )
        return validation.url

    def _validate_redirect_location(
        self,
        location: str | None,
        initial_params: dict[str, list[str]],
    ) -> str:
        if not isinstance(location, str) or not location.strip():
            raise NFCeRedirectError(
                "Redirecionamento 302 sem cabeçalho Location válido.",
                status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                http_status_code=302,
            )

        candidate = location.strip()
        if any(ch.isspace() for ch in candidate):
            raise NFCeRedirectError(
                "Cabeçalho Location de redirecionamento malformado.",
                status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                http_status_code=302,
            )

        parsed = urlparse(candidate)
        host = _extract_strict_https_host(parsed)
        if host is None:
            raise NFCeRedirectError(
                "Destino de redirecionamento inválido: esquema HTTPS estrito, sem credenciais e porta padrão são obrigatórios.",
                status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                http_status_code=302,
            )

        if host != ALLOWED_REDIRECT_HOST:
            raise NFCeRedirectError(
                "Destino de redirecionamento fora da allowlist oficial autorizada.",
                status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                http_status_code=302,
            )

        normalized_path = parsed.path.lower()
        if parsed.params or ";" in normalized_path or normalized_path != ALLOWED_REDIRECT_PATH:
            raise NFCeRedirectError(
                "Caminho de destino do redirecionamento fora do endpoint oficial autorizado.",
                status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                http_status_code=302,
            )

        if parsed.fragment:
            raise NFCeRedirectError(
                "Destino de redirecionamento não deve conter fragmentos.",
                status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                http_status_code=302,
            )

        dest_params = _parse_query_exact(parsed.query)
        if dest_params is None or any(len(vals) != 1 for vals in dest_params.values()):
            raise NFCeRedirectError(
                "Parâmetros de consulta inválidos no destino de redirecionamento.",
                status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                http_status_code=302,
            )

        if "p" in initial_params:
            if set(dest_params.keys()) != {"p"} or dest_params["p"] != initial_params["p"]:
                raise NFCeRedirectError(
                    "Parâmetro de consulta alterado ou inesperado no redirecionamento.",
                    status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                    http_status_code=302,
                )
        elif dest_params != initial_params:
            raise NFCeRedirectError(
                "Parâmetros de consulta alterados durante o redirecionamento.",
                status=NFCeConsultationStatus.REDIRECT_BLOCKED,
                http_status_code=302,
            )

        return candidate

    def _verify_host_resolves_to_public_ips(self, host: str) -> None:
        try:
            infos = self._dns_resolver(host, 443)
        except OSError as exc:
            raise NFCeConnectionError(
                "Falha na resolução DNS do host oficial da consulta NFC-e.",
                status=NFCeConsultationStatus.CONNECTION_ERROR,
            ) from exc

        if not infos:
            raise NFCeConnectionError(
                "Resolução DNS não retornou endereços válidos para o host oficial.",
                status=NFCeConsultationStatus.CONNECTION_ERROR,
            )

        for entry in infos:
            sockaddr = entry[4]
            ip_str = sockaddr[0]
            if not _is_public_ip(ip_str):
                raise NFCeConnectionError(
                    "Conexão bloqueada: host resolveu para endereço IP não público.",
                    status=NFCeConsultationStatus.CONNECTION_ERROR,
                )

    def _perform_get(self, session: Any, target_url: str, host: str) -> Any:
        self._verify_host_resolves_to_public_ips(host)

        headers = {
            "User-Agent": self._user_agent,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
            "Cache-Control": "no-store",
        }
        try:
            response = session.get(
                target_url,
                headers=headers,
                timeout=(self._connect_timeout, self._read_timeout),
                allow_redirects=False,
                verify=True,
                stream=True,
            )
        except requests.exceptions.ConnectTimeout as exc:
            raise NFCeConnectTimeoutError(
                "Tempo limite de conexão excedido ao consultar a SEFAZ-RS.",
                status=NFCeConsultationStatus.TIMEOUT,
            ) from exc
        except requests.exceptions.ReadTimeout as exc:
            raise NFCeReadTimeoutError(
                "Tempo limite de leitura excedido ao consultar a SEFAZ-RS.",
                status=NFCeConsultationStatus.TIMEOUT,
            ) from exc
        except requests.exceptions.SSLError as exc:
            raise NFCeConnectionError(
                "Falha na verificação TLS/SSL ao consultar o servidor oficial.",
                status=NFCeConsultationStatus.CONNECTION_ERROR,
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            parsed_target = urlparse(target_url)
            if (
                parsed_target.hostname
                and parsed_target.hostname.lower() == "www.sefaz.rs.gov.br"
                and parsed_target.query
            ):
                fallback_url = (
                    f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?{parsed_target.query}"
                )
                logger.warning(
                    "Conexão resetada em www.sefaz.rs.gov.br; tentando fallback oficial SVRS."
                )
                self._validate_redirect_location(
                    fallback_url,
                    parse_qs(parsed_target.query, keep_blank_values=True),
                )
                self._verify_host_resolves_to_public_ips("dfe-portal.svrs.rs.gov.br")
                try:
                    response = session.get(
                        fallback_url,
                        headers=headers,
                        timeout=(self._connect_timeout, self._read_timeout),
                        allow_redirects=False,
                        verify=True,
                        stream=True,
                    )
                except requests.exceptions.ConnectTimeout as fb_exc:
                    raise NFCeConnectTimeoutError(
                        "Tempo limite de conexão excedido ao consultar a SEFAZ-RS.",
                        status=NFCeConsultationStatus.TIMEOUT,
                    ) from fb_exc
                except requests.exceptions.ReadTimeout as fb_exc:
                    raise NFCeReadTimeoutError(
                        "Tempo limite de leitura excedido ao consultar a SEFAZ-RS.",
                        status=NFCeConsultationStatus.TIMEOUT,
                    ) from fb_exc
                except requests.exceptions.SSLError as fb_exc:
                    raise NFCeConnectionError(
                        "Falha na verificação TLS/SSL ao consultar o servidor oficial.",
                        status=NFCeConsultationStatus.CONNECTION_ERROR,
                    ) from fb_exc
                except requests.exceptions.RequestException as fb_exc:
                    raise NFCeConnectionError(
                        "Falha de rede ou conexão ao consultar a SEFAZ-RS.",
                        status=NFCeConsultationStatus.CONNECTION_ERROR,
                    ) from fb_exc
            else:
                raise NFCeConnectionError(
                    "Falha de rede ou conexão ao consultar a SEFAZ-RS.",
                    status=NFCeConsultationStatus.CONNECTION_ERROR,
                ) from exc
        except requests.exceptions.RequestException as exc:
            raise NFCeConnectionError(
                "Falha de rede ou conexão ao consultar a SEFAZ-RS.",
                status=NFCeConsultationStatus.CONNECTION_ERROR,
            ) from exc

        logger.debug(
            "Consulta NFC-e RS concluída com status HTTP %s.",
            getattr(response, "status_code", None),
        )
        return response

    def _raise_for_unexpected_status(self, status_code: int) -> None:
        if status_code in UNAVAILABLE_STATUS_CODES:
            raise NFCeHttpStatusError(
                f"Serviço da SEFAZ-RS temporariamente indisponível (HTTP {status_code}).",
                status=NFCeConsultationStatus.SEFAZ_UNAVAILABLE,
                http_status_code=status_code,
            )
        raise NFCeHttpStatusError(
            f"Resposta HTTP inesperada da SEFAZ-RS (HTTP {status_code}).",
            status=NFCeConsultationStatus.HTTP_ERROR,
            http_status_code=status_code,
        )

    def _process_html_response(
        self,
        response: Any,
        *,
        final_url: str,
        redirect_count: int,
    ) -> NFCeHttpResponse:
        raw_content_type = response.headers.get("Content-Type")
        media_type, charset = _extract_content_type_and_charset(raw_content_type)
        if media_type not in ALLOWED_CONTENT_TYPES:
            raise NFCeUnsupportedContentTypeError(
                f"Content-Type incompatível com HTML ({media_type or 'ausente'}).",
                status=NFCeConsultationStatus.UNSUPPORTED_CONTENT_TYPE,
                http_status_code=response.status_code,
            )

        content_length_header = response.headers.get("Content-Length")
        if content_length_header is not None:
            try:
                declared_length = int(content_length_header)
            except ValueError:
                declared_length = None
            if declared_length is not None and declared_length > self._max_response_bytes:
                raise NFCeResponseTooLargeError(
                    f"Resposta excede o limite máximo permitido ({self._max_response_bytes} bytes).",
                    status=NFCeConsultationStatus.RESPONSE_TOO_LARGE,
                    http_status_code=response.status_code,
                )

        raw_bytes = self._read_bounded_body(response)
        if not raw_bytes:
            raise NFCeEmptyResponseError(
                "Corpo da resposta HTTP vazio.",
                status=NFCeConsultationStatus.EMPTY_RESPONSE,
                http_status_code=response.status_code,
            )

        try:
            html = raw_bytes.decode(charset, errors="strict")
        except (LookupError, UnicodeDecodeError) as exc:
            raise NFCeEncodingError(
                f"Falha ao decodificar resposta HTML com charset '{charset}'.",
                status=NFCeConsultationStatus.PARSE_ERROR,
                http_status_code=response.status_code,
            ) from exc

        if not html.strip():
            raise NFCeEmptyResponseError(
                "Corpo da resposta HTML contém apenas espaços em branco.",
                status=NFCeConsultationStatus.EMPTY_RESPONSE,
                http_status_code=response.status_code,
            )

        if "<" not in html or ">" not in html:
            raise NFCeInvalidHtmlResponseError(
                "Conteúdo retornado não possui marcação HTML válida.",
                status=NFCeConsultationStatus.LAYOUT_UNRECOGNIZED,
                http_status_code=response.status_code,
            )

        return NFCeHttpResponse(
            html=html,
            final_url=final_url,
            status_code=response.status_code,
            content_type=media_type,
            charset=charset,
            redirect_count=redirect_count,
            bytes_received=len(raw_bytes),
        )

    def _read_bounded_body(self, response: Any) -> bytes:
        buffer = bytearray()
        try:
            for chunk in response.iter_content(chunk_size=self._chunk_size):
                if not chunk:
                    continue
                buffer.extend(chunk)
                if len(buffer) > self._max_response_bytes:
                    raise NFCeResponseTooLargeError(
                        f"Resposta excede o limite máximo permitido ({self._max_response_bytes} bytes).",
                        status=NFCeConsultationStatus.RESPONSE_TOO_LARGE,
                        http_status_code=response.status_code,
                    )
        except requests.exceptions.ReadTimeout as exc:
            raise NFCeReadTimeoutError(
                "Tempo limite de leitura excedido durante o download da resposta.",
                status=NFCeConsultationStatus.TIMEOUT,
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise NFCeConnectionError(
                "Conexão interrompida durante o download da resposta HTTP.",
                status=NFCeConsultationStatus.CONNECTION_ERROR,
            ) from exc
        return bytes(buffer)
