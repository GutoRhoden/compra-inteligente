"""Serviço orquestrador para consulta pública e reconciliação de NFC-e do RS.

Coordena o pipeline completo entre componentes já validados:
1. Leitura de QR Code em imagem (`QRCodeService`).
2. Validação estrutural estrita HTTPS da URL (`validate_nfce_url`).
3. Transporte HTTP seguro com controle de redirecionamento e SSRF (`NFCeHttpClient`).
4. Extração estruturada do HTML da SEFAZ-RS / SVRS (`NFCeParserService`).
5. Reconciliação obrigatória da chave de acesso e metadados QR × HTML.

Garantias de segurança e integridade:
- Nunca retorna sucesso quando a chave do HTML diverge da chave do QR Code.
- Nunca propaga `str(exc)` ou mensagens externas não controladas.
- Nunca registra URL completa, parâmetro `p`, chave de acesso, HTML ou tracebacks em logs.
- Armazena em `source_url` exclusivamente `scheme://netloc/path` sanitizado.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any, TypeIs
from urllib.parse import urlparse

from src.models.nfce_document import (
    DataProvenance,
    NFCeConsultationResult,
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
)
from src.models.qr_code_result import QRCodeResult
from src.services.nfce_http_client import NFCeHttpClient, NFCeHttpError, NFCeHttpResponse
from src.services.nfce_parser_service import NFCeParserService
from src.services.qr_code_service import ImageInput, QRCodeService
from src.utils.url_validator import (
    UrlValidationResult,
    UrlValidationStatus,
    validate_nfce_url,
)

logger = logging.getLogger(__name__)

# Apenas dígitos ASCII: `\d` aceitaria também dígitos Unicode de outros alfabetos.
_ACCESS_KEY_RE = re.compile(r"[0-9]{44}")

UrlValidatorFn = Callable[..., UrlValidationResult]

_QR_UNREADABLE_MSG = "Não foi possível ler um QR Code válido na imagem fornecida."
_INVALID_URL_MSG = "URL de consulta NFC-e inválida ou incompatível com a política HTTPS."
_DOMAIN_NOT_ALLOWED_MSG = "Domínio da URL não autorizado para consulta de NFC-e do RS."
_MISSING_QR_KEY_MSG = "Chave de acesso ausente ou inválida nos dados do QR Code."
_MISSING_HTML_KEY_MSG = "Chave de acesso ausente ou inválida no HTML retornado pela consulta."
_KEY_MISMATCH_MSG = (
    "Inconsistência fiscal: a chave de acesso do HTML diverge da chave do QR Code."
)
_UNEXPECTED_HTTP_MSG = "Erro interno inesperado durante a consulta HTTP à SEFAZ-RS."
_UNEXPECTED_INTERNAL_MSG = "Erro interno inesperado durante o processamento da NFC-e."
_ENV_MISMATCH_WARNING = (
    "Divergência entre o ambiente informado no QR Code e o ambiente exibido no HTML."
)
_ENV_UNREADABLE_WARNING = (
    "O ambiente informado no QR Code não pôde ser interpretado; "
    "a consistência com o HTML não foi confirmada."
)

_CONTROLLED_HTTP_STATUS_MESSAGES: dict[NFCeConsultationStatus, str] = {
    NFCeConsultationStatus.INVALID_INPUT_URL: _INVALID_URL_MSG,
    NFCeConsultationStatus.DOMAIN_NOT_ALLOWED: _DOMAIN_NOT_ALLOWED_MSG,
    NFCeConsultationStatus.REDIRECT_BLOCKED: (
        "Redirecionamento HTTP bloqueado pela política de segurança da consulta NFC-e."
    ),
    NFCeConsultationStatus.TIMEOUT: (
        "Tempo limite excedido ao consultar o portal público da SEFAZ-RS."
    ),
    NFCeConsultationStatus.CONNECTION_ERROR: (
        "Falha de conexão ou verificação de rede ao consultar a SEFAZ-RS."
    ),
    NFCeConsultationStatus.SEFAZ_UNAVAILABLE: (
        "Serviço de consulta pública da SEFAZ-RS temporariamente indisponível."
    ),
    NFCeConsultationStatus.HTTP_ERROR: (
        "O servidor da SEFAZ-RS retornou um status HTTP inesperado."
    ),
    NFCeConsultationStatus.UNSUPPORTED_CONTENT_TYPE: (
        "O servidor retornou um tipo de conteúdo incompatível com documento HTML."
    ),
    NFCeConsultationStatus.RESPONSE_TOO_LARGE: (
        "A resposta HTTP excedeu o limite máximo de tamanho permitido."
    ),
    NFCeConsultationStatus.EMPTY_RESPONSE: (
        "A consulta pública retornou uma resposta vazia."
    ),
    NFCeConsultationStatus.LAYOUT_UNRECOGNIZED: (
        "O conteúdo retornado não corresponde ao layout esperado da NFC-e da SEFAZ-RS."
    ),
    NFCeConsultationStatus.PARSE_ERROR: (
        "Falha ao decodificar ou interpretar a resposta da consulta NFC-e."
    ),
}

_CONTROLLED_PARSER_STATUS_MESSAGES: dict[NFCeConsultationStatus, str] = {
    NFCeConsultationStatus.EMPTY_RESPONSE: (
        "O documento HTML retornado pela consulta está vazio."
    ),
    NFCeConsultationStatus.CAPTCHA_OR_BOT_BLOCK: (
        "A consulta pública exigiu verificação anti-bot ou CAPTCHA."
    ),
    NFCeConsultationStatus.NOT_FOUND: (
        "A NFC-e consultada não foi encontrada na base pública da SEFAZ-RS."
    ),
    NFCeConsultationStatus.PENDING_CONTINGENCY: (
        "A SEFAZ-RS informou que a NFC-e foi emitida em contingência e aguarda autorização."
    ),
    NFCeConsultationStatus.LAYOUT_UNRECOGNIZED: (
        "O HTML retornado não possui a estrutura reconhecida do DANFE NFC-e da SEFAZ-RS."
    ),
    NFCeConsultationStatus.PARSE_ERROR: (
        "Não foi possível extrair dados fiscais válidos do HTML retornado."
    ),
}

_QR_ENVIRONMENT_MAP: dict[str, NFCeEnvironment] = {
    "producao": NFCeEnvironment.PRODUCAO,
    "homologacao": NFCeEnvironment.HOMOLOGACAO,
}


def _sanitize_source_url(raw_url: str | None) -> str | None:
    """Retorna exclusivamente `scheme://netloc/path` sem query, params, fragmentos ou credenciais."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None
    parsed = urlparse(raw_url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        return None
    if parsed.username is not None or parsed.password is not None or parsed.hostname is None:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    host = parsed.hostname.lower()
    netloc = f"{host}:{port}" if port is not None else host
    clean_path = parsed.path.split(";", 1)[0]
    return f"{scheme}://{netloc}{clean_path}"


def _normalize_http_status_code(value: object) -> int | None:
    """Garante compatibilidade com o invariante 100..599 (excluindo bool) de NFCeConsultationResult."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if 100 <= value <= 599:
        return value
    return None


def _is_valid_44_digit_key(value: object) -> TypeIs[str]:
    """Valida chave de 44 dígitos ASCII e estreita o tipo para `str` em ambos os ramos."""
    return isinstance(value, str) and bool(_ACCESS_KEY_RE.fullmatch(value))


def _merge_warnings(*sources: Iterable[str] | None) -> list[str]:
    """Consolida warnings preservando a ordem de ocorrência, sem duplicações e sem alterar as origens."""
    merged: list[str] = []
    seen: set[str] = set()
    for source in sources:
        if not source:
            continue
        for warning in source:
            if isinstance(warning, str) and warning not in seen:
                seen.add(warning)
                merged.append(warning)
    return merged


def _normalize_qr_environment(raw_value: object) -> NFCeEnvironment | None:
    """Normaliza o ambiente do QR; retorna None para valores não textuais ou desconhecidos."""
    if not isinstance(raw_value, str):
        return None
    return _QR_ENVIRONMENT_MAP.get(raw_value.strip().lower())


class NFCeConsultaService:
    """Orquestrador stateless da consulta pública e reconciliação da NFC-e RS."""

    def __init__(
        self,
        *,
        qr_code_service: QRCodeService | None = None,
        http_client: NFCeHttpClient | None = None,
        parser_service: NFCeParserService | None = None,
        url_validator: UrlValidatorFn | None = None,
    ) -> None:
        self._qr_code_service = (
            qr_code_service
            if qr_code_service is not None
            else QRCodeService(allow_legacy_http=False)
        )
        self._http_client = http_client if http_client is not None else NFCeHttpClient()
        self._parser_service = (
            parser_service if parser_service is not None else NFCeParserService()
        )
        self._url_validator: UrlValidatorFn = (
            url_validator if url_validator is not None else validate_nfce_url
        )

    def consult_from_image(self, image_input: ImageInput) -> NFCeConsultationResult:
        """Executa o fluxo completo a partir de uma imagem contendo QR Code de NFC-e."""
        try:
            qr_result = self._qr_code_service.read_qr_code(image_input)
        except Exception as exc:
            logger.error(
                "Falha inesperada na etapa 'qr_read' (%s).",
                type(exc).__name__,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                error_message=_UNEXPECTED_INTERNAL_MSG,
            )

        if not isinstance(qr_result, QRCodeResult):
            logger.error(
                "Contrato inválido retornado na etapa 'qr_read' (%s).",
                type(qr_result).__name__,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                error_message=_UNEXPECTED_INTERNAL_MSG,
            )

        if not qr_result.success:
            logger.info(
                "Consulta NFC-e encerrada na leitura do QR Code com status=%s.",
                NFCeConsultationStatus.INVALID_INPUT_URL.value,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.INVALID_INPUT_URL,
                error_message=_QR_UNREADABLE_MSG,
            )

        structured = (
            qr_result.structured_data if isinstance(qr_result.structured_data, dict) else {}
        )
        if (
            not qr_result.is_valid_url
            or not isinstance(qr_result.url, str)
            or not qr_result.url.strip()
        ):
            validation_status = structured.get("validation_status")
            if validation_status == UrlValidationStatus.UNAUTHORIZED_DOMAIN.value:
                logger.info(
                    "URL do QR Code rejeitada por domínio não autorizado (status=%s).",
                    NFCeConsultationStatus.DOMAIN_NOT_ALLOWED.value,
                )
                return NFCeConsultationResult(
                    success=False,
                    status=NFCeConsultationStatus.DOMAIN_NOT_ALLOWED,
                    error_message=_DOMAIN_NOT_ALLOWED_MSG,
                )

            logger.info(
                "URL do QR Code rejeitada na validação inicial (status=%s).",
                NFCeConsultationStatus.INVALID_INPUT_URL.value,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.INVALID_INPUT_URL,
                error_message=_INVALID_URL_MSG,
            )

        return self.consult_from_url(qr_result.url)

    def consult_from_url(self, url: str) -> NFCeConsultationResult:
        """Executa validação HTTPS estrita, consulta HTTP, parsing HTML e reconciliação."""
        try:
            validation = self._url_validator(url, allow_legacy_http=False)
        except Exception as exc:
            logger.error(
                "Falha inesperada na etapa 'url_validation' (%s).",
                type(exc).__name__,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                error_message=_UNEXPECTED_INTERNAL_MSG,
            )

        if not isinstance(validation, UrlValidationResult):
            logger.error(
                "Contrato inválido retornado na etapa 'url_validation' (%s).",
                type(validation).__name__,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                error_message=_UNEXPECTED_INTERNAL_MSG,
            )

        if (
            not validation.is_valid
            or not isinstance(validation.url, str)
            or not validation.url.strip()
        ):
            if validation.status is UrlValidationStatus.UNAUTHORIZED_DOMAIN:
                logger.info(
                    "Consulta NFC-e bloqueada por domínio não autorizado (status=%s).",
                    NFCeConsultationStatus.DOMAIN_NOT_ALLOWED.value,
                )
                return NFCeConsultationResult(
                    success=False,
                    status=NFCeConsultationStatus.DOMAIN_NOT_ALLOWED,
                    error_message=_DOMAIN_NOT_ALLOWED_MSG,
                )

            logger.info(
                "Consulta NFC-e bloqueada por URL inválida (status=%s).",
                NFCeConsultationStatus.INVALID_INPUT_URL.value,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.INVALID_INPUT_URL,
                error_message=_INVALID_URL_MSG,
            )

        structured = (
            validation.structured_data if isinstance(validation.structured_data, dict) else {}
        )
        qr_access_key = structured.get("chNFe")
        if not _is_valid_44_digit_key(qr_access_key):
            logger.warning(
                "Validação da URL concluída sem chave de acesso válida nos metadados."
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.INVALID_INPUT_URL,
                error_message=_MISSING_QR_KEY_MSG,
            )
        sanitized_initial_url = _sanitize_source_url(validation.url)

        try:
            http_response = self._http_client.fetch_html(validation.url)
        except NFCeHttpError as exc:
            failure_status = (
                exc.status
                if isinstance(exc.status, NFCeConsultationStatus)
                and exc.status
                not in {
                    NFCeConsultationStatus.SUCCESS,
                    NFCeConsultationStatus.PARTIAL_SUCCESS,
                    NFCeConsultationStatus.PENDING_CONTINGENCY,
                }
                else NFCeConsultationStatus.HTTP_ERROR
            )
            safe_code = _normalize_http_status_code(exc.http_status_code)
            controlled_msg = _CONTROLLED_HTTP_STATUS_MESSAGES.get(
                failure_status,
                _CONTROLLED_HTTP_STATUS_MESSAGES[NFCeConsultationStatus.HTTP_ERROR],
            )
            logger.info(
                "Consulta HTTP NFC-e falhou de forma controlada: status=%s, http_status=%s.",
                failure_status.value,
                safe_code,
            )
            return NFCeConsultationResult(
                success=False,
                status=failure_status,
                source_url=sanitized_initial_url,
                http_status_code=safe_code,
                error_message=controlled_msg,
            )
        except Exception as exc:
            logger.error(
                "Falha inesperada na etapa 'http_fetch' (%s).",
                type(exc).__name__,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.CONNECTION_ERROR,
                source_url=sanitized_initial_url,
                error_message=_UNEXPECTED_HTTP_MSG,
            )

        if not isinstance(http_response, NFCeHttpResponse):
            logger.error(
                "Contrato inválido retornado na etapa 'http_fetch' (%s).",
                type(http_response).__name__,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.CONNECTION_ERROR,
                source_url=sanitized_initial_url,
                error_message=_UNEXPECTED_HTTP_MSG,
            )

        safe_http_code = _normalize_http_status_code(http_response.status_code)
        sanitized_final_url = (
            _sanitize_source_url(http_response.final_url) or sanitized_initial_url
        )
        logger.debug(
            "Transporte HTTP NFC-e concluído: http_status=%s, redirects=%s.",
            safe_http_code,
            http_response.redirect_count,
        )

        try:
            parse_result = self._parser_service.parse_html(http_response.html)
        except Exception as exc:
            logger.error(
                "Falha inesperada na etapa 'html_parse' (%s).",
                type(exc).__name__,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                source_url=sanitized_final_url,
                http_status_code=safe_http_code,
                error_message=_UNEXPECTED_INTERNAL_MSG,
            )

        if not isinstance(parse_result, NFCeConsultationResult):
            logger.error(
                "Contrato inválido retornado na etapa 'html_parse' (%s).",
                type(parse_result).__name__,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                source_url=sanitized_final_url,
                http_status_code=safe_http_code,
                error_message=_UNEXPECTED_INTERNAL_MSG,
            )

        if not parse_result.success or parse_result.document is None:
            failure_status = (
                parse_result.status
                if parse_result.status
                not in {
                    NFCeConsultationStatus.SUCCESS,
                    NFCeConsultationStatus.PARTIAL_SUCCESS,
                }
                else NFCeConsultationStatus.PARSE_ERROR
            )
            controlled_msg = _CONTROLLED_PARSER_STATUS_MESSAGES.get(
                failure_status,
                _CONTROLLED_PARSER_STATUS_MESSAGES[NFCeConsultationStatus.PARSE_ERROR],
            )
            logger.info(
                "Parsing HTML NFC-e encerrado sem documento válido: status=%s.",
                failure_status.value,
            )
            return NFCeConsultationResult(
                success=False,
                status=failure_status,
                source_url=sanitized_final_url,
                http_status_code=safe_http_code,
                error_message=controlled_msg,
                warnings=list(parse_result.warnings),
            )

        try:
            return self._reconcile_and_consolidate(
                validation=validation,
                qr_access_key=qr_access_key,
                parse_result=parse_result,
                sanitized_source_url=sanitized_final_url,
                http_status_code=safe_http_code,
            )
        except Exception as exc:
            logger.error(
                "Falha inesperada na etapa 'reconciliation' (%s).",
                type(exc).__name__,
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                source_url=sanitized_final_url,
                http_status_code=safe_http_code,
                error_message=_UNEXPECTED_INTERNAL_MSG,
            )

    def _reconcile_and_consolidate(
        self,
        *,
        validation: UrlValidationResult,
        qr_access_key: str,
        parse_result: NFCeConsultationResult,
        sanitized_source_url: str | None,
        http_status_code: int | None,
    ) -> NFCeConsultationResult:
        document = parse_result.document
        if not isinstance(document, NFCeDocument) or not _is_valid_44_digit_key(
            document.access_key
        ):
            logger.warning("Documento retornado pelo parser não contém chave de acesso válida.")
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                source_url=sanitized_source_url,
                http_status_code=http_status_code,
                error_message=_MISSING_HTML_KEY_MSG,
            )

        if document.access_key != qr_access_key:
            logger.warning(
                "Reconciliação da NFC-e rejeitada por divergência de chave de acesso."
            )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                document=None,
                source_url=sanitized_source_url,
                http_status_code=http_status_code,
                error_message=_KEY_MISMATCH_MSG,
            )

        # Toda a reconciliação opera sobre cópias locais: o documento devolvido pelo
        # parser nunca é alterado, nem mesmo quando ocorre uma exceção mais adiante.
        final_status = (
            NFCeConsultationStatus.PARTIAL_SUCCESS
            if parse_result.status is NFCeConsultationStatus.PARTIAL_SUCCESS
            else NFCeConsultationStatus.SUCCESS
        )
        warnings = _merge_warnings(parse_result.warnings, document.warnings)
        field_provenance = dict(document.field_provenance)
        missing_fields = list(document.missing_fields)
        reconciled_qr_version = document.qr_version
        reconciled_environment = document.environment

        # Versão do QR obtida exclusivamente pelo atributo público `validation.version`
        qr_version = validation.version
        if (
            reconciled_qr_version is None
            and isinstance(qr_version, str)
            and qr_version.strip()
        ):
            reconciled_qr_version = qr_version.strip()
            field_provenance["qr_version"] = DataProvenance.EXTRACTED_QR
            missing_fields = [name for name in missing_fields if name != "qr_version"]

        # Reconciliação de ambiente (produção / homologação)
        structured: dict[str, Any] = (
            validation.structured_data if isinstance(validation.structured_data, dict) else {}
        )
        raw_qr_env = structured.get("environment")
        if raw_qr_env is not None:
            qr_env = _normalize_qr_environment(raw_qr_env)
            if qr_env is None:
                # Informação do QR não interpretável: nada é inventado nem sobrescrito,
                # mas a consistência com o HTML não pôde ser confirmada.
                warnings = _merge_warnings(warnings, [_ENV_UNREADABLE_WARNING])
                final_status = NFCeConsultationStatus.PARTIAL_SUCCESS
            elif reconciled_environment is None:
                reconciled_environment = qr_env
                field_provenance["environment"] = DataProvenance.EXTRACTED_QR
                missing_fields = [name for name in missing_fields if name != "environment"]
            elif reconciled_environment != qr_env:
                field_provenance["environment"] = DataProvenance.UNCONFIRMED
                warnings = _merge_warnings(warnings, [_ENV_MISMATCH_WARNING])
                final_status = NFCeConsultationStatus.PARTIAL_SUCCESS

        # `replace` reexecuta `NFCeDocument.__post_init__`; elementos internos de `items`
        # e `payments` são compartilhados (não são modificados), as coleções são novas.
        reconciled_document = replace(
            document,
            environment=reconciled_environment,
            qr_version=reconciled_qr_version,
            issuer=replace(
                document.issuer,
                field_provenance=dict(document.issuer.field_provenance),
            ),
            items=list(document.items),
            payments=list(document.payments),
            field_provenance=field_provenance,
            missing_fields=missing_fields,
            warnings=list(warnings),
        )

        logger.info(
            "Consulta e reconciliação da NFC-e concluídas com status=%s.",
            final_status.value,
        )
        return NFCeConsultationResult(
            success=True,
            status=final_status,
            document=reconciled_document,
            source_url=sanitized_source_url,
            http_status_code=http_status_code,
            warnings=list(warnings),
        )
