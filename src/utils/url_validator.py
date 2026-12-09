"""Validador estrutural de URLs de QR Code da NFC-e do Rio Grande do Sul.

Este módulo executa apenas análise sintática e estrutural sem realizar
requisições HTTP, sem seguir redirecionamentos e sem atestar autenticidade fiscal.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any
from urllib.parse import ParseResult, unquote, urlparse

OFFICIAL_SEFAZ_RS_HOSTS: frozenset[str] = frozenset(
    {
        "www.sefaz.rs.gov.br",
    }
)

OFFICIAL_SEFAZ_RS_PATHS: frozenset[str] = frozenset(
    {
        "/nfce/nfce-com.aspx",
    }
)

_ACCESS_KEY_RE = re.compile(r"^\d{44}$")
_DIGITS_RE = re.compile(r"^\d+$")
_CNPJ_RE = re.compile(r"^\d{14}$")
_CPF_RE = re.compile(r"^\d{11}$")
_FOREIGN_ID_XSD_RE = re.compile(r"^[!-ÿ]{5,20}$")
_HEX_40_RE = re.compile(r"^[0-9A-Fa-f]{40}$")
_HEX_56_RE = re.compile(r"^[0-9A-Fa-f]{56}$")
_HEX_ANY_RE = re.compile(r"^[0-9A-Fa-f]+$")
_DECIMAL_RE = re.compile(r"^\d+(\.\d{1,2})?$")
_V3_SIGNATURE_RE = re.compile(r"^[A-Za-z0-9+/=_-]+$")
_INVALID_PERCENT_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")

_V3_RECIPIENT_TYPES: dict[str, str] = {
    "1": "cnpj",
    "2": "cpf",
    "3": "id_estrangeiro",
}

_VALID_ENVIRONMENTS: dict[str, str] = {
    "1": "producao",
    "2": "homologacao",
}


class UrlValidationStatus(str, Enum):
    """Classificação do resultado da validação estrutural da URL."""

    VALID = "valid"
    NOT_A_URL = "not_a_url"
    INVALID_URL = "invalid_url"
    INVALID_SCHEME = "invalid_scheme"
    UNAUTHORIZED_DOMAIN = "unauthorized_domain"
    UNRECOGNIZED_FORMAT = "unrecognized_format"
    INVALID_PARAMETERS = "invalid_parameters"


@dataclass(frozen=True, slots=True)
class UrlValidationResult:
    """Resultado detalhado da validação estrutural de uma URL de NFC-e."""

    is_valid: bool
    status: UrlValidationStatus
    url: str | None = None
    version: str | None = None
    emission_mode: str | None = None
    error_message: str | None = None
    structured_data: dict[str, Any] = field(default_factory=dict)


def _failure(
    status: UrlValidationStatus,
    message: str,
    *,
    url: str | None = None,
    version: str | None = None,
    emission_mode: str | None = None,
    structured_data: dict[str, Any] | None = None,
) -> UrlValidationResult:
    data = dict(structured_data) if structured_data else {}
    data["validation_status"] = status.value
    return UrlValidationResult(
        is_valid=False,
        status=status,
        url=url,
        version=version,
        emission_mode=emission_mode,
        error_message=message,
        structured_data=data,
    )


def _extract_host(parsed: ParseResult) -> str | None:
    """Extrai o hostname normalizado validando ausência de credenciais e porta atípica."""
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.hostname is None:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is not None:
        expected_port = 443 if parsed.scheme.lower() == "https" else 80
        if port != expected_port:
            return None
    return parsed.hostname.lower()


def _is_valid_access_key(ch_nfe: str) -> bool:
    """Valida formato estrutural da chave de acesso NFC-e-RS (44 dígitos, UF 43, modelo 65)."""
    return (
        bool(_ACCESS_KEY_RE.fullmatch(ch_nfe))
        and ch_nfe[0:2] == "43"
        and ch_nfe[20:22] == "65"
    )


def _is_valid_day(day: str) -> bool:
    return len(day) == 2 and day.isdigit() and 1 <= int(day) <= 31


def _is_valid_amount(value: str) -> bool:
    if not _DECIMAL_RE.fullmatch(value):
        return False
    try:
        return Decimal(value) >= Decimal("0")
    except InvalidOperation:
        return False


def _is_valid_positive_int_token(token: str) -> bool:
    return bool(_DIGITS_RE.fullmatch(token)) and int(token) > 0


def _is_valid_v2_cid_token(token: str) -> bool:
    """Valida cIdToken do QR v2 conforme Manual 6.1 (1 a 6 dígitos, sem zeros à esquerda)."""
    return (
        1 <= len(token) <= 6
        and token.isdigit()
        and not token.startswith("0")
    )


def _has_control_chars(value: str) -> bool:
    """Rejeita caracteres de controle Unicode (categoria Cc, incluindo ASCII NUL/DEL e C1)."""
    return any(unicodedata.category(ch) == "Cc" for ch in value)


def _is_valid_foreign_id(value: str) -> bool:
    """Valida idEstrangeiro conforme XSD (leiauteNFe_v4.00.xsd) com política adicional contra categoria Unicode Cc."""
    return bool(_FOREIGN_ID_XSD_RE.fullmatch(value)) and not _has_control_chars(value)


def _parse_query_params(query: str) -> dict[str, list[str]] | None:
    """Analisa a query string decodificando percent-encoding uma única vez sem converter '+' em espaço."""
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


def _build_key_metadata(ch_nfe: str) -> dict[str, Any]:
    return {
        "chNFe": ch_nfe,
        "uf_code": ch_nfe[0:2],
        "document_model": ch_nfe[20:22],
    }


def _validate_pipe_v2(fields: list[str], url: str) -> UrlValidationResult:
    """Valida formato pipe-delimited da versão 2.00 (5 campos online, 8 offline)."""
    if len(fields) == 5:
        ch_nfe, n_versao, tp_amb, c_id_token, c_hash = fields
        if n_versao != "2":
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Versão do QR Code incompatível com o layout v2.00.",
                url=url,
                version="2.00",
            )
        if not _is_valid_access_key(ch_nfe):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro chNFe inválido: deve conter 44 dígitos numéricos.",
                url=url,
                version="2.00",
                emission_mode="online",
            )
        if tp_amb not in _VALID_ENVIRONMENTS:
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro tpAmb inválido: esperado '1' (produção) ou '2' (homologação).",
                url=url,
                version="2.00",
                emission_mode="online",
            )
        if not _is_valid_v2_cid_token(c_id_token):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro cIdToken inválido para o layout v2.00 (esperado 1 a 6 dígitos sem zeros à esquerda).",
                url=url,
                version="2.00",
                emission_mode="online",
            )
        if not _HEX_40_RE.fullmatch(c_hash):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro cHashQRCode inválido: deve conter 40 caracteres hexadecimais.",
                url=url,
                version="2.00",
                emission_mode="online",
            )

        data = {
            **_build_key_metadata(ch_nfe),
            "qr_version": "2.00",
            "nVersao": n_versao,
            "emission_mode": "online",
            "tpAmb": tp_amb,
            "environment": _VALID_ENVIRONMENTS[tp_amb],
            "cIdToken": c_id_token,
            "cHashQRCode": c_hash,
            "validation_status": UrlValidationStatus.VALID.value,
        }
        return UrlValidationResult(
            is_valid=True,
            status=UrlValidationStatus.VALID,
            url=url,
            version="2.00",
            emission_mode="online",
            structured_data=data,
        )

    if len(fields) == 8:
        ch_nfe, n_versao, tp_amb, dia, v_nf, dig_val, c_id_token, c_hash = fields
        if n_versao != "2":
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Versão do QR Code incompatível com o layout v2.00.",
                url=url,
                version="2.00",
            )
        if not _is_valid_access_key(ch_nfe):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro chNFe inválido: deve conter 44 dígitos numéricos.",
                url=url,
                version="2.00",
                emission_mode="offline",
            )
        if tp_amb not in _VALID_ENVIRONMENTS:
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro tpAmb inválido: esperado '1' (produção) ou '2' (homologação).",
                url=url,
                version="2.00",
                emission_mode="offline",
            )
        if not _is_valid_day(dia):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro dia inválido para contingência off-line v2.00.",
                url=url,
                version="2.00",
                emission_mode="offline",
            )
        if not _is_valid_amount(v_nf):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro vNF inválido para contingência off-line v2.00.",
                url=url,
                version="2.00",
                emission_mode="offline",
            )
        if not _HEX_56_RE.fullmatch(dig_val):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro digVal inválido para contingência off-line v2.00 (esperados 56 caracteres hexadecimais).",
                url=url,
                version="2.00",
                emission_mode="offline",
            )
        if not _is_valid_v2_cid_token(c_id_token):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro cIdToken inválido para contingência off-line v2.00 (esperado 1 a 6 dígitos sem zeros à esquerda).",
                url=url,
                version="2.00",
                emission_mode="offline",
            )
        if not _HEX_40_RE.fullmatch(c_hash):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro cHashQRCode inválido: deve conter 40 caracteres hexadecimais.",
                url=url,
                version="2.00",
                emission_mode="offline",
            )

        data = {
            **_build_key_metadata(ch_nfe),
            "qr_version": "2.00",
            "nVersao": n_versao,
            "emission_mode": "offline",
            "tpAmb": tp_amb,
            "environment": _VALID_ENVIRONMENTS[tp_amb],
            "dia": dia,
            "vNF": v_nf,
            "digVal": dig_val,
            "cIdToken": c_id_token,
            "cHashQRCode": c_hash,
            "validation_status": UrlValidationStatus.VALID.value,
        }
        return UrlValidationResult(
            is_valid=True,
            status=UrlValidationStatus.VALID,
            url=url,
            version="2.00",
            emission_mode="offline",
            structured_data=data,
        )

    return _failure(
        UrlValidationStatus.INVALID_PARAMETERS,
        "Quantidade de parâmetros inválida para o layout v2.00 do QR Code.",
        url=url,
        version="2.00",
    )


def _validate_v3_recipient(
    tp_id_dest: str,
    id_dest: str,
    url: str,
) -> UrlValidationResult | None:
    """Valida consistência entre tp_idDest e idDest conforme NT 2025.001 v1.03."""
    if not tp_id_dest and not id_dest:
        return None

    if not tp_id_dest and id_dest:
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetro idDest informado sem tp_idDest na contingência off-line v3.00.",
            url=url,
            version="3.00",
            emission_mode="offline",
        )

    if tp_id_dest == "1":
        if not _CNPJ_RE.fullmatch(id_dest):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro idDest inválido para tp_idDest='1': esperado CNPJ com 14 dígitos.",
                url=url,
                version="3.00",
                emission_mode="offline",
            )
        return None

    if tp_id_dest == "2":
        if not _CPF_RE.fullmatch(id_dest):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro idDest inválido para tp_idDest='2': esperado CPF com 11 dígitos.",
                url=url,
                version="3.00",
                emission_mode="offline",
            )
        return None

    if tp_id_dest == "3":
        if id_dest != "":
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro idDest deve permanecer vazio quando tp_idDest='3' (destinatário estrangeiro), conforme Manual 6.1.",
                url=url,
                version="3.00",
                emission_mode="offline",
            )
        return None

    return _failure(
        UrlValidationStatus.INVALID_PARAMETERS,
        "Parâmetro tp_idDest inválido para contingência off-line v3.00.",
        url=url,
        version="3.00",
        emission_mode="offline",
    )


def _validate_pipe_v3(fields: list[str], url: str) -> UrlValidationResult:
    """Valida formato pipe-delimited da versão 3.00 (NT 2025.001 v1.03)."""
    if len(fields) == 3:
        ch_nfe, n_versao, tp_amb = fields
        if n_versao != "3":
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Versão do QR Code incompatível com o layout v3.00.",
                url=url,
                version="3.00",
            )
        if not _is_valid_access_key(ch_nfe):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro chNFe inválido: deve conter 44 dígitos numéricos.",
                url=url,
                version="3.00",
                emission_mode="online",
            )
        if tp_amb not in _VALID_ENVIRONMENTS:
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro tpAmb inválido: esperado '1' (produção) ou '2' (homologação).",
                url=url,
                version="3.00",
                emission_mode="online",
            )

        data = {
            **_build_key_metadata(ch_nfe),
            "qr_version": "3.00",
            "nVersao": n_versao,
            "emission_mode": "online",
            "tpAmb": tp_amb,
            "environment": _VALID_ENVIRONMENTS[tp_amb],
            "validation_status": UrlValidationStatus.VALID.value,
        }
        return UrlValidationResult(
            is_valid=True,
            status=UrlValidationStatus.VALID,
            url=url,
            version="3.00",
            emission_mode="online",
            structured_data=data,
        )

    if len(fields) == 8:
        ch_nfe, n_versao, tp_amb, dia, v_nf, tp_id_dest, id_dest, signature = fields
        if n_versao != "3":
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Versão do QR Code incompatível com o layout v3.00.",
                url=url,
                version="3.00",
            )
        if not _is_valid_access_key(ch_nfe):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro chNFe inválido: deve conter 44 dígitos numéricos.",
                url=url,
                version="3.00",
                emission_mode="offline",
            )
        if tp_amb not in _VALID_ENVIRONMENTS:
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro tpAmb inválido: esperado '1' (produção) ou '2' (homologação).",
                url=url,
                version="3.00",
                emission_mode="offline",
            )
        if not _is_valid_day(dia):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro dia inválido para contingência off-line v3.00.",
                url=url,
                version="3.00",
                emission_mode="offline",
            )
        if not _is_valid_amount(v_nf):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Parâmetro vNF inválido para contingência off-line v3.00.",
                url=url,
                version="3.00",
                emission_mode="offline",
            )
        recipient_error = _validate_v3_recipient(tp_id_dest, id_dest, url)
        if recipient_error is not None:
            return recipient_error
        if not signature or not _V3_SIGNATURE_RE.fullmatch(signature):
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Assinatura digital ausente ou inválida no QR Code v3.00 off-line.",
                url=url,
                version="3.00",
                emission_mode="offline",
            )

        data: dict[str, Any] = {
            **_build_key_metadata(ch_nfe),
            "qr_version": "3.00",
            "nVersao": n_versao,
            "emission_mode": "offline",
            "tpAmb": tp_amb,
            "environment": _VALID_ENVIRONMENTS[tp_amb],
            "dia": dia,
            "vNF": v_nf,
            "consumer_identified": bool(tp_id_dest),
            "assinatura": signature,
            "validation_status": UrlValidationStatus.VALID.value,
        }
        if tp_id_dest:
            data["tp_idDest"] = tp_id_dest
            data["recipient_id_type"] = _V3_RECIPIENT_TYPES[tp_id_dest]
            data["idDest"] = id_dest

        return UrlValidationResult(
            is_valid=True,
            status=UrlValidationStatus.VALID,
            url=url,
            version="3.00",
            emission_mode="offline",
            structured_data=data,
        )

    return _failure(
        UrlValidationStatus.INVALID_PARAMETERS,
        "Quantidade de parâmetros inválida para o layout v3.00 do QR Code.",
        url=url,
        version="3.00",
    )


def _validate_pipe_format(
    p_value: str,
    url: str,
    *,
    scheme: str,
) -> UrlValidationResult:
    if not p_value:
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetro 'p' vazio na URL do QR Code.",
            url=url,
        )
    fields = p_value.split("|")
    if len(fields) < 2:
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetro 'p' não contém campos delimitados por '|'.",
            url=url,
        )
    n_versao = fields[1]
    if n_versao == "2":
        return _validate_pipe_v2(fields, url)
    if n_versao == "3":
        return _validate_pipe_v3(fields, url)
    return _failure(
        UrlValidationStatus.UNRECOGNIZED_FORMAT,
        f"Versão do QR Code não reconhecida no parâmetro 'p': {n_versao!r}.",
        url=url,
    )


def _validate_v1_query(params: dict[str, str], url: str) -> UrlValidationResult:
    """Valida formato legado v1.00 baseado em parâmetros nomeados de query string."""
    required_keys = (
        "chNFe",
        "nVersao",
        "tpAmb",
        "dhEmi",
        "vNF",
        "vICMS",
        "digVal",
        "cIdToken",
        "cHashQRCode",
    )
    allowed_keys = set(required_keys) | {"cDest"}

    unknown_keys = set(params.keys()) - allowed_keys
    if unknown_keys:
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            f"Parâmetros não reconhecidos no layout v1.00: {', '.join(sorted(unknown_keys))}.",
            url=url,
            version="1.00",
        )

    missing_keys = [key for key in required_keys if not params.get(key)]
    if missing_keys:
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            f"Parâmetros obrigatórios ausentes no layout v1.00: {', '.join(missing_keys)}.",
            url=url,
            version="1.00",
        )

    if params["nVersao"] != "100":
        return _failure(
            UrlValidationStatus.UNRECOGNIZED_FORMAT,
            f"Versão não reconhecida no parâmetro nVersao: {params['nVersao']!r}.",
            url=url,
        )
    if not _is_valid_access_key(params["chNFe"]):
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetro chNFe inválido: deve conter 44 dígitos numéricos.",
            url=url,
            version="1.00",
        )
    if params["tpAmb"] not in _VALID_ENVIRONMENTS:
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetro tpAmb inválido: esperado '1' (produção) ou '2' (homologação).",
            url=url,
            version="1.00",
        )
    if not _HEX_ANY_RE.fullmatch(params["dhEmi"]):
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetro dhEmi inválido no layout v1.00: esperado valor hexadecimal.",
            url=url,
            version="1.00",
        )
    if not _is_valid_amount(params["vNF"]) or not _is_valid_amount(params["vICMS"]):
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetros vNF ou vICMS inválidos no layout v1.00.",
            url=url,
            version="1.00",
        )
    if not _HEX_ANY_RE.fullmatch(params["digVal"]):
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetro digVal inválido no layout v1.00.",
            url=url,
            version="1.00",
        )
    if not _is_valid_positive_int_token(params["cIdToken"]):
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetro cIdToken inválido no layout v1.00.",
            url=url,
            version="1.00",
        )
    if not _HEX_40_RE.fullmatch(params["cHashQRCode"]):
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetro cHashQRCode inválido: deve conter 40 caracteres hexadecimais.",
            url=url,
            version="1.00",
        )

    data: dict[str, Any] = {
        **_build_key_metadata(params["chNFe"]),
        "qr_version": "1.00",
        "nVersao": params["nVersao"],
        "emission_mode": "v1",
        "tpAmb": params["tpAmb"],
        "environment": _VALID_ENVIRONMENTS[params["tpAmb"]],
        "dhEmi": params["dhEmi"],
        "vNF": params["vNF"],
        "vICMS": params["vICMS"],
        "digVal": params["digVal"],
        "cIdToken": params["cIdToken"],
        "cHashQRCode": params["cHashQRCode"],
        "validation_status": UrlValidationStatus.VALID.value,
    }
    if params.get("cDest"):
        data["cDest"] = params["cDest"]

    return UrlValidationResult(
        is_valid=True,
        status=UrlValidationStatus.VALID,
        url=url,
        version="1.00",
        emission_mode="v1",
        structured_data=data,
    )


def validate_nfce_url(
    raw_content: str | None,
    *,
    allow_legacy_http: bool = False,
) -> UrlValidationResult:
    """Valida estruturalmente o conteúdo decodificado de um QR Code da NFC-e RS.

    Diferencia conteúdo não-URL, URL inválida, domínio não autorizado, esquema
    HTTP não permitido, formato não reconhecido e parâmetros inválidos.
    """
    if not isinstance(raw_content, str) or not raw_content.strip():
        return _failure(
            UrlValidationStatus.NOT_A_URL,
            "Conteúdo do QR Code vazio ou não textual.",
        )

    candidate = raw_content.strip()
    if any(ch.isspace() for ch in candidate):
        return _failure(
            UrlValidationStatus.NOT_A_URL,
            "Conteúdo do QR Code não é uma URL válida.",
        )

    parsed = urlparse(candidate)
    if not parsed.scheme:
        return _failure(
            UrlValidationStatus.NOT_A_URL,
            "Conteúdo do QR Code não é uma URL válida.",
        )

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        return _failure(
            UrlValidationStatus.INVALID_URL,
            "URL malformada ou esquema não suportado.",
        )

    host = _extract_host(parsed)
    if host is None:
        return _failure(
            UrlValidationStatus.INVALID_URL,
            "URL inválida: host ausente, credenciais embutidas ou porta não padrão.",
        )

    if host not in OFFICIAL_SEFAZ_RS_HOSTS:
        return _failure(
            UrlValidationStatus.UNAUTHORIZED_DOMAIN,
            f"Domínio não autorizado para NFC-e do Rio Grande do Sul: {host}.",
            url=candidate,
        )

    if scheme != "https" and not allow_legacy_http:
        return _failure(
            UrlValidationStatus.INVALID_SCHEME,
            "Esquema HTTPS é obrigatório pela especificação padrão.",
            url=candidate,
        )

    normalized_path = parsed.path.lower()
    if (
        parsed.params
        or ";" in normalized_path
        or normalized_path not in OFFICIAL_SEFAZ_RS_PATHS
    ):
        return _failure(
            UrlValidationStatus.UNRECOGNIZED_FORMAT,
            f"Caminho de consulta NFC-e não reconhecido para a SEFAZ-RS: {parsed.path or '/'}.",
            url=candidate,
        )

    if parsed.fragment:
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "URL de QR Code NFC-e não deve conter fragmentos.",
            url=candidate,
        )

    if not parsed.query:
        return _failure(
            UrlValidationStatus.UNRECOGNIZED_FORMAT,
            "URL sem parâmetros de consulta do QR Code NFC-e.",
            url=candidate,
        )

    raw_params = _parse_query_params(parsed.query)
    if raw_params is None:
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Query string malformada na URL do QR Code NFC-e.",
            url=candidate,
        )

    if any(len(values) != 1 for values in raw_params.values()):
        return _failure(
            UrlValidationStatus.INVALID_PARAMETERS,
            "Parâmetros duplicados na query string da URL.",
            url=candidate,
        )

    flat_params = {key: values[0] for key, values in raw_params.items()}

    if "p" in flat_params:
        if len(flat_params) != 1:
            return _failure(
                UrlValidationStatus.INVALID_PARAMETERS,
                "Formato com parâmetro 'p' não deve conter parâmetros extras na query string.",
                url=candidate,
            )
        return _validate_pipe_format(flat_params["p"], candidate, scheme=scheme)

    if "chNFe" in flat_params or "nVersao" in flat_params:
        return _validate_v1_query(flat_params, candidate)

    return _failure(
        UrlValidationStatus.UNRECOGNIZED_FORMAT,
        "Formato de parâmetros do QR Code NFC-e não reconhecido.",
        url=candidate,
    )
