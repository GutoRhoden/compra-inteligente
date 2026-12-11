"""Repositório SQLite para persistência e recuperação estruturada de NFC-e.

Responsabilidades:
- Traduzir `NFCeDocument`, `NFCeIssuer`, `NFCeItem` e `NFCePayment` para as
  quatro tabelas do schema v1 (`issuers`, `nfce_documents`, `nfce_items`,
  `nfce_payments`) e reconstruí-los fielmente sem perda de precisão `Decimal`.
- Normalizar CNPJs para a representação canônica de 14 dígitos ASCII.
- Sanitizar `source_url` removendo query strings, fragmentos e parâmetros `;`.
- Tratar datetimes aware (normalizados em UTC) e naive (preservados sem fuso
  artificial) com ordenação e filtragem determinísticas por domínio temporal.

Limites arquiteturais:
- Opera exclusivamente sobre uma `sqlite3.Connection` aberta externamente.
- Nunca abre ou fecha conexões e nunca executa `BEGIN`, `COMMIT` ou `ROLLBACK`.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlparse

from src.models.nfce_document import (
    DataProvenance,
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeIssuer,
    NFCeItem,
    NFCePayment,
)

logger = logging.getLogger(__name__)

_ACCESS_KEY_ASCII_RE = re.compile(r"^[0-9]{44}$")
_CNPJ_ALLOWED_CHARS_RE = re.compile(r"^[0-9./\- ]*$")
_CNPJ_14_ASCII_RE = re.compile(r"^[0-9]{14}$")
_CNPJ_MASK_TRANSLATION = str.maketrans("", "", "./- ")

_ISSUER_PROVENANCE_PREFIX = "__empty_issuer__."

_ALLOWED_PERSISTED_STATUSES: frozenset[NFCeConsultationStatus] = frozenset(
    {
        NFCeConsultationStatus.SUCCESS,
        NFCeConsultationStatus.PARTIAL_SUCCESS,
    }
)

_SQL_IS_AWARE_ISSUED_AT = (
    "(d.issued_at IS NOT NULL AND (d.issued_at LIKE '%+00:00' OR d.issued_at LIKE '%Z'))"
)
_SQL_IS_NAIVE_ISSUED_AT = (
    "(d.issued_at IS NOT NULL AND NOT (d.issued_at LIKE '%+00:00' OR d.issued_at LIKE '%Z'))"
)

_DOCUMENT_SELECT_BASE = """
SELECT
    d.id AS doc_id,
    d.access_key AS doc_access_key,
    d.issuer_id AS doc_issuer_id,
    d.environment AS doc_environment,
    d.qr_version AS doc_qr_version,
    d.number AS doc_number,
    d.series AS doc_series,
    d.issued_at AS doc_issued_at,
    d.authorization_protocol AS doc_authorization_protocol,
    d.declared_items_count AS doc_declared_items_count,
    d.subtotal_amount AS doc_subtotal_amount,
    d.discount_amount AS doc_discount_amount,
    d.total_amount AS doc_total_amount,
    d.consultation_status AS doc_consultation_status,
    d.source_url AS doc_source_url,
    d.field_provenance_json AS doc_field_provenance_json,
    d.missing_fields_json AS doc_missing_fields_json,
    d.warnings_json AS doc_warnings_json,
    d.created_at AS doc_created_at,
    i.id AS issuer_row_id,
    i.cnpj AS issuer_cnpj,
    i.name AS issuer_name,
    i.ie AS issuer_ie,
    i.address AS issuer_address,
    i.field_provenance_json AS issuer_field_provenance_json
FROM nfce_documents d
LEFT JOIN issuers i ON i.id = d.issuer_id
"""


class NFCePersistenceError(RuntimeError):
    """Exceção base para erros na camada de persistência da NFC-e."""


class DuplicateNFCeError(NFCePersistenceError):
    """Tentativa de persistir uma NFC-e cuja chave de acesso já existe no banco."""


class IssuerConflictError(NFCePersistenceError):
    """Conflito cadastral entre dados não vazios para um mesmo CNPJ de emitente."""


class PersistenceIntegrityError(NFCePersistenceError):
    """Violação de contrato de argumentos, restrições SQL ou integridade referencial."""


class PersistenceCorruptedDataError(NFCePersistenceError):
    """Falha ao reconstruir modelos de domínio a partir dos dados armazenados."""


@dataclass(frozen=True, slots=True)
class StoredNFCeRecord:
    """Registro imutável representando uma NFC-e persistida e seus metadados relacionais."""

    document_id: int
    issuer_id: int | None
    consultation_status: NFCeConsultationStatus
    source_url: str | None
    created_at: datetime
    document: NFCeDocument


def _has_control_chars(value: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" for ch in value)


def _normalize_cnpj(raw_cnpj: object) -> str | None:
    """Normaliza CNPJ para exatamente 14 dígitos ASCII sem validar dígitos verificadores."""
    if raw_cnpj is None:
        return None
    if not isinstance(raw_cnpj, str):
        raise PersistenceIntegrityError("O campo CNPJ deve ser str ou None.")
    if not _CNPJ_ALLOWED_CHARS_RE.fullmatch(raw_cnpj):
        raise PersistenceIntegrityError(
            "O campo CNPJ contém caracteres inválidos fora da máscara permitida."
        )
    if raw_cnpj.strip(" ") == "":
        return None
    digits = raw_cnpj.translate(_CNPJ_MASK_TRANSLATION)
    if not _CNPJ_14_ASCII_RE.fullmatch(digits):
        raise PersistenceIntegrityError(
            "O campo CNPJ normalizado deve conter exatamente 14 dígitos ASCII."
        )
    return digits


def _sanitize_source_url(raw_url: object) -> str | None:
    """Valida e reduz `source_url` a `scheme://host[:port]/clean_path` sem query ou fragmento."""
    if raw_url is None:
        return None
    if not isinstance(raw_url, str):
        raise PersistenceIntegrityError("O campo source_url deve ser str ou None.")
    if _has_control_chars(raw_url):
        raise PersistenceIntegrityError(
            "O campo source_url contém caracteres de controle inválidos."
        )
    stripped = raw_url.strip(" ")
    if not stripped:
        return None
    if any(ch.isspace() for ch in stripped) or "\\" in stripped:
        raise PersistenceIntegrityError("O campo source_url possui formato de URL inválido.")

    parsed = urlparse(stripped)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise PersistenceIntegrityError(
            "O campo source_url exige esquema HTTP ou HTTPS e autoridade válida."
        )
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
        or parsed.hostname is None
        or not parsed.hostname.strip(".")
    ):
        raise PersistenceIntegrityError(
            "O campo source_url contém credenciais embutidas ou hostname inválido."
        )

    try:
        port = parsed.port
    except ValueError as exc:
        raise PersistenceIntegrityError("O campo source_url contém porta inválida.") from exc

    host = parsed.hostname.lower()
    formatted_host = f"[{host}]" if ":" in host else host
    netloc = f"{formatted_host}:{port}" if port is not None else formatted_host

    clean_segments = [segment.split(";", 1)[0] for segment in parsed.path.split("/")]
    clean_path = "/".join(clean_segments)
    return f"{scheme}://{netloc}{clean_path}"


def _is_aware_datetime(dt: datetime) -> bool:
    """Retorna True somente quando `tzinfo` e `utcoffset(dt)` não forem `None`."""
    return dt.tzinfo is not None and dt.tzinfo.utcoffset(dt) is not None


def _serialize_issued_at(dt: object) -> str | None:
    if dt is None:
        return None
    if not isinstance(dt, datetime):
        raise PersistenceIntegrityError("O campo issued_at deve ser datetime ou None.")
    if _is_aware_datetime(dt):
        return dt.astimezone(timezone.utc).isoformat()
    return dt.isoformat()


def _deserialize_datetime(raw: object, *, field_name: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise PersistenceCorruptedDataError(
            f"Valor temporal ausente ou inválido na coluna '{field_name}'."
        )
    try:
        return datetime.fromisoformat(raw)
    except ValueError as exc:
        raise PersistenceCorruptedDataError(
            f"Formato ISO-8601 inválido armazenado na coluna '{field_name}'."
        ) from exc


def _decimal_to_text(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise PersistenceIntegrityError(
            f"O campo '{field_name}' exige Decimal ou None, recebeu {type(value).__name__}."
        )
    if not value.is_finite():
        raise PersistenceIntegrityError(
            f"O campo '{field_name}' não aceita Decimal não finito."
        )
    return str(value)


def _text_to_decimal(raw: object, *, field_name: str) -> Decimal | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise PersistenceCorruptedDataError(
            f"Representação textual inválida para Decimal na coluna '{field_name}'."
        )
    try:
        parsed = Decimal(raw)
    except InvalidOperation as exc:
        raise PersistenceCorruptedDataError(
            f"Não foi possível converter '{field_name}' para Decimal."
        ) from exc
    if not parsed.is_finite():
        raise PersistenceCorruptedDataError(
            f"Valor Decimal não finito encontrado na coluna '{field_name}'."
        )
    return parsed


def _serialize_provenance(provenance: object, *, field_name: str) -> str:
    if not isinstance(provenance, dict):
        raise PersistenceIntegrityError(
            f"O campo '{field_name}' deve ser um dicionário de proveniência."
        )
    serializable: dict[str, str] = {}
    for key, val in provenance.items():
        if not isinstance(key, str) or not key:
            raise PersistenceIntegrityError(
                f"Chave inválida no dicionário de proveniência '{field_name}'."
            )
        if not isinstance(val, DataProvenance):
            raise PersistenceIntegrityError(
                f"Valor inválido em '{field_name}': esperado DataProvenance."
            )
        serializable[key] = val.value
    return json.dumps(serializable, ensure_ascii=False, sort_keys=True)


def _deserialize_provenance(raw_json: object, *, field_name: str) -> dict[str, DataProvenance]:
    if not isinstance(raw_json, str):
        raise PersistenceCorruptedDataError(
            f"JSON de proveniência ausente ou não textual em '{field_name}'."
        )
    try:
        loaded = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise PersistenceCorruptedDataError(
            f"JSON malformado armazenado em '{field_name}'."
        ) from exc
    if not isinstance(loaded, dict):
        raise PersistenceCorruptedDataError(
            f"Estrutura JSON inesperada em '{field_name}': esperado objeto."
        )
    result: dict[str, DataProvenance] = {}
    for key, val in loaded.items():
        if not isinstance(key, str) or not key or not isinstance(val, str):
            raise PersistenceCorruptedDataError(
                f"Entrada inválida no JSON de proveniência '{field_name}'."
            )
        try:
            result[key] = DataProvenance(val)
        except ValueError as exc:
            raise PersistenceCorruptedDataError(
                f"Valor de DataProvenance desconhecido em '{field_name}'."
            ) from exc
    return result


def _serialize_str_list(values: object, *, field_name: str) -> str:
    if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
        raise PersistenceIntegrityError(
            f"O campo '{field_name}' deve ser uma lista de strings."
        )
    return json.dumps(values, ensure_ascii=False, sort_keys=True)


def _deserialize_str_list(raw_json: object, *, field_name: str) -> list[str]:
    if not isinstance(raw_json, str):
        raise PersistenceCorruptedDataError(
            f"JSON de lista ausente ou não textual em '{field_name}'."
        )
    try:
        loaded = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise PersistenceCorruptedDataError(
            f"JSON malformado armazenado em '{field_name}'."
        ) from exc
    if not isinstance(loaded, list) or not all(isinstance(item, str) for item in loaded):
        raise PersistenceCorruptedDataError(
            f"Estrutura JSON inesperada em '{field_name}': esperada lista de strings."
        )
    return list(loaded)


def _validate_access_key_arg(access_key: object) -> str:
    if not isinstance(access_key, str) or not _ACCESS_KEY_ASCII_RE.fullmatch(access_key):
        raise PersistenceIntegrityError(
            "O argumento access_key deve ser uma string com exatamente 44 dígitos ASCII."
        )
    return access_key


def _validate_positive_int_arg(value: object, *, arg_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PersistenceIntegrityError(
            f"O argumento '{arg_name}' deve ser um inteiro positivo."
        )
    return value


def _validate_non_negative_int_arg(value: object, *, arg_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PersistenceIntegrityError(
            f"O argumento '{arg_name}' deve ser um inteiro não negativo."
        )
    return value


def _clean_optional_text(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise PersistenceIntegrityError(f"O campo '{field_name}' deve ser str ou None.")
    stripped = value.strip()
    return stripped if stripped else None


def _is_access_key_unique_violation(exc: sqlite3.IntegrityError) -> bool:
    message = str(exc).lower()
    return "unique constraint failed" in message and "nfce_documents.access_key" in message


class NFCeRepository:
    """Repositório SQLite stateless para persistência e consulta de documentos NFC-e."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        if not isinstance(connection, sqlite3.Connection):
            raise TypeError("connection deve ser uma instância aberta de sqlite3.Connection.")
        self._conn = connection

    def exists_by_access_key(self, access_key: str) -> bool:
        """Retorna True se já existir documento persistido para a chave de acesso."""
        validated_key = _validate_access_key_arg(access_key)
        row = self._conn.execute(
            "SELECT 1 FROM nfce_documents WHERE access_key = ? LIMIT 1",
            (validated_key,),
        ).fetchone()
        return row is not None

    def save_document(
        self,
        document: NFCeDocument,
        *,
        consultation_status: NFCeConsultationStatus,
        source_url: str | None = None,
    ) -> StoredNFCeRecord:
        """Persiste um `NFCeDocument` completo dentro de uma transação externa ativa."""
        if not self._conn.in_transaction:
            raise NFCePersistenceError(
                "save_document exige uma transação SQLite ativa controlada pelo DatabaseManager."
            )

        if not isinstance(document, NFCeDocument):
            raise PersistenceIntegrityError("document deve ser uma instância de NFCeDocument.")
        validated_key = _validate_access_key_arg(document.access_key)

        if (
            not isinstance(consultation_status, NFCeConsultationStatus)
            or consultation_status not in _ALLOWED_PERSISTED_STATUSES
        ):
            raise PersistenceIntegrityError(
                "consultation_status obrigatório: permitido apenas SUCCESS ou PARTIAL_SUCCESS."
            )

        if document.environment is not None and not isinstance(
            document.environment, NFCeEnvironment
        ):
            raise PersistenceIntegrityError(
                "document.environment deve ser NFCeEnvironment ou None."
            )

        sanitized_url = _sanitize_source_url(source_url)
        serialized_issued_at = _serialize_issued_at(document.issued_at)

        if self.exists_by_access_key(validated_key):
            raise DuplicateNFCeError(
                "Já existe uma NFC-e persistida para a chave de acesso informada."
            )

        now_utc = datetime.now(timezone.utc)
        now_iso = now_utc.isoformat()

        try:
            issuer_id, empty_issuer_prov = self._resolve_or_insert_issuer(
                document.issuer,
                now_iso=now_iso,
            )

            merged_doc_provenance = dict(document.field_provenance)
            if issuer_id is None and empty_issuer_prov:
                for key, prov in empty_issuer_prov.items():
                    merged_doc_provenance[f"{_ISSUER_PROVENANCE_PREFIX}{key}"] = prov

            doc_prov_json = _serialize_provenance(
                merged_doc_provenance,
                field_name="document.field_provenance",
            )
            missing_json = _serialize_str_list(
                document.missing_fields,
                field_name="document.missing_fields",
            )
            warnings_json = _serialize_str_list(
                document.warnings,
                field_name="document.warnings",
            )

            qr_version = _clean_optional_text(document.qr_version, field_name="qr_version")
            number = _clean_optional_text(document.number, field_name="number")
            series = _clean_optional_text(document.series, field_name="series")
            protocol = _clean_optional_text(
                document.authorization_protocol,
                field_name="authorization_protocol",
            )
            declared_count = (
                _validate_non_negative_int_arg(
                    document.declared_items_count,
                    arg_name="declared_items_count",
                )
                if document.declared_items_count is not None
                else None
            )

            cursor = self._conn.execute(
                """
                INSERT INTO nfce_documents (
                    access_key,
                    issuer_id,
                    environment,
                    qr_version,
                    number,
                    series,
                    issued_at,
                    authorization_protocol,
                    declared_items_count,
                    subtotal_amount,
                    discount_amount,
                    total_amount,
                    consultation_status,
                    source_url,
                    field_provenance_json,
                    missing_fields_json,
                    warnings_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    validated_key,
                    issuer_id,
                    document.environment.value if document.environment is not None else None,
                    qr_version,
                    number,
                    series,
                    serialized_issued_at,
                    protocol,
                    declared_count,
                    _decimal_to_text(document.subtotal_amount, field_name="subtotal_amount"),
                    _decimal_to_text(document.discount_amount, field_name="discount_amount"),
                    _decimal_to_text(document.total_amount, field_name="total_amount"),
                    consultation_status.value,
                    sanitized_url,
                    doc_prov_json,
                    missing_json,
                    warnings_json,
                    now_iso,
                ),
            )
            document_id = cursor.lastrowid
            if not isinstance(document_id, int) or document_id <= 0:
                raise NFCePersistenceError("Falha ao obter o ID gerado para nfce_documents.")

            self._insert_items(document_id, document.items)
            self._insert_payments(document_id, document.payments)
        except sqlite3.IntegrityError as exc:
            if _is_access_key_unique_violation(exc):
                raise DuplicateNFCeError(
                    "Já existe uma NFC-e persistida para a chave de acesso informada."
                ) from exc
            raise PersistenceIntegrityError(
                "Violação de integridade ao persistir dados da NFC-e."
            ) from exc

        logger.debug(
            "NFC-e persistida na sessão transacional: document_id=%s, status=%s.",
            document_id,
            consultation_status.value,
        )

        record = self.get_by_id(document_id)
        if record is None:
            raise NFCePersistenceError(
                "Não foi possível recuperar o registro recém-inserido da NFC-e."
            )
        return record

    def get_by_access_key(self, access_key: str) -> StoredNFCeRecord | None:
        """Recupera uma NFC-e completa pela chave de acesso de 44 dígitos ASCII."""
        validated_key = _validate_access_key_arg(access_key)
        row = self._conn.execute(
            f"{_DOCUMENT_SELECT_BASE} WHERE d.access_key = ?",
            (validated_key,),
        ).fetchone()
        if row is None:
            return None
        return self._reconstruct_record(row)

    def get_by_id(self, document_id: int) -> StoredNFCeRecord | None:
        """Recupera uma NFC-e completa pelo identificador primário interno."""
        validated_id = _validate_positive_int_arg(document_id, arg_name="document_id")
        row = self._conn.execute(
            f"{_DOCUMENT_SELECT_BASE} WHERE d.id = ?",
            (validated_id,),
        ).fetchone()
        if row is None:
            return None
        return self._reconstruct_record(row)

    def list_documents(
        self,
        *,
        issuer_id: int | None = None,
        issued_from: datetime | None = None,
        issued_to: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoredNFCeRecord]:
        """Lista documentos com ordenação determinística por domínio temporal e paginação SQL."""
        validated_limit = _validate_positive_int_arg(limit, arg_name="limit")
        validated_offset = _validate_non_negative_int_arg(offset, arg_name="offset")
        validated_issuer_id = (
            _validate_positive_int_arg(issuer_id, arg_name="issuer_id")
            if issuer_id is not None
            else None
        )

        where_clauses: list[str] = []
        params: list[Any] = []

        if validated_issuer_id is not None:
            where_clauses.append("d.issuer_id = ?")
            params.append(validated_issuer_id)

        self._append_temporal_filters(
            where_clauses=where_clauses,
            params=params,
            issued_from=issued_from,
            issued_to=issued_to,
        )

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        query = f"""
        {_DOCUMENT_SELECT_BASE}
        {where_sql}
        ORDER BY
            CASE
                WHEN d.issued_at IS NULL THEN 2
                WHEN d.issued_at LIKE '%+00:00' OR d.issued_at LIKE '%Z' THEN 0
                ELSE 1
            END ASC,
            d.issued_at DESC,
            d.id DESC
        LIMIT ? OFFSET ?
        """
        params.extend([validated_limit, validated_offset])

        rows = self._conn.execute(query, tuple(params)).fetchall()
        return [self._reconstruct_record(row) for row in rows]

    @staticmethod
    def _append_temporal_filters(
        *,
        where_clauses: list[str],
        params: list[Any],
        issued_from: datetime | None,
        issued_to: datetime | None,
    ) -> None:
        if issued_from is not None and not isinstance(issued_from, datetime):
            raise PersistenceIntegrityError("issued_from deve ser datetime ou None.")
        if issued_to is not None and not isinstance(issued_to, datetime):
            raise PersistenceIntegrityError("issued_to deve ser datetime ou None.")

        if issued_from is None and issued_to is None:
            return

        if issued_from is not None and issued_to is not None:
            from_aware = _is_aware_datetime(issued_from)
            to_aware = _is_aware_datetime(issued_to)
            if from_aware != to_aware:
                raise PersistenceIntegrityError(
                    "issued_from e issued_to devem pertencer ao mesmo domínio temporal (ambos aware ou ambos naive)."
                )
            cmp_from = (
                issued_from.astimezone(timezone.utc)
                if from_aware
                else issued_from.replace(tzinfo=None)
            )
            cmp_to = (
                issued_to.astimezone(timezone.utc)
                if to_aware
                else issued_to.replace(tzinfo=None)
            )
            if cmp_from > cmp_to:
                raise PersistenceIntegrityError(
                    "issued_from não pode ser posterior a issued_to."
                )
            domain_is_aware = from_aware
        else:
            ref_dt = issued_from if issued_from is not None else issued_to
            assert ref_dt is not None
            domain_is_aware = _is_aware_datetime(ref_dt)

        where_clauses.append(
            _SQL_IS_AWARE_ISSUED_AT if domain_is_aware else _SQL_IS_NAIVE_ISSUED_AT
        )

        if issued_from is not None:
            serialized_from = (
                issued_from.astimezone(timezone.utc).isoformat()
                if domain_is_aware
                else issued_from.isoformat()
            )
            where_clauses.append("d.issued_at >= ?")
            params.append(serialized_from)

        if issued_to is not None:
            serialized_to = (
                issued_to.astimezone(timezone.utc).isoformat()
                if domain_is_aware
                else issued_to.isoformat()
            )
            where_clauses.append("d.issued_at <= ?")
            params.append(serialized_to)

    def _resolve_or_insert_issuer(
        self,
        issuer: NFCeIssuer,
        *,
        now_iso: str,
    ) -> tuple[int | None, dict[str, DataProvenance]]:
        if not isinstance(issuer, NFCeIssuer):
            raise PersistenceIntegrityError("document.issuer deve ser uma instância de NFCeIssuer.")

        normalized_cnpj = _normalize_cnpj(issuer.cnpj)
        name = _clean_optional_text(issuer.name, field_name="issuer.name")
        ie = _clean_optional_text(issuer.ie, field_name="issuer.ie")
        address = _clean_optional_text(issuer.address, field_name="issuer.address")

        # Valida proveniência do emitente mesmo quando todos os campos forem None
        _serialize_provenance(issuer.field_provenance, field_name="issuer.field_provenance")

        if normalized_cnpj is None and name is None and ie is None and address is None:
            return None, dict(issuer.field_provenance)

        if normalized_cnpj is None:
            prov_json = _serialize_provenance(
                issuer.field_provenance,
                field_name="issuer.field_provenance",
            )
            cur = self._conn.execute(
                """
                INSERT INTO issuers (
                    cnpj, name, ie, address, field_provenance_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (None, name, ie, address, prov_json, now_iso, now_iso),
            )
            issuer_id = cur.lastrowid
            if not isinstance(issuer_id, int) or issuer_id <= 0:
                raise NFCePersistenceError("Falha ao obter ID gerado para emitente sem CNPJ.")
            return issuer_id, {}

        existing = self._conn.execute(
            """
            SELECT id, cnpj, name, ie, address, field_provenance_json
            FROM issuers
            WHERE cnpj = ?
            """,
            (normalized_cnpj,),
        ).fetchone()

        if existing is None:
            prov_json = _serialize_provenance(
                issuer.field_provenance,
                field_name="issuer.field_provenance",
            )
            cur = self._conn.execute(
                """
                INSERT INTO issuers (
                    cnpj, name, ie, address, field_provenance_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (normalized_cnpj, name, ie, address, prov_json, now_iso, now_iso),
            )
            issuer_id = cur.lastrowid
            if not isinstance(issuer_id, int) or issuer_id <= 0:
                raise NFCePersistenceError("Falha ao obter ID gerado para emitente.")
            return issuer_id, {}

        existing_id = int(existing["id"])
        existing_provenance = _deserialize_provenance(
            existing["field_provenance_json"],
            field_name="issuers.field_provenance_json",
        )
        updated_provenance = dict(existing_provenance)

        incoming_fields = {
            "name": name,
            "ie": ie,
            "address": address,
        }
        merged_fields: dict[str, str | None] = {}
        needs_update = False

        for field_name, incoming_val in incoming_fields.items():
            existing_val: str | None = existing[field_name]
            if existing_val is not None and incoming_val is not None:
                if existing_val != incoming_val:
                    raise IssuerConflictError(
                        f"Conflito cadastral para o emitente existente no campo '{field_name}'."
                    )
                merged_fields[field_name] = existing_val
            elif existing_val is None and incoming_val is not None:
                merged_fields[field_name] = incoming_val
                if field_name in issuer.field_provenance:
                    updated_provenance[field_name] = issuer.field_provenance[field_name]
                needs_update = True
            else:
                merged_fields[field_name] = existing_val

        if "cnpj" not in updated_provenance and "cnpj" in issuer.field_provenance:
            updated_provenance["cnpj"] = issuer.field_provenance["cnpj"]
            needs_update = True

        if needs_update:
            updated_prov_json = _serialize_provenance(
                updated_provenance,
                field_name="issuer.field_provenance",
            )
            self._conn.execute(
                """
                UPDATE issuers
                SET name = ?, ie = ?, address = ?, field_provenance_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    merged_fields["name"],
                    merged_fields["ie"],
                    merged_fields["address"],
                    updated_prov_json,
                    now_iso,
                    existing_id,
                ),
            )

        return existing_id, {}

    def _insert_items(self, document_id: int, items: list[NFCeItem]) -> None:
        if not isinstance(items, list) or not all(isinstance(it, NFCeItem) for it in items):
            raise PersistenceIntegrityError("document.items deve conter apenas NFCeItem.")

        for idx, item in enumerate(items, start=1):
            description = _clean_optional_text(
                item.description,
                field_name=f"items[{idx}].description",
            )
            if description is None:
                raise PersistenceIntegrityError(
                    f"items[{idx}].description não pode ser vazio."
                )
            item_number = (
                _validate_positive_int_arg(
                    item.item_number,
                    arg_name=f"items[{idx}].item_number",
                )
                if item.item_number is not None
                else None
            )
            item_prov_json = _serialize_provenance(
                item.field_provenance,
                field_name=f"items[{idx}].field_provenance",
            )

            self._conn.execute(
                """
                INSERT INTO nfce_items (
                    document_id,
                    item_number,
                    description,
                    code,
                    ean,
                    quantity,
                    unit,
                    unit_price,
                    total_price,
                    discount_amount,
                    field_provenance_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    item_number,
                    description,
                    _clean_optional_text(item.code, field_name=f"items[{idx}].code"),
                    _clean_optional_text(item.ean, field_name=f"items[{idx}].ean"),
                    _decimal_to_text(item.quantity, field_name=f"items[{idx}].quantity"),
                    _clean_optional_text(item.unit, field_name=f"items[{idx}].unit"),
                    _decimal_to_text(item.unit_price, field_name=f"items[{idx}].unit_price"),
                    _decimal_to_text(item.total_price, field_name=f"items[{idx}].total_price"),
                    _decimal_to_text(
                        item.discount_amount,
                        field_name=f"items[{idx}].discount_amount",
                    ),
                    item_prov_json,
                ),
            )

    def _insert_payments(self, document_id: int, payments: list[NFCePayment]) -> None:
        if not isinstance(payments, list) or not all(
            isinstance(pay, NFCePayment) for pay in payments
        ):
            raise PersistenceIntegrityError(
                "document.payments deve conter apenas NFCePayment."
            )

        for idx, payment in enumerate(payments, start=1):
            method = _clean_optional_text(
                payment.method,
                field_name=f"payments[{idx}].method",
            )
            if method is None:
                raise PersistenceIntegrityError(f"payments[{idx}].method não pode ser vazio.")
            pay_prov_json = _serialize_provenance(
                payment.field_provenance,
                field_name=f"payments[{idx}].field_provenance",
            )

            self._conn.execute(
                """
                INSERT INTO nfce_payments (
                    document_id,
                    method,
                    amount,
                    field_provenance_json
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    document_id,
                    method,
                    _decimal_to_text(payment.amount, field_name=f"payments[{idx}].amount"),
                    pay_prov_json,
                ),
            )

    def _reconstruct_record(self, row: sqlite3.Row) -> StoredNFCeRecord:
        raw_doc_id = row["doc_id"]
        if isinstance(raw_doc_id, bool) or not isinstance(raw_doc_id, int) or raw_doc_id <= 0:
            raise PersistenceCorruptedDataError("ID inválido em nfce_documents.")

        raw_access_key = row["doc_access_key"]
        if not isinstance(raw_access_key, str) or not _ACCESS_KEY_ASCII_RE.fullmatch(
            raw_access_key
        ):
            raise PersistenceCorruptedDataError(
                "Chave de acesso corrompida armazenada em nfce_documents."
            )

        raw_status = row["doc_consultation_status"]
        if not isinstance(raw_status, str):
            raise PersistenceCorruptedDataError(
                "consultation_status corrompido em nfce_documents."
            )
        try:
            consultation_status = NFCeConsultationStatus(raw_status)
        except ValueError as exc:
            raise PersistenceCorruptedDataError(
                "Valor desconhecido de consultation_status em nfce_documents."
            ) from exc
        if consultation_status not in _ALLOWED_PERSISTED_STATUSES:
            raise PersistenceCorruptedDataError(
                "Status de consulta incompatível com documento persistido."
            )

        raw_env = row["doc_environment"]
        environment: NFCeEnvironment | None = None
        if raw_env is not None:
            if not isinstance(raw_env, str):
                raise PersistenceCorruptedDataError("environment corrompido em nfce_documents.")
            try:
                environment = NFCeEnvironment(raw_env)
            except ValueError as exc:
                raise PersistenceCorruptedDataError(
                    "Valor desconhecido de environment em nfce_documents."
                ) from exc

        issued_at = (
            _deserialize_datetime(row["doc_issued_at"], field_name="nfce_documents.issued_at")
            if row["doc_issued_at"] is not None
            else None
        )
        created_at = _deserialize_datetime(
            row["doc_created_at"],
            field_name="nfce_documents.created_at",
        )

        raw_doc_prov = _deserialize_provenance(
            row["doc_field_provenance_json"],
            field_name="nfce_documents.field_provenance_json",
        )
        doc_provenance: dict[str, DataProvenance] = {}
        embedded_issuer_prov: dict[str, DataProvenance] = {}
        for key, prov in raw_doc_prov.items():
            if key.startswith(_ISSUER_PROVENANCE_PREFIX):
                sub_key = key[len(_ISSUER_PROVENANCE_PREFIX) :]
                if sub_key:
                    embedded_issuer_prov[sub_key] = prov
            else:
                doc_provenance[key] = prov

        missing_fields = _deserialize_str_list(
            row["doc_missing_fields_json"],
            field_name="nfce_documents.missing_fields_json",
        )
        warnings = _deserialize_str_list(
            row["doc_warnings_json"],
            field_name="nfce_documents.warnings_json",
        )

        raw_issuer_id = row["doc_issuer_id"]
        issuer_id: int | None = None
        if raw_issuer_id is not None:
            if (
                isinstance(raw_issuer_id, bool)
                or not isinstance(raw_issuer_id, int)
                or raw_issuer_id <= 0
                or row["issuer_row_id"] is None
            ):
                raise PersistenceCorruptedDataError(
                    "Referência issuer_id corrompida ou órfã em nfce_documents."
                )
            issuer_id = raw_issuer_id
            issuer_prov = _deserialize_provenance(
                row["issuer_field_provenance_json"],
                field_name="issuers.field_provenance_json",
            )
            issuer = NFCeIssuer(
                name=self._expect_optional_str(row["issuer_name"], "issuers.name"),
                cnpj=self._expect_optional_str(row["issuer_cnpj"], "issuers.cnpj"),
                ie=self._expect_optional_str(row["issuer_ie"], "issuers.ie"),
                address=self._expect_optional_str(row["issuer_address"], "issuers.address"),
                field_provenance=issuer_prov,
            )
        else:
            issuer = NFCeIssuer(field_provenance=embedded_issuer_prov)

        items = self._load_items(raw_doc_id)
        payments = self._load_payments(raw_doc_id)

        raw_declared_count = row["doc_declared_items_count"]
        if raw_declared_count is not None and (
            isinstance(raw_declared_count, bool)
            or not isinstance(raw_declared_count, int)
            or raw_declared_count < 0
        ):
            raise PersistenceCorruptedDataError(
                "declared_items_count corrompido em nfce_documents."
            )

        raw_source_url = self._expect_optional_str(
            row["doc_source_url"],
            "nfce_documents.source_url",
        )
        if raw_source_url is not None:
            try:
                sanitized_check = _sanitize_source_url(raw_source_url)
            except PersistenceIntegrityError as exc:
                raise PersistenceCorruptedDataError(
                    "source_url inválida armazenada em nfce_documents."
                ) from exc
            if sanitized_check != raw_source_url:
                raise PersistenceCorruptedDataError(
                    "source_url não sanitizada encontrada em nfce_documents."
                )

        try:
            document = NFCeDocument(
                access_key=raw_access_key,
                environment=environment,
                qr_version=self._expect_optional_str(
                    row["doc_qr_version"],
                    "nfce_documents.qr_version",
                ),
                number=self._expect_optional_str(row["doc_number"], "nfce_documents.number"),
                series=self._expect_optional_str(row["doc_series"], "nfce_documents.series"),
                issued_at=issued_at,
                authorization_protocol=self._expect_optional_str(
                    row["doc_authorization_protocol"],
                    "nfce_documents.authorization_protocol",
                ),
                issuer=issuer,
                items=items,
                declared_items_count=raw_declared_count,
                subtotal_amount=_text_to_decimal(
                    row["doc_subtotal_amount"],
                    field_name="nfce_documents.subtotal_amount",
                ),
                discount_amount=_text_to_decimal(
                    row["doc_discount_amount"],
                    field_name="nfce_documents.discount_amount",
                ),
                total_amount=_text_to_decimal(
                    row["doc_total_amount"],
                    field_name="nfce_documents.total_amount",
                ),
                payments=payments,
                field_provenance=doc_provenance,
                missing_fields=missing_fields,
                warnings=warnings,
            )
        except (TypeError, ValueError) as exc:
            raise PersistenceCorruptedDataError(
                "Invariante de NFCeDocument violado pelos dados armazenados."
            ) from exc

        return StoredNFCeRecord(
            document_id=raw_doc_id,
            issuer_id=issuer_id,
            consultation_status=consultation_status,
            source_url=raw_source_url,
            created_at=created_at,
            document=document,
        )

    def _load_items(self, document_id: int) -> list[NFCeItem]:
        rows = self._conn.execute(
            """
            SELECT
                item_number,
                description,
                code,
                ean,
                quantity,
                unit,
                unit_price,
                total_price,
                discount_amount,
                field_provenance_json
            FROM nfce_items
            WHERE document_id = ?
            ORDER BY id ASC
            """,
            (document_id,),
        ).fetchall()

        items: list[NFCeItem] = []
        for row in rows:
            raw_item_number = row["item_number"]
            if raw_item_number is not None and (
                isinstance(raw_item_number, bool)
                or not isinstance(raw_item_number, int)
            ):
                raise PersistenceCorruptedDataError("item_number corrompido em nfce_items.")

            raw_desc = row["description"]
            if not isinstance(raw_desc, str):
                raise PersistenceCorruptedDataError("description corrompida em nfce_items.")

            item_prov = _deserialize_provenance(
                row["field_provenance_json"],
                field_name="nfce_items.field_provenance_json",
            )

            try:
                item = NFCeItem(
                    description=raw_desc,
                    item_number=raw_item_number,
                    code=self._expect_optional_str(row["code"], "nfce_items.code"),
                    ean=self._expect_optional_str(row["ean"], "nfce_items.ean"),
                    quantity=_text_to_decimal(
                        row["quantity"],
                        field_name="nfce_items.quantity",
                    ),
                    unit=self._expect_optional_str(row["unit"], "nfce_items.unit"),
                    unit_price=_text_to_decimal(
                        row["unit_price"],
                        field_name="nfce_items.unit_price",
                    ),
                    total_price=_text_to_decimal(
                        row["total_price"],
                        field_name="nfce_items.total_price",
                    ),
                    discount_amount=_text_to_decimal(
                        row["discount_amount"],
                        field_name="nfce_items.discount_amount",
                    ),
                    field_provenance=item_prov,
                )
            except (TypeError, ValueError) as exc:
                raise PersistenceCorruptedDataError(
                    "Invariante de NFCeItem violado pelos dados armazenados."
                ) from exc
            items.append(item)

        return items

    def _load_payments(self, document_id: int) -> list[NFCePayment]:
        rows = self._conn.execute(
            """
            SELECT
                method,
                amount,
                field_provenance_json
            FROM nfce_payments
            WHERE document_id = ?
            ORDER BY id ASC
            """,
            (document_id,),
        ).fetchall()

        payments: list[NFCePayment] = []
        for row in rows:
            raw_method = row["method"]
            if not isinstance(raw_method, str):
                raise PersistenceCorruptedDataError("method corrompido em nfce_payments.")

            pay_prov = _deserialize_provenance(
                row["field_provenance_json"],
                field_name="nfce_payments.field_provenance_json",
            )

            try:
                payment = NFCePayment(
                    method=raw_method,
                    amount=_text_to_decimal(
                        row["amount"],
                        field_name="nfce_payments.amount",
                    ),
                    field_provenance=pay_prov,
                )
            except (TypeError, ValueError) as exc:
                raise PersistenceCorruptedDataError(
                    "Invariante de NFCePayment violado pelos dados armazenados."
                ) from exc
            payments.append(payment)

        return payments

    @staticmethod
    def _expect_optional_str(value: object, col_name: str) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise PersistenceCorruptedDataError(
                f"Tipo inesperado em '{col_name}': esperado TEXT ou NULL."
            )
        return value
