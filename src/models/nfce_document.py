"""Modelos de domínio para representação estruturada de dados extraídos da NFC-e.

Este módulo define apenas estruturas de dados tipadas, imutáveis ou validadas,
sem dependências de transporte HTTP (requests), interface (Streamlit) ou IA (Gemini).
Todos os valores monetários e quantitativos utilizam exclusivamente `decimal.Decimal`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum

_ACCESS_KEY_RE = re.compile(r"^\d{44}$")


class DataProvenance(str, Enum):
    """Origem rastreável de um dado associado à NFC-e."""

    EXTRACTED_HTML = "extracted_html"
    EXTRACTED_QR = "extracted_qr"
    ABSENT = "absent"
    UNCONFIRMED = "unconfirmed"


class NFCeEnvironment(str, Enum):
    """Ambiente de emissão da NFC-e conforme parâmetro fiscal `tpAmb`."""

    PRODUCAO = "producao"
    HOMOLOGACAO = "homologacao"


class NFCeConsultationStatus(str, Enum):
    """Classificação do resultado da consulta pública da NFC-e na SEFAZ-RS.

    Nota normativa sobre `PENDING_CONTINGENCY`:
    Conforme orientação oficial da Receita Estadual do RS, notas emitidas em
    contingência off-line podem ser transmitidas até o primeiro dia útil
    subsequente (não há temporizador fixo de 24 horas). Uma consulta somente
    deve receber o status `PENDING_CONTINGENCY` quando houver evidência
    explícita retornada pela SEFAZ-RS, nunca por inferência temporal.
    """

    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    PENDING_CONTINGENCY = "pending_contingency"
    NOT_FOUND = "not_found"
    INVALID_INPUT_URL = "invalid_input_url"
    DOMAIN_NOT_ALLOWED = "domain_not_allowed"
    REDIRECT_BLOCKED = "redirect_blocked"
    TIMEOUT = "timeout"
    CONNECTION_ERROR = "connection_error"
    SEFAZ_UNAVAILABLE = "sefaz_unavailable"
    HTTP_ERROR = "http_error"
    CAPTCHA_OR_BOT_BLOCK = "captcha_or_bot_block"
    EMPTY_RESPONSE = "empty_response"
    UNSUPPORTED_CONTENT_TYPE = "unsupported_content_type"
    RESPONSE_TOO_LARGE = "response_too_large"
    LAYOUT_UNRECOGNIZED = "layout_unrecognized"
    PARSE_ERROR = "parse_error"


_SUCCESSFUL_STATUSES: frozenset[NFCeConsultationStatus] = frozenset(
    {
        NFCeConsultationStatus.SUCCESS,
        NFCeConsultationStatus.PARTIAL_SUCCESS,
    }
)


def _validate_optional_decimal(
    value: Decimal | None,
    field_name: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
) -> None:
    """Garante que campos decimais nunca recebam float, NaN, Infinity ou sinais inválidos."""
    if value is None:
        return
    if not isinstance(value, Decimal):
        raise TypeError(
            f"O campo '{field_name}' exige Decimal ou None, recebeu {type(value).__name__}."
        )
    if not value.is_finite():
        raise ValueError(f"O campo '{field_name}' não aceita Decimal não finito ({value}).")
    if not allow_negative and (value < Decimal("0") or value.is_signed()):
        raise ValueError(f"O campo '{field_name}' não aceita valor negativo ({value}).")
    if not allow_zero and value == Decimal("0"):
        raise ValueError(f"O campo '{field_name}' exige valor maior que zero.")


@dataclass(slots=True)
class NFCeIssuer:
    """Dados do estabelecimento emitente efetivamente extraídos da NFC-e."""

    name: str | None = None
    cnpj: str | None = None
    ie: str | None = None
    address: str | None = None
    field_provenance: dict[str, DataProvenance] = field(default_factory=dict)


@dataclass(slots=True)
class NFCePayment:
    """Forma de pagamento exibida no resumo da NFC-e."""

    method: str
    amount: Decimal | None = None
    field_provenance: dict[str, DataProvenance] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("O campo 'method' de NFCePayment não pode ser vazio.")
        _validate_optional_decimal(self.amount, "amount", allow_negative=False, allow_zero=True)


@dataclass(slots=True)
class NFCeItem:
    """Item de produto adquirido conforme registrado na consulta da NFC-e.

    Campos não disponibilizados na página oficial devem permanecer `None` e
    registrados em `field_provenance` com `DataProvenance.ABSENT`.
    """

    description: str
    item_number: int | None = None
    code: str | None = None
    ean: str | None = None
    quantity: Decimal | None = None
    unit: str | None = None
    unit_price: Decimal | None = None
    total_price: Decimal | None = None
    discount_amount: Decimal | None = None
    field_provenance: dict[str, DataProvenance] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("O campo 'description' de NFCeItem é obrigatório e não pode ser vazio.")
        if self.item_number is not None and (
            isinstance(self.item_number, bool)
            or not isinstance(self.item_number, int)
            or self.item_number <= 0
        ):
            raise ValueError("O campo 'item_number' deve ser um inteiro positivo ou None.")
        _validate_optional_decimal(
            self.quantity,
            "quantity",
            allow_negative=False,
            allow_zero=False,
        )
        _validate_optional_decimal(
            self.unit_price,
            "unit_price",
            allow_negative=False,
            allow_zero=True,
        )
        _validate_optional_decimal(
            self.total_price,
            "total_price",
            allow_negative=False,
            allow_zero=True,
        )
        _validate_optional_decimal(
            self.discount_amount,
            "discount_amount",
            allow_negative=False,
            allow_zero=True,
        )


@dataclass(slots=True)
class NFCeDocument:
    """Representação estruturada dos dados disponíveis de uma NFC-e consultada."""

    access_key: str
    environment: NFCeEnvironment | None = None
    qr_version: str | None = None
    number: str | None = None
    series: str | None = None
    issued_at: datetime | None = None
    authorization_protocol: str | None = None
    issuer: NFCeIssuer = field(default_factory=NFCeIssuer)
    items: list[NFCeItem] = field(default_factory=list)
    declared_items_count: int | None = None
    subtotal_amount: Decimal | None = None
    discount_amount: Decimal | None = None
    total_amount: Decimal | None = None
    payments: list[NFCePayment] = field(default_factory=list)
    field_provenance: dict[str, DataProvenance] = field(default_factory=dict)
    missing_fields: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.access_key, str) or not _ACCESS_KEY_RE.fullmatch(self.access_key):
            raise ValueError("O campo 'access_key' deve conter exatamente 44 dígitos numéricos.")
        if self.declared_items_count is not None and (
            isinstance(self.declared_items_count, bool)
            or not isinstance(self.declared_items_count, int)
            or self.declared_items_count < 0
        ):
            raise ValueError("O campo 'declared_items_count' deve ser um inteiro não negativo ou None.")
        _validate_optional_decimal(
            self.subtotal_amount,
            "subtotal_amount",
            allow_negative=False,
            allow_zero=True,
        )
        _validate_optional_decimal(
            self.discount_amount,
            "discount_amount",
            allow_negative=False,
            allow_zero=True,
        )
        _validate_optional_decimal(
            self.total_amount,
            "total_amount",
            allow_negative=False,
            allow_zero=True,
        )
        if not all(isinstance(item, NFCeItem) for item in self.items):
            raise TypeError("Todos os elementos de 'items' devem ser instâncias de NFCeItem.")
        if not all(isinstance(payment, NFCePayment) for payment in self.payments):
            raise TypeError(
                "Todos os elementos de 'payments' devem ser instâncias de NFCePayment."
            )


@dataclass(slots=True)
class NFCeConsultationResult:
    """Resultado consolidado de uma tentativa de consulta e extração de NFC-e."""

    success: bool
    status: NFCeConsultationStatus
    document: NFCeDocument | None = None
    source_url: str | None = None
    http_status_code: int | None = None
    error_message: str | None = None
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.success, bool):
            raise TypeError(
                f"O campo 'success' deve ser bool, recebeu {type(self.success).__name__}."
            )
        if not isinstance(self.status, NFCeConsultationStatus):
            raise TypeError(
                "O campo 'status' deve ser uma instância de NFCeConsultationStatus."
            )
        if self.document is not None and not isinstance(self.document, NFCeDocument):
            raise TypeError(
                "O campo 'document' deve ser uma instância de NFCeDocument ou None."
            )
        expected_success = self.status in _SUCCESSFUL_STATUSES
        if self.success != expected_success:
            raise ValueError(
                f"Inconsistência entre success={self.success} e status={self.status.value!r}."
            )
        if self.success and self.document is None:
            raise ValueError(
                "Resultados com success=True devem conter uma instância de NFCeDocument."
            )
        if self.http_status_code is not None:
            if isinstance(self.http_status_code, bool) or not isinstance(
                self.http_status_code, int
            ):
                raise TypeError("O campo 'http_status_code' deve ser um inteiro entre 100 e 599 ou None.")
            if not (100 <= self.http_status_code <= 599):
                raise ValueError("O campo 'http_status_code' deve estar entre 100 e 599.")
