"""Formatadores puros e agregação financeira para a camada de interface.

Opera exclusivamente com `Decimal` para valores financeiros e quantitativos
(sem qualquer conversão para `float`), formata datas, CNPJ e chave de acesso
no padrão brasileiro e produz indicadores para o Dashboard com detecção exata
de truncamento acima de `DASHBOARD_MAX_RECORDS`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from src.models.nfce_document import NFCeConsultationStatus, NFCeIssuer, NFCeItem
from src.models.product_categorization import (
    CategorizationStatus,
    ProductCategorizationResult,
    ProductCategory,
)
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.nfce_workflow_service import NFCeWorkflowResult, NFCeWorkflowStatus

DASHBOARD_MAX_RECORDS: int = 1000

_CNPJ_CANONICAL_RE = re.compile(r"^[0-9]{14}$")
_CNPJ_MASKED_RE = re.compile(r"^[0-9]{2}\.[0-9]{3}\.[0-9]{3}/[0-9]{4}-[0-9]{2}$")
_ACCESS_KEY_44_RE = re.compile(r"^[0-9]{44}$")

_CONSULTATION_FAILURE_HINTS: dict[NFCeConsultationStatus, str] = {
    NFCeConsultationStatus.INVALID_INPUT_URL: (
        "Não foi possível identificar um QR Code válido da NFC-e do RS na entrada fornecida."
    ),
    NFCeConsultationStatus.DOMAIN_NOT_ALLOWED: (
        "O QR Code aponta para um domínio externo não autorizado para consulta da SEFAZ-RS."
    ),
    NFCeConsultationStatus.REDIRECT_BLOCKED: (
        "O redirecionamento retornado pelo servidor violou a política de segurança da consulta."
    ),
    NFCeConsultationStatus.TIMEOUT: (
        "O portal público da SEFAZ-RS demorou para responder. Tente novamente em instantes."
    ),
    NFCeConsultationStatus.CONNECTION_ERROR: (
        "Não foi possível estabelecer conexão segura com o portal público da SEFAZ-RS."
    ),
    NFCeConsultationStatus.SEFAZ_UNAVAILABLE: (
        "O serviço público de consulta da SEFAZ-RS está temporariamente indisponível."
    ),
    NFCeConsultationStatus.HTTP_ERROR: (
        "O portal da SEFAZ-RS retornou uma resposta HTTP inesperada durante a consulta."
    ),
    NFCeConsultationStatus.CAPTCHA_OR_BOT_BLOCK: (
        "O portal da SEFAZ-RS solicitou verificação anti-bot (CAPTCHA) para esta consulta."
    ),
    NFCeConsultationStatus.NOT_FOUND: (
        "A NFC-e consultada não foi localizada na base pública da SEFAZ-RS."
    ),
    NFCeConsultationStatus.PENDING_CONTINGENCY: (
        "A nota foi emitida em contingência e ainda aguarda transmissão/autorização na SEFAZ-RS."
    ),
    NFCeConsultationStatus.EMPTY_RESPONSE: (
        "O portal da SEFAZ-RS retornou uma resposta vazia."
    ),
    NFCeConsultationStatus.UNSUPPORTED_CONTENT_TYPE: (
        "O portal retornou um formato de resposta incompatível com a página HTML da NFC-e."
    ),
    NFCeConsultationStatus.RESPONSE_TOO_LARGE: (
        "A resposta retornada excedeu o limite seguro de leitura configurado."
    ),
    NFCeConsultationStatus.LAYOUT_UNRECOGNIZED: (
        "A estrutura da página retornada não corresponde ao layout reconhecido do DANFE NFC-e RS."
    ),
    NFCeConsultationStatus.PARSE_ERROR: (
        "Não foi possível interpretar ou reconciliar com segurança os dados fiscais retornados."
    ),
}


@dataclass(frozen=True, slots=True)
class DashboardSummary:
    """Resumo agregado imutável das compras consultadas para exibição no Dashboard."""

    documents_count: int
    total_amount: Decimal
    unconfirmed_total_count: int
    total_items_count: int
    distinct_issuers_count: int
    is_limited_sample: bool


def _validate_finite_decimal(value: object, *, arg_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(
            f"'{arg_name}' exige Decimal ou None, recebeu {type(value).__name__}."
        )
    if not value.is_finite():
        raise ValueError(f"'{arg_name}' não aceita Decimal não finito (NaN/Infinity).")
    return value


def _group_thousands(int_digits: str) -> str:
    chunks: list[str] = []
    for end in range(len(int_digits), 0, -3):
        start = max(0, end - 3)
        chunks.append(int_digits[start:end])
    return ".".join(reversed(chunks))


def _split_decimal_parts(value: Decimal) -> tuple[bool, str, str]:
    """Decompõe um `Decimal` finito em `(is_negative, int_digits, frac_digits)` sem `float`."""
    sign, digits, exponent = value.as_tuple()
    if not isinstance(exponent, int):
        raise ValueError("Expoente não finito inesperado em Decimal.")
    is_negative = bool(sign) and value != Decimal("0")
    digit_str = "".join(str(d) for d in digits)

    if exponent >= 0:
        int_raw = digit_str + ("0" * exponent)
        frac_str = ""
    else:
        scale = -exponent
        padded = digit_str.zfill(scale + 1)
        int_raw = padded[:-scale]
        frac_str = padded[-scale:]

    int_str = int_raw.lstrip("0") or "0"
    return is_negative, int_str, frac_str


def format_brl_money(
    value: Decimal | None,
    *,
    fallback: str = "Não informado",
) -> str:
    """Formata um `Decimal` monetário como `R$ 1.234,56` preservando precisão adicional."""
    if value is None:
        return fallback
    dec = _validate_finite_decimal(value, arg_name="value")
    is_negative, int_str, frac_str = _split_decimal_parts(dec)
    if len(frac_str) < 2:
        frac_str = frac_str.ljust(2, "0")
    grouped = _group_thousands(int_str)
    prefix = "-R$ " if is_negative else "R$ "
    return f"{prefix}{grouped},{frac_str}"


def format_quantity(
    value: Decimal | None,
    *,
    fallback: str = "Não informado",
) -> str:
    """Formata um `Decimal` quantitativo preservando exatamente suas casas decimais."""
    if value is None:
        return fallback
    dec = _validate_finite_decimal(value, arg_name="value")
    is_negative, int_str, frac_str = _split_decimal_parts(dec)
    grouped = _group_thousands(int_str)
    sign_prefix = "-" if is_negative else ""
    if not frac_str:
        return f"{sign_prefix}{grouped}"
    return f"{sign_prefix}{grouped},{frac_str}"


def _format_utc_offset(offset: timedelta) -> str:
    if offset == timedelta(0):
        return "UTC"
    total_minutes = int(offset.total_seconds() // 60)
    sign = "+" if total_minutes >= 0 else "-"
    abs_minutes = abs(total_minutes)
    hours, minutes = divmod(abs_minutes, 60)
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


def format_datetime_br(
    value: datetime | None,
    *,
    fallback: str = "Não informada",
) -> str:
    """Formata `datetime` em `DD/MM/AAAA HH:MM:SS` sem inventar fuso para valores naive.

    Para datetimes timezone-aware (`utcoffset() is not None`), mantém o horário
    no próprio fuso do objeto e acrescenta o indicador explícito `(UTC)` ou
    `(UTC±HH:MM)`.
    """
    if value is None:
        return fallback
    if not isinstance(value, datetime):
        raise TypeError(
            f"'value' exige datetime ou None, recebeu {type(value).__name__}."
        )
    base = value.strftime("%d/%m/%Y %H:%M:%S")
    offset = value.tzinfo.utcoffset(value) if value.tzinfo is not None else None
    if offset is None:
        return base
    return f"{base} ({_format_utc_offset(offset)})"


def _extract_canonical_cnpj(raw: str) -> str | None:
    stripped = raw.strip(" ")
    if _CNPJ_CANONICAL_RE.fullmatch(stripped):
        return stripped
    if _CNPJ_MASKED_RE.fullmatch(stripped):
        return (
            stripped[:2]
            + stripped[3:6]
            + stripped[7:10]
            + stripped[11:15]
            + stripped[16:18]
        )
    return None


def format_cnpj(
    value: str | None,
    *,
    fallback: str = "Não informado",
) -> str:
    """Formata CNPJ canônico de 14 dígitos ASCII (ou já mascarado) como `00.000.000/0001-00`."""
    if value is None:
        return fallback
    if not isinstance(value, str):
        raise TypeError(f"'value' exige str ou None, recebeu {type(value).__name__}.")
    digits = _extract_canonical_cnpj(value)
    if digits is None:
        return fallback
    return f"{digits[:2]}.{digits[2:5]}.{digits[5:8]}/{digits[8:12]}-{digits[12:14]}"


def format_access_key(
    value: str | None,
    *,
    fallback: str = "Não informada",
) -> str:
    """Formata chave de acesso de 44 dígitos ASCII em 11 blocos de 4 dígitos."""
    if value is None:
        return fallback
    if not isinstance(value, str):
        raise TypeError(f"'value' exige str ou None, recebeu {type(value).__name__}.")
    stripped = value.strip(" ")
    if not _ACCESS_KEY_44_RE.fullmatch(stripped):
        return fallback
    return " ".join(stripped[i : i + 4] for i in range(0, 44, 4))


def _has_any_issuer_data(issuer: NFCeIssuer) -> bool:
    return any(
        isinstance(val, str) and bool(val.strip())
        for val in (issuer.cnpj, issuer.name, issuer.ie, issuer.address)
    )


def _resolve_issuer_identity(record: StoredNFCeRecord) -> tuple[str, int | str] | None:
    """Identifica o estabelecimento sem agrupar emitentes distintos pelo nome."""
    if record.issuer_id is not None:
        return ("issuer_id", record.issuer_id)

    issuer = record.document.issuer
    if isinstance(issuer.cnpj, str):
        canonical = _extract_canonical_cnpj(issuer.cnpj)
        if canonical is not None:
            return ("cnpj", canonical)

    if _has_any_issuer_data(issuer):
        return ("unidentified_document_issuer", record.document_id)

    return None


def build_dashboard_summary(
    records: Sequence[StoredNFCeRecord],
    *,
    max_records: int = DASHBOARD_MAX_RECORDS,
) -> DashboardSummary:
    """Calcula indicadores financeiros e operacionais com `Decimal` puro.

    Aceita uma sequência com até `max_records + 1` registros: processa no máximo
    os primeiros `max_records` e define `is_limited_sample=True` exclusivamente
    quando `len(records) > max_records`.
    """
    if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records <= 0:
        raise ValueError("max_records deve ser um inteiro positivo.")
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        raise TypeError("records deve ser uma Sequence de StoredNFCeRecord.")

    total_received = len(records)
    is_limited_sample = total_received > max_records
    analyzed = records[:max_records]

    total_amount = Decimal("0.00")
    unconfirmed_total_count = 0
    total_items_count = 0
    distinct_issuers: set[tuple[str, int | str]] = set()

    for rec in analyzed:
        if not isinstance(rec, StoredNFCeRecord):
            raise TypeError("Todos os elementos de records devem ser StoredNFCeRecord.")
        doc = rec.document
        total_items_count += len(doc.items)

        if doc.total_amount is None:
            unconfirmed_total_count += 1
        else:
            dec_total = _validate_finite_decimal(
                doc.total_amount,
                arg_name="document.total_amount",
            )
            total_amount += dec_total

        issuer_key = _resolve_issuer_identity(rec)
        if issuer_key is not None:
            distinct_issuers.add(issuer_key)

    return DashboardSummary(
        documents_count=len(analyzed),
        total_amount=total_amount,
        unconfirmed_total_count=unconfirmed_total_count,
        total_items_count=total_items_count,
        distinct_issuers_count=len(distinct_issuers),
        is_limited_sample=is_limited_sample,
    )


def map_workflow_status_feedback(
    result: NFCeWorkflowResult,
) -> tuple[str, str]:
    """Retorna `(título, mensagem_orientativa)` seguros para cada `NFCeWorkflowStatus`."""
    if not isinstance(result, NFCeWorkflowResult):
        raise TypeError("result deve ser uma instância de NFCeWorkflowResult.")

    status = result.status

    if status is NFCeWorkflowStatus.PERSISTED:
        return (
            "NFC-e registrada com sucesso",
            (
                "Os dados disponíveis na consulta pública foram extraídos e salvos no "
                "histórico local para acompanhamento financeiro."
            ),
        )

    if status is NFCeWorkflowStatus.PARTIALLY_PERSISTED:
        return (
            "NFC-e registrada com extração parcial",
            (
                "A compra foi salva no histórico local, mas parte dos campos estava "
                "ausente ou não pôde ser confirmada na consulta pública. Confira os "
                "avisos do documento."
            ),
        )

    if status is NFCeWorkflowStatus.ALREADY_EXISTS:
        return (
            "NFC-e já cadastrada no histórico",
            (
                "Esta nota fiscal já estava armazenada no banco local. Nenhum registro "
                "foi duplicado ou sobrescrito."
            ),
        )

    if status is NFCeWorkflowStatus.CONSULTATION_FAILED:
        consult_status = (
            result.consultation.status if result.consultation is not None else None
        )
        hint = (
            _CONSULTATION_FAILURE_HINTS.get(consult_status)
            if consult_status is not None
            else None
        )
        return (
            "Não foi possível concluir a consulta da NFC-e",
            hint
            or (
                "A consulta pública não retornou dados elegíveis para registro. "
                "Verifique a imagem enviada e tente novamente."
            ),
        )

    if status is NFCeWorkflowStatus.PERSISTENCE_FAILED:
        return (
            "Consulta concluída, mas não foi possível salvar no histórico",
            (
                "Os dados da NFC-e foram obtidos na consulta pública e podem ser "
                "conferidos abaixo, porém ocorreu uma falha controlada ao gravá-los no "
                "banco de dados local."
            ),
        )

    return (
        "Erro inesperado ao processar a NFC-e",
        (
            "Ocorreu uma falha interna inesperada durante o processamento. "
            "Nenhuma alteração indevida foi gravada. Tente novamente."
        ),
    )


@dataclass(frozen=True, slots=True)
class CategorySpendSummary:
    """Resumo financeiro imutável de uma categoria específica."""

    category: ProductCategory
    total_amount: Decimal
    confirmed_price_items_count: int
    unconfirmed_price_items_count: int


@dataclass(frozen=True, slots=True)
class CategoryAggregationSummary:
    """Agregação financeira e operacional por categoria de produtos em `Decimal` puro."""

    by_category: tuple[CategorySpendSummary, ...]
    total_classified_amount: Decimal
    classified_confirmed_price_count: int
    classified_unconfirmed_price_count: int
    unclassified_count: int
    ambiguous_count: int
    fallback_unavailable_count: int


def build_category_aggregation(
    entries: Sequence[tuple[NFCeItem, ProductCategorizationResult | None]],
) -> CategoryAggregationSummary:
    """Agrega valores financeiros por `ProductCategory` sem `float` e sem converter `None` em zero.

    Soma exclusivamente itens com `status == CLASSIFIED` e `item.total_price is not None`.
    """
    if isinstance(entries, (str, bytes, bytearray)) or not isinstance(entries, Sequence):
        raise TypeError("entries deve ser uma Sequence de (NFCeItem, ProductCategorizationResult | None).")

    totals_by_cat: dict[ProductCategory, Decimal] = {}
    confirmed_by_cat: dict[ProductCategory, int] = {}
    unconfirmed_by_cat: dict[ProductCategory, int] = {}

    total_classified_amount = Decimal("0.00")
    classified_confirmed_price_count = 0
    classified_unconfirmed_price_count = 0
    unclassified_count = 0
    ambiguous_count = 0
    fallback_unavailable_count = 0

    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError(
                "Cada elemento de entries deve ser uma tupla (NFCeItem, ProductCategorizationResult | None)."
            )
        item, cat_result = entry
        if not isinstance(item, NFCeItem):
            raise TypeError("O primeiro elemento deve ser NFCeItem.")
        if cat_result is not None and not isinstance(cat_result, ProductCategorizationResult):
            raise TypeError(
                "O segundo elemento deve ser ProductCategorizationResult ou None."
            )

        if cat_result is None or cat_result.status is CategorizationStatus.UNCLASSIFIED:
            unclassified_count += 1
            continue

        if cat_result.status is CategorizationStatus.AMBIGUOUS:
            ambiguous_count += 1
            continue

        if cat_result.status is CategorizationStatus.FALLBACK_UNAVAILABLE:
            fallback_unavailable_count += 1
            continue

        # status is CategorizationStatus.CLASSIFIED (category garantida não nula)
        category = cat_result.category
        if category is None:
            unclassified_count += 1
            continue

        if category not in totals_by_cat:
            totals_by_cat[category] = Decimal("0.00")
            confirmed_by_cat[category] = 0
            unconfirmed_by_cat[category] = 0

        if item.total_price is None:
            classified_unconfirmed_price_count += 1
            unconfirmed_by_cat[category] += 1
        else:
            dec_price = _validate_finite_decimal(
                item.total_price,
                arg_name="item.total_price",
            )
            totals_by_cat[category] += dec_price
            total_classified_amount += dec_price
            classified_confirmed_price_count += 1
            confirmed_by_cat[category] += 1

    ordered_summaries = tuple(
        CategorySpendSummary(
            category=cat,
            total_amount=totals_by_cat[cat],
            confirmed_price_items_count=confirmed_by_cat[cat],
            unconfirmed_price_items_count=unconfirmed_by_cat[cat],
        )
        for cat in sorted(
            totals_by_cat.keys(),
            key=lambda c: (-totals_by_cat[c], c.value),
        )
    )

    return CategoryAggregationSummary(
        by_category=ordered_summaries,
        total_classified_amount=total_classified_amount,
        classified_confirmed_price_count=classified_confirmed_price_count,
        classified_unconfirmed_price_count=classified_unconfirmed_price_count,
        unclassified_count=unclassified_count,
        ambiguous_count=ambiguous_count,
        fallback_unavailable_count=fallback_unavailable_count,
    )


def format_percentage(
    value: Decimal | None,
    *,
    fallback: str = "Não informado",
) -> str:
    """Formata um `Decimal` percentual no padrão brasileiro (`12,34%`)."""
    if value is None:
        return fallback
    dec = _validate_finite_decimal(value, arg_name="value")
    is_negative, int_digits, frac_digits = _split_decimal_parts(dec)
    if len(frac_digits) < 2:
        frac_digits = frac_digits.ljust(2, "0")
    sign_prefix = "-" if is_negative else ""
    return f"{sign_prefix}{_group_thousands(int_digits)},{frac_digits}%"


def format_signed_brl_delta(
    value: Decimal | None,
    *,
    fallback: str = "Não informado",
) -> str:
    """Formata variação monetária em `Decimal` com sinal explícito (`+R$ ...` / `-R$ ...`)."""
    if value is None:
        return fallback
    dec = _validate_finite_decimal(value, arg_name="value")
    if dec == Decimal("0"):
        return "R$ 0,00"
    is_negative, int_digits, frac_digits = _split_decimal_parts(dec)
    if len(frac_digits) < 2:
        frac_digits = frac_digits.ljust(2, "0")
    sign_prefix = "-" if is_negative else "+"
    return f"{sign_prefix}R$ {_group_thousands(int_digits)},{frac_digits}"
