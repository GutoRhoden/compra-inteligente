"""Camada visual Streamlit do projeto Compra Inteligente — AI Market Insights.

Fornece as views de Dashboard, Nova Consulta, Histórico e o componente
compartilhado de detalhamento de NFC-e, consumindo exclusivamente
`NFCeWorkflowService`, `validators.py` e `formatters.py`, sem acessar SQLite,
executar SQL, realizar chamadas HTTP ou converter valores financeiros para `float`.
"""

from __future__ import annotations

import logging
import re
from calendar import monthrange
from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import streamlit as st

from src.interface.formatters import (
    DASHBOARD_MAX_RECORDS,
    build_category_aggregation,
    build_dashboard_summary,
    format_access_key,
    format_brl_money,
    format_cnpj,
    format_datetime_br,
    format_percentage,
    format_quantity,
    format_signed_brl_delta,
    map_workflow_status_feedback,
)
from src.interface.validators import ALLOWED_EXTENSIONS, validate_uploaded_image
from src.models.nfce_document import (
    DataProvenance,
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeIssuer,
    NFCeItem,
    NFCePayment,
)
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
    ProductCategory,
)
from src.models.temporal_analysis import TimeGranularity, TrendDirection
from src.repositories.nfce_repository import StoredNFCeRecord
from src.repositories.nutrition_repository import NutritionRepository
from src.repositories.product_categorization_repository import (
    StoredItemCategorization,
    StoredItemRef,
)
from src.services.categorization_workflow_service import NFCeCategorizationWorkflowService
from src.services.nfce_workflow_service import (
    NFCeWorkflowResult,
    NFCeWorkflowService,
    NFCeWorkflowStatus,
)

if TYPE_CHECKING:
    from src.interface.bootstrap import DashboardAnalyticsServices

logger = logging.getLogger(__name__)

HISTORY_PAGE_SIZE: int = 20
DASHBOARD_RECENT_LIMIT: int = 10

SESSION_LAST_WORKFLOW_RESULT = "last_workflow_result"
SESSION_SELECTED_ACCESS_KEY = "selected_access_key"
SESSION_HISTORY_PAGE = "history_page"
SESSION_HISTORY_ISSUER_FILTER = "history_issuer_filter"

_ACCESS_KEY_44_ASCII_RE = re.compile(r"^[0-9]{44}$")

_PROVENANCE_LABELS: dict[DataProvenance, str] = {
    DataProvenance.EXTRACTED_HTML: "Confirmado (HTML SEFAZ-RS)",
    DataProvenance.EXTRACTED_QR: "Confirmado (QR Code)",
    DataProvenance.ABSENT: "Não informado",
    DataProvenance.UNCONFIRMED: "Não confirmado / inconsistente",
}

_ENVIRONMENT_LABELS: dict[NFCeEnvironment, str] = {
    NFCeEnvironment.PRODUCAO: "Produção",
    NFCeEnvironment.HOMOLOGACAO: "Homologação",
}

_CONSULTATION_STATUS_LABELS: dict[NFCeConsultationStatus, str] = {
    NFCeConsultationStatus.SUCCESS: "Completa",
    NFCeConsultationStatus.PARTIAL_SUCCESS: "Extração parcial",
}

_CAT_STATUS_LABELS: dict[CategorizationStatus, str] = {
    CategorizationStatus.CLASSIFIED: "Classificado",
    CategorizationStatus.AMBIGUOUS: "Ambíguo",
    CategorizationStatus.UNCLASSIFIED: "Não classificado",
    CategorizationStatus.FALLBACK_UNAVAILABLE: "Classificação indisponível",
}

_CAT_CONFIDENCE_LABELS: dict[ConfidenceLevel, str] = {
    ConfidenceLevel.HIGH: "Alta",
    ConfidenceLevel.MEDIUM: "Média",
    ConfidenceLevel.LOW: "Baixa",
}

_CAT_METHOD_LABELS: dict[CategorizationMethod, str] = {
    CategorizationMethod.DETERMINISTIC_RULE: "Regra determinística",
    CategorizationMethod.GEMINI_SEMANTIC: "Gemini (semântica)",
    CategorizationMethod.NONE: "Não aplicado",
}


def _format_categorization_category(res: ProductCategorizationResult | None) -> str:
    if res is None:
        return "Não classificado"
    if res.category is not None:
        return res.category.value
    return _CAT_STATUS_LABELS.get(res.status, "Não classificado")


def _sanitize_display_url(raw_url: str | None) -> str | None:
    """Garante que apenas `scheme://host/path` seja exibido, sem query string ou credenciais."""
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


def _format_provenance(prov: DataProvenance | None) -> str:
    if prov is None:
        return "Não registrado"
    return _PROVENANCE_LABELS.get(prov, prov.value)


def _format_status_badge(status: NFCeConsultationStatus | None) -> str:
    if status is None:
        return "Não informado"
    return _CONSULTATION_STATUS_LABELS.get(status, status.value)


def _format_issuer_display_name(issuer: NFCeIssuer) -> str:
    if issuer.name and issuer.name.strip():
        return issuer.name.strip()
    if issuer.cnpj and issuer.cnpj.strip():
        formatted_cnpj = format_cnpj(issuer.cnpj, fallback="")
        if formatted_cnpj:
            return f"CNPJ {formatted_cnpj}"
    return "Estabelecimento não informado"


def _format_value_with_provenance(
    formatted_value: str,
    *,
    is_missing: bool,
    provenance: DataProvenance | None,
    missing_fallback: str = "Não informado",
) -> str:
    if is_missing:
        if provenance is DataProvenance.UNCONFIRMED:
            return "Não confirmado (inválido)"
        return missing_fallback
    if provenance is DataProvenance.UNCONFIRMED:
        return f"{formatted_value} (não confirmado)"
    return formatted_value


def _build_summary_rows(records: Sequence[StoredNFCeRecord]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for rec in records:
        doc = rec.document
        total_str = _format_value_with_provenance(
            format_brl_money(doc.total_amount),
            is_missing=(doc.total_amount is None),
            provenance=doc.field_provenance.get("total_amount"),
        )
        rows.append(
            {
                "Data de Emissão": format_datetime_br(doc.issued_at),
                "Estabelecimento": _format_issuer_display_name(doc.issuer),
                "CNPJ": format_cnpj(doc.issuer.cnpj),
                "Itens": str(len(doc.items)),
                "Valor Total": total_str,
                "Situação": _format_status_badge(rec.consultation_status),
                "Chave de Acesso": format_access_key(doc.access_key),
            }
        )
    return rows


def _build_record_option_label(record: StoredNFCeRecord) -> str:
    doc = record.document
    issuer_label = _format_issuer_display_name(doc.issuer)
    date_label = format_datetime_br(doc.issued_at)
    total_label = format_brl_money(doc.total_amount)
    key_tail = doc.access_key[-8:]
    return f"{date_label} — {issuer_label} — {total_label} (final {key_tail})"


def render_nfce_details(
    document: NFCeDocument,
    *,
    consultation_status: NFCeConsultationStatus | None = None,
    source_url: str | None = None,
    document_id: int | None = None,
    categorization_workflow: NFCeCategorizationWorkflowService | None = None,
) -> None:
    """Exibe o detalhamento completo e rastreável de um `NFCeDocument`.

    Componente compartilhado entre Nova Consulta, Dashboard e Histórico.
    """
    if not isinstance(document, NFCeDocument):
        raise TypeError("document deve ser uma instância válida de NFCeDocument.")

    st.subheader("Detalhes da NFC-e")
    st.caption(
        "Nota informativa: os dados abaixo representam a extração estruturada da "
        "consulta pública da SEFAZ-RS para controle financeiro e não constituem "
        "certificação jurídica ou criptográfica absoluta de autenticidade fiscal."
    )

    _render_document_and_issuer_header(
        document,
        consultation_status=consultation_status,
    )
    _render_financial_totals(document)

    categorized_pairs: list[tuple[StoredItemRef, StoredItemCategorization | None]] | None = None
    if document_id is not None and categorization_workflow is not None:
        categorized_pairs = _load_document_categorizations(
            categorization_workflow,
            document_id=document_id,
        )

    if categorized_pairs is not None:
        _render_categorized_items_table(categorized_pairs)
        _render_reclassification_actions(
            categorization_workflow=categorization_workflow,  # type: ignore[arg-type]
            document_id=document_id,  # type: ignore[arg-type]
        )
    else:
        _render_items_table(document.items)

    _render_payments_table(document.payments)
    _render_informational_integrity(
        document,
        consultation_status=consultation_status,
        source_url=source_url,
    )


def _load_document_categorizations(
    categorization_workflow: NFCeCategorizationWorkflowService,
    *,
    document_id: int,
) -> list[tuple[StoredItemRef, StoredItemCategorization | None]] | None:
    try:
        return categorization_workflow.get_document_categorizations(document_id)
    except Exception as exc:
        logger.warning(
            "Falha ao carregar categorizações do documento (%s).",
            type(exc).__name__,
        )
        st.warning("Não foi possível carregar as categorizações salvas desta nota.")
        return None


def _render_categorized_items_table(
    pairs: Sequence[tuple[StoredItemRef, StoredItemCategorization | None]],
) -> None:
    st.markdown("#### Produtos e Itens (com Categorização)")
    if not pairs:
        st.warning("Nenhum item válido foi extraído para este documento.")
        return

    rows: list[dict[str, str]] = []
    for item_ref, stored_cat in pairs:
        item = item_ref.item
        prov = item.field_provenance
        cat_res = stored_cat.result if stored_cat is not None else None
        rows.append(
            {
                "Item": (
                    str(item.item_number)
                    if item.item_number is not None
                    else _format_value_with_provenance(
                        "",
                        is_missing=True,
                        provenance=prov.get("item_number"),
                    )
                ),
                "Descrição": item.description,
                "Categoria": _format_categorization_category(cat_res),
                "Status": (
                    _CAT_STATUS_LABELS.get(cat_res.status, cat_res.status.value)
                    if cat_res is not None
                    else "Não classificado"
                ),
                "Confiança": (
                    _CAT_CONFIDENCE_LABELS.get(cat_res.confidence, cat_res.confidence.value)
                    if cat_res is not None
                    else "Não informada"
                ),
                "Método": (
                    _CAT_METHOD_LABELS.get(cat_res.method, cat_res.method.value)
                    if cat_res is not None
                    else "Não aplicado"
                ),
                "Quantidade": _format_value_with_provenance(
                    format_quantity(item.quantity),
                    is_missing=(item.quantity is None),
                    provenance=prov.get("quantity"),
                ),
                "Unidade": _format_value_with_provenance(
                    item.unit or "",
                    is_missing=(not item.unit),
                    provenance=prov.get("unit"),
                    missing_fallback="Não informada",
                ),
                "Valor Unitário": _format_value_with_provenance(
                    format_brl_money(item.unit_price),
                    is_missing=(item.unit_price is None),
                    provenance=prov.get("unit_price"),
                ),
                "Valor Total": _format_value_with_provenance(
                    format_brl_money(item.total_price),
                    is_missing=(item.total_price is None),
                    provenance=prov.get("total_price"),
                ),
            }
        )

    st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_reclassification_actions(
    *,
    categorization_workflow: NFCeCategorizationWorkflowService,
    document_id: int,
) -> None:
    col_retry, col_force = st.columns(2)
    with col_retry:
        if st.button(
            "Tentar novamente indisponíveis",
            key=f"retry_fallback_btn_{document_id}",
        ):
            try:
                with st.spinner("Reprocessando itens com classificação indisponível..."):
                    categorization_workflow.categorize_document(
                        document_id,
                        retry_fallback=True,
                    )
                st.success("Reprocessamento de itens indisponíveis concluído.")
                st.rerun()
            except Exception as exc:
                logger.warning(
                    "Falha ao reprocessar itens indisponíveis (%s).",
                    type(exc).__name__,
                )
                st.warning(
                    "Não foi possível reprocessar as classificações indisponíveis no momento."
                )
    with col_force:
        if st.button(
            "Reclassificar tudo (substituir atuais)",
            key=f"force_reclassify_btn_{document_id}",
        ):
            try:
                with st.spinner("Reclassificando todos os itens da nota..."):
                    categorization_workflow.categorize_document(
                        document_id,
                        force_reclassify=True,
                    )
                st.success("Reclassificação completa concluída e salva.")
                st.rerun()
            except Exception as exc:
                logger.warning(
                    "Falha na reclassificação completa (%s).",
                    type(exc).__name__,
                )
                st.warning("Não foi possível concluir a reclassificação completa no momento.")


def _render_document_and_issuer_header(
    document: NFCeDocument,
    *,
    consultation_status: NFCeConsultationStatus | None,
) -> None:
    issuer = document.issuer
    col_issuer, col_doc = st.columns(2)

    with col_issuer:
        st.markdown("#### Estabelecimento Emitente")
        name_text = _format_value_with_provenance(
            issuer.name or "",
            is_missing=(not issuer.name),
            provenance=issuer.field_provenance.get("name"),
        )
        cnpj_formatted = format_cnpj(issuer.cnpj, fallback="")
        cnpj_text = _format_value_with_provenance(
            cnpj_formatted,
            is_missing=(not cnpj_formatted),
            provenance=issuer.field_provenance.get("cnpj"),
        )
        ie_text = _format_value_with_provenance(
            issuer.ie or "",
            is_missing=(not issuer.ie),
            provenance=issuer.field_provenance.get("ie"),
            missing_fallback="Não informada",
        )
        addr_text = _format_value_with_provenance(
            issuer.address or "",
            is_missing=(not issuer.address),
            provenance=issuer.field_provenance.get("address"),
        )

        st.markdown(f"- **Razão Social / Nome:** {name_text}")
        st.markdown(f"- **CNPJ:** {cnpj_text}")
        st.markdown(f"- **Inscrição Estadual:** {ie_text}")
        st.markdown(f"- **Endereço:** {addr_text}")

    with col_doc:
        st.markdown("#### Identificação do Documento")
        env_raw = (
            _ENVIRONMENT_LABELS.get(document.environment, document.environment.value)
            if document.environment is not None
            else ""
        )
        env_text = _format_value_with_provenance(
            env_raw,
            is_missing=(document.environment is None),
            provenance=document.field_provenance.get("environment"),
        )
        issued_text = _format_value_with_provenance(
            format_datetime_br(document.issued_at),
            is_missing=(document.issued_at is None),
            provenance=document.field_provenance.get("issued_at"),
            missing_fallback="Não informada",
        )
        number_text = _format_value_with_provenance(
            document.number or "",
            is_missing=(not document.number),
            provenance=document.field_provenance.get("number"),
        )
        series_text = _format_value_with_provenance(
            document.series or "",
            is_missing=(not document.series),
            provenance=document.field_provenance.get("series"),
            missing_fallback="Não informada",
        )
        protocol_text = _format_value_with_provenance(
            document.authorization_protocol or "",
            is_missing=(not document.authorization_protocol),
            provenance=document.field_provenance.get("authorization_protocol"),
        )
        qr_ver_text = _format_value_with_provenance(
            document.qr_version or "",
            is_missing=(not document.qr_version),
            provenance=document.field_provenance.get("qr_version"),
            missing_fallback="Não informada",
        )

        st.markdown(f"- **Situação da Consulta:** {_format_status_badge(consultation_status)}")
        st.markdown(f"- **Número / Série:** {number_text} / {series_text}")
        st.markdown(f"- **Data de Emissão:** {issued_text}")
        st.markdown(f"- **Ambiente:** {env_text}")
        st.markdown(f"- **Protocolo de Autorização:** {protocol_text}")
        st.markdown(f"- **Versão do QR Code:** {qr_ver_text}")

    st.markdown("**Chave de Acesso:**")
    st.code(format_access_key(document.access_key), language=None)


def _render_financial_totals(document: NFCeDocument) -> None:
    st.markdown("#### Resumo Financeiro")
    c1, c2, c3, c4 = st.columns(4)

    total_str = _format_value_with_provenance(
        format_brl_money(document.total_amount),
        is_missing=(document.total_amount is None),
        provenance=document.field_provenance.get("total_amount"),
    )
    subtotal_str = _format_value_with_provenance(
        format_brl_money(document.subtotal_amount),
        is_missing=(document.subtotal_amount is None),
        provenance=document.field_provenance.get("subtotal_amount"),
    )
    discount_str = _format_value_with_provenance(
        format_brl_money(document.discount_amount),
        is_missing=(document.discount_amount is None),
        provenance=document.field_provenance.get("discount_amount"),
    )
    declared_str = _format_value_with_provenance(
        str(document.declared_items_count) if document.declared_items_count is not None else "",
        is_missing=(document.declared_items_count is None),
        provenance=document.field_provenance.get("declared_items_count"),
        missing_fallback="Não informada",
    )

    c1.metric("Valor Total", total_str)
    c2.metric("Subtotal", subtotal_str)
    c3.metric("Desconto", discount_str)
    c4.metric("Itens (Extraídos / Declarados)", f"{len(document.items)} / {declared_str}")


def _render_items_table(items: Sequence[NFCeItem]) -> None:
    st.markdown("#### Produtos e Itens")
    if not items:
        st.warning("Nenhum item válido foi extraído para este documento.")
        return

    item_rows: list[dict[str, str]] = []
    for item in items:
        prov = item.field_provenance
        item_rows.append(
            {
                "Item": (
                    str(item.item_number)
                    if item.item_number is not None
                    else _format_value_with_provenance(
                        "",
                        is_missing=True,
                        provenance=prov.get("item_number"),
                    )
                ),
                "Descrição": item.description,
                "Código": _format_value_with_provenance(
                    item.code or "",
                    is_missing=(not item.code),
                    provenance=prov.get("code"),
                ),
                "EAN/GTIN": _format_value_with_provenance(
                    item.ean or "",
                    is_missing=(not item.ean),
                    provenance=prov.get("ean"),
                ),
                "Quantidade": _format_value_with_provenance(
                    format_quantity(item.quantity),
                    is_missing=(item.quantity is None),
                    provenance=prov.get("quantity"),
                ),
                "Unidade": _format_value_with_provenance(
                    item.unit or "",
                    is_missing=(not item.unit),
                    provenance=prov.get("unit"),
                    missing_fallback="Não informada",
                ),
                "Valor Unitário": _format_value_with_provenance(
                    format_brl_money(item.unit_price),
                    is_missing=(item.unit_price is None),
                    provenance=prov.get("unit_price"),
                ),
                "Valor Total": _format_value_with_provenance(
                    format_brl_money(item.total_price),
                    is_missing=(item.total_price is None),
                    provenance=prov.get("total_price"),
                ),
                "Desconto": _format_value_with_provenance(
                    format_brl_money(item.discount_amount),
                    is_missing=(item.discount_amount is None),
                    provenance=prov.get("discount_amount"),
                ),
            }
        )

    st.dataframe(item_rows, use_container_width=True, hide_index=True)


def _render_payments_table(payments: Sequence[NFCePayment]) -> None:
    st.markdown("#### Formas de Pagamento")
    if not payments:
        st.info("Nenhuma forma de pagamento informada neste documento.")
        return

    payment_rows: list[dict[str, str]] = []
    for pay in payments:
        prov = pay.field_provenance
        payment_rows.append(
            {
                "Forma de Pagamento": _format_value_with_provenance(
                    pay.method.strip(),
                    is_missing=False,
                    provenance=prov.get("method"),
                ),
                "Valor": _format_value_with_provenance(
                    format_brl_money(pay.amount),
                    is_missing=(pay.amount is None),
                    provenance=prov.get("amount"),
                ),
                "Proveniência do Valor": _format_provenance(prov.get("amount")),
            }
        )

    st.dataframe(payment_rows, use_container_width=True, hide_index=True)


def _render_informational_integrity(
    document: NFCeDocument,
    *,
    consultation_status: NFCeConsultationStatus | None,
    source_url: str | None,
) -> None:
    if document.warnings:
        warnings_bullet = "\n".join(f"- {w}" for w in document.warnings)
        st.warning(f"**Avisos de extração / consistência:**\n{warnings_bullet}")

    with st.expander("Integridade informacional e proveniência dos dados"):
        st.markdown(
            f"- **Status da Consulta:** `{consultation_status.value}`"
            if consultation_status is not None
            else "- **Status da Consulta:** Não informado"
        )
        safe_url = _sanitize_display_url(source_url)
        st.markdown(
            f"- **Endpoint de Origem (sanitizado):** `{safe_url}`"
            if safe_url
            else "- **Endpoint de Origem:** Não informado"
        )

        if document.missing_fields:
            missing_str = ", ".join(f"`{f}`" for f in document.missing_fields)
            st.markdown(f"- **Campos não informados (`missing_fields`):** {missing_str}")
        else:
            st.markdown("- **Campos não informados (`missing_fields`):** Nenhum registrado.")

        prov_rows: list[dict[str, str]] = []
        for field_key in sorted(document.field_provenance.keys()):
            prov_rows.append(
                {
                    "Escopo": "Documento",
                    "Campo": field_key,
                    "Classificação": _format_provenance(document.field_provenance[field_key]),
                }
            )
        for issuer_key in sorted(document.issuer.field_provenance.keys()):
            prov_rows.append(
                {
                    "Escopo": "Emitente",
                    "Campo": f"issuer.{issuer_key}",
                    "Classificação": _format_provenance(
                        document.issuer.field_provenance[issuer_key]
                    ),
                }
            )

        for idx, item in enumerate(document.items, start=1):
            item_label = f"Item #{item.item_number}" if item.item_number is not None else f"Item #{idx}"
            for item_key in sorted(item.field_provenance.keys()):
                prov_rows.append(
                    {
                        "Escopo": item_label,
                        "Campo": f"items[{idx - 1}].{item_key}",
                        "Classificação": _format_provenance(item.field_provenance[item_key]),
                    }
                )
        for idx, pay in enumerate(document.payments, start=1):
            for pay_key in sorted(pay.field_provenance.keys()):
                prov_rows.append(
                    {
                        "Escopo": f"Pagamento #{idx}",
                        "Campo": f"payments[{idx - 1}].{pay_key}",
                        "Classificação": _format_provenance(pay.field_provenance[pay_key]),
                    }
                )

        if prov_rows:
            st.dataframe(prov_rows, use_container_width=True, hide_index=True)


def _render_analytics_overview_tab(
    analytics_services: DashboardAnalyticsServices,
) -> None:
    if analytics_services.financial_service is None:
        st.info("Análise financeira detalhada indisponível sem serviço de categorização.")
        return
    try:
        fin = analytics_services.financial_service.analyze_period()
    except Exception as exc:
        logger.warning("Falha na análise financeira (%s).", type(exc).__name__)
        st.warning("Não foi possível carregar a visão financeira consolidada no momento.")
        return

    ov = fin.overview
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Fiscal Confirmado", format_brl_money(ov.total_confirmed_amount))
    c2.metric("Notas Confirmadas", str(ov.confirmed_documents_count))
    c3.metric("Ticket Médio", format_brl_money(ov.average_ticket))
    c4.metric("Total Classificado (itens)", format_brl_money(fin.total_classified_amount))

    with st.container(border=True):
        st.subheader("Distribuição por Categoria")
        if fin.category_shares:
            rows = [
                {
                    "Categoria": cs.category.value,
                    "Total Confirmado": format_brl_money(cs.total_amount),
                    "Participação": format_percentage(cs.percentage_of_classified),
                    "Itens com Preço": str(cs.confirmed_price_items_count),
                    "Itens sem Preço": str(cs.unconfirmed_price_items_count),
                }
                for cs in fin.category_shares
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("Nenhum item classificado com preço confirmado no período.")

        st.caption(
            f"Valores fora de categorias confirmadas — Ambíguos: {format_brl_money(fin.ambiguous_amount)} | "
            f"Não classificados: {format_brl_money(fin.unclassified_amount)} | "
            f"Indisponível: {format_brl_money(fin.fallback_unavailable_amount)} | "
            f"Sem registro: {format_brl_money(fin.uncategorized_amount)}"
        )


def _render_analytics_temporal_tab(
    analytics_services: DashboardAnalyticsServices,
) -> None:
    col_chart, col_comp = st.columns([3, 2])
    with col_chart:
        with st.container(border=True):
            st.subheader("Evolução dos Gastos")
            granularity_label = st.selectbox(
                "Granularidade temporal",
                options=["Mensal", "Semanal", "Diária"],
                key="dashboard_temporal_granularity",
            )
            granularity_map = {
                "Mensal": TimeGranularity.MONTHLY,
                "Semanal": TimeGranularity.WEEKLY,
                "Diária": TimeGranularity.DAILY,
            }
            granularity = granularity_map[granularity_label]

            try:
                temp = analytics_services.temporal_service.analyze_series(granularity=granularity)
            except Exception as exc:
                logger.warning("Falha na análise temporal (%s).", type(exc).__name__)
                st.warning("Não foi possível carregar a evolução temporal no momento.")
                temp = None

            if temp is not None:
                trend_labels = {
                    TrendDirection.UP: "Alta (descritiva)",
                    TrendDirection.DOWN: "Queda (descritiva)",
                    TrendDirection.STABLE: "Estável (descritiva)",
                    TrendDirection.INSUFFICIENT_DATA: "Histórico insuficiente (< 3 períodos)",
                }
                st.caption(f"Direção observada: **{trend_labels[temp.trend]}**")

                if temp.points:
                    chart_data = {
                        pt.period_key: pt.total_confirmed_amount for pt in temp.points
                    }
                    st.bar_chart(chart_data, color="#10B981")
                else:
                    st.info("Sem pontos temporais com data confirmada para exibir.")

    # Comparação mensal automática (mês atual vs mês anterior em UTC)
    now_utc = datetime.now(timezone.utc)
    curr_from = datetime(now_utc.year, now_utc.month, 1, 0, 0, 0, tzinfo=timezone.utc)
    curr_to = datetime(
        now_utc.year,
        now_utc.month,
        monthrange(now_utc.year, now_utc.month)[1],
        23,
        59,
        59,
        tzinfo=timezone.utc,
    )
    prev_year = now_utc.year - 1 if now_utc.month == 1 else now_utc.year
    prev_month = 12 if now_utc.month == 1 else now_utc.month - 1
    prev_from = datetime(prev_year, prev_month, 1, 0, 0, 0, tzinfo=timezone.utc)
    prev_to = datetime(
        prev_year,
        prev_month,
        monthrange(prev_year, prev_month)[1],
        23,
        59,
        59,
        tzinfo=timezone.utc,
    )
    with col_comp:
        with st.container(border=True):
            st.subheader("Comparação Mensal")
            try:
                comp = analytics_services.temporal_service.compare_periods(
                    current_from=curr_from,
                    current_to=curr_to,
                    previous_from=prev_from,
                    previous_to=prev_to,
                    is_current_incomplete=True,
                )
                st.metric(
                    "Mês Atual (em andamento)",
                    format_brl_money(comp.current_overview.total_confirmed_amount),
                    delta=format_signed_brl_delta(comp.amount_delta),
                )
                st.metric(
                    "Mês Anterior",
                    format_brl_money(comp.previous_overview.total_confirmed_amount),
                )
                st.metric(
                    "Variação Percentual",
                    format_percentage(comp.amount_delta_percentage),
                )
            except Exception as exc:
                logger.warning("Falha na comparação entre períodos (%s).", type(exc).__name__)
                st.warning("Não foi possível calcular a comparação entre períodos no momento.")


def _render_analytics_products_tab(
    analytics_services: DashboardAnalyticsServices,
) -> None:
    try:
        prod_res = analytics_services.product_service.analyze_products()
    except Exception as exc:
        logger.warning("Falha na análise de produtos (%s).", type(exc).__name__)
        st.warning("Não foi possível carregar a análise de produtos no momento.")
        return

    if not prod_res.products:
        st.info("Nenhum produto identificado para análise no histórico atual.")
        return

    rows = []
    for p in prod_res.products[:50]:
        qty_str = ", ".join(
            f"{format_quantity(q.confirmed_quantity)} {q.unit}"
            for q in p.quantities_by_unit
            if q.confirmed_quantity_count > 0
        ) or "Não informada"
        price_str = ", ".join(
            f"{ps.unit}: {format_brl_money(ps.avg_unit_price)}"
            for ps in p.price_summary_by_unit
            if ps.avg_unit_price is not None
        ) or "Não informado"
        rows.append(
            {
                "Produto": p.representative_description,
                "Total Gasto": format_brl_money(p.total_confirmed_amount),
                "Participação": format_percentage(p.percentage_of_total_spend),
                "Compras": str(p.distinct_documents_count),
                "Recorrente": "Sim" if p.is_recurring else "Não",
                "Quantidades": qty_str,
                "Preço Unit. Médio": price_str,
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_analytics_budget_tab(
    analytics_services: DashboardAnalyticsServices,
) -> None:
    now_utc = datetime.now(timezone.utc)
    col_form, col_status = st.columns([1, 2])
    with col_form:
        with st.container(border=True):
            st.subheader("Definir Orçamento")
            col_y, col_m = st.columns(2)
            year = int(
                col_y.number_input(
                    "Ano",
                    min_value=2000,
                    max_value=2100,
                    value=now_utc.year,
                    step=1,
                    key="budget_year_input",
                )
            )
            month = int(
                col_m.number_input(
                    "Mês",
                    min_value=1,
                    max_value=12,
                    value=now_utc.month,
                    step=1,
                    key="budget_month_input",
                )
            )

            cat_options = ["Geral (todas as categorias)"] + [c.value for c in ProductCategory]
            selected_cat_label = st.selectbox(
                "Escopo do orçamento",
                options=cat_options,
                key="budget_category_select",
            )
            selected_category = (
                None
                if selected_cat_label == "Geral (todas as categorias)"
                else ProductCategory(selected_cat_label)
            )

            with st.form("budget_upsert_form"):
                limit_str = st.text_input(
                    "Limite mensal (R$, ex.: 1500.00)",
                    value="",
                    key="budget_limit_input",
                )
                submitted = st.form_submit_button("Salvar orçamento")

            if submitted:
                try:
                    cleaned = limit_str.strip().replace(",", ".")
                    limit_dec = Decimal(cleaned)
                    analytics_services.budget_service.set_budget(
                        year=year,
                        month=month,
                        amount_limit=limit_dec,
                        category=selected_category,
                    )
                    st.success("Orçamento mensal salvo com sucesso.")
                except (InvalidOperation, ValueError, TypeError) as exc:
                    st.error(f"Valor de orçamento inválido: {exc}")
                except Exception as exc:
                    logger.warning("Falha ao salvar orçamento (%s).", type(exc).__name__)
                    st.error("Não foi possível salvar o orçamento no banco local.")

    with col_status:
        with st.container(border=True):
            st.subheader("Acompanhamento do Orçamento")
            try:
                status = analytics_services.budget_service.get_budget_status(
                    year=year,
                    month=month,
                    category=selected_category,
                )
            except Exception as exc:
                logger.warning("Falha ao consultar orçamento (%s).", type(exc).__name__)
                st.warning("Não foi possível consultar o status do orçamento no momento.")
                return

            if status is None:
                st.info("Nenhum orçamento definido para o mês e escopo selecionados.")
                return

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Limite", format_brl_money(status.budget.amount_limit))
            b2.metric("Gasto Confirmado", format_brl_money(status.spent_amount))
            b3.metric("Saldo Restante", format_brl_money(status.remaining_amount))
            b4.metric("Consumido", format_percentage(status.consumed_percentage))

            progress_pct = min(
                max(int(status.consumed_percentage.to_integral_value(rounding=ROUND_HALF_UP)), 0),
                100,
            )
            st.progress(progress_pct)
            if status.is_exceeded:
                st.error("Atenção: o orçamento definido para este período foi excedido.")
            else:
                st.success("Orçamento dentro do limite definido para o período.")


def _render_analytics_nutrition_tab(
    analytics_services: DashboardAnalyticsServices,
    *,
    categorization_workflow: NFCeCategorizationWorkflowService | None,
    document_ids: Sequence[int],
) -> None:
    if (
        analytics_services.nutrition_service is None
        or analytics_services.nutrition_db_manager is None
        or categorization_workflow is None
    ):
        st.info("Análise nutricional indisponível sem serviço de categorização e cache local.")
        return

    try:
        entries = categorization_workflow.list_entries_for_aggregation(document_ids)
        with analytics_services.nutrition_db_manager.connection() as conn:
            cached_profiles = NutritionRepository(conn).list_all(limit=1000)
        profiles_by_key: dict[str, list] = {}
        for prof in cached_profiles:
            profiles_by_key.setdefault(prof.canonical_key, []).append(prof)
        nut_res = analytics_services.nutrition_service.analyze_items(entries, profiles_by_key)
    except Exception as exc:
        logger.warning("Falha na análise nutricional (%s).", type(exc).__name__)
        st.warning("Não foi possível carregar os indicadores nutricionais no momento.")
        return

    ov = nut_res.overview
    st.caption(
        "Este indicador representa a disponibilidade de informações nutricionais nos "
        "produtos identificados. Não representa a qualidade geral da alimentação."
    )
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Itens Alimentícios", str(ov.total_food_items_count))
    n2.metric("Perfis Completos", str(ov.matched_items_count))
    n3.metric("Perfis Parciais", str(ov.partial_data_items_count))
    n4.metric("Cobertura", format_percentage(nut_res.coverage_percentage))

    st.caption(
        f"Não encontrados: {ov.not_found_items_count} | "
        f"Ambíguos: {ov.ambiguous_items_count} | "
        f"Indisponíveis: {ov.unavailable_items_count}"
    )

    if nut_res.nova_distribution:
        st.subheader("Distribuição NOVA (1 a 4)")
        st.bar_chart({f"NOVA {s.nova_group}": s.items_count for s in nut_res.nova_distribution})
        st.dataframe(
            [
                {
                    "Grupo NOVA": str(s.nova_group),
                    "Itens": str(s.items_count),
                    "Participação": format_percentage(s.percentage_of_nova_classified),
                    "Gasto Confirmado": format_brl_money(s.confirmed_spend_amount),
                }
                for s in nut_res.nova_distribution
            ],
            use_container_width=True,
            hide_index=True,
        )

    if nut_res.nutriscore_distribution:
        st.subheader("Distribuição Nutri-Score (A a E)")
        st.bar_chart({s.grade: s.items_count for s in nut_res.nutriscore_distribution})
        st.dataframe(
            [
                {
                    "Nutri-Score": s.grade,
                    "Itens": str(s.items_count),
                    "Participação": format_percentage(s.percentage_of_scored),
                    "Gasto Confirmado": format_brl_money(s.confirmed_spend_amount),
                }
                for s in nut_res.nutriscore_distribution
            ],
            use_container_width=True,
            hide_index=True,
        )

    if nut_res.nutrient_estimates:
        st.subheader("Estimativa Nutricional dos Produtos Adquiridos")
        st.caption(
            "Estimativa baseada apenas em produtos com unidade fiscal compatível (KG/G para 100g; "
            "L/ML para 100ml). Itens vendidos por UN sem peso confirmado são excluídos. "
            "Não representa consumo efetivo."
        )
        st.dataframe(
            [
                {
                    "Nutriente": e.nutrient_key,
                    "Base": e.reference_basis.value,
                    "Total Estimado": format_quantity(e.estimated_total_amount),
                    "Itens Incluídos": str(e.included_items_count),
                    "Excluídos (UN/incompatível)": str(e.excluded_incompatible_unit_count),
                }
                for e in nut_res.nutrient_estimates
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "Fontes: Open Food Facts (API v3, ODbL) e TACO 4ª Edição (NEPA/Unicamp). "
        "Dados ausentes não são convertidos em zero."
    )


def render_dashboard_view(
    workflow: NFCeWorkflowService,
    *,
    categorization_workflow: NFCeCategorizationWorkflowService | None = None,
    analytics_services: DashboardAnalyticsServices | None = None,
) -> None:
    """Renderiza o Dashboard geral de compras registradas."""
    if not isinstance(workflow, NFCeWorkflowService):
        raise TypeError("workflow deve ser uma instância válida de NFCeWorkflowService.")

    st.header("Dashboard de Compras")
    st.caption(
        "Visão consolidada das notas fiscais eletrônicas (NFC-e) registradas localmente."
    )

    try:
        records = workflow.list_history(
            limit=DASHBOARD_MAX_RECORDS + 1,
            offset=0,
        )
    except Exception as exc:
        logger.error(
            "Falha ao consultar histórico para o Dashboard (%s).",
            type(exc).__name__,
        )
        st.error(
            "Não foi possível carregar o histórico de compras do banco local no momento."
        )
        return

    summary = build_dashboard_summary(records, max_records=DASHBOARD_MAX_RECORDS)

    if summary.is_limited_sample:
        st.warning(
            f"Amostra limitada: os indicadores abaixo refletem apenas as "
            f"{DASHBOARD_MAX_RECORDS} compras mais recentes e não representam o "
            f"histórico completo armazenado."
        )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Gasto (confirmado)", format_brl_money(summary.total_amount))
    m2.metric("Notas Fiscais", str(summary.documents_count))
    m3.metric("Itens Registrados", str(summary.total_items_count))
    m4.metric("Estabelecimentos", str(summary.distinct_issuers_count))
    m5.metric("Sem Total Confirmado", str(summary.unconfirmed_total_count))

    if summary.unconfirmed_total_count > 0:
        st.info(
            f"Há {summary.unconfirmed_total_count} nota(s) com extração parcial sem "
            "valor total confirmado. Esses registros não foram convertidos em zero."
        )

    if not records:
        st.info(
            "Nenhuma NFC-e cadastrada ainda. Utilize a seção 'Nova Consulta' para "
            "registrar sua primeira compra."
        )

    analyzed_records = records[:DASHBOARD_MAX_RECORDS]
    recent_records = analyzed_records[:DASHBOARD_RECENT_LIMIT]

    if records and categorization_workflow is not None:
        _render_dashboard_category_breakdown(
            categorization_workflow=categorization_workflow,
            document_ids=[r.document_id for r in analyzed_records],
        )

    if analytics_services is not None:
        st.divider()
        tab_fin, tab_temp, tab_prod, tab_budget, tab_nutrition = st.tabs(
            [
                "Visão Geral & Categorias",
                "Evolução Temporal",
                "Análise de Produtos",
                "Orçamento Mensal",
                "Qualidade Alimentar",
            ]
        )
        with tab_fin:
            _render_analytics_overview_tab(analytics_services)
        with tab_temp:
            _render_analytics_temporal_tab(analytics_services)
        with tab_prod:
            _render_analytics_products_tab(analytics_services)
        with tab_budget:
            _render_analytics_budget_tab(analytics_services)
        with tab_nutrition:
            _render_analytics_nutrition_tab(
                analytics_services,
                categorization_workflow=categorization_workflow,
                document_ids=[r.document_id for r in analyzed_records],
            )

    if not records:
        return

    st.subheader("Compras Recentes")
    st.dataframe(
        _build_summary_rows(recent_records),
        use_container_width=True,
        hide_index=True,
    )

    label_by_key = {
        rec.document.access_key: _build_record_option_label(rec) for rec in recent_records
    }
    key_options = list(label_by_key.keys())

    selected_recent_key = st.selectbox(
        "Selecione uma compra recente para visualizar os detalhes",
        options=key_options,
        format_func=lambda key: label_by_key.get(key, key),
        key="dashboard_selected_recent_label",
    )
    if st.button("Ver detalhes da compra selecionada", key="dashboard_open_details_btn"):
        st.session_state[SESSION_SELECTED_ACCESS_KEY] = selected_recent_key

    active_key = st.session_state.get(SESSION_SELECTED_ACCESS_KEY)
    if isinstance(active_key, str) and active_key:
        matched = next(
            (r for r in analyzed_records if r.document.access_key == active_key),
            None,
        )
        if matched is not None:
            st.divider()
            render_nfce_details(
                matched.document,
                consultation_status=matched.consultation_status,
                source_url=matched.source_url,
                document_id=matched.document_id,
                categorization_workflow=categorization_workflow,
            )


def _render_dashboard_category_breakdown(
    *,
    categorization_workflow: NFCeCategorizationWorkflowService,
    document_ids: Sequence[int],
) -> None:
    if not document_ids:
        return
    try:
        entries = categorization_workflow.list_entries_for_aggregation(document_ids)
    except Exception as exc:
        logger.warning(
            "Falha ao carregar agregação por categoria no Dashboard (%s).",
            type(exc).__name__,
        )
        st.warning("Não foi possível carregar a distribuição por categoria no momento.")
        return

    agg = build_category_aggregation(entries)
    st.subheader("Gastos por Categoria (itens classificados com preço confirmado)")
    if agg.by_category:
        cat_rows = [
            {
                "Categoria": cs.category.value,
                "Total Confirmado": format_brl_money(cs.total_amount),
                "Itens com Preço": str(cs.confirmed_price_items_count),
                "Itens sem Preço": str(cs.unconfirmed_price_items_count),
            }
            for cs in agg.by_category
        ]
        st.dataframe(cat_rows, use_container_width=True, hide_index=True)
    else:
        st.info("Nenhum item classificado com preço confirmado na amostra atual.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Classificado", format_brl_money(agg.total_classified_amount))
    c2.metric("Não Classificados", str(agg.unclassified_count))
    c3.metric("Ambíguos", str(agg.ambiguous_count))
    c4.metric("Classificação Indisponível", str(agg.fallback_unavailable_count))


def render_new_consultation_view(
    workflow: NFCeWorkflowService,
    *,
    categorization_workflow: NFCeCategorizationWorkflowService | None = None,
) -> None:
    """Renderiza a tela de Nova Consulta (upload de imagem do QR Code ou URL pública)."""
    if not isinstance(workflow, NFCeWorkflowService):
        raise TypeError("workflow deve ser uma instância válida de NFCeWorkflowService.")

    st.header("Nova Consulta de NFC-e")
    st.caption(
        "Envie a foto/imagem do QR Code impresso no DANFE ou informe a URL pública "
        "da NFC-e da SEFAZ-RS."
    )

    tab_upload, tab_url = st.tabs(["Imagem do QR Code", "URL do QR Code"])

    with tab_upload:
        with st.form("nfce_upload_form", clear_on_submit=False):
            uploaded_file = st.file_uploader(
                "Selecione uma imagem (PNG, JPG, JPEG, WEBP ou BMP — até 10 MiB)",
                type=sorted(ALLOWED_EXTENSIONS),
                key="nfce_qr_file_uploader",
            )
            submit_upload = st.form_submit_button("Processar imagem do QR Code")

        if submit_upload:
            if uploaded_file is None:
                st.warning(
                    "Selecione um arquivo de imagem antes de iniciar o processamento."
                )
            else:
                raw_bytes = uploaded_file.getvalue()
                validation = validate_uploaded_image(
                    raw_bytes,
                    filename=getattr(uploaded_file, "name", None),
                    mime_type=getattr(uploaded_file, "type", None),
                )
                if not validation.is_valid:
                    st.error(
                        validation.error_message
                        or "O arquivo enviado não passou na validação de imagem."
                    )
                else:
                    with st.spinner("Lendo QR Code, consultando SEFAZ-RS e salvando..."):
                        result = _safe_execute_image_workflow(workflow, raw_bytes)
                    _maybe_categorize_after_submission(result, categorization_workflow)
                    st.session_state[SESSION_LAST_WORKFLOW_RESULT] = result

    with tab_url:
        with st.form("nfce_url_form", clear_on_submit=False):
            url_input = st.text_input(
                "URL pública do QR Code (SEFAZ-RS)",
                placeholder="https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=...",
                key="nfce_qr_url_input",
            )
            submit_url = st.form_submit_button("Consultar NFC-e por URL")

        if submit_url:
            cleaned_url = url_input.strip() if isinstance(url_input, str) else ""
            if not cleaned_url:
                st.warning("Informe a URL do QR Code da NFC-e antes de consultar.")
            else:
                with st.spinner("Consultando SEFAZ-RS e salvando no histórico..."):
                    result = _safe_execute_url_workflow(workflow, cleaned_url)
                _maybe_categorize_after_submission(result, categorization_workflow)
                st.session_state[SESSION_LAST_WORKFLOW_RESULT] = result

    stored_result = st.session_state.get(SESSION_LAST_WORKFLOW_RESULT)
    if isinstance(stored_result, NFCeWorkflowResult):
        st.divider()
        _render_workflow_outcome(
            stored_result,
            categorization_workflow=categorization_workflow,
        )


def _maybe_categorize_after_submission(
    result: NFCeWorkflowResult,
    categorization_workflow: NFCeCategorizationWorkflowService | None,
) -> None:
    if categorization_workflow is None:
        return
    if result.status not in {
        NFCeWorkflowStatus.PERSISTED,
        NFCeWorkflowStatus.PARTIALLY_PERSISTED,
    }:
        return
    if result.storage is None:
        return
    try:
        categorization_workflow.categorize_document(result.storage.record.document_id)
    except Exception as exc:
        logger.warning(
            "Falha controlada na categorização pós-consulta (%s).",
            type(exc).__name__,
        )
        st.warning(
            "A NFC-e foi salva com sucesso, mas não foi possível concluir a "
            "categorização automática dos produtos neste momento."
        )


def _safe_execute_image_workflow(
    workflow: NFCeWorkflowService,
    raw_bytes: bytes,
) -> NFCeWorkflowResult:
    try:
        return workflow.process_from_image(raw_bytes)
    except Exception as exc:
        logger.error(
            "Exceção não tratada ao chamar process_from_image na UI (%s).",
            type(exc).__name__,
        )
        return NFCeWorkflowResult(
            status=NFCeWorkflowStatus.UNEXPECTED_ERROR,
            consultation=None,
            storage=None,
            error_message="Erro interno inesperado ao processar a imagem enviada.",
        )


def _safe_execute_url_workflow(
    workflow: NFCeWorkflowService,
    url: str,
) -> NFCeWorkflowResult:
    try:
        return workflow.process_from_url(url)
    except Exception as exc:
        logger.error(
            "Exceção não tratada ao chamar process_from_url na UI (%s).",
            type(exc).__name__,
        )
        return NFCeWorkflowResult(
            status=NFCeWorkflowStatus.UNEXPECTED_ERROR,
            consultation=None,
            storage=None,
            error_message="Erro interno inesperado ao processar a URL informada.",
        )


def _render_workflow_outcome(
    result: NFCeWorkflowResult,
    *,
    categorization_workflow: NFCeCategorizationWorkflowService | None = None,
) -> None:
    title, guidance = map_workflow_status_feedback(result)
    status = result.status

    if status is NFCeWorkflowStatus.PERSISTED:
        st.success(f"**{title}** — {guidance}")
    elif status is NFCeWorkflowStatus.PARTIALLY_PERSISTED:
        st.warning(f"**{title}** — {guidance}")
    elif status is NFCeWorkflowStatus.ALREADY_EXISTS:
        st.info(f"**{title}** — {guidance}")
    elif status is NFCeWorkflowStatus.CONSULTATION_FAILED:
        st.error(f"**{title}** — {guidance}")
    elif status is NFCeWorkflowStatus.PERSISTENCE_FAILED:
        st.warning(f"**{title}** — {guidance}")
        if result.error_message:
            st.error(f"Detalhe da falha de armazenamento: {result.error_message}")
    else:
        st.error(f"**{title}** — {guidance}")

    if result.storage is not None:
        rec = result.storage.record
        render_nfce_details(
            rec.document,
            consultation_status=rec.consultation_status,
            source_url=rec.source_url,
            document_id=rec.document_id,
            categorization_workflow=categorization_workflow,
        )
    elif result.consultation is not None and result.consultation.document is not None:
        st.info(
            "Visualização dos dados obtidos na consulta (este documento NÃO foi salvo "
            "no histórico local)."
        )
        render_nfce_details(
            result.consultation.document,
            consultation_status=result.consultation.status,
            source_url=result.consultation.source_url,
        )


def render_history_view(
    workflow: NFCeWorkflowService,
    *,
    categorization_workflow: NFCeCategorizationWorkflowService | None = None,
) -> None:
    """Renderiza a tela de Histórico paginado, filtros disponíveis e busca por chave."""
    if not isinstance(workflow, NFCeWorkflowService):
        raise TypeError("workflow deve ser uma instância válida de NFCeWorkflowService.")

    st.header("Histórico de NFC-e")
    st.caption(
        "Consulte compras armazenadas, filtre por estabelecimento ou localize uma nota "
        "pela chave de acesso de 44 dígitos."
    )

    _render_access_key_lookup(workflow)
    st.divider()

    try:
        filter_sample = workflow.list_history(
            limit=DASHBOARD_MAX_RECORDS + 1,
            offset=0,
        )
    except Exception as exc:
        logger.error(
            "Falha ao carregar registros para filtros do Histórico (%s).",
            type(exc).__name__,
        )
        st.error("Não foi possível consultar o histórico local no momento.")
        return

    selected_issuer_id = _render_issuer_filter(filter_sample)
    st.caption(
        "Nota sobre filtro de período: a filtragem universal por intervalo de datas "
        "permanece desabilitada nesta versão para evitar exclusão silenciosa entre "
        "registros com fuso horário, sem fuso horário ou sem data de emissão confirmada."
    )

    current_page = _get_current_history_page()
    try:
        batch = workflow.list_history(
            issuer_id=selected_issuer_id,
            limit=HISTORY_PAGE_SIZE + 1,
            offset=current_page * HISTORY_PAGE_SIZE,
        )
    except Exception as exc:
        logger.error(
            "Falha ao listar página do Histórico (%s).",
            type(exc).__name__,
        )
        st.error("Falha ao carregar a página solicitada do histórico.")
        return

    has_next_page = len(batch) > HISTORY_PAGE_SIZE
    page_records = batch[:HISTORY_PAGE_SIZE]

    if not page_records:
        if current_page > 0:
            st.session_state[SESSION_HISTORY_PAGE] = 0
            st.info("Página ajustada para o início do histórico.")
        else:
            st.info("Nenhuma NFC-e encontrada para os critérios atuais.")
        _render_selected_history_record_details(
            workflow,
            page_records,
            categorization_workflow=categorization_workflow,
        )
        return

    st.dataframe(
        _build_summary_rows(page_records),
        use_container_width=True,
        hide_index=True,
    )

    col_prev, col_info, col_next = st.columns([1, 2, 1])
    with col_prev:
        if st.button(
            "Página anterior",
            disabled=(current_page == 0),
            key="history_prev_page_btn",
        ):
            st.session_state[SESSION_HISTORY_PAGE] = max(0, current_page - 1)
            st.rerun()
    with col_info:
        st.markdown(f"**Página {current_page + 1}** (exibindo {len(page_records)} nota(s))")
    with col_next:
        if st.button(
            "Próxima página",
            disabled=(not has_next_page),
            key="history_next_page_btn",
        ):
            st.session_state[SESSION_HISTORY_PAGE] = current_page + 1
            st.rerun()

    label_by_key = {
        rec.document.access_key: _build_record_option_label(rec) for rec in page_records
    }
    selected_page_key = st.selectbox(
        "Selecione uma nota da página para abrir o detalhamento completo",
        options=list(label_by_key.keys()),
        format_func=lambda key: label_by_key.get(key, key),
        key="history_selected_record_label",
    )
    if st.button("Exibir detalhes da nota", key="history_open_details_btn"):
        st.session_state[SESSION_SELECTED_ACCESS_KEY] = selected_page_key

    _render_selected_history_record_details(
        workflow,
        page_records,
        categorization_workflow=categorization_workflow,
    )


def _get_current_history_page() -> int:
    raw = st.session_state.get(SESSION_HISTORY_PAGE, 0)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        st.session_state[SESSION_HISTORY_PAGE] = 0
        return 0
    return raw


def _render_issuer_filter(sample_records: Sequence[StoredNFCeRecord]) -> int | None:
    issuer_labels: dict[int, str] = {}
    for rec in sample_records[:DASHBOARD_MAX_RECORDS]:
        if rec.issuer_id is not None and rec.issuer_id not in issuer_labels:
            issuer_labels[rec.issuer_id] = _format_issuer_display_name(rec.document.issuer)

    options: list[int | None] = [None] + sorted(
        issuer_labels.keys(),
        key=lambda iid: issuer_labels[iid].lower(),
    )

    def _format_option(iid: int | None) -> str:
        if iid is None:
            return "Todos os estabelecimentos"
        return f"{issuer_labels[iid]} (ID #{iid})"

    selected_id = st.selectbox(
        "Filtrar por estabelecimento (identificados nas compras consultadas)",
        options=options,
        format_func=_format_option,
        key="history_issuer_selectbox",
    )

    if len(sample_records) > DASHBOARD_MAX_RECORDS:
        st.caption(
            f"A lista de estabelecimentos acima foi construída a partir da amostra "
            f"recente de {DASHBOARD_MAX_RECORDS} registros."
        )

    previous_filter = st.session_state.get(SESSION_HISTORY_ISSUER_FILTER)
    if selected_id != previous_filter:
        st.session_state[SESSION_HISTORY_ISSUER_FILTER] = selected_id
        st.session_state[SESSION_HISTORY_PAGE] = 0

    return selected_id


def _render_access_key_lookup(workflow: NFCeWorkflowService) -> None:
    with st.form("history_access_key_form", clear_on_submit=False):
        raw_key = st.text_input(
            "Buscar nota específica por chave de acesso (44 dígitos)",
            placeholder="4326 0100 0000 0000 0000 6500 1000 0000 0110 0000 0010",
            key="history_access_key_input",
        )
        submit_search = st.form_submit_button("Buscar por chave")

    if submit_search:
        normalized_key = raw_key.replace(" ", "").strip() if isinstance(raw_key, str) else ""
        if not _ACCESS_KEY_44_ASCII_RE.fullmatch(normalized_key):
            st.warning(
                "Informe uma chave de acesso válida contendo exatamente 44 dígitos numéricos."
            )
        else:
            try:
                found = workflow.get_stored_by_access_key(normalized_key)
            except Exception as exc:
                logger.error(
                    "Falha ao buscar NFC-e por chave no Histórico (%s).",
                    type(exc).__name__,
                )
                st.error("Não foi possível realizar a busca por chave no momento.")
                return

            if found is None:
                st.info("Nenhuma NFC-e encontrada no histórico para a chave informada.")
            else:
                st.session_state[SESSION_SELECTED_ACCESS_KEY] = normalized_key


def _render_selected_history_record_details(
    workflow: NFCeWorkflowService,
    page_records: Sequence[StoredNFCeRecord],
    *,
    categorization_workflow: NFCeCategorizationWorkflowService | None = None,
) -> None:
    selected_key = st.session_state.get(SESSION_SELECTED_ACCESS_KEY)
    if not isinstance(selected_key, str) or not _ACCESS_KEY_44_ASCII_RE.fullmatch(
        selected_key
    ):
        return

    matched = next(
        (rec for rec in page_records if rec.document.access_key == selected_key),
        None,
    )
    if matched is None:
        try:
            matched = workflow.get_stored_by_access_key(selected_key)
        except Exception as exc:
            logger.error(
                "Falha ao carregar detalhes da NFC-e selecionada (%s).",
                type(exc).__name__,
            )
            st.error("Não foi possível carregar os detalhes da NFC-e selecionada.")
            return

    if matched is not None:
        st.divider()
        render_nfce_details(
            matched.document,
            consultation_status=matched.consultation_status,
            source_url=matched.source_url,
            document_id=matched.document_id,
            categorization_workflow=categorization_workflow,
        )
