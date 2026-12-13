"""Ponto de entrada principal da aplicação Streamlit Compra Inteligente."""

from __future__ import annotations

import logging

import streamlit as st

from src.interface.bootstrap import (
    BootstrapError,
    get_analytics_services,
    get_categorization_workflow_service,
    get_workflow_service,
)
from src.interface.views import (
    render_dashboard_view,
    render_history_view,
    render_new_consultation_view,
)

logger = logging.getLogger(__name__)

PAGE_DASHBOARD = "Dashboard"
PAGE_NEW_CONSULTATION = "Nova consulta"
PAGE_HISTORY = "Histórico"
PAGE_ABOUT = "Sobre o projeto"

NAVIGATION_PAGES: tuple[str, ...] = (
    PAGE_DASHBOARD,
    PAGE_NEW_CONSULTATION,
    PAGE_HISTORY,
    PAGE_ABOUT,
)


def render_about_view() -> None:
    """Renderiza a página institucional com o escopo atual e evolutivo do projeto."""
    st.header("Sobre o projeto")
    st.markdown(
        "**Compra Inteligente — AI Market Insights** é uma aplicação voltada ao "
        "registro estruturado e acompanhamento de compras de supermercado a partir "
        "de Notas Fiscais de Consumidor Eletrônicas (NFC-e)."
    )

    st.subheader("Capacidades disponíveis nesta versão")
    st.markdown(
        "- **Leitura e validação de QR Code de NFC-e (RS):** decodificação de "
        "imagens e validação estrutural/normativa da URL oficial da SEFAZ-RS.\n"
        "- **Consulta pública oficial:** obtenção segura da página pública da "
        "NFC-e com extração estruturada de emitente, itens, totais e pagamentos.\n"
        "- **Persistência local em SQLite:** armazenamento transacional com "
        "precisão decimal (`Decimal`), prevenção de duplicidade e histórico paginado.\n"
        "- **Análises financeiras, de produtos, temporais e orçamento:** "
        "indicadores consolidados, séries diárias/semanais/mensais, ranking de "
        "produtos e acompanhamento de orçamento mensal."
    )

    st.subheader("Evolução planejada (próximas etapas)")
    st.info(
        "Os insights nutricionais assistidos por IA (ex.: integração com Open Food Facts) "
        "fazem parte do roadmap evolutivo do projeto e ainda não estão implementados nesta versão."
    )


def _render_sidebar_navigation() -> str:
    st.sidebar.title("Compra Inteligente")
    st.sidebar.caption("AI Market Insights")
    st.sidebar.markdown(
        "Registro e acompanhamento estruturado de compras via NFC-e."
    )
    st.sidebar.divider()
    selected = st.sidebar.radio(
        "Navegação",
        options=NAVIGATION_PAGES,
        key="app_navigation_page",
    )
    return selected if isinstance(selected, str) else PAGE_DASHBOARD


def main() -> None:
    """Configura a página Streamlit, renderiza a navegação e despacha a view ativa."""
    st.set_page_config(
        page_title="Compra Inteligente",
        page_icon="🛒",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    selected_page = _render_sidebar_navigation()

    if selected_page == PAGE_ABOUT:
        render_about_view()
        return

    try:
        workflow = get_workflow_service()
    except BootstrapError as exc:
        logger.error(
            "Falha controlada na inicialização da aplicação (%s).",
            type(exc).__name__,
        )
        st.error(
            f"Não foi possível inicializar a aplicação: {exc} "
            "Verifique a configuração do armazenamento local e tente novamente."
        )
        return

    try:
        categorization_workflow = get_categorization_workflow_service()
    except BootstrapError as exc:
        logger.warning(
            "Categorização inicializada como indisponível (%s).",
            type(exc).__name__,
        )
        categorization_workflow = None

    try:
        analytics_services = get_analytics_services(workflow, categorization_workflow)
    except BootstrapError as exc:
        logger.warning(
            "Serviços analíticos inicializados como indisponíveis (%s).",
            type(exc).__name__,
        )
        analytics_services = None

    if selected_page == PAGE_DASHBOARD:
        render_dashboard_view(
            workflow,
            categorization_workflow=categorization_workflow,
            analytics_services=analytics_services,
        )
    elif selected_page == PAGE_NEW_CONSULTATION:
        render_new_consultation_view(workflow, categorization_workflow=categorization_workflow)
    elif selected_page == PAGE_HISTORY:
        render_history_view(workflow, categorization_workflow=categorization_workflow)
    else:
        st.error("Página de navegação inválida.")


if __name__ == "__main__":
    main()
