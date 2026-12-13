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
    with st.container(border=True):
        st.markdown(
            "**Compra Inteligente — AI Market Insights** é uma aplicação voltada ao "
            "registro estruturado, categorização híbrida e acompanhamento financeiro e "
            "nutricional de compras de supermercado a partir de NFC-e (SEFAZ-RS)."
        )

    col_cap, col_arch = st.columns(2)
    with col_cap:
        with st.container(border=True):
            st.subheader("Capacidades disponíveis nesta versão")
            st.markdown(
                "- **Leitura e validação de QR Code de NFC-e (RS):** decodificação OpenCV/ZXing e validação normativa.\n"
                "- **Consulta pública segura:** extração de emitente, itens, totais e pagamentos.\n"
                "- **Persistência local em SQLite (v4):** transações ACID com precisão `Decimal` e prevenção de duplicidade.\n"
                "- **Categorização híbrida:** regras determinísticas + fallback semântico Gemini.\n"
                "- **Análises e Qualidade Alimentar:** séries temporais, produtos, orçamento mensal, Open Food Facts v3 e TACO."
            )
    with col_arch:
        with st.container(border=True):
            st.subheader("Arquitetura e Tecnologias")
            st.markdown(
                "- **Camadas desacopladas:** `models` → `repositories` → `services` → `interface`.\n"
                "- **Stack:** Python 3.13, Streamlit, SQLite, OpenCV, ZXing, Requests, BeautifulSoup4, `google-genai` e pytest.\n"
                "- **Confiabilidade:** zero conversão de `Decimal` para `float` nos cálculos e ausência de chamadas externas no carregamento do Dashboard."
            )

    with st.container(border=True):
        st.subheader("Evolução planejada (próximas etapas)")
        st.info(
            "A consulta nutricional em lote sob demanda pela interface e recomendações "
            "nutricionais personalizadas fazem parte do roadmap evolutivo e ainda não estão implementados nesta versão."
        )


def _inject_base_styles() -> None:
    st.markdown(
        """
        <style>
        .ci-header {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
        }
        .ci-header-title {
            font-size: 1.35rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .ci-header-subtitle {
            font-size: 0.85rem;
            color: #64748B;
            margin: 0.15rem 0 0 0;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.75rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_top_navigation() -> str:
    st.markdown(
        """
        <div class="ci-header">
            <p class="ci-header-title">Compra Inteligente &bull; AI Market Insights</p>
            <p class="ci-header-subtitle">Registro estruturado, categorização híbrida e análise de compras via NFC-e.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    selected = st.radio(
        "Navegação",
        options=NAVIGATION_PAGES,
        horizontal=True,
        key="app_navigation_page",
        label_visibility="collapsed",
    )
    st.divider()
    return selected if isinstance(selected, str) else PAGE_DASHBOARD


def main() -> None:
    """Configura a página Streamlit, renderiza a navegação e despacha a view ativa."""
    st.set_page_config(
        page_title="Compra Inteligente",
        page_icon="🛒",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_base_styles()

    selected_page = _render_top_navigation()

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
