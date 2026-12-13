"""Bootstrap e injeção de dependências da camada de interface Streamlit.

Responsável por inicializar o schema SQLite e montar o grafo de serviços até
`NFCeWorkflowService` sem manter conexões SQLite abertas entre operações e sem
expor detalhes sensíveis de infraestrutura em falhas de inicialização.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.repositories.database import (
    DEFAULT_DATABASE_PATH,
    DatabaseManager,
    SchemaVersionError,
)
from src.services.budget_service import BudgetService
from src.services.categorization_workflow_service import NFCeCategorizationWorkflowService
from src.services.deterministic_categorizer import DeterministicCategorizer
from src.services.financial_analysis_service import FinancialAnalysisService
from src.services.gemini_categorizer import GeminiCategorizer
from src.services.nfce_consulta_service import NFCeConsultaService
from src.services.nfce_http_client import NFCeHttpClient
from src.services.nfce_parser_service import NFCeParserService
from src.services.nfce_storage_service import NFCeStorageService
from src.services.nfce_workflow_service import NFCeWorkflowService
from src.services.nutrition_analysis_service import NutritionAnalysisService
from src.services.product_analysis_service import ProductAnalysisService
from src.services.product_categorization_service import ProductCategorizationService
from src.services.product_categorization_storage_service import (
    ProductCategorizationStorageService,
)
from src.services.qr_code_service import QRCodeService
from src.services.temporal_analysis_service import TemporalAnalysisService

logger = logging.getLogger(__name__)

_BOOTSTRAP_SCHEMA_ERROR_MSG = (
    "Não foi possível inicializar o banco de dados local: versão de schema incompatível."
)
_BOOTSTRAP_STORAGE_ERROR_MSG = (
    "Não foi possível inicializar o armazenamento local da aplicação."
)
_BOOTSTRAP_CONFIG_ERROR_MSG = (
    "Configuração inválida para o armazenamento local da aplicação."
)


class BootstrapError(RuntimeError):
    """Falha controlada ao inicializar os recursos da aplicação."""


def _resolve_effective_db_path(db_path: str | Path | None) -> str | Path:
    if db_path is not None:
        if not isinstance(db_path, (str, Path)):
            raise TypeError("db_path deve ser str, Path ou None.")
        if isinstance(db_path, str) and not db_path.strip():
            raise BootstrapError(_BOOTSTRAP_CONFIG_ERROR_MSG)
        return db_path

    env_value = os.getenv("DATABASE_PATH")
    if env_value is None:
        return DEFAULT_DATABASE_PATH
    if not env_value.strip():
        raise BootstrapError(_BOOTSTRAP_CONFIG_ERROR_MSG)
    return env_value.strip()


def build_workflow_service(
    *,
    db_path: str | Path | None = None,
) -> NFCeWorkflowService:
    """Constrói o `NFCeWorkflowService` e inicializa o schema SQLite de forma controlada."""
    load_dotenv(override=False)
    target_db_path = _resolve_effective_db_path(db_path)

    try:
        database_manager = DatabaseManager(target_db_path)
        database_manager.initialize_schema()
    except SchemaVersionError as exc:
        logger.error(
            "Falha de compatibilidade de schema no bootstrap (%s).",
            type(exc).__name__,
        )
        raise BootstrapError(_BOOTSTRAP_SCHEMA_ERROR_MSG) from exc
    except (sqlite3.Error, OSError) as exc:
        logger.error(
            "Falha de armazenamento/IO no bootstrap (%s).",
            type(exc).__name__,
        )
        raise BootstrapError(_BOOTSTRAP_STORAGE_ERROR_MSG) from exc

    qr_service = QRCodeService(allow_legacy_http=False)
    http_client = NFCeHttpClient()
    parser_service = NFCeParserService()
    consulta_service = NFCeConsultaService(
        qr_code_service=qr_service,
        http_client=http_client,
        parser_service=parser_service,
    )
    storage_service = NFCeStorageService(database_manager)
    return NFCeWorkflowService(consulta_service, storage_service)


@st.cache_resource(show_spinner=False)
def get_workflow_service() -> NFCeWorkflowService:
    """Retorna a instância compartilhada e stateless de `NFCeWorkflowService`."""
    return build_workflow_service()


def build_categorization_workflow_service(
    *,
    db_path: str | Path | None = None,
) -> NFCeCategorizationWorkflowService:
    """Constrói o `NFCeCategorizationWorkflowService` sem manter conexões abertas."""
    load_dotenv(override=False)
    target_db_path = _resolve_effective_db_path(db_path)

    try:
        database_manager = DatabaseManager(target_db_path)
        database_manager.initialize_schema()
    except SchemaVersionError as exc:
        logger.error(
            "Falha de compatibilidade de schema no bootstrap de categorização (%s).",
            type(exc).__name__,
        )
        raise BootstrapError(_BOOTSTRAP_SCHEMA_ERROR_MSG) from exc
    except (sqlite3.Error, OSError) as exc:
        logger.error(
            "Falha de armazenamento/IO no bootstrap de categorização (%s).",
            type(exc).__name__,
        )
        raise BootstrapError(_BOOTSTRAP_STORAGE_ERROR_MSG) from exc

    deterministic = DeterministicCategorizer()
    gemini = GeminiCategorizer()
    cat_service = ProductCategorizationService(
        deterministic_categorizer=deterministic,
        gemini_categorizer=gemini,
    )
    storage_service = ProductCategorizationStorageService(database_manager)
    return NFCeCategorizationWorkflowService(cat_service, storage_service)


@st.cache_resource(show_spinner=False)
def get_categorization_workflow_service() -> NFCeCategorizationWorkflowService:
    """Retorna a instância compartilhada e stateless de `NFCeCategorizationWorkflowService`."""
    return build_categorization_workflow_service()


@dataclass(frozen=True, slots=True)
class DashboardAnalyticsServices:
    """Container imutável com os serviços analíticos consumidos pelo Dashboard."""

    financial_service: FinancialAnalysisService | None
    product_service: ProductAnalysisService
    temporal_service: TemporalAnalysisService
    budget_service: BudgetService
    nutrition_service: NutritionAnalysisService | None = None
    nutrition_db_manager: DatabaseManager | None = None


def build_analytics_services(
    *,
    workflow_service: NFCeWorkflowService,
    categorization_workflow_service: NFCeCategorizationWorkflowService | None = None,
    db_path: str | Path | None = None,
) -> DashboardAnalyticsServices:
    """Compõe os serviços analíticos reutilizando os workflows existentes."""
    load_dotenv(override=False)
    target_db_path = _resolve_effective_db_path(db_path)

    try:
        database_manager = DatabaseManager(target_db_path)
        database_manager.initialize_schema()
    except SchemaVersionError as exc:
        logger.error(
            "Falha de compatibilidade de schema no bootstrap analítico (%s).",
            type(exc).__name__,
        )
        raise BootstrapError(_BOOTSTRAP_SCHEMA_ERROR_MSG) from exc
    except (sqlite3.Error, OSError) as exc:
        logger.error(
            "Falha de armazenamento/IO no bootstrap analítico (%s).",
            type(exc).__name__,
        )
        raise BootstrapError(_BOOTSTRAP_STORAGE_ERROR_MSG) from exc

    financial_service = (
        FinancialAnalysisService(workflow_service, categorization_workflow_service)
        if categorization_workflow_service is not None
        else None
    )
    product_service = ProductAnalysisService(workflow_service)
    temporal_service = TemporalAnalysisService(workflow_service)
    budget_service = BudgetService(
        database_manager,
        workflow_service,
        categorization_workflow_service=categorization_workflow_service,
    )
    nutrition_service = NutritionAnalysisService()
    return DashboardAnalyticsServices(
        financial_service=financial_service,
        product_service=product_service,
        temporal_service=temporal_service,
        budget_service=budget_service,
        nutrition_service=nutrition_service,
        nutrition_db_manager=database_manager,
    )


@st.cache_resource(show_spinner=False)
def get_analytics_services(
    _workflow_service: NFCeWorkflowService | None = None,
    _categorization_workflow_service: NFCeCategorizationWorkflowService | None = None,
) -> DashboardAnalyticsServices:
    """Retorna o container compartilhado de serviços analíticos para o Dashboard."""
    workflow = _workflow_service if _workflow_service is not None else get_workflow_service()
    cat_workflow = _categorization_workflow_service
    if cat_workflow is None and _workflow_service is None:
        try:
            cat_workflow = get_categorization_workflow_service()
        except BootstrapError:
            cat_workflow = None
    return build_analytics_services(
        workflow_service=workflow,
        categorization_workflow_service=cat_workflow,
    )
