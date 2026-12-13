"""Testes offline do ponto de entrada principal Streamlit (`app.py` — Subetapa 4.2.2-B)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec

import pytest
from streamlit.testing.v1 import AppTest

from src.interface.bootstrap import BootstrapError
from src.services.nfce_workflow_service import NFCeWorkflowService
from tests.test_interface_views import _InMemoryTestEventLoop

APP_FILE = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app_test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reutiliza `_InMemoryTestEventLoop` apenas nos testes `AppTest` de `app.py`."""
    monkeypatch.setattr(
        "streamlit.testing.v1.local_script_runner.asyncio.new_event_loop",
        _InMemoryTestEventLoop,
    )


def _make_workflow_mock() -> MagicMock:
    wf: MagicMock = create_autospec(NFCeWorkflowService, instance=True)
    wf.list_history.return_value = []
    wf.get_stored_by_access_key.return_value = None
    return wf


def _collect_texts(elements: Any) -> str:
    return "\n".join(str(getattr(el, "value", "")) for el in elements)


def test_app_initial_config_and_default_dashboard_navigation(
    app_test_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wf = _make_workflow_mock()
    mock_get_wf = MagicMock(return_value=wf)
    monkeypatch.setattr("src.interface.bootstrap.get_workflow_service", mock_get_wf)

    at = AppTest.from_file(str(APP_FILE)).run()
    assert not at.exception

    # Sidebar com identidade visual e exatamente 4 destinos de navegação
    assert "Compra Inteligente" in _collect_texts(at.sidebar.title)
    assert "AI Market Insights" in _collect_texts(at.sidebar.caption)
    nav = at.sidebar.radio(key="app_navigation_page")
    assert nav.options == [
        "Dashboard",
        "Nova consulta",
        "Histórico",
        "Sobre o projeto",
    ]
    assert nav.value == "Dashboard"

    # Dashboard renderizado com as 5 abas e workflow acionado para list_history
    mock_get_wf.assert_called_once()
    assert wf.list_history.call_count >= 1
    wf.process_from_image.assert_not_called()
    wf.process_from_url.assert_not_called()
    assert "Dashboard de Compras" in _collect_texts(at.header)

    # Nenhum serviço armazenado em session_state
    for val in at.session_state.to_dict().values():
        assert not isinstance(val, NFCeWorkflowService)


def test_app_navigation_to_new_consultation_and_history_views(
    app_test_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wf = _make_workflow_mock()
    monkeypatch.setattr("src.interface.bootstrap.get_workflow_service", lambda: wf)

    at = AppTest.from_file(str(APP_FILE)).run()
    assert not at.exception

    # Navega para Nova consulta
    at.sidebar.radio(key="app_navigation_page").set_value("Nova consulta")
    at.run()
    assert not at.exception
    assert "Nova Consulta de NFC-e" in _collect_texts(at.header)
    wf.process_from_image.assert_not_called()
    wf.process_from_url.assert_not_called()

    # Navega para Histórico
    at.sidebar.radio(key="app_navigation_page").set_value("Histórico")
    at.run()
    assert not at.exception
    assert "Histórico de NFC-e" in _collect_texts(at.header)


def test_app_about_page_does_not_call_workflow_and_states_current_vs_future_scope(
    app_test_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_get_wf = MagicMock(side_effect=AssertionError("Não deve inicializar workflow na página Sobre"))
    monkeypatch.setattr("src.interface.bootstrap.get_workflow_service", mock_get_wf)

    at = AppTest.from_file(str(APP_FILE))
    at.session_state["app_navigation_page"] = "Sobre o projeto"
    at.run()
    assert not at.exception

    mock_get_wf.assert_not_called()
    assert "Sobre o projeto" in _collect_texts(at.header)
    md_text = _collect_texts(at.markdown)
    assert "QR Code de NFC-e" in md_text
    assert "Consulta pública" in md_text
    assert "SQLite" in md_text

    info_text = _collect_texts(at.info)
    assert "ainda não estão implementados nesta versão" in info_text


def test_app_bootstrap_error_displays_safe_message_without_rendering_views(
    app_test_env: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        "src.interface.bootstrap.get_workflow_service",
        MagicMock(side_effect=BootstrapError("Não foi possível inicializar o banco local.")),
    )

    with caplog.at_level(logging.ERROR):
        at = AppTest.from_file(str(APP_FILE)).run()

    assert not at.exception
    assert len(at.error) == 1
    err_text = _collect_texts(at.error)
    assert "Não foi possível inicializar a aplicação" in err_text
    assert "Traceback" not in err_text
    assert "Dashboard de Compras" not in _collect_texts(at.header)
    assert "BootstrapError" in caplog.text


def test_app_set_page_config_is_called_first_and_base_exception_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app as app_module

    calls: list[str] = []

    def _fake_set_page_config(**kwargs: Any) -> None:
        calls.append("set_page_config")
        assert kwargs["page_title"] == "Compra Inteligente"
        assert kwargs["layout"] == "wide"
        assert kwargs["initial_sidebar_state"] == "expanded"

    def _fake_sidebar_nav() -> str:
        calls.append("sidebar_nav")
        return app_module.PAGE_DASHBOARD

    monkeypatch.setattr(app_module.st, "set_page_config", _fake_set_page_config)
    monkeypatch.setattr(app_module, "_render_sidebar_navigation", _fake_sidebar_nav)
    monkeypatch.setattr(
        app_module,
        "get_workflow_service",
        MagicMock(side_effect=KeyboardInterrupt("interrupcao deliberada")),
    )

    with pytest.raises(KeyboardInterrupt):
        app_module.main()

    assert calls == ["set_page_config", "sidebar_nav"]


def test_bootstrap_categorization_workflow_caches_and_works_without_gemini_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.interface.bootstrap import (
        build_categorization_workflow_service,
        get_categorization_workflow_service,
    )
    from src.services.categorization_workflow_service import (
        NFCeCategorizationWorkflowService,
    )

    db_file = tmp_path / "boot_cat.db"
    monkeypatch.setattr("src.interface.bootstrap.load_dotenv", lambda **kw: False)
    monkeypatch.setenv("DATABASE_PATH", str(db_file))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    get_categorization_workflow_service.clear()
    try:
        wf1 = get_categorization_workflow_service()
        wf2 = get_categorization_workflow_service()
        assert isinstance(wf1, NFCeCategorizationWorkflowService)
        assert wf1 is wf2

        isolated = build_categorization_workflow_service(db_path=tmp_path / "iso.db")
        assert isolated is not wf1
    finally:
        get_categorization_workflow_service.clear()
