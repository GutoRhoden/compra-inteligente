"""Testes offline de views e componentes compartilhados Streamlit (Subetapa 4.2.2-A)."""

from __future__ import annotations

import ast
import asyncio
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec

import pytest
from streamlit.testing.v1 import AppTest

from src.interface.formatters import DASHBOARD_MAX_RECORDS
from src.interface.validators import MAX_UPLOAD_BYTES
from src.interface.views import (
    DASHBOARD_RECENT_LIMIT,
    HISTORY_PAGE_SIZE,
    SESSION_HISTORY_ISSUER_FILTER,
    SESSION_HISTORY_PAGE,
    SESSION_LAST_WORKFLOW_RESULT,
    SESSION_SELECTED_ACCESS_KEY,
    render_dashboard_view,
    render_history_view,
    render_new_consultation_view,
    render_nfce_details,
)
from src.models.nfce_document import (
    DataProvenance,
    NFCeConsultationResult,
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeIssuer,
    NFCeItem,
    NFCePayment,
)
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.nfce_storage_service import NFCeStorageOutcome
from src.services.nfce_workflow_service import (
    NFCeWorkflowResult,
    NFCeWorkflowService,
    NFCeWorkflowStatus,
)


class _InMemoryTestEventLoop(asyncio.AbstractEventLoop):
    """Event loop em memória para testes offline do `AppTest` no Windows.

    O `LocalScriptRunner` do Streamlit cria `asyncio.new_event_loop()` apenas para
    instalá-lo na thread do script via `asyncio.set_event_loop(loop)` (sem
    executá-lo) e fechá-lo ao final. No Windows, `ProactorEventLoop` abre um
    `socket.socketpair()` em `127.0.0.1`, que bloqueia indefinidamente quando o
    sandbox isola a rede/loopback. Esta subclasse atende integralmente aos
    métodos usados pelo `ScriptRunner`/`LocalScriptRunner` (`is_running`,
    `is_closed`, `close`) sem abrir sockets.
    """

    def __init__(self) -> None:
        self._closed = False

    def is_running(self) -> bool:
        return False

    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        self._closed = True


@pytest.fixture
def app_test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Substitui `asyncio.new_event_loop` apenas no `LocalScriptRunner` dos testes `AppTest`."""
    monkeypatch.setattr(
        "streamlit.testing.v1.local_script_runner.asyncio.new_event_loop",
        _InMemoryTestEventLoop,
    )


# ---------------------------------------------------------------------------
# Wrappers standalone para execução isolada via AppTest.from_function
# ---------------------------------------------------------------------------


def _dashboard_script(workflow, categorization_workflow=None) -> None:
    from src.interface.views import render_dashboard_view

    render_dashboard_view(workflow, categorization_workflow=categorization_workflow)


def _new_consultation_script(workflow, categorization_workflow=None) -> None:
    from src.interface.views import render_new_consultation_view

    render_new_consultation_view(workflow, categorization_workflow=categorization_workflow)


def _history_script(workflow) -> None:
    from src.interface.views import render_history_view

    render_history_view(workflow)


def _details_script(
    document,
    consultation_status=None,
    source_url=None,
) -> None:
    from src.interface.views import render_nfce_details

    render_nfce_details(
        document,
        consultation_status=consultation_status,
        source_url=source_url,
    )


# ---------------------------------------------------------------------------
# Fábricas sintéticas determinísticas (100% offline, sem dados reais)
# ---------------------------------------------------------------------------


def _key(n: int) -> str:
    return f"4326010000000000000065001{n:09d}1{n:08d}0"


def _synthetic_png(extra_size: int = 32) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + (b"\x00" * extra_size)


def _make_workflow_mock() -> MagicMock:
    mock_wf: MagicMock = create_autospec(NFCeWorkflowService, instance=True)
    mock_wf.list_history.return_value = []
    mock_wf.get_stored_by_access_key.return_value = None
    return mock_wf


def _make_document(
    doc_num: int = 1,
    *,
    issuer_name: str | None = "SUPERMERCADO EXEMPLO LTDA",
    cnpj: str | None = "12345678000199",
    ie: str | None = "0960000001",
    address: str | None = "AV CENTRAL, 100, PORTO ALEGRE, RS",
    total_amount: Decimal | None = Decimal("45.90"),
    subtotal_amount: Decimal | None = Decimal("47.90"),
    discount_amount: Decimal | None = Decimal("2.00"),
    issued_at: datetime | None = datetime(2026, 3, 15, 14, 30, 0),
    items: list[NFCeItem] | None = None,
    payments: list[NFCePayment] | None = None,
    warnings: list[str] | None = None,
    missing_fields: list[str] | None = None,
    doc_provenance: dict[str, DataProvenance] | None = None,
    issuer_provenance: dict[str, DataProvenance] | None = None,
) -> NFCeDocument:
    resolved_items = (
        items
        if items is not None
        else [
            NFCeItem(
                description="ARROZ INTEGRAL 1KG",
                item_number=1,
                code="1001",
                ean="7890000000011",
                quantity=Decimal("1.046"),
                unit="KG",
                unit_price=Decimal("10.00"),
                total_price=Decimal("10.46"),
                discount_amount=Decimal("0.00"),
                field_provenance={
                    "description": DataProvenance.EXTRACTED_HTML,
                    "quantity": DataProvenance.EXTRACTED_HTML,
                    "total_price": DataProvenance.EXTRACTED_HTML,
                },
            ),
            NFCeItem(
                description="CAFE TORRADO 500G",
                item_number=2,
                code="1002",
                ean=None,
                quantity=Decimal("2"),
                unit="UN",
                unit_price=Decimal("18.72"),
                total_price=Decimal("37.44"),
                discount_amount=None,
                field_provenance={
                    "description": DataProvenance.EXTRACTED_HTML,
                    "ean": DataProvenance.ABSENT,
                },
            ),
        ]
    )
    resolved_payments = (
        payments
        if payments is not None
        else [
            NFCePayment(
                method="Cartão de Crédito",
                amount=total_amount,
                field_provenance={
                    "method": DataProvenance.EXTRACTED_HTML,
                    "amount": (
                        DataProvenance.EXTRACTED_HTML
                        if total_amount is not None
                        else DataProvenance.ABSENT
                    ),
                },
            )
        ]
    )
    return NFCeDocument(
        access_key=_key(doc_num),
        environment=NFCeEnvironment.PRODUCAO,
        qr_version="2.00",
        number=str(1000 + doc_num),
        series="1",
        issued_at=issued_at,
        authorization_protocol=f"143260000{doc_num:06d}",
        issuer=NFCeIssuer(
            name=issuer_name,
            cnpj=cnpj,
            ie=ie,
            address=address,
            field_provenance=issuer_provenance
            or {
                "name": (
                    DataProvenance.EXTRACTED_HTML
                    if issuer_name
                    else DataProvenance.ABSENT
                ),
                "cnpj": (
                    DataProvenance.EXTRACTED_HTML if cnpj else DataProvenance.ABSENT
                ),
            },
        ),
        items=resolved_items,
        declared_items_count=len(resolved_items),
        subtotal_amount=subtotal_amount,
        discount_amount=discount_amount,
        total_amount=total_amount,
        payments=resolved_payments,
        field_provenance=doc_provenance
        or {
            "access_key": DataProvenance.EXTRACTED_HTML,
            "total_amount": (
                DataProvenance.EXTRACTED_HTML
                if total_amount is not None
                else DataProvenance.ABSENT
            ),
        },
        missing_fields=missing_fields if missing_fields is not None else [],
        warnings=warnings if warnings is not None else [],
    )


def _make_stored_record(
    doc_num: int = 1,
    *,
    issuer_id: int | None = 1,
    issuer_name: str | None = "SUPERMERCADO EXEMPLO LTDA",
    cnpj: str | None = "12345678000199",
    total_amount: Decimal | None = Decimal("45.90"),
    status: NFCeConsultationStatus = NFCeConsultationStatus.SUCCESS,
    source_url: str | None = "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
    document: NFCeDocument | None = None,
) -> StoredNFCeRecord:
    doc = document or _make_document(
        doc_num,
        issuer_name=issuer_name,
        cnpj=cnpj,
        total_amount=total_amount,
    )
    return StoredNFCeRecord(
        document_id=doc_num,
        issuer_id=issuer_id,
        consultation_status=status,
        source_url=source_url,
        created_at=datetime(2026, 3, 15, 18, 0, 0, tzinfo=timezone.utc),
        document=doc,
    )


def _collect_texts(elements: Any) -> str:
    return "\n".join(str(getattr(el, "value", "")) for el in elements)


# ---------------------------------------------------------------------------
# 1. Arquitetura, restrições de importação e validação de argumentos
# ---------------------------------------------------------------------------


def test_views_module_respects_layer_isolation_and_forbids_float() -> None:
    views_path = Path(__file__).resolve().parents[1] / "src" / "interface" / "views.py"
    source = views_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(views_path))

    forbidden_roots = {"sqlite3", "requests", "cv2", "zxingcpp", "bs4"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            assert root not in forbidden_roots
        elif isinstance(node, ast.Assert):
            pytest.fail("views.py não deve utilizar 'assert' em código de produção.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "float", "views.py não deve converter valores para float."


def test_public_views_reject_invalid_arguments_with_type_error() -> None:
    with pytest.raises(TypeError, match="NFCeWorkflowService"):
        render_dashboard_view(object())  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="NFCeWorkflowService"):
        render_new_consultation_view("invalido")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="NFCeWorkflowService"):
        render_history_view(None)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="NFCeDocument"):
        render_nfce_details({"access_key": _key(1)})  # type: ignore[arg-type]


def test_views_do_not_capture_base_exception_like_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    monkeypatch.setattr(st, "header", lambda *a, **kw: None)
    monkeypatch.setattr(st, "caption", lambda *a, **kw: None)
    monkeypatch.setattr(
        "src.interface.views._render_access_key_lookup", lambda *a, **kw: None
    )

    wf = _make_workflow_mock()
    wf.list_history.side_effect = KeyboardInterrupt("interrupcao deliberada")

    with pytest.raises(KeyboardInterrupt):
        render_dashboard_view(wf)

    with pytest.raises(KeyboardInterrupt):
        render_history_view(wf)


# ---------------------------------------------------------------------------
# 2. Dashboard (render_dashboard_view)
# ---------------------------------------------------------------------------


def test_dashboard_empty_state(app_test_env: None) -> None:
    wf = _make_workflow_mock()
    wf.list_history.return_value = []

    at = AppTest.from_function(_dashboard_script, args=(wf,)).run()
    assert not at.exception

    wf.list_history.assert_called_once_with(
        limit=DASHBOARD_MAX_RECORDS + 1,
        offset=0,
    )
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total Gasto (confirmado)"] == "R$ 0,00"
    assert metrics["Notas Fiscais"] == "0"
    assert metrics["Itens Registrados"] == "0"
    assert metrics["Estabelecimentos"] == "0"
    assert metrics["Sem Total Confirmado"] == "0"

    assert len(at.warning) == 0
    assert len(at.dataframe) == 0
    assert "Nenhuma NFC-e cadastrada ainda" in _collect_texts(at.info)


def test_dashboard_populated_state_and_selection_opens_shared_details(
    app_test_env: None,
) -> None:
    rec1 = _make_stored_record(
        1,
        issuer_id=10,
        issuer_name="MERCADO ALFA",
        total_amount=Decimal("120.50"),
    )
    rec2 = _make_stored_record(
        2,
        issuer_id=20,
        issuer_name="PADARIA BETA",
        cnpj="98765432000188",
        total_amount=Decimal("30.25"),
    )
    wf = _make_workflow_mock()
    wf.list_history.return_value = [rec1, rec2]

    at = AppTest.from_function(_dashboard_script, args=(wf,)).run()
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total Gasto (confirmado)"] == "R$ 150,75"
    assert metrics["Notas Fiscais"] == "2"
    assert metrics["Itens Registrados"] == "4"
    assert metrics["Estabelecimentos"] == "2"
    assert metrics["Sem Total Confirmado"] == "0"
    assert len(at.warning) == 0
    assert len(at.dataframe) == 1

    recent_df = at.dataframe[0].value
    assert list(recent_df["Estabelecimento"]) == ["MERCADO ALFA", "PADARIA BETA"]
    assert list(recent_df["Valor Total"]) == ["R$ 120,50", "R$ 30,25"]

    at.selectbox(key="dashboard_selected_recent_label").set_value(rec2.document.access_key)
    at.button(key="dashboard_open_details_btn").click()
    at.run()
    assert not at.exception

    assert at.session_state[SESSION_SELECTED_ACCESS_KEY] == rec2.document.access_key
    for val in at.session_state.to_dict().values():
        assert not isinstance(val, NFCeWorkflowService)

    subheaders = _collect_texts(at.subheader)
    assert "Detalhes da NFC-e" in subheaders
    markdown_all = _collect_texts(at.markdown)
    assert "PADARIA BETA" in markdown_all
    assert "98.765.432/0001-88" in markdown_all


def test_dashboard_exact_1000_records_has_no_truncation_warning(
    app_test_env: None,
) -> None:
    records = [
        _make_stored_record(i, issuer_id=1, total_amount=Decimal("1.50"))
        for i in range(1, DASHBOARD_MAX_RECORDS + 1)
    ]
    wf = _make_workflow_mock()
    wf.list_history.return_value = records

    at = AppTest.from_function(_dashboard_script, args=(wf,)).run()
    assert not at.exception
    assert len(at.warning) == 0

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Notas Fiscais"] == "1000"
    assert metrics["Total Gasto (confirmado)"] == "R$ 1.500,00"
    assert len(at.dataframe[0].value) == DASHBOARD_RECENT_LIMIT


def test_dashboard_1001_records_shows_limited_sample_warning_and_caps_at_1000(
    app_test_env: None,
) -> None:
    records = [
        _make_stored_record(i, issuer_id=1, total_amount=Decimal("2.00"))
        for i in range(1, DASHBOARD_MAX_RECORDS + 1)
    ]
    records.append(
        _make_stored_record(
            DASHBOARD_MAX_RECORDS + 1,
            issuer_id=99,
            total_amount=Decimal("9999.99"),
        )
    )
    wf = _make_workflow_mock()
    wf.list_history.return_value = records

    at = AppTest.from_function(_dashboard_script, args=(wf,)).run()
    assert not at.exception

    warnings_text = _collect_texts(at.warning)
    assert "Amostra limitada" in warnings_text
    assert "1000 compras mais recentes" in warnings_text

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Notas Fiscais"] == "1000"
    assert metrics["Total Gasto (confirmado)"] == "R$ 2.000,00"
    assert metrics["Estabelecimentos"] == "1"


def test_dashboard_partial_values_and_missing_totals_never_become_zero(
    app_test_env: None,
) -> None:
    confirmed = _make_stored_record(1, total_amount=Decimal("55.40"))
    partial_doc = _make_document(
        2,
        total_amount=None,
        subtotal_amount=None,
        discount_amount=None,
        missing_fields=["total_amount"],
        doc_provenance={"total_amount": DataProvenance.ABSENT},
    )
    partial_rec = _make_stored_record(
        2,
        total_amount=None,
        status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        document=partial_doc,
    )

    wf = _make_workflow_mock()
    wf.list_history.return_value = [confirmed, partial_rec]

    at = AppTest.from_function(_dashboard_script, args=(wf,)).run()
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total Gasto (confirmado)"] == "R$ 55,40"
    assert metrics["Notas Fiscais"] == "2"
    assert metrics["Sem Total Confirmado"] == "1"

    info_text = _collect_texts(at.info)
    assert "não foram convertidos em zero" in info_text

    df = at.dataframe[0].value
    assert list(df["Valor Total"]) == ["R$ 55,40", "Não informado"]
    assert list(df["Situação"]) == ["Completa", "Extração parcial"]


def test_dashboard_history_failure_displays_safe_error(app_test_env: None) -> None:
    wf = _make_workflow_mock()
    wf.list_history.side_effect = RuntimeError("sqlite3://caminho/secreto/interno.db")

    at = AppTest.from_function(_dashboard_script, args=(wf,)).run()
    assert not at.exception
    assert len(at.error) == 1
    err_text = _collect_texts(at.error)
    assert "Não foi possível carregar o histórico" in err_text
    assert "secreto" not in err_text


# ---------------------------------------------------------------------------
# 3. Nova Consulta (render_new_consultation_view)
# ---------------------------------------------------------------------------


def test_new_consultation_valid_png_upload_requires_submit_and_allows_retry(
    app_test_env: None,
) -> None:
    rec = _make_stored_record(1)
    consultation = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=rec.document,
        source_url=rec.source_url,
    )
    wf = _make_workflow_mock()
    wf.process_from_image.return_value = NFCeWorkflowResult(
        status=NFCeWorkflowStatus.PERSISTED,
        consultation=consultation,
        storage=NFCeStorageOutcome(record=rec, already_exists=False),
    )

    at = AppTest.from_function(_new_consultation_script, args=(wf,)).run()
    assert not at.exception

    png_bytes = _synthetic_png()
    at.file_uploader(key="nfce_qr_file_uploader").upload(
        "cupom.png",
        png_bytes,
        mime_type="image/png",
    )
    # Rerun apenas com arquivo no widget, sem clicar no submit -> não processa
    at.run()
    assert not at.exception
    wf.process_from_image.assert_not_called()

    # Submissão explícita com arquivo -> processa 1 vez
    at.file_uploader(key="nfce_qr_file_uploader").upload(
        "cupom.png",
        png_bytes,
        mime_type="image/png",
    )
    at.button[0].click()
    at.run()
    assert not at.exception
    wf.process_from_image.assert_called_once_with(png_bytes)
    assert "NFC-e registrada com sucesso" in _collect_texts(at.success)
    assert "Detalhes da NFC-e" in _collect_texts(at.subheader)

    # Rerun comum sem nova submissão -> preserva resultado na sessão sem reexecutar workflow
    at.run()
    assert not at.exception
    assert wf.process_from_image.call_count == 1
    assert "NFC-e registrada com sucesso" in _collect_texts(at.success)

    # Nova tentativa deliberada com o mesmo arquivo -> permitida (sem bloqueio por hash)
    at.button[0].click()
    at.run()
    assert not at.exception
    assert wf.process_from_image.call_count == 2


def test_new_consultation_empty_upload_invalid_upload_and_oversized_file(
    app_test_env: None,
) -> None:
    wf = _make_workflow_mock()
    at = AppTest.from_function(_new_consultation_script, args=(wf,)).run()

    # 1) Submissão sem arquivo
    at.button[0].click()
    at.run()
    assert not at.exception
    assert "Selecione um arquivo de imagem" in _collect_texts(at.warning)
    wf.process_from_image.assert_not_called()

    # 2) Conteúdo inválido disfarçado de PNG
    at.file_uploader(key="nfce_qr_file_uploader").upload(
        "falso.png",
        b"texto puro invalido",
        mime_type="image/png",
    )
    at.button[0].click()
    at.run()
    assert not at.exception
    assert len(at.error) == 1
    wf.process_from_image.assert_not_called()

    # 3) Arquivo acima do limite de 10 MiB
    oversized_png = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (MAX_UPLOAD_BYTES + 1))
    at.file_uploader(key="nfce_qr_file_uploader").upload(
        "gigante.png",
        oversized_png,
        mime_type="image/png",
    )
    at.button[0].click()
    at.run()
    assert not at.exception
    assert "10 MiB" in _collect_texts(at.error)
    wf.process_from_image.assert_not_called()


def test_new_consultation_empty_url_and_submitted_url_with_rerun_stability(
    app_test_env: None,
) -> None:
    rec = _make_stored_record(3)
    consultation = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=rec.document,
        source_url=rec.source_url,
    )
    wf = _make_workflow_mock()
    wf.process_from_url.return_value = NFCeWorkflowResult(
        status=NFCeWorkflowStatus.PERSISTED,
        consultation=consultation,
        storage=NFCeStorageOutcome(record=rec, already_exists=False),
    )

    at = AppTest.from_function(_new_consultation_script, args=(wf,)).run()

    # URL apenas com espaços -> aviso local, sem acionar workflow
    at.text_input(key="nfce_qr_url_input").set_value("   ")
    at.button[1].click()
    at.run()
    assert not at.exception
    assert "Informe a URL do QR Code" in _collect_texts(at.warning)
    wf.process_from_url.assert_not_called()

    # URL submetida -> chama workflow com URL sanitizada de espaços extremos
    target_url = "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=43260100000000000000650010000000031000000030|2|1|1|ABCDEF"
    at.text_input(key="nfce_qr_url_input").set_value(f"  {target_url}  ")
    at.button[1].click()
    at.run()
    assert not at.exception
    wf.process_from_url.assert_called_once_with(target_url)
    assert "NFC-e registrada com sucesso" in _collect_texts(at.success)

    # Rerun sem submissão -> não reprocessa
    at.run()
    assert wf.process_from_url.call_count == 1
    assert isinstance(at.session_state[SESSION_LAST_WORKFLOW_RESULT], NFCeWorkflowResult)

    # Nova submissão deliberada -> reprocessa normalmente
    at.button[1].click()
    at.run()
    assert wf.process_from_url.call_count == 2


@pytest.mark.parametrize(
    ("wf_status", "expected_banner_attr", "expected_title_snippet"),
    [
        (NFCeWorkflowStatus.PERSISTED, "success", "NFC-e registrada com sucesso"),
        (
            NFCeWorkflowStatus.PARTIALLY_PERSISTED,
            "warning",
            "NFC-e registrada com extração parcial",
        ),
        (
            NFCeWorkflowStatus.ALREADY_EXISTS,
            "info",
            "NFC-e já cadastrada no histórico",
        ),
        (
            NFCeWorkflowStatus.CONSULTATION_FAILED,
            "error",
            "Não foi possível concluir a consulta da NFC-e",
        ),
        (
            NFCeWorkflowStatus.PERSISTENCE_FAILED,
            "warning",
            "Consulta concluída, mas não foi possível salvar no histórico",
        ),
        (
            NFCeWorkflowStatus.UNEXPECTED_ERROR,
            "error",
            "Erro inesperado ao processar a NFC-e",
        ),
    ],
)
def test_new_consultation_renders_all_six_workflow_statuses_distinctly(
    app_test_env: None,
    wf_status: NFCeWorkflowStatus,
    expected_banner_attr: str,
    expected_title_snippet: str,
) -> None:
    doc = _make_document(7)
    rec = _make_stored_record(
        7,
        status=(
            NFCeConsultationStatus.PARTIAL_SUCCESS
            if wf_status is NFCeWorkflowStatus.PARTIALLY_PERSISTED
            else NFCeConsultationStatus.SUCCESS
        ),
        document=doc,
    )

    if wf_status is NFCeWorkflowStatus.PERSISTED:
        result = NFCeWorkflowResult(
            status=wf_status,
            consultation=NFCeConsultationResult(
                success=True,
                status=NFCeConsultationStatus.SUCCESS,
                document=doc,
            ),
            storage=NFCeStorageOutcome(record=rec, already_exists=False),
        )
    elif wf_status is NFCeWorkflowStatus.PARTIALLY_PERSISTED:
        result = NFCeWorkflowResult(
            status=wf_status,
            consultation=NFCeConsultationResult(
                success=True,
                status=NFCeConsultationStatus.PARTIAL_SUCCESS,
                document=doc,
            ),
            storage=NFCeStorageOutcome(record=rec, already_exists=False),
        )
    elif wf_status is NFCeWorkflowStatus.ALREADY_EXISTS:
        result = NFCeWorkflowResult(
            status=wf_status,
            consultation=NFCeConsultationResult(
                success=True,
                status=NFCeConsultationStatus.SUCCESS,
                document=doc,
            ),
            storage=NFCeStorageOutcome(record=rec, already_exists=True),
        )
    elif wf_status is NFCeWorkflowStatus.CONSULTATION_FAILED:
        result = NFCeWorkflowResult(
            status=wf_status,
            consultation=NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.NOT_FOUND,
                document=None,
                error_message="A NFC-e consultada não foi encontrada.",
            ),
            storage=None,
            error_message="A NFC-e consultada não foi encontrada.",
        )
    elif wf_status is NFCeWorkflowStatus.PERSISTENCE_FAILED:
        result = NFCeWorkflowResult(
            status=wf_status,
            consultation=NFCeConsultationResult(
                success=True,
                status=NFCeConsultationStatus.SUCCESS,
                document=doc,
                source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
            ),
            storage=None,
            error_message="Conflito cadastral detectado para o emitente.",
        )
    else:
        result = NFCeWorkflowResult(
            status=NFCeWorkflowStatus.UNEXPECTED_ERROR,
            consultation=None,
            storage=None,
            error_message="Erro interno inesperado ao processar a NFC-e.",
        )

    wf = _make_workflow_mock()
    wf.process_from_url.return_value = result

    at = AppTest.from_function(_new_consultation_script, args=(wf,)).run()
    at.text_input(key="nfce_qr_url_input").set_value("https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=1")
    at.button[1].click()
    at.run()
    assert not at.exception

    banners = getattr(at, expected_banner_attr)
    assert expected_title_snippet in _collect_texts(banners)

    if wf_status is NFCeWorkflowStatus.PERSISTENCE_FAILED:
        # Documento disponível na consulta DEVE ser exibido, mas com aviso explícito de que NÃO foi salvo
        assert len(at.success) == 0
        assert "NÃO foi salvo no histórico local" in _collect_texts(at.info)
        assert "Conflito cadastral detectado" in _collect_texts(at.error)
        assert "Detalhes da NFC-e" in _collect_texts(at.subheader)
        assert "ARROZ INTEGRAL 1KG" in str(at.dataframe[0].value.to_dict())
    elif wf_status in {
        NFCeWorkflowStatus.CONSULTATION_FAILED,
        NFCeWorkflowStatus.UNEXPECTED_ERROR,
    }:
        assert len(at.success) == 0
        assert "Detalhes da NFC-e" not in _collect_texts(at.subheader)


def test_new_consultation_handles_unexpected_runtime_exception_from_service(
    app_test_env: None,
) -> None:
    wf = _make_workflow_mock()
    wf.process_from_url.side_effect = RuntimeError("detalhe sensivel inesperado")

    at = AppTest.from_function(_new_consultation_script, args=(wf,)).run()
    at.text_input(key="nfce_qr_url_input").set_value("https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=1")
    at.button[1].click()
    at.run()
    assert not at.exception

    err_text = _collect_texts(at.error)
    assert "Erro inesperado ao processar a NFC-e" in err_text
    assert "detalhe sensivel" not in err_text


# ---------------------------------------------------------------------------
# 4. Detalhamento Compartilhado (render_nfce_details)
# ---------------------------------------------------------------------------


def test_details_complete_document_sanitizes_source_url_and_formats_decimals(
    app_test_env: None,
) -> None:
    doc = _make_document(
        10,
        warnings=["Divergência menor em campo secundário."],
        missing_fields=["items[1].ean"],
    )
    unsanitized_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        "?p=43260100000000000000650010000000101000000100|2|1|1|SEGREDO_HASH"
    )

    at = AppTest.from_function(
        _details_script,
        args=(doc, NFCeConsultationStatus.SUCCESS, unsanitized_url),
    ).run()
    assert not at.exception

    md_text = _collect_texts(at.markdown)
    assert "SUPERMERCADO EXEMPLO LTDA" in md_text
    assert "12.345.678/0001-99" in md_text
    assert "0960000001" in md_text
    assert "AV CENTRAL, 100, PORTO ALEGRE, RS" in md_text
    assert "1010 / 1" in md_text
    assert "15/03/2026 14:30:00" in md_text
    assert "Produção" in md_text
    assert "143260000000010" in md_text

    # URL sanitizada: preserva host/path, remove query string sensível
    assert "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx" in md_text
    assert "SEGREDO_HASH" not in md_text
    assert "items[1].ean" in md_text

    # Aviso não absolutista sobre autenticidade fiscal
    assert "não constituem certificação jurídica" in _collect_texts(at.caption)

    # Chave de acesso formatada em 11 blocos de 4 dígitos
    code_text = _collect_texts(at.code)
    assert "4326 0100 0000 0000 0000 6500" in code_text

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Valor Total"] == "R$ 45,90"
    assert metrics["Subtotal"] == "R$ 47,90"
    assert metrics["Desconto"] == "R$ 2,00"
    assert metrics["Itens (Extraídos / Declarados)"] == "2 / 2"

    items_df = at.dataframe[0].value
    assert list(items_df["Quantidade"]) == ["1,046", "2"]
    assert list(items_df["EAN/GTIN"]) == ["7890000000011", "Não informado"]
    assert list(items_df["Desconto"]) == ["R$ 0,00", "Não informado"]

    payments_df = at.dataframe[1].value
    assert list(payments_df["Forma de Pagamento"]) == ["Cartão de Crédito"]
    assert list(payments_df["Valor"]) == ["R$ 45,90"]

    assert "Divergência menor em campo secundário." in _collect_texts(at.warning)


def test_details_missing_and_unconfirmed_fields_distinguished_never_zero(
    app_test_env: None,
) -> None:
    sparse_doc = NFCeDocument(
        access_key=_key(88),
        environment=NFCeEnvironment.HOMOLOGACAO,
        qr_version=None,
        number=None,
        series=None,
        issued_at=None,
        authorization_protocol=None,
        issuer=NFCeIssuer(
            name=None,
            cnpj=None,
            ie=None,
            address=None,
            field_provenance={
                "name": DataProvenance.ABSENT,
                "cnpj": DataProvenance.UNCONFIRMED,
            },
        ),
        items=[],
        declared_items_count=None,
        subtotal_amount=None,
        discount_amount=None,
        total_amount=None,
        payments=[],
        field_provenance={
            "access_key": DataProvenance.EXTRACTED_QR,
            "environment": DataProvenance.UNCONFIRMED,
            "total_amount": DataProvenance.UNCONFIRMED,
            "subtotal_amount": DataProvenance.ABSENT,
            "discount_amount": DataProvenance.ABSENT,
        },
        missing_fields=["issuer.name", "items", "total_amount"],
        warnings=[],
    )

    at = AppTest.from_function(
        _details_script,
        args=(sparse_doc, NFCeConsultationStatus.PARTIAL_SUCCESS, None),
    ).run()
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Valor Total"] == "Não confirmado (inválido)"
    assert metrics["Subtotal"] == "Não informado"
    assert metrics["Desconto"] == "Não informado"
    assert metrics["Itens (Extraídos / Declarados)"] == "0 / Não informada"

    md_text = _collect_texts(at.markdown)
    assert "**Razão Social / Nome:** Não informado" in md_text
    assert "**CNPJ:** Não confirmado (inválido)" in md_text
    assert "**Inscrição Estadual:** Não informada" in md_text
    assert "**Ambiente:** Homologação (não confirmado)" in md_text

    assert "Nenhum item válido foi extraído" in _collect_texts(at.warning)
    assert "Nenhuma forma de pagamento informada" in _collect_texts(at.info)

    # Tabela de proveniência presente dentro do expander
    assert len(at.dataframe) == 1
    prov_df = at.dataframe[0].value
    classifications = set(prov_df["Classificação"])
    assert "Confirmado (QR Code)" in classifications
    assert "Não informado" in classifications
    assert "Não confirmado / inconsistente" in classifications


# ---------------------------------------------------------------------------
# 5. Histórico (render_history_view)
# ---------------------------------------------------------------------------


def test_history_empty_state_and_temporal_policy_notice(app_test_env: None) -> None:
    wf = _make_workflow_mock()
    wf.list_history.return_value = []

    at = AppTest.from_function(_history_script, args=(wf,)).run()
    assert not at.exception

    assert "Nenhuma NFC-e encontrada" in _collect_texts(at.info)
    captions_text = _collect_texts(at.caption)
    assert "filtragem universal por intervalo de datas permanece desabilitada" in captions_text


def test_history_pagination_next_and_previous_page(app_test_env: None) -> None:
    all_records = [
        _make_stored_record(i, issuer_id=1, total_amount=Decimal(f"{i}.00"))
        for i in range(1, HISTORY_PAGE_SIZE + 6)
    ]

    def _fake_list_history(
        *,
        issuer_id: int | None = None,
        issued_from: datetime | None = None,
        issued_to: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[StoredNFCeRecord]:
        filtered = [
            r for r in all_records if issuer_id is None or r.issuer_id == issuer_id
        ]
        return filtered[offset : offset + limit]

    wf = _make_workflow_mock()
    wf.list_history.side_effect = _fake_list_history

    at = AppTest.from_function(_history_script, args=(wf,)).run()
    assert not at.exception

    assert at.session_state[SESSION_HISTORY_PAGE] == 0 if SESSION_HISTORY_PAGE in at.session_state else True
    assert "**Página 1** (exibindo 20 nota(s))" in _collect_texts(at.markdown)
    assert at.button(key="history_prev_page_btn").disabled is True
    assert at.button(key="history_next_page_btn").disabled is False
    assert len(at.dataframe[0].value) == HISTORY_PAGE_SIZE

    # Avança para página 2
    at.button(key="history_next_page_btn").click()
    at.run()
    assert not at.exception

    assert at.session_state[SESSION_HISTORY_PAGE] == 1
    assert "**Página 2** (exibindo 5 nota(s))" in _collect_texts(at.markdown)
    assert at.button(key="history_prev_page_btn").disabled is False
    assert at.button(key="history_next_page_btn").disabled is True
    assert len(at.dataframe[0].value) == 5

    # Retorna para página 1
    at.button(key="history_prev_page_btn").click()
    at.run()
    assert not at.exception

    assert at.session_state[SESSION_HISTORY_PAGE] == 0
    assert "**Página 1** (exibindo 20 nota(s))" in _collect_texts(at.markdown)


def test_history_issuer_filter_and_filter_change_resets_pagination(
    app_test_env: None,
) -> None:
    issuer1_records = [
        _make_stored_record(i, issuer_id=1, issuer_name="MERCADO UM")
        for i in range(1, HISTORY_PAGE_SIZE + 4)
    ]
    issuer2_records = [
        _make_stored_record(
            100,
            issuer_id=2,
            issuer_name="FARMACIA DOIS",
            cnpj="11222333000144",
        )
    ]
    all_records = issuer1_records + issuer2_records

    def _fake_list_history(
        *,
        issuer_id: int | None = None,
        issued_from: datetime | None = None,
        issued_to: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[StoredNFCeRecord]:
        filtered = [
            r for r in all_records if issuer_id is None or r.issuer_id == issuer_id
        ]
        return filtered[offset : offset + limit]

    wf = _make_workflow_mock()
    wf.list_history.side_effect = _fake_list_history

    at = AppTest.from_function(_history_script, args=(wf,)).run()
    assert not at.exception

    issuer_select = at.selectbox(key="history_issuer_selectbox")
    assert issuer_select.options == [
        "Todos os estabelecimentos",
        "FARMACIA DOIS (ID #2)",
        "MERCADO UM (ID #1)",
    ]

    # Avança para página 2 na listagem geral
    at.button(key="history_next_page_btn").click()
    at.run()
    assert at.session_state[SESSION_HISTORY_PAGE] == 1

    # Troca filtro de estabelecimento -> deve resetar página para 0 imediatamente
    at.selectbox(key="history_issuer_selectbox").set_value("FARMACIA DOIS (ID #2)")
    at.run()
    assert not at.exception

    assert at.session_state[SESSION_HISTORY_ISSUER_FILTER] == 2
    assert at.session_state[SESSION_HISTORY_PAGE] == 0
    assert "**Página 1** (exibindo 1 nota(s))" in _collect_texts(at.markdown)
    df = at.dataframe[0].value
    assert list(df["Estabelecimento"]) == ["FARMACIA DOIS"]


def test_history_access_key_search_found_nonexistent_invalid_and_row_selection(
    app_test_env: None,
) -> None:
    rec1 = _make_stored_record(1, issuer_id=1, issuer_name="LOJA PAGINA")
    rec_hidden = _make_stored_record(99, issuer_id=2, issuer_name="LOJA BUSCA DIRETA")

    wf = _make_workflow_mock()
    wf.list_history.return_value = [rec1]
    wf.get_stored_by_access_key.side_effect = lambda k: (
        rec_hidden if k == rec_hidden.document.access_key else None
    )

    at = AppTest.from_function(_history_script, args=(wf,)).run()
    assert not at.exception

    # 1) Chave malformada -> aviso local, sem consultar workflow
    at.text_input(key="history_access_key_input").set_value("12345-chave-curta")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert "exatamente 44 dígitos" in _collect_texts(at.warning)
    wf.get_stored_by_access_key.assert_not_called()

    # 2) Chave de 44 dígitos inexistente -> mensagem informativa
    missing_key = _key(555)
    at.text_input(key="history_access_key_input").set_value(missing_key)
    at.button[0].click()
    at.run()
    assert not at.exception
    wf.get_stored_by_access_key.assert_called_once_with(missing_key)
    assert "Nenhuma NFC-e encontrada no histórico para a chave informada." in _collect_texts(at.info)

    # 3) Chave existente (inclusive digitada com espaços em blocos) -> abre detalhamento compartilhado
    spaced_key = " ".join(
        rec_hidden.document.access_key[i : i + 4] for i in range(0, 44, 4)
    )
    at.text_input(key="history_access_key_input").set_value(spaced_key)
    at.button[0].click()
    at.run()
    assert not at.exception
    assert "Detalhes da NFC-e" in _collect_texts(at.subheader)
    assert "LOJA BUSCA DIRETA" in _collect_texts(at.markdown)

    # 4) Seleção direta de registro listado na página
    at.selectbox(key="history_selected_record_label").set_value(rec1.document.access_key)
    at.button(key="history_open_details_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state[SESSION_SELECTED_ACCESS_KEY] == rec1.document.access_key
    assert "LOJA PAGINA" in _collect_texts(at.markdown)


# ---------------------------------------------------------------------------
# 6. Integração da Categorização na UI (Subetapa 4.3.4-B)
# ---------------------------------------------------------------------------


def test_new_consultation_categorizes_on_persisted_skips_already_exists_and_handles_failure(
    app_test_env: None,
) -> None:
    from src.models.product_categorization import (
        CategorizationMethod,
        CategorizationStatus,
        ConfidenceLevel,
        ProductCategorizationResult,
        ProductCategory,
    )
    from src.repositories.product_categorization_repository import (
        StoredItemCategorization,
        StoredItemRef,
    )
    from src.services.categorization_workflow_service import (
        NFCeCategorizationWorkflowService,
    )

    rec = _make_stored_record(10)
    consultation = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=rec.document,
        source_url=rec.source_url,
    )
    wf = _make_workflow_mock()
    cat_wf: MagicMock = create_autospec(NFCeCategorizationWorkflowService, instance=True)

    stored_cat = StoredItemCategorization(
        categorization_id=1,
        item_id=101,
        document_id=rec.document_id,
        result=ProductCategorizationResult(
            category=ProductCategory.CEREAIS_E_GRAOS,
            status=CategorizationStatus.CLASSIFIED,
            method=CategorizationMethod.DETERMINISTIC_RULE,
            confidence=ConfidenceLevel.HIGH,
            justification="Regra ARROZ.",
            classifier_version="deterministic-rules-v1",
        ),
        created_at=datetime(2026, 3, 15, 18, 0, 0, tzinfo=timezone.utc),
        updated_at=datetime(2026, 3, 15, 18, 0, 0, tzinfo=timezone.utc),
    )
    cat_wf.get_document_categorizations.return_value = [
        (StoredItemRef(item_id=101, document_id=rec.document_id, item=rec.document.items[0]), stored_cat)
    ]

    # 1) PERSISTED -> chama categorize_document(document_id)
    wf.process_from_url.return_value = NFCeWorkflowResult(
        status=NFCeWorkflowStatus.PERSISTED,
        consultation=consultation,
        storage=NFCeStorageOutcome(record=rec, already_exists=False),
    )
    at = AppTest.from_function(_new_consultation_script, args=(wf, cat_wf)).run()
    at.text_input(key="nfce_qr_url_input").set_value("https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=1")
    at.button[1].click()
    at.run()
    assert not at.exception
    cat_wf.categorize_document.assert_called_once_with(rec.document_id)
    assert "Cereais e grãos" in str(at.dataframe[0].value.to_dict())

    # Rerun comum não reexecuta categorize_document
    at.run()
    assert cat_wf.categorize_document.call_count == 1

    # 2) ALREADY_EXISTS -> NÃO executa categorização automática
    cat_wf.categorize_document.reset_mock()
    wf.process_from_url.return_value = NFCeWorkflowResult(
        status=NFCeWorkflowStatus.ALREADY_EXISTS,
        consultation=consultation,
        storage=NFCeStorageOutcome(record=rec, already_exists=True),
    )
    at.button[1].click()
    at.run()
    cat_wf.categorize_document.assert_not_called()

    # 3) Falha na categorização exibe aviso controlado sem ocultar a NFC-e salva
    cat_wf.categorize_document.side_effect = RuntimeError("falha interna")
    wf.process_from_url.return_value = NFCeWorkflowResult(
        status=NFCeWorkflowStatus.PARTIALLY_PERSISTED,
        consultation=NFCeConsultationResult(
            success=True,
            status=NFCeConsultationStatus.PARTIAL_SUCCESS,
            document=rec.document,
        ),
        storage=NFCeStorageOutcome(record=rec, already_exists=False),
    )
    at.button[1].click()
    at.run()
    assert not at.exception
    assert "não foi possível concluir a categorização" in _collect_texts(at.warning)
    assert "Detalhes da NFC-e" in _collect_texts(at.subheader)


def test_dashboard_displays_category_aggregation_readonly_without_calling_categorize(
    app_test_env: None,
) -> None:
    from src.models.product_categorization import (
        CategorizationMethod,
        CategorizationStatus,
        ConfidenceLevel,
        ProductCategorizationResult,
        ProductCategory,
    )
    from src.services.categorization_workflow_service import (
        NFCeCategorizationWorkflowService,
    )

    rec = _make_stored_record(1, total_amount=Decimal("45.90"))
    wf = _make_workflow_mock()
    wf.list_history.return_value = [rec]

    cat_wf: MagicMock = create_autospec(NFCeCategorizationWorkflowService, instance=True)
    cat_wf.list_entries_for_aggregation.return_value = [
        (
            rec.document.items[0],
            ProductCategorizationResult(
                category=ProductCategory.CEREAIS_E_GRAOS,
                status=CategorizationStatus.CLASSIFIED,
                method=CategorizationMethod.DETERMINISTIC_RULE,
                confidence=ConfidenceLevel.HIGH,
                justification="Regra ARROZ.",
                classifier_version="v1",
            ),
        ),
        (
            rec.document.items[1],
            ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.FALLBACK_UNAVAILABLE,
                method=CategorizationMethod.NONE,
                confidence=ConfidenceLevel.LOW,
                justification="API indisponível.",
                classifier_version="v1",
            ),
        ),
    ]

    at = AppTest.from_function(_dashboard_script, args=(wf, cat_wf)).run()
    assert not at.exception

    cat_wf.categorize_document.assert_not_called()
    cat_wf.list_entries_for_aggregation.assert_called_once_with([rec.document_id])
    assert "Gastos por Categoria" in _collect_texts(at.subheader)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total Classificado"] == "R$ 10,46"
    assert metrics["Classificação Indisponível"] == "1"


def test_dashboard_analytics_tabs_budget_form_and_isolated_failures(
    app_test_env: None,
) -> None:
    from datetime import datetime, timezone
    from decimal import Decimal
    from unittest.mock import MagicMock

    from src.interface.bootstrap import DashboardAnalyticsServices
    from src.models.budget import BudgetDefinition, BudgetStatus
    from src.models.financial_analysis import FinancialAnalysisResult, FinancialOverview
    from src.models.product_analysis import ProductAnalysisResult
    from src.models.temporal_analysis import TemporalAnalysisResult, TimeGranularity, TrendDirection
    from src.services.budget_service import BudgetService
    from src.services.financial_analysis_service import FinancialAnalysisService
    from src.services.product_analysis_service import ProductAnalysisService
    from src.services.temporal_analysis_service import TemporalAnalysisService

    wf = _make_workflow_mock()
    wf.list_history.return_value = [_make_stored_record(1, total_amount=Decimal("100.00"))]

    fin_svc = MagicMock(spec=FinancialAnalysisService)
    fin_svc.analyze_period.return_value = FinancialAnalysisResult(
        overview=FinancialOverview(1, 1, 0, Decimal("100.00"), Decimal("100.00")),
        total_classified_amount=Decimal("0.00"),
        category_shares=(),
        ambiguous_amount=Decimal("0.00"),
        unclassified_amount=Decimal("0.00"),
        fallback_unavailable_amount=Decimal("0.00"),
        uncategorized_amount=Decimal("0.00"),
        classified_confirmed_price_count=0,
        classified_unconfirmed_price_count=0,
        ambiguous_confirmed_price_count=0,
        ambiguous_unconfirmed_price_count=0,
        unclassified_confirmed_price_count=0,
        unclassified_unconfirmed_price_count=0,
        fallback_unavailable_confirmed_price_count=0,
        fallback_unavailable_unconfirmed_price_count=0,
        uncategorized_confirmed_price_count=0,
        uncategorized_unconfirmed_price_count=0,
    )
    prod_svc = MagicMock(spec=ProductAnalysisService)
    prod_svc.analyze_products.side_effect = RuntimeError("Falha isolada produtos")

    temp_svc = MagicMock(spec=TemporalAnalysisService)
    temp_svc.analyze_series.return_value = TemporalAnalysisResult(
        granularity=TimeGranularity.MONTHLY,
        points=(),
        trend=TrendDirection.INSUFFICIENT_DATA,
        documents_without_date_count=0,
        without_date_confirmed_amount=Decimal("0.00"),
        without_date_unconfirmed_amount_count=0,
        issuers_breakdown=(),
    )
    temp_svc.compare_periods.side_effect = RuntimeError("Sem comparação")

    budget_svc = MagicMock(spec=BudgetService)
    budget_def = BudgetDefinition(
        budget_id=1,
        year=2026,
        month=12,
        category=None,
        amount_limit=Decimal("50.00"),
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    budget_svc.get_budget_status.return_value = BudgetStatus(
        budget=budget_def,
        spent_amount=Decimal("100.00"),
        remaining_amount=Decimal("-50.00"),
        consumed_percentage=Decimal("200.00"),
        is_exceeded=True,
        confirmed_documents_count=1,
        unconfirmed_documents_count=0,
    )

    analytics = DashboardAnalyticsServices(
        financial_service=fin_svc,
        product_service=prod_svc,
        temporal_service=temp_svc,
        budget_service=budget_svc,
    )

    def _run_dashboard(wf_arg: object, analytics_arg: object) -> None:
        from src.interface.views import render_dashboard_view

        render_dashboard_view(wf_arg, analytics_services=analytics_arg)  # type: ignore[arg-type]

    at = AppTest.from_function(_run_dashboard, args=(wf, analytics)).run(timeout=15)
    assert not at.exception
    # Falha isolada em produtos gera warning, mas não impede orçamento excedido
    assert any("Não foi possível carregar a análise de produtos" in w.value for w in at.warning)
    assert any("orçamento definido para este período foi excedido" in e.value for e in at.error)


def test_dashboard_budget_form_persists_updates_and_rejects_invalid_with_real_sqlite(
    app_test_env: None,
    tmp_path: Path,
) -> None:
    from datetime import datetime, timezone
    from decimal import Decimal

    from src.interface.bootstrap import DashboardAnalyticsServices
    from src.repositories.budget_repository import BudgetRepository
    from src.repositories.database import DatabaseManager
    from src.services.budget_service import BudgetService
    from src.services.product_analysis_service import ProductAnalysisService
    from src.services.temporal_analysis_service import TemporalAnalysisService

    db_path = tmp_path / "budget_apptest.db"
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    wf = _make_workflow_mock()
    wf.list_history.return_value = [_make_stored_record(1, total_amount=Decimal("100.00"))]

    budget_svc = BudgetService(mgr, wf)
    analytics = DashboardAnalyticsServices(
        financial_service=None,
        product_service=ProductAnalysisService(wf),
        temporal_service=TemporalAnalysisService(wf),
        budget_service=budget_svc,
    )

    now_utc = datetime.now(timezone.utc)

    def _run_dashboard(wf_arg: object, analytics_arg: object) -> None:
        from src.interface.views import render_dashboard_view

        render_dashboard_view(wf_arg, analytics_services=analytics_arg)  # type: ignore[arg-type]

    # 1) Renderização inicial não grava orçamento
    at = AppTest.from_function(_run_dashboard, args=(wf, analytics)).run(timeout=15)
    assert not at.exception
    assert budget_svc.get_budget(year=now_utc.year, month=now_utc.month) is None

    # 2) Envio explícito cria orçamento no SQLite temporário
    at.text_input(key="budget_limit_input").set_value("1500.00")
    at.button(key="FormSubmitter:budget_upsert_form-Salvar orçamento").click().run(timeout=15)
    assert not at.exception
    created = budget_svc.get_budget(year=now_utc.year, month=now_utc.month)
    assert created is not None
    assert created.amount_limit == Decimal("1500.00")
    assert any("Orçamento mensal salvo com sucesso" in s.value for s in at.success)

    # 3) Atualização do mesmo mês sem duplicação
    at.text_input(key="budget_limit_input").set_value("2000.00")
    at.button(key="FormSubmitter:budget_upsert_form-Salvar orçamento").click().run(timeout=15)
    assert not at.exception
    updated = budget_svc.get_budget(year=now_utc.year, month=now_utc.month)
    assert updated is not None
    assert updated.amount_limit == Decimal("2000.00")
    with mgr.connection() as conn:
        assert len(BudgetRepository(conn).list_budgets_for_month(year=now_utc.year, month=now_utc.month)) == 1

    # 4) Envio inválido não sobrescreve nem persiste
    at.text_input(key="budget_limit_input").set_value("0")
    at.button(key="FormSubmitter:budget_upsert_form-Salvar orçamento").click().run(timeout=15)
    assert any("Valor de orçamento inválido" in e.value for e in at.error)
    after_invalid = budget_svc.get_budget(year=now_utc.year, month=now_utc.month)
    assert after_invalid is not None
    assert after_invalid.amount_limit == Decimal("2000.00")


def test_dashboard_nutrition_tab_renders_with_sqlite_cache(
    app_test_env: None,
    tmp_path: Path,
) -> None:
    from datetime import datetime, timezone
    from decimal import Decimal
    from unittest.mock import MagicMock

    from src.interface.bootstrap import DashboardAnalyticsServices
    from src.models.nfce_document import NFCeItem
    from src.models.nutrition import (
        NutritionMatchStatus,
        NutritionProfile,
        NutritionReferenceBasis,
        NutritionSource,
    )
    from src.models.product_categorization import (
        CategorizationMethod,
        CategorizationStatus,
        ConfidenceLevel,
        ProductCategorizationResult,
        ProductCategory,
    )
    from src.repositories.database import DatabaseManager
    from src.repositories.nutrition_repository import NutritionRepository
    from src.services.budget_service import BudgetService
    from src.services.categorization_workflow_service import NFCeCategorizationWorkflowService
    from src.services.nutrition_analysis_service import NutritionAnalysisService
    from src.services.product_analysis_service import ProductAnalysisService
    from src.services.temporal_analysis_service import TemporalAnalysisService

    db_path = tmp_path / "nutrition_tab.db"
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    with mgr.transaction() as conn:
        NutritionRepository(conn).upsert(
            NutritionProfile(
                canonical_key="gtin:7891000100103",
                source=NutritionSource.OPEN_FOOD_FACTS,
                source_product_id="7891000100103",
                match_method="gtin_exact",
                status=NutritionMatchStatus.MATCHED,
                source_version="v3",
                nova_group=4,
                nutriscore_grade="D",
                reference_basis=NutritionReferenceBasis.PER_100G,
                nutriments=(("sugars_g", Decimal("10.0")),),
                fetched_at=now,
                updated_at=now,
            )
        )

    wf = _make_workflow_mock()
    wf.list_history.return_value = [_make_stored_record(1, total_amount=Decimal("20.00"))]

    cwf = MagicMock(spec=NFCeCategorizationWorkflowService)
    cwf.list_entries_for_aggregation.return_value = [
        (
            NFCeItem(
                description="BISCOITO",
                ean="7891000100103",
                quantity=Decimal("200"),
                unit="G",
                total_price=Decimal("20.00"),
            ),
            ProductCategorizationResult(
                category=ProductCategory.PRODUTOS_INDUSTRIALIZADOS,
                status=CategorizationStatus.CLASSIFIED,
                method=CategorizationMethod.DETERMINISTIC_RULE,
                confidence=ConfidenceLevel.HIGH,
                justification="Regra",
                classifier_version="1.0.0",
            ),
        )
    ]

    analytics = DashboardAnalyticsServices(
        financial_service=None,
        product_service=ProductAnalysisService(wf),
        temporal_service=TemporalAnalysisService(wf),
        budget_service=BudgetService(mgr, wf),
        nutrition_service=NutritionAnalysisService(),
        nutrition_db_manager=mgr,
    )

    def _run_dashboard(wf_arg: object, cwf_arg: object, analytics_arg: object) -> None:
        from src.interface.views import render_dashboard_view

        render_dashboard_view(
            wf_arg,  # type: ignore[arg-type]
            categorization_workflow=cwf_arg,  # type: ignore[arg-type]
            analytics_services=analytics_arg,  # type: ignore[arg-type]
        )

    at = AppTest.from_function(_run_dashboard, args=(wf, cwf, analytics)).run(timeout=15)
    assert not at.exception
    assert any("disponibilidade de informações nutricionais" in c.value for c in at.caption)


def test_dashboard_empty_db_renders_all_five_tabs_and_allows_budget(
    app_test_env: None,
    tmp_path: Path,
) -> None:
    from datetime import datetime, timezone
    from decimal import Decimal
    from unittest.mock import MagicMock

    from src.interface.bootstrap import DashboardAnalyticsServices
    from src.repositories.database import DatabaseManager
    from src.services.budget_service import BudgetService
    from src.services.categorization_workflow_service import NFCeCategorizationWorkflowService
    from src.services.nutrition_analysis_service import NutritionAnalysisService
    from src.services.product_analysis_service import ProductAnalysisService
    from src.services.temporal_analysis_service import TemporalAnalysisService

    db_path = tmp_path / "empty_tabs.db"
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    wf = _make_workflow_mock()
    wf.list_history.return_value = []
    cwf = MagicMock(spec=NFCeCategorizationWorkflowService)
    cwf.list_entries_for_aggregation.return_value = []

    budget_svc = BudgetService(mgr, wf)
    analytics = DashboardAnalyticsServices(
        financial_service=None,
        product_service=ProductAnalysisService(wf),
        temporal_service=TemporalAnalysisService(wf),
        budget_service=budget_svc,
        nutrition_service=NutritionAnalysisService(),
        nutrition_db_manager=mgr,
    )

    def _run_dashboard(wf_arg: object, cwf_arg: object, analytics_arg: object) -> None:
        from src.interface.views import render_dashboard_view

        render_dashboard_view(
            wf_arg,  # type: ignore[arg-type]
            categorization_workflow=cwf_arg,  # type: ignore[arg-type]
            analytics_services=analytics_arg,  # type: ignore[arg-type]
        )

    at = AppTest.from_function(_run_dashboard, args=(wf, cwf, analytics)).run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 5
    assert [t.label for t in at.tabs] == [
        "Visão Geral & Categorias",
        "Evolução Temporal",
        "Análise de Produtos",
        "Orçamento Mensal",
        "Qualidade Alimentar",
    ]

    # Mesmo com banco vazio, é possível cadastrar orçamento mensal
    now_utc = datetime.now(timezone.utc)
    at.text_input(key="budget_limit_input").set_value("1200.00")
    at.button(key="FormSubmitter:budget_upsert_form-Salvar orçamento").click().run(timeout=15)
    assert not at.exception
    saved = budget_svc.get_budget(year=now_utc.year, month=now_utc.month)
    assert saved is not None
    assert saved.amount_limit == Decimal("1200.00")
