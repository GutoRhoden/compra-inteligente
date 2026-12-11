"""Testes unitários e de integração ponta a ponta offline para `NFCeWorkflowService`."""

from __future__ import annotations

import logging
import socket
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import zxingcpp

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
from src.repositories.database import DatabaseManager, SchemaVersionError
from src.repositories.nfce_repository import (
    DuplicateNFCeError,
    IssuerConflictError,
    PersistenceCorruptedDataError,
    PersistenceIntegrityError,
    StoredNFCeRecord,
)
from src.services.nfce_consulta_service import NFCeConsultaService
from src.services.nfce_http_client import NFCeHttpClient
from src.services.nfce_parser_service import NFCeParserService
from src.services.nfce_storage_service import NFCeStorageOutcome, NFCeStorageService
from src.services.nfce_workflow_service import (
    NFCeWorkflowResult,
    NFCeWorkflowService,
    NFCeWorkflowStatus,
)
from src.services.qr_code_service import QRCodeService

SYNTHETIC_CHAVE_RS = "43260100000000000000650010000000011000000010"
VALID_QR_URL = f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1"
VALID_REDIRECT_URL = (
    f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={SYNTHETIC_CHAVE_RS}%7C3%7C1"
)
FIXTURE_HTML_PATH = Path("tests/fixtures/nfce/sefaz_rs_sample.html")

_NON_PERSISTABLE_CONSULTATION_STATUSES: tuple[NFCeConsultationStatus, ...] = tuple(
    status
    for status in NFCeConsultationStatus
    if status
    not in {
        NFCeConsultationStatus.SUCCESS,
        NFCeConsultationStatus.PARTIAL_SUCCESS,
    }
)


def _make_qr_png_bytes(payload: str, *, scale: int = 8) -> bytes:
    barcode = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.QRCode)
    image = zxingcpp.write_barcode_to_image(barcode, scale=scale, add_quiet_zones=True)
    matrix = np.asarray(image)
    ok, encoded = cv2.imencode(".png", matrix)
    assert ok is True
    return encoded.tobytes()


def _public_dns_resolver(host: str, port: int) -> list[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("200.198.130.10", port))]


def _make_mock_http_session_for_html(html_bytes: bytes) -> MagicMock:
    resp_302 = MagicMock()
    resp_302.status_code = 302
    resp_302.headers = {"Location": VALID_REDIRECT_URL}
    resp_302.iter_content.return_value = iter([])

    resp_200 = MagicMock()
    resp_200.status_code = 200
    resp_200.headers = {"Content-Type": "text/html; charset=utf-8"}
    resp_200.iter_content.return_value = iter([html_bytes[:1024], html_bytes[1024:]])

    session = MagicMock()
    session.cookies = MagicMock()
    session.get.side_effect = [resp_302, resp_200]
    return session


def _make_stub_document(*, warnings: list[str] | None = None) -> NFCeDocument:
    return NFCeDocument(
        access_key=SYNTHETIC_CHAVE_RS,
        environment=NFCeEnvironment.PRODUCAO,
        qr_version="3.00",
        issued_at=datetime(2026, 12, 8, 10, 30, 0),
        issuer=NFCeIssuer(
            name="SUPERMERCADO EXEMPLO LTDA.",
            cnpj="00000000000100",
            field_provenance={"name": DataProvenance.EXTRACTED_HTML},
        ),
        items=[
            NFCeItem(
                item_number=1,
                description="ITEM TESTE",
                quantity=Decimal("1"),
                unit="UN",
                unit_price=Decimal("10.00"),
                total_price=Decimal("10.00"),
            )
        ],
        declared_items_count=1,
        total_amount=Decimal("10.00"),
        payments=[NFCePayment(method="PIX", amount=Decimal("10.00"))],
        field_provenance={"access_key": DataProvenance.EXTRACTED_HTML},
        missing_fields=["issuer.ie"],
        warnings=list(warnings) if warnings is not None else [],
    )


def _make_stored_record(
    document: NFCeDocument,
    *,
    status: NFCeConsultationStatus = NFCeConsultationStatus.SUCCESS,
) -> StoredNFCeRecord:
    return StoredNFCeRecord(
        document_id=1,
        issuer_id=1,
        consultation_status=status,
        source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        created_at=datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc),
        document=document,
    )


def test_constructor_validates_dependencies() -> None:
    consulta_mock = MagicMock(spec=NFCeConsultaService)
    storage_mock = MagicMock(spec=NFCeStorageService)

    with pytest.raises(TypeError):
        NFCeWorkflowService("invalido", storage_mock)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NFCeWorkflowService(consulta_mock, "invalido")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("consult_status", "already_exists", "expected_workflow_status"),
    [
        (NFCeConsultationStatus.SUCCESS, False, NFCeWorkflowStatus.PERSISTED),
        (NFCeConsultationStatus.PARTIAL_SUCCESS, False, NFCeWorkflowStatus.PARTIALLY_PERSISTED),
        (NFCeConsultationStatus.SUCCESS, True, NFCeWorkflowStatus.ALREADY_EXISTS),
        (NFCeConsultationStatus.PARTIAL_SUCCESS, True, NFCeWorkflowStatus.ALREADY_EXISTS),
    ],
)
def test_decision_and_precedence_rules_for_eligible_consultations(
    consult_status: NFCeConsultationStatus,
    already_exists: bool,
    expected_workflow_status: NFCeWorkflowStatus,
) -> None:
    doc = _make_stub_document(
        warnings=["Divergência de contagem"]
        if consult_status is NFCeConsultationStatus.PARTIAL_SUCCESS
        else []
    )
    consultation = NFCeConsultationResult(
        success=True,
        status=consult_status,
        document=doc,
        source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        http_status_code=200,
        warnings=list(doc.warnings),
    )
    outcome = NFCeStorageOutcome(
        record=_make_stored_record(doc, status=consult_status),
        already_exists=already_exists,
    )

    consulta_mock = MagicMock(spec=NFCeConsultaService)
    consulta_mock.consult_from_url.return_value = consultation
    storage_mock = MagicMock(spec=NFCeStorageService)
    storage_mock.save_consultation.return_value = outcome

    workflow = NFCeWorkflowService(consulta_mock, storage_mock)
    result = workflow.process_from_url(VALID_QR_URL)

    assert result.status is expected_workflow_status
    assert result.consultation is consultation
    assert result.storage is outcome
    assert result.error_message is None
    storage_mock.save_consultation.assert_called_once_with(consultation)


@pytest.mark.parametrize("non_persistable_status", _NON_PERSISTABLE_CONSULTATION_STATUSES)
def test_all_non_persistable_consultation_statuses_return_consultation_failed_without_storage(
    non_persistable_status: NFCeConsultationStatus,
) -> None:
    consultation = NFCeConsultationResult(
        success=False,
        status=non_persistable_status,
        document=None,
        error_message="Falha controlada da consulta.",
    )
    consulta_mock = MagicMock(spec=NFCeConsultaService)
    consulta_mock.consult_from_image.return_value = consultation
    storage_mock = MagicMock(spec=NFCeStorageService)

    workflow = NFCeWorkflowService(consulta_mock, storage_mock)
    result = workflow.process_from_image(b"imagem-teste")

    assert result.status is NFCeWorkflowStatus.CONSULTATION_FAILED
    assert result.consultation is consultation
    assert result.storage is None
    assert result.error_message == "Falha controlada da consulta."
    storage_mock.save_consultation.assert_not_called()


@pytest.mark.parametrize(
    "persistence_exc",
    [
        IssuerConflictError(f"Conflito CNPJ 00000000000100 chave {SYNTHETIC_CHAVE_RS}"),
        PersistenceIntegrityError(f"Integridade URL={VALID_QR_URL}"),
        PersistenceCorruptedDataError(f"Corrompido {SYNTHETIC_CHAVE_RS}"),
        DuplicateNFCeError(f"Duplicada {SYNTHETIC_CHAVE_RS}"),
        SchemaVersionError("Schema v99"),
        sqlite3.OperationalError(f"database locked {SYNTHETIC_CHAVE_RS}"),
    ],
)
def test_controlled_persistence_exceptions_return_persistence_failed_preserving_consultation(
    persistence_exc: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    doc = _make_stub_document()
    consultation = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=doc,
        source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        http_status_code=200,
    )
    consulta_mock = MagicMock(spec=NFCeConsultaService)
    consulta_mock.consult_from_url.return_value = consultation
    storage_mock = MagicMock(spec=NFCeStorageService)
    storage_mock.save_consultation.side_effect = persistence_exc

    workflow = NFCeWorkflowService(consulta_mock, storage_mock)

    with caplog.at_level(logging.DEBUG):
        result = workflow.process_from_url(VALID_QR_URL)

    assert result.status is NFCeWorkflowStatus.PERSISTENCE_FAILED
    assert result.consultation is consultation
    assert result.storage is None
    assert result.error_message is not None
    assert SYNTHETIC_CHAVE_RS not in result.error_message
    assert "00000000000100" not in result.error_message
    assert "NFCE-COM.aspx" not in result.error_message
    assert SYNTHETIC_CHAVE_RS not in caplog.text
    assert "00000000000100" not in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.parametrize("failing_stage", ["consultation_image", "consultation_url", "persistence"])
def test_unexpected_exceptions_return_unexpected_error_without_leaking_sensitive_data(
    failing_stage: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    boom = RuntimeError(f"Erro com chave={SYNTHETIC_CHAVE_RS} e URL={VALID_QR_URL}")
    doc = _make_stub_document()
    consultation = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=doc,
        source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        http_status_code=200,
    )
    consulta_mock = MagicMock(spec=NFCeConsultaService)
    storage_mock = MagicMock(spec=NFCeStorageService)

    if failing_stage == "consultation_image":
        consulta_mock.consult_from_image.side_effect = boom
    elif failing_stage == "consultation_url":
        consulta_mock.consult_from_url.side_effect = boom
    else:
        consulta_mock.consult_from_url.return_value = consultation
        storage_mock.save_consultation.side_effect = boom

    workflow = NFCeWorkflowService(consulta_mock, storage_mock)

    with caplog.at_level(logging.DEBUG):
        if failing_stage == "consultation_image":
            result = workflow.process_from_image(b"img")
        else:
            result = workflow.process_from_url(VALID_QR_URL)

    assert result.status is NFCeWorkflowStatus.UNEXPECTED_ERROR
    assert result.storage is None
    if failing_stage == "persistence":
        assert result.consultation is consultation
    else:
        assert result.consultation is None
    assert result.error_message is not None
    assert SYNTHETIC_CHAVE_RS not in result.error_message
    assert "NFCE-COM.aspx" not in result.error_message
    assert SYNTHETIC_CHAVE_RS not in caplog.text
    assert "NFCE-COM.aspx" not in caplog.text
    assert "Traceback" not in caplog.text
    assert "RuntimeError" in caplog.text


def test_base_exception_is_not_swallowed() -> None:
    consulta_mock = MagicMock(spec=NFCeConsultaService)
    consulta_mock.consult_from_url.side_effect = KeyboardInterrupt()
    storage_mock = MagicMock(spec=NFCeStorageService)

    workflow = NFCeWorkflowService(consulta_mock, storage_mock)
    with pytest.raises(KeyboardInterrupt):
        workflow.process_from_url(VALID_QR_URL)


def test_workflow_result_post_init_rejects_contradictory_combinations() -> None:
    doc = _make_stub_document()
    res_ok = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=doc,
    )
    res_partial = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        document=doc,
    )
    res_failed = NFCeConsultationResult(
        success=False,
        status=NFCeConsultationStatus.TIMEOUT,
        document=None,
    )
    out_new = NFCeStorageOutcome(record=_make_stored_record(doc), already_exists=False)
    out_dup = NFCeStorageOutcome(record=_make_stored_record(doc), already_exists=True)

    # Combinações contraditórias obrigatórias
    with pytest.raises(ValueError):
        NFCeWorkflowResult(status=NFCeWorkflowStatus.PERSISTED, consultation=res_partial, storage=out_new)
    with pytest.raises(ValueError):
        NFCeWorkflowResult(status=NFCeWorkflowStatus.PARTIALLY_PERSISTED, consultation=res_ok, storage=out_new)
    with pytest.raises(ValueError):
        NFCeWorkflowResult(status=NFCeWorkflowStatus.ALREADY_EXISTS, consultation=res_ok, storage=out_new)
    with pytest.raises(ValueError):
        NFCeWorkflowResult(status=NFCeWorkflowStatus.CONSULTATION_FAILED, consultation=res_failed, storage=out_new)
    with pytest.raises(ValueError):
        NFCeWorkflowResult(status=NFCeWorkflowStatus.PERSISTENCE_FAILED, consultation=res_ok, storage=out_new)
    with pytest.raises(ValueError):
        NFCeWorkflowResult(status=NFCeWorkflowStatus.UNEXPECTED_ERROR, consultation=None, storage=out_dup)


def test_history_methods_delegate_directly_to_storage_service() -> None:
    consulta_mock = MagicMock(spec=NFCeConsultaService)
    storage_mock = MagicMock(spec=NFCeStorageService)
    rec = _make_stored_record(_make_stub_document())
    storage_mock.list_documents.return_value = [rec]
    storage_mock.get_by_access_key.return_value = rec

    workflow = NFCeWorkflowService(consulta_mock, storage_mock)
    dt_from = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    dt_to = datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)

    history = workflow.list_history(
        issuer_id=1,
        issued_from=dt_from,
        issued_to=dt_to,
        limit=25,
        offset=5,
    )
    found = workflow.get_stored_by_access_key(SYNTHETIC_CHAVE_RS)

    assert history == [rec]
    assert found == rec
    storage_mock.list_documents.assert_called_once_with(
        issuer_id=1,
        issued_from=dt_from,
        issued_to=dt_to,
        limit=25,
        offset=5,
    )
    storage_mock.get_by_access_key.assert_called_once_with(SYNTHETIC_CHAVE_RS)


def test_end_to_end_offline_pipeline_persists_and_handles_resubmission_idempotently(
    tmp_path: Path,
) -> None:
    """Teste ponta a ponta real (offline): QR PNG -> QRCodeService -> NFCeConsultaService
    -> NFCeHttpClient (sessão/DNS mockados) -> NFCeParserService -> NFCeStorageService
    -> DatabaseManager + SQLite real em tmp_path.
    """
    fixture_bytes = FIXTURE_HTML_PATH.read_bytes()
    db_manager = DatabaseManager(tmp_path / "e2e_workflow.db")
    db_manager.initialize_schema()

    http_client = NFCeHttpClient(
        session_factory=lambda: _make_mock_http_session_for_html(fixture_bytes),
        dns_resolver=_public_dns_resolver,
    )
    consulta_service = NFCeConsultaService(
        qr_code_service=QRCodeService(allow_legacy_http=False),
        http_client=http_client,
        parser_service=NFCeParserService(),
    )
    storage_service = NFCeStorageService(db_manager)
    workflow = NFCeWorkflowService(consulta_service, storage_service)

    qr_png = _make_qr_png_bytes(VALID_QR_URL)

    # 1ª submissão: consulta completa e persistência nova
    first = workflow.process_from_image(qr_png)

    assert first.status is NFCeWorkflowStatus.PERSISTED
    assert first.error_message is None
    assert first.consultation is not None
    assert first.consultation.status is NFCeConsultationStatus.SUCCESS
    assert first.storage is not None
    assert first.storage.already_exists is False

    stored_doc = first.storage.record.document
    assert stored_doc.access_key == SYNTHETIC_CHAVE_RS
    assert stored_doc.issuer.name == "SUPERMERCADO EXEMPLO LTDA."
    assert stored_doc.issuer.cnpj == "00000000000100"
    assert stored_doc.total_amount == Decimal("40.64")
    assert len(stored_doc.items) == 2
    assert stored_doc.items[1].quantity == Decimal("1.046")
    assert len(stored_doc.payments) == 1
    assert stored_doc.payments[0].method == "Cartão de Crédito"
    assert stored_doc.payments[0].amount == Decimal("40.64")
    assert stored_doc.qr_version == "3.00"
    assert stored_doc.field_provenance["qr_version"] is DataProvenance.EXTRACTED_QR

    # 2ª submissão da mesma NFC-e: ALREADY_EXISTS sem duplicar nem sobrescrever
    second = workflow.process_from_image(qr_png)

    assert second.status is NFCeWorkflowStatus.ALREADY_EXISTS
    assert second.storage is not None
    assert second.storage.already_exists is True
    assert second.storage.record == first.storage.record

    # Verificação direta no SQLite real + métodos de histórico do workflow
    with db_manager.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM issuers").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM nfce_documents").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM nfce_items").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM nfce_payments").fetchone()[0] == 1

    assert workflow.get_stored_by_access_key(SYNTHETIC_CHAVE_RS) == first.storage.record
    assert len(workflow.list_history()) == 1
