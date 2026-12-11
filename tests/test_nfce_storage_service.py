"""Testes unitários e de integração SQLite offline para `NFCeStorageService`."""

from __future__ import annotations

import dataclasses
import inspect
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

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
from src.repositories.database import DatabaseManager
from src.repositories.nfce_repository import (
    DuplicateNFCeError,
    IssuerConflictError,
    NFCeRepository,
    PersistenceIntegrityError,
    StoredNFCeRecord,
)
from src.services.nfce_storage_service import (
    NFCeStorageOutcome,
    NFCeStorageService,
    NonPersistableConsultationError,
)


def _key(n: int) -> str:
    return f"4326010000000000000065001{n:09d}1{n:08d}0"


@pytest.fixture
def db_manager(tmp_path: Path) -> DatabaseManager:
    manager = DatabaseManager(tmp_path / "storage_test.db")
    manager.initialize_schema()
    return manager


def _make_document(
    *,
    access_key: str | None = None,
    cnpj: str | None = "00.000.000/0001-00",
    issuer_name: str | None = "SUPERMERCADO EXEMPLO LTDA.",
    issued_at: datetime | None = datetime(2026, 12, 9, 10, 30, 0),
    warnings: list[str] | None = None,
    missing_fields: list[str] | None = None,
) -> NFCeDocument:
    return NFCeDocument(
        access_key=access_key if access_key is not None else _key(1),
        environment=NFCeEnvironment.PRODUCAO,
        qr_version="3.00",
        number="000123",
        series="1",
        issued_at=issued_at,
        authorization_protocol="143000000000123",
        issuer=NFCeIssuer(
            name=issuer_name,
            cnpj=cnpj,
            ie=None,
            address="RUA EXEMPLO, 100, PORTO ALEGRE, RS",
            field_provenance={
                "name": DataProvenance.EXTRACTED_HTML,
                "cnpj": DataProvenance.EXTRACTED_HTML,
                "ie": DataProvenance.ABSENT,
                "address": DataProvenance.EXTRACTED_HTML,
            },
        ),
        items=[
            NFCeItem(
                item_number=1,
                description="ARROZ INTEGRAL 1KG",
                code="1001",
                quantity=Decimal("2"),
                unit="UN",
                unit_price=Decimal("8.50"),
                total_price=Decimal("17.00"),
                field_provenance={"description": DataProvenance.EXTRACTED_HTML},
            ),
            NFCeItem(
                item_number=2,
                description="BANANA PRATA KG",
                code="1002",
                quantity=Decimal("1.250"),
                unit="KG",
                unit_price=Decimal("6.40"),
                total_price=Decimal("8.00"),
                field_provenance={"description": DataProvenance.EXTRACTED_HTML},
            ),
        ],
        declared_items_count=2,
        total_amount=Decimal("25.00"),
        payments=[
            NFCePayment(
                method="PIX",
                amount=Decimal("25.00"),
                field_provenance={"method": DataProvenance.EXTRACTED_HTML},
            )
        ],
        field_provenance={
            "access_key": DataProvenance.EXTRACTED_HTML,
            "qr_version": DataProvenance.EXTRACTED_QR,
            "total_amount": DataProvenance.EXTRACTED_HTML,
        },
        missing_fields=list(missing_fields) if missing_fields is not None else ["issuer.ie"],
        warnings=list(warnings) if warnings is not None else [],
    )


def _make_consultation_result(
    *,
    status: NFCeConsultationStatus = NFCeConsultationStatus.SUCCESS,
    document: NFCeDocument | None = None,
    source_url: str | None = "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p=ignorado#frag",
) -> NFCeConsultationResult:
    doc = document if document is not None else _make_document()
    return NFCeConsultationResult(
        success=True,
        status=status,
        document=doc,
        source_url=source_url,
        http_status_code=200,
        warnings=list(doc.warnings),
    )


def test_save_consultation_success_and_partial_success_persist_faithfully(
    db_manager: DatabaseManager,
) -> None:
    service = NFCeStorageService(db_manager)

    # 1. SUCCESS
    doc_ok = _make_document(access_key=_key(1))
    res_ok = _make_consultation_result(
        status=NFCeConsultationStatus.SUCCESS,
        document=doc_ok,
        source_url=f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={doc_ok.access_key}|3|1",
    )
    outcome_ok = service.save_consultation(res_ok)

    assert isinstance(outcome_ok, NFCeStorageOutcome)
    assert outcome_ok.already_exists is False
    assert isinstance(outcome_ok.record, StoredNFCeRecord)
    assert outcome_ok.record.consultation_status is NFCeConsultationStatus.SUCCESS
    assert outcome_ok.record.source_url == "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce"
    assert outcome_ok.record.document.access_key == doc_ok.access_key
    assert outcome_ok.record.document.total_amount == Decimal("25.00")
    assert outcome_ok.record.document.items[1].quantity == Decimal("1.250")
    assert outcome_ok.record.document.issuer.cnpj == "00000000000100"

    # Imutabilidade de NFCeStorageOutcome
    assert dataclasses.is_dataclass(outcome_ok)
    with pytest.raises(dataclasses.FrozenInstanceError):
        outcome_ok.already_exists = True  # type: ignore[misc]
    assert not hasattr(outcome_ok, "__dict__")

    # 2. PARTIAL_SUCCESS preservando warnings e missing_fields
    doc_partial = _make_document(
        access_key=_key(2),
        warnings=["Divergência de quantidade declarada"],
        missing_fields=["issuer.ie", "items[2].ean"],
    )
    res_partial = _make_consultation_result(
        status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        document=doc_partial,
        source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
    )
    outcome_partial = service.save_consultation(res_partial)

    assert outcome_partial.already_exists is False
    assert outcome_partial.record.consultation_status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert outcome_partial.record.document.warnings == ["Divergência de quantidade declarada"]
    assert outcome_partial.record.document.missing_fields == ["issuer.ie", "items[2].ean"]


@pytest.mark.parametrize(
    "bad_result",
    [
        None,
        "nao-e-resultado",
        123,
        NFCeConsultationResult(
            success=False,
            status=NFCeConsultationStatus.PARSE_ERROR,
            document=None,
            error_message="erro",
        ),
        NFCeConsultationResult(
            success=False,
            status=NFCeConsultationStatus.TIMEOUT,
            document=None,
            error_message="timeout",
        ),
        NFCeConsultationResult(
            success=False,
            status=NFCeConsultationStatus.PENDING_CONTINGENCY,
            document=None,
            error_message="contingência",
        ),
    ],
)
def test_non_persistable_results_raise_without_opening_transaction(
    db_manager: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
    bad_result: Any,
) -> None:
    tx_spy = MagicMock(side_effect=AssertionError("Não deveria abrir transação"))
    monkeypatch.setattr(db_manager, "transaction", tx_spy)
    service = NFCeStorageService(db_manager)

    with pytest.raises(NonPersistableConsultationError):
        service.save_consultation(bad_result)

    tx_spy.assert_not_called()

    # Também testa instância adulterada com success=True e document=None após construção
    adulterated = _make_consultation_result()
    adulterated.document = None
    with pytest.raises(NonPersistableConsultationError):
        service.save_consultation(adulterated)
    tx_spy.assert_not_called()


def test_duplicate_consultation_returns_existing_record_without_overwriting(
    db_manager: DatabaseManager,
) -> None:
    service = NFCeStorageService(db_manager)

    first_doc = _make_document(access_key=_key(10), warnings=["aviso-original"])
    first_outcome = service.save_consultation(
        _make_consultation_result(
            status=NFCeConsultationStatus.PARTIAL_SUCCESS,
            document=first_doc,
        )
    )
    assert first_outcome.already_exists is False

    # Segunda tentativa com a mesma chave mas warnings diferentes não deve sobrescrever
    second_doc = _make_document(access_key=_key(10), warnings=["aviso-novo-nao-persistido"])
    second_outcome = service.save_consultation(
        _make_consultation_result(
            status=NFCeConsultationStatus.SUCCESS,
            document=second_doc,
        )
    )

    assert second_outcome.already_exists is True
    assert second_outcome.record == first_outcome.record
    assert second_outcome.record.consultation_status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert second_outcome.record.document.warnings == ["aviso-original"]

    with db_manager.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM nfce_documents").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM nfce_items").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM nfce_payments").fetchone()[0] == 1


def test_duplicate_error_propagates_when_existing_record_cannot_be_retrieved(
    db_manager: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = NFCeStorageService(db_manager)
    monkeypatch.setattr(
        NFCeRepository,
        "save_document",
        lambda *a, **kw: (_ for _ in ()).throw(DuplicateNFCeError("duplicada")),
    )
    monkeypatch.setattr(NFCeRepository, "get_by_access_key", lambda *a, **kw: None)

    with pytest.raises(DuplicateNFCeError, match="duplicada"):
        service.save_consultation(_make_consultation_result(document=_make_document(access_key=_key(11))))


def test_atomic_rollback_cleans_all_tables_on_mid_save_failure(
    db_manager: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = NFCeStorageService(db_manager)
    monkeypatch.setattr(
        NFCeRepository,
        "_insert_payments",
        lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("falha simulada no pagamento")),
    )

    with pytest.raises(sqlite3.OperationalError, match="falha simulada no pagamento"):
        service.save_consultation(
            _make_consultation_result(
                document=_make_document(access_key=_key(20), cnpj="11.222.333/0001-44")
            )
        )

    # Verifica em conexão independente que nenhuma das quatro tabelas possui registros parciais
    with db_manager.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM issuers").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM nfce_documents").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM nfce_items").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM nfce_payments").fetchone()[0] == 0


def test_issuer_conflict_and_integrity_errors_propagate_with_rollback(
    db_manager: DatabaseManager,
) -> None:
    service = NFCeStorageService(db_manager)
    service.save_consultation(
        _make_consultation_result(
            document=_make_document(
                access_key=_key(30),
                cnpj="22.333.444/0001-55",
                issuer_name="MERCADO ORIGINAL",
            )
        )
    )

    # Conflito cadastral para o mesmo CNPJ
    with pytest.raises(IssuerConflictError):
        service.save_consultation(
            _make_consultation_result(
                document=_make_document(
                    access_key=_key(31),
                    cnpj="22333444000155",
                    issuer_name="MERCADO DIVERGENTE",
                )
            )
        )

    # Erro de integridade (source_url inválida com credenciais)
    with pytest.raises(PersistenceIntegrityError):
        service.save_consultation(
            _make_consultation_result(
                document=_make_document(access_key=_key(32)),
                source_url="https://user:pass@dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
            )
        )

    with db_manager.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM nfce_documents").fetchone()[0] == 1


def test_connections_are_always_closed_after_success_duplicate_and_failure(
    db_manager: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_connections: list[sqlite3.Connection] = []
    original_open = db_manager._open_connection

    def tracking_open() -> sqlite3.Connection:
        conn = original_open()
        opened_connections.append(conn)
        return conn

    monkeypatch.setattr(db_manager, "_open_connection", tracking_open)
    service = NFCeStorageService(db_manager)

    # 1. Sucesso
    res = _make_consultation_result(document=_make_document(access_key=_key(40)))
    service.save_consultation(res)
    # 2. Duplicidade (abre transação + abre leitura)
    service.save_consultation(res)
    # 3. Falha (source_url inválida)
    with pytest.raises(PersistenceIntegrityError):
        service.save_consultation(
            _make_consultation_result(
                document=_make_document(access_key=_key(41)),
                source_url="ftp://host/invalido",
            )
        )
    # 4. Leitura
    assert service.get_by_access_key(_key(40)) is not None

    assert len(opened_connections) == 5
    for conn in opened_connections:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


def test_read_methods_delegate_filters_pagination_and_return_none_when_missing(
    db_manager: DatabaseManager,
) -> None:
    service = NFCeStorageService(db_manager)
    assert service.get_by_access_key(_key(99)) is None

    out1 = service.save_consultation(
        _make_consultation_result(
            document=_make_document(
                access_key=_key(50),
                cnpj="33.333.333/0001-33",
                issuer_name="MERCADO A",
                issued_at=datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc),
            )
        )
    )
    out2 = service.save_consultation(
        _make_consultation_result(
            document=_make_document(
                access_key=_key(51),
                cnpj="33.333.333/0001-33",
                issuer_name="MERCADO A",
                issued_at=datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc),
            )
        )
    )
    out3 = service.save_consultation(
        _make_consultation_result(
            document=_make_document(
                access_key=_key(52),
                cnpj="44.444.444/0001-44",
                issuer_name="MERCADO B",
                issued_at=datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc),
            )
        )
    )

    fetched = service.get_by_access_key(_key(51))
    assert fetched == out2.record

    by_issuer = service.list_documents(issuer_id=out1.record.issuer_id)
    assert [r.document_id for r in by_issuer] == [out2.record.document_id, out1.record.document_id]

    by_period = service.list_documents(
        issued_from=datetime(2026, 12, 2, 0, 0, 0, tzinfo=timezone.utc),
        issued_to=datetime(2026, 12, 9, 23, 59, 59, tzinfo=timezone.utc),
    )
    assert [r.document_id for r in by_period] == [out2.record.document_id]

    paged = service.list_documents(limit=2, offset=1)
    assert [r.document_id for r in paged] == [out2.record.document_id, out1.record.document_id]
    assert len(service.list_documents(limit=10, offset=0)) == 3
    assert service.list_documents(limit=1, offset=0)[0].document_id == out3.record.document_id


def test_constructor_validation_and_public_signatures() -> None:
    raw_conn = sqlite3.connect(":memory:")
    try:
        for invalid_db in (None, "data/test.db", raw_conn):
            with pytest.raises(TypeError):
                NFCeStorageService(invalid_db)  # type: ignore[arg-type]
    finally:
        raw_conn.close()

    save_sig = inspect.signature(NFCeStorageService.save_consultation)
    assert list(save_sig.parameters.keys()) == ["self", "result"]

    get_sig = inspect.signature(NFCeStorageService.get_by_access_key)
    assert list(get_sig.parameters.keys()) == ["self", "access_key"]

    list_sig = inspect.signature(NFCeStorageService.list_documents)
    assert list(list_sig.parameters.keys()) == [
        "self",
        "issuer_id",
        "issued_from",
        "issued_to",
        "limit",
        "offset",
    ]
