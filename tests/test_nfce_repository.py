"""Testes unitários e de integração SQLite offline para `NFCeRepository`."""

from __future__ import annotations

import dataclasses
import inspect
import logging
import sqlite3
from datetime import datetime, timedelta, timezone, tzinfo
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from src.models.nfce_document import (
    DataProvenance,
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
    NFCePersistenceError,
    NFCeRepository,
    PersistenceCorruptedDataError,
    PersistenceIntegrityError,
    StoredNFCeRecord,
    _normalize_cnpj,
    _sanitize_source_url,
)


class _NullOffsetTz(tzinfo):
    """Objeto tzinfo cujo utcoffset retorna None (classificado como naive pelo Python)."""

    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return None

    def dst(self, dt: datetime | None) -> timedelta | None:
        return None

    def tzname(self, dt: datetime | None) -> str | None:
        return "NULL_OFFSET"


def _key(n: int) -> str:
    return f"4326010000000000000065001{n:09d}1{n:08d}0"


@pytest.fixture
def db_manager(tmp_path: Path) -> DatabaseManager:
    manager = DatabaseManager(tmp_path / "repo_test.db")
    manager.initialize_schema()
    return manager


def _sample_document(
    *,
    access_key: str | None = None,
    cnpj: str | None = "00.000.000/0001-00",
    issuer_name: str | None = "SUPERMERCADO EXEMPLO LTDA.",
    issuer_ie: str | None = "1234567890",
    issuer_address: str | None = "RUA EXEMPLO, 100, PORTO ALEGRE, RS",
    issued_at: datetime | None = datetime(2026, 12, 8, 10, 30, 0),
    environment: NFCeEnvironment | None = NFCeEnvironment.PRODUCAO,
) -> NFCeDocument:
    return NFCeDocument(
        access_key=access_key if access_key is not None else _key(1),
        environment=environment,
        qr_version="3.00",
        number="000001",
        series="1",
        issued_at=issued_at,
        authorization_protocol="143000000000001",
        issuer=NFCeIssuer(
            name=issuer_name,
            cnpj=cnpj,
            ie=issuer_ie,
            address=issuer_address,
            field_provenance={
                "name": DataProvenance.EXTRACTED_HTML,
                "cnpj": DataProvenance.EXTRACTED_HTML,
                "ie": DataProvenance.EXTRACTED_HTML,
                "address": DataProvenance.EXTRACTED_HTML,
            },
        ),
        items=[
            NFCeItem(
                item_number=1,
                description="PAPEL HIG NEED 60M",
                code="32705",
                ean="7890000000001",
                quantity=Decimal("1"),
                unit="UN",
                unit_price=Decimal("24.9800"),
                total_price=Decimal("24.98"),
                discount_amount=Decimal("0.00"),
                field_provenance={
                    "description": DataProvenance.EXTRACTED_HTML,
                    "quantity": DataProvenance.EXTRACTED_HTML,
                    "unit_price": DataProvenance.EXTRACTED_HTML,
                    "total_price": DataProvenance.EXTRACTED_HTML,
                },
            ),
            NFCeItem(
                item_number=2,
                description="COXA SOBRE COXA TEMPERADA KG",
                code="25501",
                ean=None,
                quantity=Decimal("1.046"),
                unit="KG",
                unit_price=Decimal("14.97"),
                total_price=Decimal("15.66"),
                discount_amount=None,
                field_provenance={
                    "description": DataProvenance.EXTRACTED_HTML,
                    "ean": DataProvenance.ABSENT,
                    "quantity": DataProvenance.EXTRACTED_HTML,
                },
            ),
        ],
        declared_items_count=2,
        subtotal_amount=Decimal("40.64"),
        discount_amount=Decimal("0.00"),
        total_amount=Decimal("40.64"),
        payments=[
            NFCePayment(
                method="Cartão de Crédito",
                amount=Decimal("30.64"),
                field_provenance={
                    "method": DataProvenance.EXTRACTED_HTML,
                    "amount": DataProvenance.EXTRACTED_HTML,
                },
            ),
            NFCePayment(
                method="PIX",
                amount=Decimal("10.00"),
                field_provenance={
                    "method": DataProvenance.EXTRACTED_HTML,
                    "amount": DataProvenance.EXTRACTED_HTML,
                },
            ),
        ],
        field_provenance={
            "access_key": DataProvenance.EXTRACTED_HTML,
            "qr_version": DataProvenance.EXTRACTED_QR,
            "environment": DataProvenance.EXTRACTED_HTML,
            "total_amount": DataProvenance.EXTRACTED_HTML,
        },
        missing_fields=["items[2].ean"],
        warnings=["aviso-sintetico-1"],
    )


def test_insert_and_full_reconstruction_preserves_decimals_enums_json_and_immutability(
    db_manager: DatabaseManager,
    caplog: pytest.LogCaptureFixture,
) -> None:
    doc = _sample_document()
    raw_url = f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p={doc.access_key}%7C3%7C1#secao"

    with caplog.at_level(logging.DEBUG):
        with db_manager.transaction() as conn:
            repo = NFCeRepository(conn)
            assert repo.exists_by_access_key(doc.access_key) is False
            saved = repo.save_document(
                doc,
                consultation_status=NFCeConsultationStatus.PARTIAL_SUCCESS,
                source_url=raw_url,
            )
            assert repo.exists_by_access_key(doc.access_key) is True

    # StoredNFCeRecord é imutável (frozen=True, slots=True)
    assert dataclasses.is_dataclass(saved)
    with pytest.raises(dataclasses.FrozenInstanceError):
        saved.document_id = 999  # type: ignore[misc]
    assert not hasattr(saved, "__dict__")

    with db_manager.connection() as conn:
        repo = NFCeRepository(conn)
        by_key = repo.get_by_access_key(doc.access_key)
        by_id = repo.get_by_id(saved.document_id)

        # Verifica JSON determinístico ordenado e Unicode preservado diretamente no SQLite
        raw_row = conn.execute(
            "SELECT field_provenance_json, warnings_json, source_url FROM nfce_documents WHERE id = ?",
            (saved.document_id,),
        ).fetchone()
        assert raw_row is not None
        assert raw_row["field_provenance_json"] == (
            '{"access_key": "extracted_html", "environment": "extracted_html", '
            '"qr_version": "extracted_qr", "total_amount": "extracted_html"}'
        )
        assert raw_row["source_url"] == "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce"

    assert by_key is not None and by_id is not None
    assert by_key == saved
    assert by_id == saved
    assert by_key.consultation_status is NFCeConsultationStatus.PARTIAL_SUCCESS
    assert by_key.source_url == "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce"
    assert by_key.created_at.tzinfo == timezone.utc

    reconstructed = by_key.document
    assert reconstructed.access_key == doc.access_key
    assert reconstructed.environment is NFCeEnvironment.PRODUCAO
    assert reconstructed.qr_version == "3.00"
    assert reconstructed.number == "000001"
    assert reconstructed.series == "1"
    assert reconstructed.issued_at == datetime(2026, 12, 8, 10, 30, 0)
    assert reconstructed.authorization_protocol == "143000000000001"
    assert reconstructed.issuer.cnpj == "00000000000100"
    assert reconstructed.issuer.name == "SUPERMERCADO EXEMPLO LTDA."
    assert reconstructed.issuer.ie == "1234567890"
    assert reconstructed.issuer.address == "RUA EXEMPLO, 100, PORTO ALEGRE, RS"
    assert reconstructed.field_provenance == doc.field_provenance
    assert reconstructed.missing_fields == ["items[2].ean"]
    assert reconstructed.warnings == ["aviso-sintetico-1"]

    # Precisão Decimal preservada até a escala (ex.: "24.9800" vs "24.98", "1.046")
    assert str(reconstructed.items[0].unit_price) == "24.9800"
    assert str(reconstructed.items[1].quantity) == "1.046"
    assert str(reconstructed.items[0].discount_amount) == "0.00"
    assert reconstructed.items[1].discount_amount is None
    assert [p.method for p in reconstructed.payments] == ["Cartão de Crédito", "PIX"]
    assert [p.amount for p in reconstructed.payments] == [Decimal("30.64"), Decimal("10.00")]

    # Nenhum vazamento de chave, CNPJ ou query em logs
    assert doc.access_key not in caplog.text
    assert "00000000000100" not in caplog.text
    assert "?p=" not in caplog.text


def test_consultation_status_is_mandatory_and_accepts_only_success_or_partial(
    db_manager: DatabaseManager,
) -> None:
    sig = inspect.signature(NFCeRepository.save_document)
    assert sig.parameters["consultation_status"].default is inspect.Parameter.empty

    with db_manager.transaction() as conn:
        repo = NFCeRepository(conn)
        rec_ok = repo.save_document(
            _sample_document(access_key=_key(10)),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )
        assert rec_ok.consultation_status is NFCeConsultationStatus.SUCCESS

        for bad_status in (
            NFCeConsultationStatus.PARSE_ERROR,
            NFCeConsultationStatus.PENDING_CONTINGENCY,
            NFCeConsultationStatus.TIMEOUT,
            "success",
            None,
        ):
            with pytest.raises(PersistenceIntegrityError):
                repo.save_document(
                    _sample_document(access_key=_key(11)),
                    consultation_status=bad_status,  # type: ignore[arg-type]
                )


def test_cnpj_normalization_deduplication_and_invalid_inputs(
    db_manager: DatabaseManager,
) -> None:
    assert _normalize_cnpj(None) is None
    assert _normalize_cnpj("") is None
    assert _normalize_cnpj("    ") is None
    assert _normalize_cnpj("00.000.000/0001-00") == "00000000000100"
    assert _normalize_cnpj(" 00000000000100 ") == "00000000000100"

    for invalid_cnpj in (
        12345678901234,
        True,
        "00.000.000/0001-0A",
        "00.000.000/0001-0",
        "00.000.000/0001-000",
        "00000000000100\t",
        "00000000000100\n",
        "\t",
        "\n",
        "./-",
        "00_000_000/0001-00",
        "٠٠000000000100",  # dígitos Unicode não-ASCII
    ):
        with pytest.raises(PersistenceIntegrityError):
            _normalize_cnpj(invalid_cnpj)

    # Deduplicação entre CNPJ com máscara e CNPJ sem máscara
    with db_manager.transaction() as conn:
        repo = NFCeRepository(conn)
        r1 = repo.save_document(
            _sample_document(access_key=_key(20), cnpj="11.222.333/0001-44"),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )
        r2 = repo.save_document(
            _sample_document(access_key=_key(21), cnpj="11222333000144"),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )
        assert r1.issuer_id is not None
        assert r1.issuer_id == r2.issuer_id
        count = conn.execute("SELECT COUNT(*) FROM issuers").fetchone()[0]
        assert count == 1
        r3 = repo.save_document(
            _sample_document(access_key=_key(22), cnpj="99.888.777/0001-66"),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )
        assert r3.issuer_id != r1.issuer_id
        by_issuer = repo.list_documents(issuer_id=r1.issuer_id)
        assert {rec.document_id for rec in by_issuer} == {r1.document_id, r2.document_id}


def test_issuer_incremental_enrichment_without_overwriting_with_none_and_conflict(
    db_manager: DatabaseManager,
) -> None:
    # 1ª nota: apenas CNPJ e nome (endereço e IE ausentes)
    with db_manager.transaction() as conn:
        repo = NFCeRepository(conn)
        first = repo.save_document(
            _sample_document(
                access_key=_key(30),
                cnpj="22.333.444/0001-55",
                issuer_name="MERCADO CENTRAL",
                issuer_ie=None,
                issuer_address=None,
            ),
            consultation_status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        )

    # 2ª nota: mesmo CNPJ, nome=None (não deve apagar o existente!) e endereço novo (deve enriquecer!)
    with db_manager.transaction() as conn:
        repo = NFCeRepository(conn)
        second = repo.save_document(
            _sample_document(
                access_key=_key(31),
                cnpj="22333444000155",
                issuer_name=None,
                issuer_ie="998877",
                issuer_address="AV. BRASIL, 500",
            ),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )

    assert second.issuer_id == first.issuer_id
    assert second.document.issuer.name == "MERCADO CENTRAL"
    assert second.document.issuer.ie == "998877"
    assert second.document.issuer.address == "AV. BRASIL, 500"

    # 3ª nota: mesmo CNPJ mas nome divergente -> IssuerConflictError e rollback externo atômico
    with pytest.raises(IssuerConflictError):
        with db_manager.transaction() as conn:
            repo = NFCeRepository(conn)
            repo.save_document(
                _sample_document(
                    access_key=_key(32),
                    cnpj="22.333.444/0001-55",
                    issuer_name="OUTRA RAZAO SOCIAL",
                    issuer_ie="998877",
                    issuer_address="AV. BRASIL, 500",
                ),
                consultation_status=NFCeConsultationStatus.SUCCESS,
            )

    with db_manager.connection() as conn:
        repo = NFCeRepository(conn)
        assert repo.exists_by_access_key(_key(32)) is False
        reloaded = repo.get_by_access_key(_key(31))
        assert reloaded is not None
        assert reloaded.document.issuer.name == "MERCADO CENTRAL"


def test_issuers_without_cnpj_are_not_deduplicated_and_empty_issuer_uses_none(
    db_manager: DatabaseManager,
) -> None:
    with db_manager.transaction() as conn:
        repo = NFCeRepository(conn)
        no_cnpj_1 = repo.save_document(
            _sample_document(
                access_key=_key(40),
                cnpj=None,
                issuer_name="PADARIA BAIRRO",
                issuer_ie=None,
                issuer_address=None,
            ),
            consultation_status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        )
        no_cnpj_2 = repo.save_document(
            _sample_document(
                access_key=_key(41),
                cnpj="   ",
                issuer_name="PADARIA BAIRRO",
                issuer_ie=None,
                issuer_address=None,
            ),
            consultation_status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        )

        empty_doc = _sample_document(
            access_key=_key(42),
            cnpj=None,
            issuer_name=None,
            issuer_ie=None,
            issuer_address=None,
        )
        empty_doc.issuer.field_provenance = {
            "name": DataProvenance.ABSENT,
            "cnpj": DataProvenance.UNCONFIRMED,
            "ie": DataProvenance.ABSENT,
            "address": DataProvenance.ABSENT,
        }
        empty_saved = repo.save_document(
            empty_doc,
            consultation_status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        )

    assert no_cnpj_1.issuer_id is not None
    assert no_cnpj_2.issuer_id is not None
    assert no_cnpj_1.issuer_id != no_cnpj_2.issuer_id

    assert empty_saved.issuer_id is None
    assert empty_saved.document.issuer.name is None
    assert empty_saved.document.issuer.cnpj is None
    assert empty_saved.document.issuer.field_provenance == {
        "name": DataProvenance.ABSENT,
        "cnpj": DataProvenance.UNCONFIRMED,
        "ie": DataProvenance.ABSENT,
        "address": DataProvenance.ABSENT,
    }


def test_source_url_sanitization_and_rejection_of_invalid_urls() -> None:
    assert _sanitize_source_url(None) is None
    assert _sanitize_source_url("") is None
    assert _sanitize_source_url("   ") is None
    assert (
        _sanitize_source_url(
            "HTTPS://DFE-PORTAL.SVRS.RS.GOV.BR:443/Dfe;v=1/QrCodeNFce;jsessionid=xyz?p=123#frag"
        )
        == "https://dfe-portal.svrs.rs.gov.br:443/Dfe/QrCodeNFce"
    )

    for bad_url in (
        123,
        "ftp://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        "javascript:alert(1)",
        "https://user:pass@dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        "https://@dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        "https://dfe-portal.svrs.rs.gov.br:99999/Dfe/QrCodeNFce",
        "https://dfe-portal.svrs.rs.gov.br:abc/Dfe/QrCodeNFce",
        "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce\n",
        "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce\x00",
        "https://dfe-portal.svrs.rs.gov.br/Dfe/QrCode NFce",
        "/apenas/caminho/relativo",
    ):
        with pytest.raises(PersistenceIntegrityError):
            _sanitize_source_url(bad_url)


def test_timezone_contract_ordering_pagination_and_temporal_filters(
    db_manager: DatabaseManager,
) -> None:
    tz_br = timezone(timedelta(hours=-3))
    tz_eu = timezone(timedelta(hours=2))

    # Instantes aware distintos:
    # A1: 12:00-03:00 == 15:00 UTC (mais recente aware)
    # A2: 14:00+00:00 == 14:00 UTC
    # A3 e A4: instantes equivalentes (10:00-03:00 == 15:00+02:00 == 13:00 UTC)
    dt_a1 = datetime(2026, 12, 9, 12, 0, 0, tzinfo=tz_br)
    dt_a2 = datetime(2026, 12, 9, 14, 0, 0, tzinfo=timezone.utc)
    dt_a3 = datetime(2026, 12, 9, 10, 0, 0, tzinfo=tz_br)
    dt_a4 = datetime(2026, 12, 9, 15, 0, 0, tzinfo=tz_eu)

    # Datetimes naive (incluindo tzinfo com utcoffset() == None):
    dt_n1 = datetime(2026, 12, 10, 18, 0, 0)
    dt_n2 = datetime(2026, 12, 10, 9, 0, 0, tzinfo=_NullOffsetTz())

    with db_manager.transaction() as conn:
        repo = NFCeRepository(conn)
        rec_null = repo.save_document(
            _sample_document(access_key=_key(50), issued_at=None),
            consultation_status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        )
        rec_n2 = repo.save_document(
            _sample_document(access_key=_key(51), issued_at=dt_n2),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )
        rec_a3 = repo.save_document(
            _sample_document(access_key=_key(52), issued_at=dt_a3),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )
        rec_a1 = repo.save_document(
            _sample_document(access_key=_key(53), issued_at=dt_a1),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )
        rec_n1 = repo.save_document(
            _sample_document(access_key=_key(54), issued_at=dt_n1),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )
        rec_a4 = repo.save_document(
            _sample_document(access_key=_key(55), issued_at=dt_a4),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )
        rec_a2 = repo.save_document(
            _sample_document(access_key=_key(56), issued_at=dt_a2),
            consultation_status=NFCeConsultationStatus.SUCCESS,
        )

    # Reconstrução fiel: aware em UTC preservando instante exato; naive sem fuso inventado
    assert rec_a1.document.issued_at == dt_a1
    assert rec_a1.document.issued_at is not None
    assert rec_a1.document.issued_at.utcoffset() == timedelta(0)
    assert rec_a3.document.issued_at == rec_a4.document.issued_at
    assert rec_n1.document.issued_at == datetime(2026, 12, 10, 18, 0, 0)
    assert rec_n1.document.issued_at is not None and rec_n1.document.issued_at.tzinfo is None
    assert rec_n2.document.issued_at == datetime(2026, 12, 10, 9, 0, 0)
    assert rec_n2.document.issued_at is not None and rec_n2.document.issued_at.tzinfo is None
    assert rec_null.document.issued_at is None

    with db_manager.connection() as conn:
        repo = NFCeRepository(conn)
        all_docs = repo.list_documents(limit=20, offset=0)
        expected_ids = [
            rec_a1.document_id,  # Aware 15:00 UTC
            rec_a2.document_id,  # Aware 14:00 UTC
            rec_a4.document_id,  # Aware 13:00 UTC (id maior que rec_a3)
            rec_a3.document_id,  # Aware 13:00 UTC
            rec_n1.document_id,  # Naive 18:00
            rec_n2.document_id,  # Naive 09:00
            rec_null.document_id,  # NULL
        ]
        assert [r.document_id for r in all_docs] == expected_ids

        # Paginação SQL
        page_1 = repo.list_documents(limit=3, offset=0)
        page_2 = repo.list_documents(limit=3, offset=3)
        page_3 = repo.list_documents(limit=3, offset=6)
        assert [r.document_id for r in page_1 + page_2 + page_3] == expected_ids

        # Filtro aware restringe exclusivamente ao grupo aware (normalizando offset)
        aware_filtered = repo.list_documents(
            issued_from=datetime(2026, 12, 9, 10, 30, 0, tzinfo=tz_br),  # 13:30 UTC
            issued_to=datetime(2026, 12, 9, 17, 0, 0, tzinfo=tz_eu),  # 15:00 UTC
        )
        assert [r.document_id for r in aware_filtered] == [
            rec_a1.document_id,
            rec_a2.document_id,
        ]

        # Filtro naive restringe exclusivamente ao grupo naive
        naive_filtered = repo.list_documents(
            issued_from=datetime(2026, 12, 10, 8, 0, 0),
            issued_to=datetime(2026, 12, 10, 12, 0, 0),
        )
        assert [r.document_id for r in naive_filtered] == [rec_n2.document_id]

        # Filtros incompatíveis (aware + naive) e intervalo invertido são rejeitados
        with pytest.raises(PersistenceIntegrityError):
            repo.list_documents(
                issued_from=datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc),
                issued_to=datetime(2026, 12, 9, 12, 0, 0),
            )
        with pytest.raises(PersistenceIntegrityError):
            repo.list_documents(
                issued_from=datetime(2026, 12, 9, 15, 0, 0),
                issued_to=datetime(2026, 12, 9, 10, 0, 0),
            )


def test_duplicate_access_key_and_distinct_sqlite_constraint_errors(
    db_manager: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _sample_document(access_key=_key(60))
    with db_manager.transaction() as conn:
        repo = NFCeRepository(conn)
        repo.save_document(doc, consultation_status=NFCeConsultationStatus.SUCCESS)

        # 1. Pré-verificação detecta duplicidade
        with pytest.raises(DuplicateNFCeError):
            repo.save_document(doc, consultation_status=NFCeConsultationStatus.SUCCESS)

    # 2. Corrida simulada: pré-verificação retorna False, mas o INSERT bate na UNIQUE de access_key
    with pytest.raises(DuplicateNFCeError):
        with db_manager.transaction() as conn:
            repo = NFCeRepository(conn)
            monkeypatch.setattr(repo, "exists_by_access_key", lambda _k: False)
            repo.save_document(doc, consultation_status=NFCeConsultationStatus.SUCCESS)

    # 3. Distinção explícita: violações UNIQUE (fora de access_key), CHECK, NOT NULL e FK
    # geram PersistenceIntegrityError e nunca são mascaradas como DuplicateNFCeError.
    for integrity_msg in (
        "UNIQUE constraint failed: issuers.cnpj",
        "CHECK constraint failed: declared_items_count >= 0",
        "NOT NULL constraint failed: nfce_items.description",
        "FOREIGN KEY constraint failed",
    ):
        with db_manager.transaction() as real_conn:
            repo_other = NFCeRepository(real_conn)
            monkeypatch.setattr(
                repo_other,
                "_resolve_or_insert_issuer",
                lambda *_a, _m=integrity_msg, **_kw: (_ for _ in ()).throw(
                    sqlite3.IntegrityError(_m)
                ),
            )
            with pytest.raises(PersistenceIntegrityError) as exc_info:
                repo_other.save_document(
                    _sample_document(access_key=_key(61)),
                    consultation_status=NFCeConsultationStatus.SUCCESS,
                )
            assert not isinstance(exc_info.value, DuplicateNFCeError)
            assert isinstance(exc_info.value.__cause__, sqlite3.IntegrityError)


def test_active_transaction_required_and_atomic_external_rollback(
    db_manager: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Sem transação ativa (`connection()` em vez de `transaction()`)
    with db_manager.connection() as conn:
        repo = NFCeRepository(conn)
        with pytest.raises(NFCePersistenceError, match="transação SQLite ativa"):
            repo.save_document(
                _sample_document(access_key=_key(70)),
                consultation_status=NFCeConsultationStatus.SUCCESS,
            )
        # Repositório não fechou a conexão recebida
        assert conn.execute("SELECT 1").fetchone()[0] == 1

    # Rollback externo atômico quando falha ocorre ao inserir pagamentos
    with pytest.raises(RuntimeError, match="falha em pagamentos"):
        with db_manager.transaction() as conn:
            repo = NFCeRepository(conn)
            monkeypatch.setattr(
                repo,
                "_insert_payments",
                lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("falha em pagamentos")),
            )
            repo.save_document(
                _sample_document(access_key=_key(71), cnpj="77.888.999/0001-00"),
                consultation_status=NFCeConsultationStatus.SUCCESS,
            )

    with db_manager.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM nfce_documents").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM issuers").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM nfce_items").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM nfce_payments").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("corrupt_sql", "params", "expects_chained_cause"),
    [
        ("UPDATE nfce_documents SET total_amount = ? WHERE id = 1", ("NAO-DECIMAL",), True),
        ("UPDATE nfce_documents SET total_amount = ? WHERE id = 1", ("NaN",), False),
        ("UPDATE nfce_documents SET issued_at = ? WHERE id = 1", ("data-invalida",), True),
        ("UPDATE nfce_documents SET environment = ? WHERE id = 1", ("ambiente_invalido",), True),
        ("UPDATE nfce_documents SET consultation_status = ? WHERE id = 1", ("timeout",), False),
        ("UPDATE nfce_documents SET field_provenance_json = ? WHERE id = 1", ("{json-quebrado",), True),
        ("UPDATE nfce_documents SET warnings_json = ? WHERE id = 1", ('{"nao": "lista"}',), False),
        (
            "UPDATE nfce_documents SET source_url = ? WHERE id = 1",
            ("https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p=vazamento",),
            False,
        ),
        ("UPDATE nfce_items SET quantity = ? WHERE document_id = 1", ("0",), True),
        ("UPDATE nfce_payments SET method = ? WHERE document_id = 1", ("   ",), True),
    ],
)
def test_corrupted_stored_data_raises_persistence_corrupted_data_error(
    tmp_path: Path,
    corrupt_sql: str,
    params: tuple[Any, ...],
    expects_chained_cause: bool,
) -> None:
    manager = DatabaseManager(tmp_path / "corrupt.db")
    manager.initialize_schema()
    doc = _sample_document(access_key=_key(80))

    with manager.transaction() as conn:
        NFCeRepository(conn).save_document(
            doc,
            consultation_status=NFCeConsultationStatus.SUCCESS,
            source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        )
        conn.execute(corrupt_sql, params)

    with manager.connection() as conn:
        repo = NFCeRepository(conn)
        with pytest.raises(PersistenceCorruptedDataError) as exc_info:
            repo.get_by_id(1)
        if expects_chained_cause:
            assert exc_info.value.__cause__ is not None


def test_public_methods_validate_arguments_strictly(db_manager: DatabaseManager) -> None:
    with pytest.raises(TypeError):
        NFCeRepository("not-a-connection")  # type: ignore[arg-type]

    with db_manager.connection() as conn:
        repo = NFCeRepository(conn)

        # Documentos inexistentes com argumentos válidos retornam None / False
        assert repo.get_by_access_key(_key(99)) is None
        assert repo.get_by_id(999) is None
        assert repo.exists_by_access_key(_key(99)) is False
        assert repo.list_documents(issuer_id=999) == []

        for bad_key in ("curta", "A" * 44, "٤" * 44, None, 123, True):
            with pytest.raises(PersistenceIntegrityError):
                repo.exists_by_access_key(bad_key)  # type: ignore[arg-type]
            with pytest.raises(PersistenceIntegrityError):
                repo.get_by_access_key(bad_key)  # type: ignore[arg-type]

        for bad_id in (0, -1, True, False, "1", None):
            with pytest.raises(PersistenceIntegrityError):
                repo.get_by_id(bad_id)  # type: ignore[arg-type]

        for bad_limit in (0, -5, True, "10"):
            with pytest.raises(PersistenceIntegrityError):
                repo.list_documents(limit=bad_limit)  # type: ignore[arg-type]

        for bad_offset in (-1, True, "0"):
            with pytest.raises(PersistenceIntegrityError):
                repo.list_documents(offset=bad_offset)  # type: ignore[arg-type]

        for bad_issuer in (0, -1, True, "1"):
            with pytest.raises(PersistenceIntegrityError):
                repo.list_documents(issuer_id=bad_issuer)  # type: ignore[arg-type]

        with pytest.raises(PersistenceIntegrityError):
            repo.list_documents(issued_from="2026-12-09")  # type: ignore[arg-type]
        with pytest.raises(PersistenceIntegrityError):
            repo.list_documents(issued_to=123)  # type: ignore[arg-type]
