"""Testes unitários e de integração offline para a Subetapa 4.2.1 (interface core)."""

from __future__ import annotations

import logging
import sqlite3
import tomllib
from collections.abc import Generator
from datetime import datetime, timedelta, timezone, tzinfo
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from src.interface.bootstrap import (
    BootstrapError,
    build_workflow_service,
    get_workflow_service,
)
from src.interface.formatters import (
    DASHBOARD_MAX_RECORDS,
    DashboardSummary,
    build_dashboard_summary,
    format_access_key,
    format_brl_money,
    format_cnpj,
    format_datetime_br,
    format_quantity,
    map_workflow_status_feedback,
)
from src.interface.validators import (
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_BYTES,
    UploadValidationResult,
    validate_uploaded_image,
)
from src.models.nfce_document import (
    NFCeConsultationResult,
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeIssuer,
    NFCeItem,
    NFCePayment,
)
from src.repositories.database import SCHEMA_VERSION, DatabaseManager, SchemaVersionError
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.nfce_storage_service import NFCeStorageOutcome
from src.services.nfce_workflow_service import (
    NFCeWorkflowResult,
    NFCeWorkflowService,
    NFCeWorkflowStatus,
)


class _NullOffsetTz(tzinfo):
    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return None

    def dst(self, dt: datetime | None) -> timedelta | None:
        return None

    def tzname(self, dt: datetime | None) -> str | None:
        return "NULL"


@pytest.fixture(autouse=True)
def _clear_streamlit_resource_cache() -> Generator[None, None, None]:
    get_workflow_service.clear()
    yield
    get_workflow_service.clear()


def _key(n: int) -> str:
    return f"4326010000000000000065001{n:09d}1{n:08d}0"


def _synthetic_png(extra_size: int = 32) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + (b"\x00" * extra_size)


def _synthetic_jpeg(extra_size: int = 32) -> bytes:
    return b"\xff\xd8\xff\xe0" + (b"\x00" * extra_size)


def _synthetic_webp(payload_size: int = 24) -> bytes:
    riff_size = (4 + payload_size).to_bytes(4, "little")
    return b"RIFF" + riff_size + b"WEBP" + (b"\x00" * payload_size)


def _synthetic_bmp(pixel_bytes: int = 16) -> bytes:
    header_size = 26
    total_size = header_size + pixel_bytes
    file_header = (
        b"BM"
        + total_size.to_bytes(4, "little")
        + b"\x00\x00\x00\x00"
        + header_size.to_bytes(4, "little")
    )
    dib_header = (12).to_bytes(4, "little") + (b"\x01\x00" * 4)
    return file_header + dib_header + (b"\x00" * pixel_bytes)


def _make_stored_record(
    doc_id: int,
    *,
    issuer_id: int | None = 1,
    cnpj: str | None = "00000000000100",
    issuer_name: str | None = "MERCADO TESTE",
    total_amount: Decimal | None = Decimal("10.00"),
    items_count: int = 1,
    status: NFCeConsultationStatus = NFCeConsultationStatus.SUCCESS,
) -> StoredNFCeRecord:
    items = [
        NFCeItem(
            item_number=idx,
            description=f"PRODUTO {idx}",
            quantity=Decimal("1"),
            unit="UN",
            unit_price=Decimal("10.00"),
            total_price=Decimal("10.00"),
        )
        for idx in range(1, items_count + 1)
    ]
    doc = NFCeDocument(
        access_key=_key(doc_id),
        environment=NFCeEnvironment.PRODUCAO,
        issuer=NFCeIssuer(name=issuer_name, cnpj=cnpj),
        items=items,
        total_amount=total_amount,
        payments=[NFCePayment(method="PIX", amount=Decimal("10.00"))],
    )
    return StoredNFCeRecord(
        document_id=doc_id,
        issuer_id=issuer_id,
        consultation_status=status,
        source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        created_at=datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc),
        document=doc,
    )


# ---------------------------------------------------------------------------
# 6. Configuração Streamlit (.streamlit/config.toml)
# ---------------------------------------------------------------------------


def test_streamlit_config_enforces_10_mib_upload_limit() -> None:
    config_path = Path(".streamlit/config.toml")
    assert config_path.is_file()
    parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert parsed["server"]["maxUploadSize"] == 10


# ---------------------------------------------------------------------------
# 7.1 Bootstrap
# ---------------------------------------------------------------------------


def test_build_workflow_service_initializes_schema_and_leaves_no_open_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[sqlite3.Connection] = []
    real_open = DatabaseManager._open_connection

    def spy_open(self: DatabaseManager) -> sqlite3.Connection:
        conn = real_open(self)
        opened.append(conn)
        return conn

    monkeypatch.setattr(DatabaseManager, "_open_connection", spy_open)

    db_file = tmp_path / "boot" / "app.db"
    workflow = build_workflow_service(db_path=db_file)

    assert isinstance(workflow, NFCeWorkflowService)
    assert db_file.is_file()
    assert workflow.list_history() == []

    # Confirma versão do schema
    check_mgr = DatabaseManager(db_file)
    with check_mgr.connection() as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        assert version == SCHEMA_VERSION

    # Nenhuma conexão permaneceu aberta após bootstrap, list_history e verificação de versão
    assert len(opened) >= 3
    for c in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            c.execute("SELECT 1")


def test_bootstrap_reads_database_path_and_caches_resource_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_a = tmp_path / "cache_a.db"
    db_b = tmp_path / "cache_b.db"
    monkeypatch.setattr("src.interface.bootstrap.load_dotenv", lambda **kw: False)
    monkeypatch.setenv("DATABASE_PATH", str(db_a))

    wf_1 = get_workflow_service()
    wf_2 = get_workflow_service()
    assert wf_1 is wf_2
    assert db_a.is_file()

    # build_workflow_service direto com db_path isolado não contamina nem usa o cache
    isolated = build_workflow_service(db_path=db_b)
    assert isolated is not wf_1
    assert db_b.is_file()

    # Limpeza explícita do cache permite nova instância apontando para outro banco
    get_workflow_service.clear()
    monkeypatch.setenv("DATABASE_PATH", str(db_b))
    wf_3 = get_workflow_service()
    assert wf_3 is not wf_1


def test_bootstrap_controlled_failures_hide_sensitive_paths_and_do_not_mask_type_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("src.interface.bootstrap.load_dotenv", lambda **kw: False)

    # Erro de programação (tipo inválido) NÃO é mascarado como BootstrapError
    with pytest.raises(TypeError):
        build_workflow_service(db_path=123)  # type: ignore[arg-type]

    # Configuração vazia gera BootstrapError controlado
    monkeypatch.setenv("DATABASE_PATH", "   ")
    with pytest.raises(BootstrapError):
        build_workflow_service()

    # Banco com versão futura incompatível -> BootstrapError encadeado sem vazar caminho
    secret_dir = tmp_path / "caminho_secreto_interno"
    secret_db = secret_dir / "incompativel.db"
    mgr = DatabaseManager(secret_db)
    with mgr.transaction() as conn:
        conn.execute("PRAGMA user_version = 99")

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(BootstrapError) as exc_schema:
            build_workflow_service(db_path=secret_db)

    assert isinstance(exc_schema.value.__cause__, SchemaVersionError)
    assert "caminho_secreto_interno" not in str(exc_schema.value)
    assert "caminho_secreto_interno" not in caplog.text

    # Falha de abertura SQLite (apontando para um diretório existente em vez de arquivo)
    dir_as_db = tmp_path / "pasta_nao_arquivo"
    dir_as_db.mkdir()
    with pytest.raises(BootstrapError) as exc_io:
        build_workflow_service(db_path=dir_as_db)
    assert isinstance(exc_io.value.__cause__, (sqlite3.Error, OSError))
    assert "pasta_nao_arquivo" not in str(exc_io.value)


# ---------------------------------------------------------------------------
# 7.2 Formatadores e Agregação do Dashboard
# ---------------------------------------------------------------------------


def test_format_brl_money_precision_negatives_none_and_invalid_values() -> None:
    assert format_brl_money(Decimal("0.00")) == "R$ 0,00"
    assert format_brl_money(Decimal("-0.00")) == "R$ 0,00"
    assert format_brl_money(Decimal("40.64")) == "R$ 40,64"
    assert format_brl_money(Decimal("1234.56")) == "R$ 1.234,56"
    assert format_brl_money(Decimal("1234567.89")) == "R$ 1.234.567,89"
    assert format_brl_money(Decimal("-40.64")) == "-R$ 40,64"
    assert format_brl_money(Decimal("-1234.56")) == "-R$ 1.234,56"
    assert format_brl_money(Decimal("10")) == "R$ 10,00"
    assert format_brl_money(Decimal("14.975")) == "R$ 14,975"
    assert format_brl_money(Decimal("24.9800")) == "R$ 24,9800"
    assert format_brl_money(None) == "Não informado"
    assert format_brl_money(None, fallback="—") == "—"

    for non_finite in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
        with pytest.raises(ValueError):
            format_brl_money(non_finite)

    for bad_type in (40.64, 10, True, "40,64"):
        with pytest.raises(TypeError):
            format_brl_money(bad_type)  # type: ignore[arg-type]


def test_format_quantity_preserves_exact_scale_and_rejects_invalid_inputs() -> None:
    assert format_quantity(Decimal("1")) == "1"
    assert format_quantity(Decimal("1000")) == "1.000"
    assert format_quantity(Decimal("1.046")) == "1,046"
    assert format_quantity(Decimal("0.450")) == "0,450"
    assert format_quantity(Decimal("2.12345")) == "2,12345"
    assert format_quantity(Decimal("-1.500")) == "-1,500"
    assert format_quantity(None) == "Não informado"

    for non_finite in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
        with pytest.raises(ValueError):
            format_quantity(non_finite)

    for bad_type in (1.046, 2, False, "1,046"):
        with pytest.raises(TypeError):
            format_quantity(bad_type)  # type: ignore[arg-type]


def test_format_datetime_br_naive_and_aware() -> None:
    assert format_datetime_br(None) == "Não informada"
    assert format_datetime_br(datetime(2026, 12, 8, 10, 30, 0)) == "08/12/2026 10:30:00"
    assert (
        format_datetime_br(datetime(2026, 12, 8, 10, 30, 0, tzinfo=_NullOffsetTz()))
        == "08/12/2026 10:30:00"
    )
    assert (
        format_datetime_br(datetime(2026, 12, 8, 13, 30, 0, tzinfo=timezone.utc))
        == "08/12/2026 13:30:00 (UTC)"
    )
    tz_br = timezone(timedelta(hours=-3))
    assert (
        format_datetime_br(datetime(2026, 12, 8, 10, 30, 0, tzinfo=tz_br))
        == "08/12/2026 10:30:00 (UTC-03:00)"
    )

    with pytest.raises(TypeError):
        format_datetime_br("2026-12-08")  # type: ignore[arg-type]


def test_format_cnpj_and_access_key_valid_and_invalid() -> None:
    assert format_cnpj("00000000000100") == "00.000.000/0001-00"
    assert format_cnpj("00.000.000/0001-00") == "00.000.000/0001-00"
    assert format_cnpj(None) == "Não informado"
    for invalid_cnpj in ("", "   ", "12345", "0000000000010A", "٠٠000000000100"):
        assert format_cnpj(invalid_cnpj) == "Não informado"
    with pytest.raises(TypeError):
        format_cnpj(12345678901234)  # type: ignore[arg-type]

    valid_key = "43260100000000000000650010000000011000000010"
    assert (
        format_access_key(valid_key)
        == "4326 0100 0000 0000 0000 6500 1000 0000 0110 0000 0010"
    )
    assert format_access_key(None) == "Não informada"
    for invalid_key in ("", "4326", "A" * 44, "٤" * 44):
        assert format_access_key(invalid_key) == "Não informada"
    with pytest.raises(TypeError):
        format_access_key(123)  # type: ignore[arg-type]


def test_build_dashboard_summary_empty_complete_partial_and_issuer_rules() -> None:
    empty = build_dashboard_summary([])
    assert empty == DashboardSummary(
        documents_count=0,
        total_amount=Decimal("0.00"),
        unconfirmed_total_count=0,
        total_items_count=0,
        distinct_issuers_count=0,
        is_limited_sample=False,
    )

    # 2 notas do mesmo issuer_id=1 + 2 notas sem CNPJ/issuer_id mas com MESMO nome (não devem agrupar!)
    # + 1 nota parcial com total_amount=None e emitente completamente vazio
    records = [
        _make_stored_record(1, issuer_id=1, total_amount=Decimal("40.64"), items_count=2),
        _make_stored_record(2, issuer_id=1, total_amount=Decimal("19.36"), items_count=1),
        _make_stored_record(
            3,
            issuer_id=None,
            cnpj=None,
            issuer_name="PADARIA DO BAIRRO",
            total_amount=Decimal("12.50"),
            items_count=3,
        ),
        _make_stored_record(
            4,
            issuer_id=None,
            cnpj=None,
            issuer_name="PADARIA DO BAIRRO",
            total_amount=Decimal("7.50"),
            items_count=1,
        ),
        _make_stored_record(
            5,
            issuer_id=None,
            cnpj=None,
            issuer_name=None,
            total_amount=None,
            items_count=2,
            status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        ),
    ]
    summary = build_dashboard_summary(records)
    assert summary.documents_count == 5
    assert summary.total_amount == Decimal("80.00")
    assert summary.unconfirmed_total_count == 1
    assert summary.total_items_count == 9
    assert summary.distinct_issuers_count == 3  # issuer_id=1 + doc 3 + doc 4
    assert summary.is_limited_sample is False


def test_build_dashboard_summary_exact_1000_vs_1001_truncation_and_invalid_max() -> None:
    assert DASHBOARD_MAX_RECORDS == 1000
    records_1001 = [
        _make_stored_record(i, issuer_id=1, total_amount=Decimal("1.00"), items_count=1)
        for i in range(1, 1002)
    ]

    # Exatamente 1.000 registros -> is_limited_sample=False
    summary_1000 = build_dashboard_summary(records_1001[:1000])
    assert summary_1000.documents_count == 1000
    assert summary_1000.total_amount == Decimal("1000.00")
    assert summary_1000.is_limited_sample is False

    # 1.001 registros -> processa somente os primeiros 1.000 e marca is_limited_sample=True
    summary_1001 = build_dashboard_summary(records_1001)
    assert summary_1001.documents_count == 1000
    assert summary_1001.total_amount == Decimal("1000.00")
    assert summary_1001.is_limited_sample is True

    for bad_max in (0, -1, True, "1000"):
        with pytest.raises(ValueError):
            build_dashboard_summary([], max_records=bad_max)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        build_dashboard_summary("invalido")  # type: ignore[arg-type]


def test_map_workflow_status_feedback_covers_all_six_statuses_safely() -> None:
    rec_ok = _make_stored_record(1, status=NFCeConsultationStatus.SUCCESS)
    rec_partial = _make_stored_record(2, status=NFCeConsultationStatus.PARTIAL_SUCCESS)

    consult_ok = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.SUCCESS,
        document=rec_ok.document,
    )
    consult_partial = NFCeConsultationResult(
        success=True,
        status=NFCeConsultationStatus.PARTIAL_SUCCESS,
        document=rec_partial.document,
    )
    consult_fail = NFCeConsultationResult(
        success=False,
        status=NFCeConsultationStatus.TIMEOUT,
        document=None,
        error_message="Timeout interno",
    )

    cases = [
        NFCeWorkflowResult(
            status=NFCeWorkflowStatus.PERSISTED,
            consultation=consult_ok,
            storage=NFCeStorageOutcome(record=rec_ok, already_exists=False),
        ),
        NFCeWorkflowResult(
            status=NFCeWorkflowStatus.PARTIALLY_PERSISTED,
            consultation=consult_partial,
            storage=NFCeStorageOutcome(record=rec_partial, already_exists=False),
        ),
        NFCeWorkflowResult(
            status=NFCeWorkflowStatus.ALREADY_EXISTS,
            consultation=consult_ok,
            storage=NFCeStorageOutcome(record=rec_ok, already_exists=True),
        ),
        NFCeWorkflowResult(
            status=NFCeWorkflowStatus.CONSULTATION_FAILED,
            consultation=consult_fail,
            storage=None,
            error_message="Falha",
        ),
        NFCeWorkflowResult(
            status=NFCeWorkflowStatus.PERSISTENCE_FAILED,
            consultation=consult_ok,
            storage=None,
            error_message="Erro banco",
        ),
        NFCeWorkflowResult(
            status=NFCeWorkflowStatus.UNEXPECTED_ERROR,
            consultation=None,
            storage=None,
            error_message="Erro inesperado",
        ),
    ]

    titles: set[str] = set()
    for wf_res in cases:
        title, message = map_workflow_status_feedback(wf_res)
        assert isinstance(title, str) and title.strip()
        assert isinstance(message, str) and message.strip()
        assert rec_ok.document.access_key not in title
        assert rec_ok.document.access_key not in message
        assert "autêntica" not in message.lower()
        titles.add(title)

    # Todos os 6 estados possuem títulos distintos, incluindo distinção clara para PERSISTENCE_FAILED
    assert len(titles) == 6

    with pytest.raises(TypeError):
        map_workflow_status_feedback("invalido")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 7.3 Validadores de Upload
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_bytes", "filename", "mime_type", "expected_ext"),
    [
        (_synthetic_png(), "nota.png", "image/png", "png"),
        (_synthetic_png(), "CAMINHO/NOTA.PNG", "image/png; charset=binary", "png"),
        (_synthetic_jpeg(), "foto.jpg", "image/jpeg", "jpg"),
        (_synthetic_jpeg(), "foto.jpeg", None, "jpeg"),
        (_synthetic_webp(), "cupom.webp", "image/webp", "webp"),
        (_synthetic_bmp(), "imagem.bmp", "image/bmp", "bmp"),
    ],
)
def test_validate_uploaded_image_accepts_valid_formats_and_buffer_types(
    raw_bytes: bytes,
    filename: str,
    mime_type: str | None,
    expected_ext: str,
) -> None:
    assert ALLOWED_EXTENSIONS == frozenset({"png", "jpg", "jpeg", "webp", "bmp"})

    for payload in (raw_bytes, bytearray(raw_bytes), memoryview(raw_bytes)):
        res = validate_uploaded_image(payload, filename=filename, mime_type=mime_type)
        assert isinstance(res, UploadValidationResult)
        assert res.is_valid is True
        assert res.error_message is None
        assert res.extension == expected_ext
        assert res.size_bytes == len(raw_bytes)


def test_validate_uploaded_image_rejects_empty_oversized_and_invalid_input_types() -> None:
    # Vazio
    empty_res = validate_uploaded_image(b"", filename="nota.png", mime_type="image/png")
    assert empty_res.is_valid is False
    assert empty_res.size_bytes == 0
    assert empty_res.error_message is not None

    # Exatamente 10 MiB é aceito; 10 MiB + 1 byte é rejeitado
    exact_limit_png = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (MAX_UPLOAD_BYTES - 8))
    assert (
        validate_uploaded_image(
            exact_limit_png,
            filename="limite.png",
            mime_type="image/png",
        ).is_valid
        is True
    )

    oversized_png = exact_limit_png + b"\x00"
    over_res = validate_uploaded_image(
        oversized_png,
        filename="grande.png",
        mime_type="image/png",
    )
    assert over_res.is_valid is False
    assert over_res.size_bytes == MAX_UPLOAD_BYTES + 1

    # Tipos de entrada inválidos
    for bad_data in (None, "nao-bytes", 12345):
        res = validate_uploaded_image(bad_data, filename="nota.png")  # type: ignore[arg-type]
        assert res.is_valid is False


@pytest.mark.parametrize(
    ("payload", "filename", "mime_type"),
    [
        # Nome ausente ou inválido
        (_synthetic_png(), None, "image/png"),
        (_synthetic_png(), "", "image/png"),
        (_synthetic_png(), "   ", "image/png"),
        (_synthetic_png(), "sem_extensao", "image/png"),
        (_synthetic_png(), ".png", "image/png"),
        (_synthetic_png(), "arquivo.", "image/png"),
        (_synthetic_png(), "nota\x00.png", "image/png"),
        # Extensão não permitida
        (_synthetic_png(), "documento.pdf", "application/pdf"),
        (_synthetic_png(), "animacao.gif", "image/gif"),
        # Assinatura incompatível com extensão (JPEG salvo como .png, mesmo com MIME image/png!)
        (_synthetic_jpeg(), "falso.png", "image/png"),
        (_synthetic_png(), "falso.jpg", "image/jpeg"),
        (_synthetic_webp(), "falso.bmp", "image/bmp"),
        # Assinatura incompatível com MIME
        (_synthetic_png(), "nota.png", "image/jpeg"),
        (_synthetic_jpeg(), "nota.jpg", "image/png"),
        (_synthetic_webp(), "nota.webp", "image/png"),
        (_synthetic_bmp(), "nota.bmp", "image/png"),
        # MIME malformado ou tipo inválido
        (_synthetic_png(), "nota.png", ""),
        (_synthetic_png(), "nota.png", "image"),
        (_synthetic_png(), "nota.png", 123),  # type: ignore[list-item]
        # Conteúdo textual disfarçado de imagem (inclusive iniciando com "BM")
        (b"<html><body>nao sou imagem</body></html>", "nota.png", "image/png"),
        (b"BM texto puro tentando fingir que e um arquivo bitmap valido", "nota.bmp", "image/bmp"),
        # Assinaturas truncadas
        (b"\x89PNG", "curto.png", "image/png"),
        (b"\xff\xd8", "curto.jpg", "image/jpeg"),
        (b"RIFF\x10\x00\x00\x00WEB", "curto.webp", "image/webp"),
        (b"BM\x00\x00", "curto.bmp", "image/bmp"),
    ],
)
def test_validate_uploaded_image_rejects_mismatched_corrupted_or_disguised_files(
    payload: bytes,
    filename: str | None,
    mime_type: Any,
) -> None:
    result = validate_uploaded_image(payload, filename=filename, mime_type=mime_type)
    assert result.is_valid is False
    assert result.error_message is not None and result.error_message.strip() != ""


def test_format_percentage_and_signed_brl_delta() -> None:
    from src.interface.formatters import format_percentage, format_signed_brl_delta

    assert format_percentage(Decimal("12.34")) == "12,34%"
    assert format_percentage(Decimal("0")) == "0,00%"
    assert format_percentage(None) == "Não informado"

    assert format_signed_brl_delta(Decimal("50.00")) == "+R$ 50,00"
    assert format_signed_brl_delta(Decimal("-25.50")) == "-R$ 25,50"
    assert format_signed_brl_delta(Decimal("0.00")) == "R$ 0,00"
    assert format_signed_brl_delta(None) == "Não informado"


def test_build_analytics_services_composes_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.interface.bootstrap import DashboardAnalyticsServices, build_analytics_services

    monkeypatch.setattr("src.interface.bootstrap.load_dotenv", lambda **kw: False)
    db_file = tmp_path / "analytics.db"
    wf = build_workflow_service(db_path=db_file)

    container_no_cat = build_analytics_services(
        workflow_service=wf,
        categorization_workflow_service=None,
        db_path=db_file,
    )
    assert isinstance(container_no_cat, DashboardAnalyticsServices)
    assert container_no_cat.financial_service is None
    assert container_no_cat.product_service is not None
    assert container_no_cat.temporal_service is not None
    assert container_no_cat.budget_service is not None
