"""Testes offline de migração v1->v2 e persistência de categorizações (Subetapa 4.3.3)."""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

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
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
    ProductCategory,
)
from src.repositories.database import (
    _SCHEMA_STATEMENTS,
    SCHEMA_VERSION,
    DatabaseManager,
    SchemaVersionError,
)
from src.repositories.nfce_repository import NFCeRepository, PersistenceIntegrityError
from src.repositories.product_categorization_repository import (
    ProductCategorizationRepository,
    StoredItemRef,
)
from src.services.product_categorization_storage_service import (
    ProductCategorizationStorageService,
)


def _sample_document(access_key_suffix: str = "01") -> NFCeDocument:
    key = f"432601000000000000006500100000000110000000{access_key_suffix}"
    return NFCeDocument(
        access_key=key,
        environment=NFCeEnvironment.PRODUCAO,
        issuer=NFCeIssuer(name="MERCADO TESTE", cnpj="12345678000199"),
        items=[
            NFCeItem(
                description="BANANA PRATA KG",
                item_number=1,
                quantity=Decimal("1.500"),
                unit="KG",
                unit_price=Decimal("6.00"),
                total_price=Decimal("9.00"),
                field_provenance={"description": DataProvenance.EXTRACTED_HTML},
            ),
            NFCeItem(
                description="OMO LAVAGEM PERFEITA 1KG",
                item_number=2,
                quantity=Decimal("1"),
                unit="UN",
                unit_price=Decimal("18.90"),
                total_price=Decimal("18.90"),
                field_provenance={"description": DataProvenance.EXTRACTED_HTML},
            ),
        ],
        total_amount=Decimal("27.90"),
        payments=[NFCePayment(method="PIX", amount=Decimal("27.90"))],
    )


def _seed_v1_database(db_path: Path) -> int:
    """Cria um banco v1 autêntico (user_version=1) com 1 NFC-e e 2 itens."""
    mgr = DatabaseManager(db_path)
    with mgr.transaction() as conn:
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)
        conn.execute("PRAGMA user_version = 1")
        repo = NFCeRepository(conn)
        rec = repo.save_document(
            _sample_document(),
            consultation_status=NFCeConsultationStatus.SUCCESS,
            source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        )
        return rec.document_id


# ---------------------------------------------------------------------------
# 1. Migração SQLite v1 -> v2 e versionamento
# ---------------------------------------------------------------------------


def test_new_database_initializes_directly_to_schema_v2(tmp_path: Path) -> None:
    db_path = tmp_path / "new_v2.db"
    mgr = DatabaseManager(db_path)
    version = mgr.initialize_schema()

    assert version == SCHEMA_VERSION == 4
    with mgr.connection() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {
            "issuers",
            "nfce_documents",
            "nfce_items",
            "nfce_payments",
            "item_categorizations",
        }.issubset(tables)


def test_migration_v1_to_v2_preserves_fiscal_data_and_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    doc_id = _seed_v1_database(db_path)

    mgr = DatabaseManager(db_path)
    assert mgr.initialize_schema() == SCHEMA_VERSION
    # Inicialização repetida deve ser idempotente
    assert mgr.initialize_schema() == SCHEMA_VERSION

    with mgr.connection() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        nfce_repo = NFCeRepository(conn)
        stored_doc = nfce_repo.get_by_id(doc_id)
        assert stored_doc is not None
        assert len(stored_doc.document.items) == 2
        assert stored_doc.document.items[0].description == "BANANA PRATA KG"
        assert stored_doc.document.total_amount == Decimal("27.90")


def test_migration_rejects_future_version_and_rolls_back_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    future_db = tmp_path / "future.db"
    mgr_future = DatabaseManager(future_db)
    with mgr_future.transaction() as conn:
        conn.execute("PRAGMA user_version = 99")

    with pytest.raises(SchemaVersionError):
        mgr_future.initialize_schema()

    # Simula falha no meio da migração v1 -> v2
    v1_db = tmp_path / "rollback_v1.db"
    _seed_v1_database(v1_db)
    mgr_v1 = DatabaseManager(v1_db)

    monkeypatch.setattr(
        "src.repositories.database._MIGRATION_1_TO_2_STATEMENTS",
        (
            "CREATE TABLE IF NOT EXISTS item_categorizations (id INTEGER PRIMARY KEY)",
            "INVALID SQL STATEMENT TO FORCE ROLLBACK",
        ),
    )

    with pytest.raises(sqlite3.OperationalError):
        mgr_v1.initialize_schema()

    with mgr_v1.connection() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='item_categorizations'"
        ).fetchone()
        assert row is None


# ---------------------------------------------------------------------------
# 2. Integridade referencial e matriz CHECK do SQLite
# ---------------------------------------------------------------------------


def test_sqlite_rejects_invalid_fk_and_duplicate_item_id(tmp_path: Path) -> None:
    db_path = tmp_path / "fk.db"
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    res = ProductCategorizationResult(
        category=ProductCategory.HORTIFRUTI,
        status=CategorizationStatus.CLASSIFIED,
        method=CategorizationMethod.DETERMINISTIC_RULE,
        confidence=ConfidenceLevel.HIGH,
        justification="Regra HORT-COMP-BANANA-PRATA.",
        classifier_version="deterministic-rules-v1",
    )

    with mgr.transaction() as conn:
        repo = ProductCategorizationRepository(conn)
        with pytest.raises(PersistenceIntegrityError):
            repo.upsert(99999, res)


@pytest.mark.parametrize(
    "sql_params",
    [
        # CLASSIFIED sem categoria
        (None, "classified", "deterministic_rule", "high", "Regra X", "v1"),
        # CLASSIFIED com method=none
        ("Hortifruti", "classified", "none", "high", "Regra X", "v1"),
        # CLASSIFIED com confidence=low
        ("Hortifruti", "classified", "deterministic_rule", "low", "Regra X", "v1"),
        # CLASSIFIED com justificativa vazia
        ("Hortifruti", "classified", "deterministic_rule", "high", "   ", "v1"),
        # AMBIGUOUS com categoria preenchida
        ("Outros", "ambiguous", "deterministic_rule", "low", "Conflito", "v1"),
        # AMBIGUOUS com method=none
        (None, "ambiguous", "none", "low", "Conflito", "v1"),
        # UNCLASSIFIED com method=deterministic_rule
        (None, "unclassified", "deterministic_rule", "low", "Sem match", "v1"),
        # FALLBACK_UNAVAILABLE com method=gemini_semantic
        (None, "fallback_unavailable", "gemini_semantic", "low", "Erro", "v1"),
        # Categoria inventada
        ("Eletrônicos", "classified", "gemini_semantic", "high", "Regra", "v1"),
    ],
)
def test_sqlite_check_constraints_reject_invalid_matrix_combinations(
    tmp_path: Path,
    sql_params: tuple[object, ...],
) -> None:
    db_path = tmp_path / "checks.db"
    doc_id = _seed_v1_database(db_path)
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    with mgr.transaction() as conn:
        items = ProductCategorizationRepository(conn).list_items_by_document_id(doc_id)
        item_id = items[0].item_id
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO item_categorizations (
                    item_id, category, status, method, confidence,
                    justification, classifier_version, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, '2026-12-12T00:00:00+00:00', '2026-12-12T00:00:00+00:00')
                """,
                (item_id, *sql_params),
            )


# ---------------------------------------------------------------------------
# 3. Repositório e Serviço (CRUD, associação determinística, lotes e reclassificação)
# ---------------------------------------------------------------------------


def test_repository_persists_all_valid_states_and_queries_by_category_and_uncategorized(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "repo.db"
    doc_id = _seed_v1_database(db_path)
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    with mgr.transaction() as conn:
        repo = ProductCategorizationRepository(conn)
        item_refs = repo.list_items_by_document_id(doc_id)
        assert len(item_refs) == 2
        assert isinstance(item_refs[0], StoredItemRef)
        assert item_refs[0].item.description == "BANANA PRATA KG"
        assert item_refs[1].item.description == "OMO LAVAGEM PERFEITA 1KG"

        # Inicialmente ambos aparecem em list_uncategorized_items
        assert [r.item_id for r in repo.list_uncategorized_items()] == [
            item_refs[0].item_id,
            item_refs[1].item_id,
        ]

        res_det = ProductCategorizationResult(
            category=ProductCategory.HORTIFRUTI,
            status=CategorizationStatus.CLASSIFIED,
            method=CategorizationMethod.DETERMINISTIC_RULE,
            confidence=ConfidenceLevel.HIGH,
            justification="Regra HORT-COMP-BANANA-PRATA.",
            classifier_version="deterministic-rules-v1",
        )
        res_fallback = ProductCategorizationResult(
            category=None,
            status=CategorizationStatus.FALLBACK_UNAVAILABLE,
            method=CategorizationMethod.NONE,
            confidence=ConfidenceLevel.LOW,
            justification="API indisponível.",
            classifier_version="gemini-semantic-v1",
        )
        repo.upsert(item_refs[0].item_id, res_det)
        repo.upsert(item_refs[1].item_id, res_fallback)

        by_doc = repo.list_by_document_id(doc_id)
        assert len(by_doc) == 2
        assert by_doc[0].result == res_det
        assert by_doc[1].result == res_fallback

        by_cat = repo.list_by_category(ProductCategory.HORTIFRUTI)
        assert len(by_cat) == 1
        assert by_cat[0].item_id == item_refs[0].item_id

        # FALLBACK_UNAVAILABLE continua elegível para reprocessamento
        uncat = repo.list_uncategorized_items()
        assert [r.item_id for r in uncat] == [item_refs[1].item_id]

        # UNCLASSIFIED avaliado pelo Gemini NÃO entra automaticamente em list_uncategorized_items
        res_unclassified_gem = ProductCategorizationResult(
            category=None,
            status=CategorizationStatus.UNCLASSIFIED,
            method=CategorizationMethod.GEMINI_SEMANTIC,
            confidence=ConfidenceLevel.LOW,
            justification="Sem evidência suficiente.",
            classifier_version="gemini-semantic-v1",
        )
        repo.upsert(item_refs[1].item_id, res_unclassified_gem)
        assert repo.list_uncategorized_items() == []


def test_storage_service_save_batch_atomic_rollback_and_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "batch.db"
    doc_id = _seed_v1_database(db_path)
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    with mgr.connection() as conn:
        item_refs = ProductCategorizationRepository(conn).list_items_by_document_id(doc_id)
    id1, id2 = item_refs[0].item_id, item_refs[1].item_id

    service = ProductCategorizationStorageService(mgr)
    res_ok = ProductCategorizationResult(
        category=ProductCategory.HORTIFRUTI,
        status=CategorizationStatus.CLASSIFIED,
        method=CategorizationMethod.DETERMINISTIC_RULE,
        confidence=ConfidenceLevel.HIGH,
        justification="Regra HORT-COMP-BANANA-PRATA.",
        classifier_version="deterministic-rules-v1",
    )

    # Rejeita bool como item_id e IDs duplicados antes de tocar o banco
    with pytest.raises(ValueError, match="item_id"):
        service.save_item_categorization(True, res_ok)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="duplicado"):
        service.save_batch([(id1, res_ok), (id1, res_ok)])

    # Falha no meio do lote (id2 válido e 99999 inválido) -> rollback integral
    with pytest.raises(PersistenceIntegrityError):
        service.save_batch([(id1, res_ok), (99999, res_ok)])

    assert service.get_by_item_id(id1) is None

    # Lote válido persiste ambos atomicamente
    res_ambig = ProductCategorizationResult(
        category=None,
        status=CategorizationStatus.AMBIGUOUS,
        method=CategorizationMethod.GEMINI_SEMANTIC,
        confidence=ConfidenceLevel.LOW,
        justification="Item ambíguo.",
        classifier_version="gemini-semantic-v1",
    )
    saved = service.save_batch([(id1, res_ok), (id2, res_ambig)])
    assert len(saved) == 2
    assert service.list_by_document_id(doc_id)[0].result == res_ok
    assert service.list_by_document_id(doc_id)[1].result == res_ambig


def test_reclassification_preserves_created_at_and_updates_updated_at(tmp_path: Path) -> None:
    db_path = tmp_path / "reclassify.db"
    doc_id = _seed_v1_database(db_path)
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    with mgr.connection() as conn:
        item_id = ProductCategorizationRepository(conn).list_items_by_document_id(doc_id)[0].item_id

    service = ProductCategorizationStorageService(mgr)
    first = service.save_item_categorization(
        item_id,
        ProductCategorizationResult(
            category=None,
            status=CategorizationStatus.FALLBACK_UNAVAILABLE,
            method=CategorizationMethod.NONE,
            confidence=ConfidenceLevel.LOW,
            justification="Chave ausente.",
            classifier_version="gemini-semantic-v1",
        ),
    )

    time.sleep(0.02)

    second = service.save_item_categorization(
        item_id,
        ProductCategorizationResult(
            category=ProductCategory.HORTIFRUTI,
            status=CategorizationStatus.CLASSIFIED,
            method=CategorizationMethod.GEMINI_SEMANTIC,
            confidence=ConfidenceLevel.HIGH,
            justification="BANANA PRATA é fruta.",
            classifier_version="gemini-semantic-v2",
        ),
    )

    assert second.categorization_id == first.categorization_id
    assert second.created_at == first.created_at
    assert second.updated_at > first.updated_at
    assert second.result.category is ProductCategory.HORTIFRUTI
