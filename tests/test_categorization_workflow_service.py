"""Testes offline para Subetapa 4.3.4-A (NFCeCategorizationWorkflowService e agregação por categoria)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.interface.formatters import (
    CategoryAggregationSummary,
    build_category_aggregation,
)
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
from src.repositories.database import DatabaseManager
from src.repositories.nfce_repository import NFCeRepository, PersistenceIntegrityError
from src.repositories.product_categorization_repository import (
    ProductCategorizationRepository,
)
from src.services.categorization_workflow_service import NFCeCategorizationWorkflowService
from src.services.gemini_categorizer import GeminiCategorizer
from src.services.product_categorization_service import ProductCategorizationService
from src.services.product_categorization_storage_service import (
    ProductCategorizationStorageService,
)


def _seed_doc(
    db_path: Path,
    descriptions: list[tuple[str, Decimal | None]],
) -> tuple[DatabaseManager, int, list[int]]:
    mgr = DatabaseManager(db_path)
    mgr.initialize_schema()

    items = [
        NFCeItem(
            description=desc,
            item_number=idx,
            quantity=Decimal("1"),
            unit="UN",
            unit_price=price,
            total_price=price,
            field_provenance={"description": DataProvenance.EXTRACTED_HTML},
        )
        for idx, (desc, price) in enumerate(descriptions, start=1)
    ]
    doc = NFCeDocument(
        access_key="43260100000000000000650010000000011000000001",
        environment=NFCeEnvironment.PRODUCAO,
        issuer=NFCeIssuer(name="MERCADO TESTE", cnpj="12345678000199"),
        items=items,
        total_amount=Decimal("50.00"),
        payments=[NFCePayment(method="PIX", amount=Decimal("50.00"))],
    )
    with mgr.transaction() as conn:
        rec = NFCeRepository(conn).save_document(
            doc,
            consultation_status=NFCeConsultationStatus.SUCCESS,
            source_url="https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce",
        )
        item_refs = ProductCategorizationRepository(conn).list_items_by_document_id(
            rec.document_id
        )
    return mgr, rec.document_id, [r.item_id for r in item_refs]


def _make_gemini_mock(category_name: str = "Limpeza", evidence: str = "OMO") -> MagicMock:
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            [
                {
                    "item_index": 0,
                    "status": "classified",
                    "category": category_name,
                    "confidence": "high",
                    "evidence": evidence,
                    "justification": f"{evidence} pertence à categoria {category_name}.",
                }
            ]
        )
    )
    return client


# ---------------------------------------------------------------------------
# 1. Orquestração (NFCeCategorizationWorkflowService)
# ---------------------------------------------------------------------------


def test_categorize_document_classifies_new_items_and_reuses_persisted_without_gemini(
    tmp_path: Path,
) -> None:
    mgr, doc_id, item_ids = _seed_doc(
        tmp_path / "wf1.db",
        [
            ("BANANA PRATA KG", Decimal("8.00")),
            ("OMO LAVAGEM PERFEITA 1KG", Decimal("18.90")),
            ("OMO LAVAGEM PERFEITA 1KG", Decimal("18.90")),  # descrição repetida
        ],
    )
    gemini_client = _make_gemini_mock("Limpeza", "OMO")
    cat_service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=gemini_client),
    )
    storage = ProductCategorizationStorageService(mgr)
    wf = NFCeCategorizationWorkflowService(cat_service, storage)

    first = wf.categorize_document(doc_id)
    assert [r.item_id for r in first] == item_ids
    assert first[0].result.category is ProductCategory.HORTIFRUTI
    assert first[1].result.category is ProductCategory.LIMPEZA
    assert first[2].result.category is ProductCategory.LIMPEZA
    assert gemini_client.models.generate_content.call_count == 2  # 2 itens elegíveis

    # Segunda execução: tudo já persistido -> ZERO chamadas ao Gemini
    gemini_client.models.generate_content.reset_mock()
    second = wf.categorize_document(doc_id)
    assert [r.item_id for r in second] == item_ids
    gemini_client.models.generate_content.assert_not_called()


def test_categorize_document_reuses_ambiguous_and_unclassified_and_respects_flags(
    tmp_path: Path,
) -> None:
    mgr, doc_id, item_ids = _seed_doc(
        tmp_path / "wf2.db",
        [
            ("PRODUTO A", Decimal("5.00")),
            ("PRODUTO B", Decimal("6.00")),
            ("PRODUTO C", Decimal("7.00")),
        ],
    )
    storage = ProductCategorizationStorageService(mgr)
    storage.save_batch(
        [
            (
                item_ids[0],
                ProductCategorizationResult(
                    category=None,
                    status=CategorizationStatus.AMBIGUOUS,
                    method=CategorizationMethod.DETERMINISTIC_RULE,
                    confidence=ConfidenceLevel.LOW,
                    justification="Ambíguo.",
                    classifier_version="deterministic-rules-v1",
                ),
            ),
            (
                item_ids[1],
                ProductCategorizationResult(
                    category=None,
                    status=CategorizationStatus.UNCLASSIFIED,
                    method=CategorizationMethod.GEMINI_SEMANTIC,
                    confidence=ConfidenceLevel.LOW,
                    justification="Sem evidência.",
                    classifier_version="gemini-semantic-v1",
                ),
            ),
            (
                item_ids[2],
                ProductCategorizationResult(
                    category=None,
                    status=CategorizationStatus.FALLBACK_UNAVAILABLE,
                    method=CategorizationMethod.NONE,
                    confidence=ConfidenceLevel.LOW,
                    justification="Indisponível.",
                    classifier_version="gemini-semantic-v1",
                ),
            ),
        ]
    )

    gemini_client = _make_gemini_mock("Outros", "PRODUTO")
    cat_service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=gemini_client),
    )
    wf = NFCeCategorizationWorkflowService(cat_service, storage)

    # Padrão: não reprocessa AMBIGUOUS, UNCLASSIFIED nem FALLBACK_UNAVAILABLE
    res_default = wf.categorize_document(doc_id)
    assert len(res_default) == 3
    gemini_client.models.generate_content.assert_not_called()

    # retry_fallback=True: reprocessa APENAS item_ids[2] (FALLBACK_UNAVAILABLE)
    res_retry = wf.categorize_document(doc_id, retry_fallback=True)
    assert gemini_client.models.generate_content.call_count == 1
    assert res_retry[0].result.status is CategorizationStatus.AMBIGUOUS
    assert res_retry[1].result.status is CategorizationStatus.UNCLASSIFIED
    assert res_retry[2].result.status is CategorizationStatus.CLASSIFIED

    # force_reclassify=True: reclassifica todos (inclusive AMBIGUOUS e UNCLASSIFIED)
    gemini_client.models.generate_content.reset_mock()
    res_forced = wf.categorize_document(doc_id, force_reclassify=True)
    assert gemini_client.models.generate_content.call_count == 3
    assert all(r.result.status is CategorizationStatus.CLASSIFIED for r in res_forced)


def test_categorize_document_handles_empty_items_invalid_doc_id_and_failures(
    tmp_path: Path,
) -> None:
    mgr = DatabaseManager(tmp_path / "empty.db")
    mgr.initialize_schema()
    storage = ProductCategorizationStorageService(mgr)
    cat_service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=_make_gemini_mock()),
    )
    wf = NFCeCategorizationWorkflowService(cat_service, storage)

    with pytest.raises(ValueError, match="document_id"):
        wf.categorize_document(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="document_id"):
        wf.categorize_document(0)

    # Documento inexistente / sem itens retorna lista vazia
    assert wf.categorize_document(9999) == []

    # Falha de persistência é propagada de forma controlada
    mgr2, doc_id, _ = _seed_doc(tmp_path / "fail.db", [("BANANA PRATA KG", Decimal("5.00"))])
    failing_storage = ProductCategorizationStorageService(mgr2)
    failing_storage.save_batch = MagicMock(  # type: ignore[method-assign]
        side_effect=PersistenceIntegrityError("falha controlada")
    )
    wf_fail = NFCeCategorizationWorkflowService(cat_service, failing_storage)
    with pytest.raises(PersistenceIntegrityError):
        wf_fail.categorize_document(doc_id)


# ---------------------------------------------------------------------------
# 2. Agregação Financeira por Categoria (build_category_aggregation)
# ---------------------------------------------------------------------------


def test_build_category_aggregation_uses_decimal_and_isolates_non_classified_items() -> None:
    assert build_category_aggregation([]) == CategoryAggregationSummary(
        by_category=(),
        total_classified_amount=Decimal("0.00"),
        classified_confirmed_price_count=0,
        classified_unconfirmed_price_count=0,
        unclassified_count=0,
        ambiguous_count=0,
        fallback_unavailable_count=0,
    )

    def _item(desc: str, price: Decimal | None) -> NFCeItem:
        return NFCeItem(description=desc, total_price=price)

    def _res(
        cat: ProductCategory | None,
        status: CategorizationStatus,
    ) -> ProductCategorizationResult:
        method = (
            CategorizationMethod.DETERMINISTIC_RULE
            if status in {CategorizationStatus.CLASSIFIED, CategorizationStatus.AMBIGUOUS}
            else CategorizationMethod.NONE
        )
        conf = ConfidenceLevel.HIGH if status is CategorizationStatus.CLASSIFIED else ConfidenceLevel.LOW
        just = "Regra." if status in {CategorizationStatus.CLASSIFIED, CategorizationStatus.AMBIGUOUS} else None
        return ProductCategorizationResult(
            category=cat,
            status=status,
            method=method,
            confidence=conf,
            justification=just,
            classifier_version="v1",
        )

    summary = build_category_aggregation(
        [
            (_item("BANANA", Decimal("10.15")), _res(ProductCategory.HORTIFRUTI, CategorizationStatus.CLASSIFIED)),
            (_item("MACA", Decimal("5.25")), _res(ProductCategory.HORTIFRUTI, CategorizationStatus.CLASSIFIED)),
            (_item("LEITE", None), _res(ProductCategory.LATICINIOS, CategorizationStatus.CLASSIFIED)),
            (_item("SAB LIQ", Decimal("20.00")), _res(None, CategorizationStatus.AMBIGUOUS)),
            (_item("DESCONHECIDO", Decimal("30.00")), _res(None, CategorizationStatus.UNCLASSIFIED)),
            (_item("SEM API", Decimal("40.00")), _res(None, CategorizationStatus.FALLBACK_UNAVAILABLE)),
            (_item("SEM REGISTRO", Decimal("50.00")), None),
        ]
    )

    assert isinstance(summary.total_classified_amount, Decimal)
    assert summary.total_classified_amount == Decimal("15.40")
    assert summary.classified_confirmed_price_count == 2
    assert summary.classified_unconfirmed_price_count == 1
    assert summary.ambiguous_count == 1
    assert summary.unclassified_count == 2  # UNCLASSIFIED + None
    assert summary.fallback_unavailable_count == 1

    assert len(summary.by_category) == 2
    assert summary.by_category[0].category is ProductCategory.HORTIFRUTI
    assert summary.by_category[0].total_amount == Decimal("15.40")
    assert summary.by_category[0].confirmed_price_items_count == 2
    assert summary.by_category[1].category is ProductCategory.LATICINIOS
    assert summary.by_category[1].total_amount == Decimal("0.00")
    assert summary.by_category[1].unconfirmed_price_items_count == 1
