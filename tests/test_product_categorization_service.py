"""Testes offline com mocks para a Subetapa 4.3.2 (GeminiCategorizer e ProductCategorizationService)."""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors

from src.models.nfce_document import DataProvenance, NFCeItem
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
    ProductCategory,
)
from src.services.gemini_categorizer import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_CLASSIFIER_VERSION,
    MAX_DESCRIPTION_LENGTH,
    MAX_GEMINI_BATCH_SIZE,
    GeminiCategorizer,
)
from src.services.product_categorization_service import ProductCategorizationService


def _item(
    description: str,
    *,
    unit: str | None = "UN",
    ean: str | None = "7890000000011",
    total_price: Decimal | None = Decimal("10.00"),
) -> NFCeItem:
    return NFCeItem(
        description=description,
        item_number=1,
        code="1001",
        ean=ean,
        quantity=Decimal("1"),
        unit=unit,
        unit_price=total_price,
        total_price=total_price,
        discount_amount=Decimal("0.00"),
        field_provenance={"description": DataProvenance.EXTRACTED_HTML},
    )


def _mock_gemini_client(payload_or_exc: Any, *, model_version: str | None = None) -> MagicMock:
    client = MagicMock()
    if isinstance(payload_or_exc, BaseException):
        client.models.generate_content.side_effect = payload_or_exc
    elif callable(payload_or_exc):
        client.models.generate_content.side_effect = payload_or_exc
    else:
        text = (
            payload_or_exc
            if isinstance(payload_or_exc, str)
            else json.dumps(payload_or_exc, ensure_ascii=False)
        )
        client.models.generate_content.return_value = SimpleNamespace(
            text=text,
            model_version=model_version,
        )
    return client


# ---------------------------------------------------------------------------
# 1. Configuração, credenciais e modelo Gemini
# ---------------------------------------------------------------------------


def test_gemini_model_reads_env_and_constructor_overrides_without_hardcoded_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.services.gemini_categorizer.load_dotenv", lambda **kw: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    default_cat = GeminiCategorizer()
    assert default_cat.model_name == DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert default_cat.is_available() is False

    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-env")
    env_cat = GeminiCategorizer()
    assert env_cat.model_name == "gemini-custom-env"

    override_cat = GeminiCategorizer(model="gemini-constructor-override")
    assert override_cat.model_name == "gemini-constructor-override"


def test_missing_api_key_never_constructs_genai_client_and_returns_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.services.gemini_categorizer.load_dotenv", lambda **kw: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    mock_ctor = MagicMock(side_effect=AssertionError("Client não deve ser construído sem chave"))
    monkeypatch.setattr("src.services.gemini_categorizer.genai.Client", mock_ctor)

    cat = GeminiCategorizer()
    res = cat.classify_item(_item("OMO LAVAGEM PERFEITA 1KG"))

    mock_ctor.assert_not_called()
    assert res.status is CategorizationStatus.FALLBACK_UNAVAILABLE
    assert res.method is CategorizationMethod.NONE
    assert res.confidence is ConfidenceLevel.LOW
    assert res.category is None


# ---------------------------------------------------------------------------
# 2. Validação estruturada, evidência literal e justificativa no GeminiCategorizer
# ---------------------------------------------------------------------------


def test_gemini_valid_structured_response_with_literal_evidence_and_model_version() -> None:
    client = _mock_gemini_client(
        [
            {
                "item_index": 0,
                "status": "classified",
                "category": "Limpeza",
                "confidence": "high",
                "evidence": "OMO LAVAGEM",
                "justification": "OMO LAVAGEM identifica sabão para lavagem de roupas na categoria Limpeza.",
            }
        ],
        model_version="gemini-3.5-flash-lite-001",
    )
    cat = GeminiCategorizer(client=client)
    res = cat.classify_item(_item("OMO LAVAGEM PERFEITA 1KG"))

    assert res.status is CategorizationStatus.CLASSIFIED
    assert res.category is ProductCategory.LIMPEZA
    assert res.method is CategorizationMethod.GEMINI_SEMANTIC
    assert res.confidence is ConfidenceLevel.HIGH
    assert "gemini-3.5-flash-lite-001" in res.classifier_version
    assert "OMO LAVAGEM" in (res.justification or "")


@pytest.mark.parametrize(
    ("entry", "expected_status", "expected_method"),
    [
        # Evidência fabricada (não consta na descrição)
        (
            {
                "item_index": 0,
                "status": "classified",
                "category": "Bebidas",
                "confidence": "high",
                "evidence": "REFRIGERANTE COLA",
                "justification": "REFRIGERANTE COLA é uma bebida gaseificada.",
            },
            CategorizationStatus.UNCLASSIFIED,
            CategorizationMethod.GEMINI_SEMANTIC,
        ),
        # Evidência vazia
        (
            {
                "item_index": 0,
                "status": "classified",
                "category": "Limpeza",
                "confidence": "high",
                "evidence": "   ",
                "justification": "Sabão em pó para roupas.",
            },
            CategorizationStatus.UNCLASSIFIED,
            CategorizationMethod.GEMINI_SEMANTIC,
        ),
        # Justificativa vazia
        (
            {
                "item_index": 0,
                "status": "classified",
                "category": "Limpeza",
                "confidence": "high",
                "evidence": "OMO",
                "justification": "   ",
            },
            CategorizationStatus.UNCLASSIFIED,
            CategorizationMethod.GEMINI_SEMANTIC,
        ),
        # Justificativa genérica
        (
            {
                "item_index": 0,
                "status": "classified",
                "category": "Limpeza",
                "confidence": "high",
                "evidence": "OMO",
                "justification": "Produto identificado.",
            },
            CategorizationStatus.UNCLASSIFIED,
            CategorizationMethod.GEMINI_SEMANTIC,
        ),
        # Confiança LOW nunca promovida a CLASSIFIED
        (
            {
                "item_index": 0,
                "status": "classified",
                "category": "Limpeza",
                "confidence": "low",
                "evidence": "OMO",
                "justification": "OMO provavelmente é produto de limpeza.",
            },
            CategorizationStatus.UNCLASSIFIED,
            CategorizationMethod.GEMINI_SEMANTIC,
        ),
        # Categoria inexistente fora do enum
        (
            {
                "item_index": 0,
                "status": "classified",
                "category": "Eletrônicos",
                "confidence": "high",
                "evidence": "OMO",
                "justification": "OMO é produto inventado.",
            },
            CategorizationStatus.FALLBACK_UNAVAILABLE,
            CategorizationMethod.NONE,
        ),
    ],
)
def test_gemini_rejects_invalid_evidence_justification_low_confidence_and_unknown_category(
    entry: dict[str, Any],
    expected_status: CategorizationStatus,
    expected_method: CategorizationMethod,
) -> None:
    client = _mock_gemini_client([entry])
    cat = GeminiCategorizer(client=client)
    res = cat.classify_item(_item("OMO MULTIUSO 1KG"))

    assert res.status is expected_status
    assert res.method is expected_method
    assert res.category is None
    assert res.confidence is ConfidenceLevel.LOW


# ---------------------------------------------------------------------------
# 3. Falhas de infraestrutura, JSON inválido e segurança de logs/payload
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload_or_exc",
    [
        "",
        "   ",
        "{json invalido",
        {"nao": "e lista"},
        genai_errors.APIError(429, {"error": {"message": "rate limit"}}),
        genai_errors.APIError(500, {"error": {"message": "internal error"}}),
        TimeoutError("request timed out"),
        ConnectionError("network unreachable"),
    ],
)
def test_gemini_handles_api_errors_timeouts_and_invalid_json_safely(
    payload_or_exc: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _mock_gemini_client(payload_or_exc)
    cat = GeminiCategorizer(client=client)

    with caplog.at_level(logging.DEBUG):
        res = cat.classify_item(_item("PRODUTO X DESCONHECIDO"))

    assert res.status is CategorizationStatus.FALLBACK_UNAVAILABLE
    assert res.method is CategorizationMethod.NONE
    assert res.category is None
    assert res.confidence is ConfidenceLevel.LOW
    assert "PRODUTO X DESCONHECIDO" not in caplog.text


# ---------------------------------------------------------------------------
# 4. Orquestração Híbrida (ProductCategorizationService)
# ---------------------------------------------------------------------------


def test_hybrid_service_does_not_call_gemini_for_deterministic_classified_items() -> None:
    client = _mock_gemini_client([])
    service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=client),
    )

    res = service.categorize_item(_item("BANANA PRATA KG"))
    assert res.status is CategorizationStatus.CLASSIFIED
    assert res.category is ProductCategory.HORTIFRUTI
    assert res.method is CategorizationMethod.DETERMINISTIC_RULE
    client.models.generate_content.assert_not_called()


def test_hybrid_service_resolves_unknown_and_eligible_ambiguity_via_gemini() -> None:
    def _fake_generate(*, model: str, contents: str, config: Any) -> Any:
        return SimpleNamespace(
            text=json.dumps(
                [
                    {
                        "item_index": 0,
                        "status": "classified",
                        "category": "Produtos industrializados",
                        "confidence": "medium",
                        "evidence": "NESCAU",
                        "justification": "NESCAU é achocolatado em pó industrializado.",
                    },
                    {
                        "item_index": 1,
                        "status": "classified",
                        "category": "Higiene pessoal",
                        "confidence": "medium",
                        "evidence": "SAB LIQ",
                        "justification": "SAB LIQ NIVEA refere-se a sabonete líquido corporal.",
                    },
                ]
            ),
            model_version="gemini-3.5-flash-lite",
        )

    client = _mock_gemini_client(_fake_generate)
    service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=client),
    )

    results = service.categorize_items(
        [
            _item("NESCAU 2.0 400G"),
            _item("SAB.LIQ. NIVEA 250ML"),
        ]
    )

    assert len(results) == 2
    assert results[0].category is ProductCategory.PRODUTOS_INDUSTRIALIZADOS
    assert results[0].method is CategorizationMethod.GEMINI_SEMANTIC
    assert results[1].category is ProductCategory.HIGIENE_PESSOAL
    assert results[1].method is CategorizationMethod.GEMINI_SEMANTIC


def test_hybrid_service_preserves_ambiguity_when_gemini_fails_or_is_insufficient() -> None:
    client = _mock_gemini_client(TimeoutError("timeout"))
    service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=client),
    )

    # SAB.LIQ. NEUTRO é AMBIGUOUS determinístico; falha do Gemini preserva AMBIGUOUS
    res_sab = service.categorize_item(_item("SAB.LIQ. NEUTRO 500ML"))
    assert res_sab.status is CategorizationStatus.AMBIGUOUS
    assert res_sab.method is CategorizationMethod.DETERMINISTIC_RULE
    assert res_sab.category is None

    # CESTA BASICA não deve sequer chamar Gemini
    client.models.generate_content.reset_mock()
    res_cesta = service.categorize_item(_item("CESTA BASICA ECONOMICA 15 ITENS"))
    assert res_cesta.status is CategorizationStatus.AMBIGUOUS
    client.models.generate_content.assert_not_called()


def test_hybrid_service_blocks_oversized_description_and_disabled_fallback() -> None:
    client = _mock_gemini_client([])
    service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=client),
    )

    long_desc = "PRODUTO DESCONHECIDO " + ("X" * MAX_DESCRIPTION_LENGTH)
    res_long = service.categorize_item(_item(long_desc))
    assert res_long.status is CategorizationStatus.UNCLASSIFIED
    assert res_long.method is CategorizationMethod.NONE
    assert "160" in (res_long.justification or "")
    client.models.generate_content.assert_not_called()

    disabled_service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=client),
        enable_gemini_fallback=False,
    )
    res_disabled = disabled_service.categorize_item(_item("PRODUTO DESCONHECIDO"))
    assert res_disabled.status is CategorizationStatus.FALLBACK_UNAVAILABLE
    client.models.generate_content.assert_not_called()


# ---------------------------------------------------------------------------
# 5. Lotes (> 30 itens), sublotes isolados, deduplicação e integridade
# ---------------------------------------------------------------------------


def test_batch_deduplication_and_unit_distinction() -> None:
    calls: list[str] = []

    def _fake_generate(*, model: str, contents: str, config: Any) -> Any:
        calls.append(contents)
        return SimpleNamespace(
            text=json.dumps(
                [
                    {
                        "item_index": 0,
                        "status": "classified",
                        "category": "Limpeza",
                        "confidence": "medium",
                        "evidence": "YPÊ",
                        "justification": "YPÊ UN refere-se a produto de limpeza.",
                    },
                    {
                        "item_index": 1,
                        "status": "classified",
                        "category": "Limpeza",
                        "confidence": "medium",
                        "evidence": "YPÊ",
                        "justification": "YPÊ LT refere-se a produto de limpeza.",
                    },
                ]
            )
        )

    client = _mock_gemini_client(_fake_generate)
    service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=client),
    )

    items = [
        _item("YPÊ CONCENTRADO", unit="UN"),
        _item("  ypê   concentrado ", unit="un"),  # mesma chave -> deduplicado
        _item("YPÊ CONCENTRADO", unit="LT"),       # unidade diferente -> distinto
    ]
    results = service.categorize_items(items)

    assert len(calls) == 1
    assert len(results) == 3
    assert results[0] == results[1]
    assert results[2].category is ProductCategory.LIMPEZA


def test_large_batch_splits_into_subbatches_of_30_and_isolates_subbatch_failure() -> None:
    call_count = 0

    def _fake_generate(*, model: str, contents: str, config: Any) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Primeiro sublote (30 itens) falha com erro 500
            raise genai_errors.APIError(500, {"error": {"message": "server error"}})
        # Segundo sublote (5 itens) responde normalmente
        return SimpleNamespace(
            text=json.dumps(
                [
                    {
                        "item_index": i,
                        "status": "classified",
                        "category": "Outros",
                        "confidence": "medium",
                        "evidence": f"ITEM{30 + i}",
                        "justification": f"ITEM{30 + i} classificado como Outros.",
                    }
                    for i in range(5)
                ]
            )
        )

    client = _mock_gemini_client(_fake_generate)
    service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=client),
    )

    items = [_item(f"DESCONHECIDO ITEM{i}") for i in range(MAX_GEMINI_BATCH_SIZE + 5)]
    results = service.categorize_items(items)

    assert call_count == 2
    assert len(results) == MAX_GEMINI_BATCH_SIZE + 5
    assert all(
        r.status is CategorizationStatus.FALLBACK_UNAVAILABLE
        for r in results[:MAX_GEMINI_BATCH_SIZE]
    )
    assert all(
        r.status is CategorizationStatus.CLASSIFIED and r.category is ProductCategory.OUTROS
        for r in results[MAX_GEMINI_BATCH_SIZE:]
    )


def test_duplicate_indices_reject_subbatch_while_missing_index_falls_back_individually() -> None:
    # Índices duplicados -> rejeita sublote inteiro
    dup_client = _mock_gemini_client(
        [
            {
                "item_index": 0,
                "status": "classified",
                "category": "Outros",
                "confidence": "medium",
                "evidence": "ALPHA",
                "justification": "ALPHA classificado como Outros.",
            },
            {
                "item_index": 0,
                "status": "classified",
                "category": "Outros",
                "confidence": "medium",
                "evidence": "ALPHA",
                "justification": "Duplicado.",
            },
        ]
    )
    dup_res = GeminiCategorizer(client=dup_client).classify_batch(
        [_item("PRODUTO ALPHA"), _item("PRODUTO BETA")]
    )
    assert all(r.status is CategorizationStatus.FALLBACK_UNAVAILABLE for r in dup_res)

    # Índice ausente sem duplicidade -> preserva item válido e aplica fallback apenas ao ausente
    partial_client = _mock_gemini_client(
        [
            {
                "item_index": 0,
                "status": "classified",
                "category": "Outros",
                "confidence": "medium",
                "evidence": "ALPHA",
                "justification": "ALPHA classificado como Outros.",
            }
        ]
    )
    partial_res = GeminiCategorizer(client=partial_client).classify_batch(
        [_item("PRODUTO ALPHA"), _item("PRODUTO BETA")]
    )
    assert partial_res[0].status is CategorizationStatus.CLASSIFIED
    assert partial_res[1].status is CategorizationStatus.FALLBACK_UNAVAILABLE


def test_nfce_item_is_never_mutated_and_sensitive_fiscal_fields_are_never_sent() -> None:
    captured_prompts: list[str] = []

    def _fake_generate(*, model: str, contents: str, config: Any) -> Any:
        captured_prompts.append(contents)
        return SimpleNamespace(
            text=json.dumps(
                [
                    {
                        "item_index": 0,
                        "status": "unclassified",
                        "category": None,
                        "confidence": "low",
                        "evidence": "GENERICO",
                        "justification": "Descrição insuficiente para classificação.",
                    }
                ]
            )
        )

    client = _mock_gemini_client(_fake_generate)
    service = ProductCategorizationService(
        gemini_categorizer=GeminiCategorizer(client=client),
    )

    original = _item("PRODUTO GENERICO XYZ", ean="7891234567890", total_price=Decimal("99.99"))
    snapshot = deepcopy(original)

    service.categorize_item(original)

    assert original == snapshot
    assert len(captured_prompts) == 1
    assert "7891234567890" not in captured_prompts[0]
    assert "99.99" not in captured_prompts[0]
