"""Integração semântica segura com a API Gemini para categorização de produtos NFC-e.

Responsabilidades:
- Gerenciar configuração de credencial (`GEMINI_API_KEY`) e modelo (`GEMINI_MODEL`,
  com candidato padrão `DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"`).
- Construir o cliente `google.genai.Client` sob demanda apenas quando houver chave
  configurada (ou utilizar cliente injetado em testes).
- Enviar exclusivamente descrição normalizada e unidade em sublotes de até
  `MAX_GEMINI_BATCH_SIZE` (30) itens únicos, sem dados pessoais ou fiscais sensíveis.
- Validar rigorosamente a saída JSON estruturada, exigindo evidência literal
  extraída da descrição e justificativa específica.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from src.models.nfce_document import NFCeItem
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
    ProductCategory,
)
from src.services.deterministic_categorizer import (
    _MEASUREMENT_TOKEN_RE,
    _STOPWORD_TOKENS,
    normalize_fiscal_description,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_CLASSIFIER_VERSION = "gemini-semantic-v1"
MAX_DESCRIPTION_LENGTH = 160
MAX_GEMINI_BATCH_SIZE = 30
DEFAULT_GEMINI_TIMEOUT_SECONDS = 15.0

_ALLOWED_CATEGORIES_BY_VALUE: dict[str, ProductCategory] = {
    cat.value: cat for cat in ProductCategory
}

_GENERIC_JUSTIFICATIONS: frozenset[str] = frozenset(
    {
        "produto identificado",
        "categoria compativel",
        "classificacao correta",
        "item de supermercado",
        "produto de supermercado",
        "categoria adequada",
        "nao identificado",
        "sem informacao",
    }
)

_RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "item_index": {"type": "integer"},
            "status": {
                "type": "string",
                "enum": ["classified", "ambiguous", "unclassified"],
            },
            "category": {
                "type": ["string", "null"],
                "enum": [cat.value for cat in ProductCategory] + [None],
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
            },
            "evidence": {"type": "string"},
            "justification": {"type": "string"},
        },
        "required": [
            "item_index",
            "status",
            "category",
            "confidence",
            "evidence",
            "justification",
        ],
        "additionalProperties": False,
    },
}

_SYSTEM_INSTRUCTION = (
    "Você é um classificador fiscal de produtos de supermercado para NFC-e. "
    "Classifique cada item exclusivamente em uma das categorias permitidas. "
    "Nunca invente EAN, NCM, preço, quantidade, marca ou dados nutricionais. "
    "O campo 'evidence' deve conter um trecho literal extraído da descrição recebida. "
    "O campo 'justification' deve explicar objetivamente a relação entre 'evidence' e a categoria. "
    "Se não houver evidência suficiente, retorne status 'unclassified' com confidence 'low'. "
    "Se houver conflito genuíno entre produtos independentes, retorne status 'ambiguous' com confidence 'low'."
)


@dataclass(frozen=True, slots=True)
class _PreparedSubbatchEntry:
    original_pos: int
    normalized_description: str
    normalized_unit: str


def _normalize_unit(unit: str | None) -> str:
    if not isinstance(unit, str):
        return ""
    return unit.strip().upper()


def _has_informative_token(tokens: tuple[str, ...]) -> bool:
    return any(
        tok not in _STOPWORD_TOKENS and not _MEASUREMENT_TOKEN_RE.fullmatch(tok)
        for tok in tokens
    )


def _contains_literal_tokens(haystack: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    n_len = len(needle)
    return any(haystack[i : i + n_len] == needle for i in range(len(haystack) - n_len + 1))


def _is_valid_justification(
    justification: object,
    evidence_tokens: tuple[str, ...],
) -> bool:
    if not isinstance(justification, str):
        return False
    stripped = justification.strip()
    if len(stripped) < 10:
        return False
    norm_just = normalize_fiscal_description(stripped)
    if norm_just.normalized.lower() in _GENERIC_JUSTIFICATIONS:
        return False
    # Deve mencionar ao menos um token informativo da evidência ou ter explicação substantiva
    informative_ev = [
        t
        for t in evidence_tokens
        if t not in _STOPWORD_TOKENS and not _MEASUREMENT_TOKEN_RE.fullmatch(t)
    ]
    if informative_ev and any(tok in norm_just.tokens for tok in informative_ev):
        return True
    return len(norm_just.tokens) >= 4 and _has_informative_token(norm_just.tokens)


def _extract_model_version(response: Any) -> str | None:
    raw = getattr(response, "model_version", None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


class GeminiCategorizer:
    """Classificador semântico baseado em Gemini com saída estruturada e validação estrita."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float = DEFAULT_GEMINI_TIMEOUT_SECONDS,
        max_description_length: int = MAX_DESCRIPTION_LENGTH,
        max_batch_size: int = MAX_GEMINI_BATCH_SIZE,
        classifier_version: str = GEMINI_CLASSIFIER_VERSION,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds deve ser um número positivo.")
        if (
            isinstance(max_description_length, bool)
            or not isinstance(max_description_length, int)
            or max_description_length <= 0
        ):
            raise ValueError("max_description_length deve ser um inteiro positivo.")
        if (
            isinstance(max_batch_size, bool)
            or not isinstance(max_batch_size, int)
            or max_batch_size <= 0
        ):
            raise ValueError("max_batch_size deve ser um inteiro positivo.")
        if not isinstance(classifier_version, str) or not classifier_version.strip():
            raise ValueError("classifier_version não pode ser vazio.")

        load_dotenv(override=False)

        resolved_key = (
            api_key.strip()
            if isinstance(api_key, str) and api_key.strip()
            else (os.getenv("GEMINI_API_KEY") or "").strip()
        )
        env_model = (os.getenv("GEMINI_MODEL") or "").strip()
        resolved_model = (
            model.strip()
            if isinstance(model, str) and model.strip()
            else (env_model or DEFAULT_GEMINI_MODEL)
        )

        self._injected_client = client
        self._client: Any | None = client
        self._api_key: str | None = resolved_key or None
        self._model = resolved_model
        self._timeout_seconds = float(timeout_seconds)
        self._max_description_length = max_description_length
        self._max_batch_size = max_batch_size
        self._version = classifier_version.strip()

    @property
    def model_name(self) -> str:
        """Identificador do modelo Gemini configurado."""
        return self._model

    @property
    def classifier_version(self) -> str:
        """Versão identificadora do classificador semântico."""
        return self._version

    def is_available(self) -> bool:
        """Retorna True se houver cliente injetado ou chave `GEMINI_API_KEY` configurada."""
        return self._client is not None or self._api_key is not None

    def classify_item(self, item: NFCeItem) -> ProductCategorizationResult:
        """Classifica um único `NFCeItem` via Gemini."""
        if not isinstance(item, NFCeItem):
            raise TypeError(
                f"item deve ser uma instância válida de NFCeItem, recebeu {type(item).__name__}."
            )
        return self.classify_batch([item])[0]

    def classify_batch(self, items: Sequence[NFCeItem]) -> list[ProductCategorizationResult]:
        """Classifica uma sequência de `NFCeItem` em sublotes seguros de até 30 itens."""
        if isinstance(items, (str, bytes, bytearray)) or not isinstance(items, Sequence):
            raise TypeError("items deve ser uma Sequence de NFCeItem.")
        for item in items:
            if not isinstance(item, NFCeItem):
                raise TypeError(
                    f"Todos os elementos devem ser NFCeItem, recebeu {type(item).__name__}."
                )
        if not items:
            return []

        results: list[ProductCategorizationResult | None] = [None] * len(items)
        eligible_entries: list[_PreparedSubbatchEntry] = []

        for idx, item in enumerate(items):
            if len(item.description) > self._max_description_length:
                results[idx] = ProductCategorizationResult(
                    category=None,
                    status=CategorizationStatus.UNCLASSIFIED,
                    method=CategorizationMethod.NONE,
                    confidence=ConfidenceLevel.LOW,
                    justification=(
                        f"Descrição excede o limite seguro de {self._max_description_length} "
                        "caracteres e não foi enviada ao classificador semântico."
                    ),
                    classifier_version=self._version,
                )
                continue

            norm = normalize_fiscal_description(item.description)
            eligible_entries.append(
                _PreparedSubbatchEntry(
                    original_pos=idx,
                    normalized_description=norm.normalized,
                    normalized_unit=_normalize_unit(item.unit),
                )
            )

        if not eligible_entries:
            return [r for r in results if r is not None]

        if not self.is_available():
            for entry in eligible_entries:
                results[entry.original_pos] = ProductCategorizationResult(
                    category=None,
                    status=CategorizationStatus.FALLBACK_UNAVAILABLE,
                    method=CategorizationMethod.NONE,
                    confidence=ConfidenceLevel.LOW,
                    justification=(
                        "Classificador semântico indisponível: GEMINI_API_KEY não configurada."
                    ),
                    classifier_version=self._version,
                )
            return [r for r in results if r is not None]

        for start in range(0, len(eligible_entries), self._max_batch_size):
            subbatch = eligible_entries[start : start + self._max_batch_size]
            sub_results = self._process_subbatch(subbatch)
            for entry, res in zip(subbatch, sub_results, strict=True):
                results[entry.original_pos] = res

        return [r for r in results if r is not None]

    def _get_or_create_client(self) -> Any:
        if self._client is None:
            if self._api_key is None:
                raise RuntimeError("GEMINI_API_KEY não configurada.")
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=genai_types.HttpOptions(
                    timeout=int(self._timeout_seconds * 1000)
                ),
            )
        return self._client

    def _process_subbatch(
        self,
        subbatch: list[_PreparedSubbatchEntry],
    ) -> list[ProductCategorizationResult]:
        payload = [
            {
                "item_index": local_idx,
                "description": entry.normalized_description,
                "unit": entry.normalized_unit or "N/A",
            }
            for local_idx, entry in enumerate(subbatch)
        ]
        prompt = (
            "Classifique os itens de supermercado abaixo em JSON seguindo o schema:\n"
            + json.dumps(payload, ensure_ascii=False)
        )

        try:
            client = self._get_or_create_client()
            config = genai_types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=0.0,
                response_mime_type="application/json",
                response_json_schema=_RESPONSE_JSON_SCHEMA,
            )
            response = client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            )
        except (
            genai_errors.APIError,
            TimeoutError,
            OSError,
            RuntimeError,
        ) as exc:
            logger.warning(
                "Falha controlada na chamada Gemini (%s).",
                type(exc).__name__,
            )
            return [
                self._infra_fallback_result(
                    "Falha de comunicação ou limite na consulta ao classificador semântico."
                )
                for _ in subbatch
            ]
        except Exception as exc:
            logger.error(
                "Erro inesperado na integração Gemini (%s).",
                type(exc).__name__,
            )
            return [
                self._infra_fallback_result(
                    "Erro interno inesperado ao consultar o classificador semântico."
                )
                for _ in subbatch
            ]

        return self._parse_and_validate_response(response, subbatch)

    def _parse_and_validate_response(
        self,
        response: Any,
        subbatch: list[_PreparedSubbatchEntry],
    ) -> list[ProductCategorizationResult]:
        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            logger.warning("Resposta vazia recebida do classificador semântico.")
            return [
                self._infra_fallback_result("Resposta vazia do classificador semântico.")
                for _ in subbatch
            ]

        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            logger.warning(
                "Resposta JSON inválida do classificador semântico (%s).",
                type(exc).__name__,
            )
            return [
                self._infra_fallback_result(
                    "Resposta JSON inválida do classificador semântico."
                )
                for _ in subbatch
            ]

        if not isinstance(parsed, list):
            return [
                self._infra_fallback_result(
                    "Formato estruturado inválido: esperado array JSON."
                )
                for _ in subbatch
            ]

        model_ver = _extract_model_version(response)
        effective_version = (
            f"{self._version} ({model_ver})" if model_ver else self._version
        )

        # Verifica índices duplicados ou fora do intervalo -> rejeita sublote inteiro
        seen_indices: set[int] = set()
        entries_by_index: dict[int, dict[str, Any]] = {}
        for item_obj in parsed:
            if not isinstance(item_obj, dict):
                return [
                    self._infra_fallback_result(
                        "Elemento estrutural inválido na resposta JSON."
                    )
                    for _ in subbatch
                ]
            idx_val = item_obj.get("item_index")
            if (
                isinstance(idx_val, bool)
                or not isinstance(idx_val, int)
                or idx_val < 0
                or idx_val >= len(subbatch)
            ):
                return [
                    self._infra_fallback_result(
                        "Índice de item inválido retornado pelo classificador semântico."
                    )
                    for _ in subbatch
                ]
            if idx_val in seen_indices:
                logger.warning("Índices duplicados detectados na resposta do sublote.")
                return [
                    self._infra_fallback_result(
                        "Índices duplicados na resposta do classificador semântico."
                    )
                    for _ in subbatch
                ]
            seen_indices.add(idx_val)
            entries_by_index[idx_val] = item_obj

        results: list[ProductCategorizationResult] = []
        for local_idx, entry in enumerate(subbatch):
            raw_item = entries_by_index.get(local_idx)
            if raw_item is None:
                results.append(
                    self._infra_fallback_result(
                        "Item ausente na resposta parcial do classificador semântico."
                    )
                )
            else:
                results.append(
                    self._validate_single_entry(
                        raw_item=raw_item,
                        entry=entry,
                        effective_version=effective_version,
                    )
                )
        return results

    def _validate_single_entry(
        self,
        *,
        raw_item: dict[str, Any],
        entry: _PreparedSubbatchEntry,
        effective_version: str,
    ) -> ProductCategorizationResult:
        raw_status = raw_item.get("status")
        raw_category = raw_item.get("category")
        raw_confidence = raw_item.get("confidence")
        raw_evidence = raw_item.get("evidence")
        raw_justification = raw_item.get("justification")

        if raw_status not in {"classified", "ambiguous", "unclassified"}:
            return self._infra_fallback_result(
                "Status inválido retornado pelo classificador semântico."
            )
        if raw_confidence not in {"high", "medium", "low"}:
            return self._infra_fallback_result(
                "Nível de confiança inválido retornado pelo classificador semântico."
            )

        if raw_status == "ambiguous":
            just = (
                raw_justification.strip()
                if isinstance(raw_justification, str) and raw_justification.strip()
                else "Ambiguidade identificada pelo classificador semântico."
            )
            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.AMBIGUOUS,
                method=CategorizationMethod.GEMINI_SEMANTIC,
                confidence=ConfidenceLevel.LOW,
                justification=just,
                classifier_version=effective_version,
            )

        if raw_status == "unclassified" or raw_confidence == "low":
            just = (
                raw_justification.strip()
                if isinstance(raw_justification, str) and raw_justification.strip()
                else "Classificador semântico não encontrou evidência suficiente."
            )
            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.UNCLASSIFIED,
                method=CategorizationMethod.GEMINI_SEMANTIC,
                confidence=ConfidenceLevel.LOW,
                justification=just,
                classifier_version=effective_version,
            )

        # raw_status == "classified" e raw_confidence in {"high", "medium"}
        if not isinstance(raw_category, str) or raw_category not in _ALLOWED_CATEGORIES_BY_VALUE:
            return self._infra_fallback_result(
                "Categoria fora da taxonomia permitida retornada pelo classificador semântico."
            )

        if not isinstance(raw_evidence, str) or not raw_evidence.strip():
            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.UNCLASSIFIED,
                method=CategorizationMethod.GEMINI_SEMANTIC,
                confidence=ConfidenceLevel.LOW,
                justification="Classificação rejeitada: evidência literal ausente.",
                classifier_version=effective_version,
            )

        ev_norm = normalize_fiscal_description(raw_evidence)
        desc_norm = normalize_fiscal_description(entry.normalized_description)
        if not ev_norm.tokens or not _has_informative_token(ev_norm.tokens):
            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.UNCLASSIFIED,
                method=CategorizationMethod.GEMINI_SEMANTIC,
                confidence=ConfidenceLevel.LOW,
                justification="Classificação rejeitada: evidência sem termos nominais.",
                classifier_version=effective_version,
            )

        if not _contains_literal_tokens(desc_norm.tokens, ev_norm.tokens):
            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.UNCLASSIFIED,
                method=CategorizationMethod.GEMINI_SEMANTIC,
                confidence=ConfidenceLevel.LOW,
                justification=(
                    "Classificação rejeitada: evidência informada não consta literalmente na descrição."
                ),
                classifier_version=effective_version,
            )

        if not _is_valid_justification(raw_justification, ev_norm.tokens):
            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.UNCLASSIFIED,
                method=CategorizationMethod.GEMINI_SEMANTIC,
                confidence=ConfidenceLevel.LOW,
                justification=(
                    "Classificação rejeitada: justificativa ausente ou genérica."
                ),
                classifier_version=effective_version,
            )

        confidence = (
            ConfidenceLevel.HIGH
            if raw_confidence == "high"
            else ConfidenceLevel.MEDIUM
        )
        return ProductCategorizationResult(
            category=_ALLOWED_CATEGORIES_BY_VALUE[raw_category],
            status=CategorizationStatus.CLASSIFIED,
            method=CategorizationMethod.GEMINI_SEMANTIC,
            confidence=confidence,
            justification=f"{raw_justification.strip()} (Evidência: '{raw_evidence.strip()}')",
            classifier_version=effective_version,
        )

    def _infra_fallback_result(self, reason: str) -> ProductCategorizationResult:
        return ProductCategorizationResult(
            category=None,
            status=CategorizationStatus.FALLBACK_UNAVAILABLE,
            method=CategorizationMethod.NONE,
            confidence=ConfidenceLevel.LOW,
            justification=reason,
            classifier_version=self._version,
        )
