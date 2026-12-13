"""Serviço orquestrador híbrido de categorização de produtos NFC-e.

Combina o classificador determinístico (`DeterministicCategorizer`) como camada
primária auditável e o classificador semântico (`GeminiCategorizer`) apenas para
itens `UNCLASSIFIED` ou `AMBIGUOUS` elegíveis, com deduplicação por
`(descrição normalizada, unidade normalizada)` e preservação integral de `NFCeItem`.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.models.nfce_document import NFCeItem
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
)
from src.services.deterministic_categorizer import (
    DeterministicCategorizer,
    normalize_fiscal_description,
)
from src.services.gemini_categorizer import (
    MAX_DESCRIPTION_LENGTH,
    GeminiCategorizer,
    _normalize_unit,
)

_NON_ELIGIBLE_AMBIGUITY_PREFIXES: tuple[str, ...] = (
    "Regra AMBIG-CESTA-BASICA:",
    "Regra AMBIG-KIT-CHURRASCO:",
)


def _is_hard_multi_category_ambiguity(result: ProductCategorizationResult) -> bool:
    if result.status is not CategorizationStatus.AMBIGUOUS:
        return False
    if not result.justification:
        return False
    return result.justification.startswith(_NON_ELIGIBLE_AMBIGUITY_PREFIXES)


class ProductCategorizationService:
    """Orquestrador híbrido determinístico + semântico (Gemini) para itens NFC-e."""

    def __init__(
        self,
        *,
        deterministic_categorizer: DeterministicCategorizer | None = None,
        gemini_categorizer: GeminiCategorizer | None = None,
        enable_gemini_fallback: bool = True,
        max_description_length: int = MAX_DESCRIPTION_LENGTH,
    ) -> None:
        if deterministic_categorizer is not None and not isinstance(
            deterministic_categorizer, DeterministicCategorizer
        ):
            raise TypeError(
                "deterministic_categorizer deve ser uma instância de DeterministicCategorizer."
            )
        if gemini_categorizer is not None and not isinstance(
            gemini_categorizer, GeminiCategorizer
        ):
            raise TypeError(
                "gemini_categorizer deve ser uma instância de GeminiCategorizer."
            )
        if not isinstance(enable_gemini_fallback, bool):
            raise TypeError("enable_gemini_fallback deve ser bool.")
        if (
            isinstance(max_description_length, bool)
            or not isinstance(max_description_length, int)
            or max_description_length <= 0
        ):
            raise ValueError("max_description_length deve ser um inteiro positivo.")

        self._deterministic = deterministic_categorizer or DeterministicCategorizer()
        self._gemini = gemini_categorizer or GeminiCategorizer()
        self._enable_gemini_fallback = enable_gemini_fallback
        self._max_description_length = max_description_length

    def categorize_item(self, item: NFCeItem) -> ProductCategorizationResult:
        """Categoriza um único `NFCeItem` sem modificá-lo."""
        if not isinstance(item, NFCeItem):
            raise TypeError(
                f"item deve ser uma instância válida de NFCeItem, recebeu {type(item).__name__}."
            )
        return self.categorize_items([item])[0]

    def categorize_items(
        self,
        items: Sequence[NFCeItem],
    ) -> list[ProductCategorizationResult]:
        """Categoriza uma sequência de `NFCeItem` preservando ordem, tamanho e imutabilidade."""
        if isinstance(items, (str, bytes, bytearray)) or not isinstance(items, Sequence):
            raise TypeError("items deve ser uma Sequence de NFCeItem.")
        for item in items:
            if not isinstance(item, NFCeItem):
                raise TypeError(
                    f"Todos os elementos devem ser NFCeItem, recebeu {type(item).__name__}."
                )
        if not items:
            return []

        final_results: list[ProductCategorizationResult | None] = [None] * len(items)
        det_results: list[ProductCategorizationResult] = [
            self._deterministic.classify(item) for item in items
        ]

        # Mapeamento de deduplicação: (normalized_desc, normalized_unit) -> posições originais
        dedup_positions: dict[tuple[str, str], list[int]] = {}
        unique_items: list[NFCeItem] = []
        unique_keys: list[tuple[str, str]] = []

        for idx, (item, det_res) in enumerate(zip(items, det_results, strict=True)):
            if det_res.status is CategorizationStatus.CLASSIFIED:
                final_results[idx] = det_res
                continue

            if _is_hard_multi_category_ambiguity(det_res):
                final_results[idx] = det_res
                continue

            if len(item.description) > self._max_description_length:
                if det_res.status is CategorizationStatus.AMBIGUOUS:
                    final_results[idx] = det_res
                else:
                    final_results[idx] = ProductCategorizationResult(
                        category=None,
                        status=CategorizationStatus.UNCLASSIFIED,
                        method=CategorizationMethod.NONE,
                        confidence=ConfidenceLevel.LOW,
                        justification=(
                            f"Descrição excede o limite seguro de {self._max_description_length} "
                            "caracteres e não foi enviada ao classificador semântico."
                        ),
                        classifier_version=self._deterministic.classifier_version,
                    )
                continue

            if not self._enable_gemini_fallback:
                if det_res.status is CategorizationStatus.AMBIGUOUS:
                    final_results[idx] = det_res
                else:
                    final_results[idx] = ProductCategorizationResult(
                        category=None,
                        status=CategorizationStatus.FALLBACK_UNAVAILABLE,
                        method=CategorizationMethod.NONE,
                        confidence=ConfidenceLevel.LOW,
                        justification="Fallback semântico Gemini desabilitado.",
                        classifier_version=self._gemini.classifier_version,
                    )
                continue

            norm = normalize_fiscal_description(item.description)
            dedup_key = (norm.normalized, _normalize_unit(item.unit))
            if dedup_key not in dedup_positions:
                dedup_positions[dedup_key] = []
                unique_items.append(item)
                unique_keys.append(dedup_key)
            dedup_positions[dedup_key].append(idx)

        if unique_items:
            gemini_results = self._gemini.classify_batch(unique_items)
            for dedup_key, gem_res in zip(unique_keys, gemini_results, strict=True):
                for orig_idx in dedup_positions[dedup_key]:
                    det_res = det_results[orig_idx]
                    if (
                        det_res.status is CategorizationStatus.AMBIGUOUS
                        and gem_res.status is not CategorizationStatus.CLASSIFIED
                    ):
                        final_results[orig_idx] = det_res
                    else:
                        final_results[orig_idx] = gem_res

        return [r for r in final_results if r is not None]
