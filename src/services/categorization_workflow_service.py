"""Orquestrador da camada de aplicação para categorização persistida de itens NFC-e.

Coordena exclusivamente `ProductCategorizationService` e
`ProductCategorizationStorageService`, sem instanciar clientes Gemini,
acessar variáveis de ambiente ou abrir conexões SQLite diretamente.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.models.nfce_document import NFCeItem
from src.models.product_categorization import (
    CategorizationStatus,
    ProductCategorizationResult,
)
from src.repositories.product_categorization_repository import (
    StoredItemCategorization,
    StoredItemRef,
    _validate_positive_int,
)
from src.services.product_categorization_service import ProductCategorizationService
from src.services.product_categorization_storage_service import (
    ProductCategorizationStorageService,
)


def _is_eligible_for_categorization(
    existing: StoredItemCategorization | None,
    *,
    retry_fallback: bool,
    force_reclassify: bool,
) -> bool:
    if force_reclassify:
        return True
    if existing is None:
        return True
    if existing.result.status is CategorizationStatus.FALLBACK_UNAVAILABLE:
        return retry_fallback
    return False


class NFCeCategorizationWorkflowService:
    """Orquestra recuperação, classificação híbrida e persistência em lote por documento."""

    def __init__(
        self,
        categorization_service: ProductCategorizationService,
        storage_service: ProductCategorizationStorageService,
    ) -> None:
        if not isinstance(categorization_service, ProductCategorizationService):
            raise TypeError(
                "categorization_service deve ser uma instância válida de ProductCategorizationService."
            )
        if not isinstance(storage_service, ProductCategorizationStorageService):
            raise TypeError(
                "storage_service deve ser uma instância válida de ProductCategorizationStorageService."
            )
        self._categorization = categorization_service
        self._storage = storage_service

    def categorize_document(
        self,
        document_id: int,
        *,
        retry_fallback: bool = False,
        force_reclassify: bool = False,
    ) -> list[StoredItemCategorization]:
        """Recupera itens de `document_id`, classifica apenas elegíveis e persiste em lote.

        A associação entre cada `NFCeItem` e sua categorização utiliza sempre
        `StoredItemRef.item_id` (nunca `zip` ou índice posicional).
        """
        validated_doc_id = _validate_positive_int(document_id, arg_name="document_id")
        if not isinstance(retry_fallback, bool):
            raise TypeError("retry_fallback deve ser bool.")
        if not isinstance(force_reclassify, bool):
            raise TypeError("force_reclassify deve ser bool.")

        item_refs: list[StoredItemRef] = self._storage.list_items_by_document_id(
            validated_doc_id
        )
        if not item_refs:
            return []

        existing_records = self._storage.list_by_document_id(validated_doc_id)
        existing_by_item_id: dict[int, StoredItemCategorization] = {
            rec.item_id: rec for rec in existing_records
        }

        pending_entries: list[tuple[int, ProductCategorizationResult]] = []
        for item_ref in item_refs:
            existing = existing_by_item_id.get(item_ref.item_id)
            if not _is_eligible_for_categorization(
                existing,
                retry_fallback=retry_fallback,
                force_reclassify=force_reclassify,
            ):
                continue

            result = self._categorization.categorize_item(item_ref.item)
            pending_entries.append((item_ref.item_id, result))

        if pending_entries:
            saved_records = self._storage.save_batch(pending_entries)
            for saved in saved_records:
                existing_by_item_id[saved.item_id] = saved

        return [
            existing_by_item_id[item_ref.item_id]
            for item_ref in item_refs
            if item_ref.item_id in existing_by_item_id
        ]

    def get_document_categorizations(
        self,
        document_id: int,
    ) -> list[tuple[StoredItemRef, StoredItemCategorization | None]]:
        """Recupera itens e categorizações persistidas de `document_id` associados por `item_id`."""
        validated_doc_id = _validate_positive_int(document_id, arg_name="document_id")
        item_refs = self._storage.list_items_by_document_id(validated_doc_id)
        if not item_refs:
            return []
        existing = self._storage.list_by_document_id(validated_doc_id)
        by_item_id = {rec.item_id: rec for rec in existing}
        return [(ref, by_item_id.get(ref.item_id)) for ref in item_refs]

    def list_entries_for_aggregation(
        self,
        document_ids: Sequence[int],
    ) -> list[tuple[NFCeItem, ProductCategorizationResult | None]]:
        """Recupera pares `(NFCeItem, ProductCategorizationResult | None)` somente leitura."""
        entries: list[tuple[NFCeItem, ProductCategorizationResult | None]] = []
        for doc_id in document_ids:
            for item_ref, stored_cat in self.get_document_categorizations(doc_id):
                entries.append(
                    (item_ref.item, stored_cat.result if stored_cat is not None else None)
                )
        return entries
