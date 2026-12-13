"""Serviço de aplicação para persistência transacional de categorizações de itens."""

from __future__ import annotations

from collections.abc import Sequence

from src.models.product_categorization import ProductCategorizationResult
from src.repositories.database import DatabaseManager
from src.repositories.product_categorization_repository import (
    ProductCategorizationRepository,
    StoredItemCategorization,
    StoredItemRef,
    _validate_positive_int,
)


class ProductCategorizationStorageService:
    """Coordena a persistência transacional de `ProductCategorizationResult` no SQLite."""

    def __init__(self, database_manager: DatabaseManager) -> None:
        if not isinstance(database_manager, DatabaseManager):
            raise TypeError(
                "database_manager deve ser uma instância válida de DatabaseManager."
            )
        self._db = database_manager

    def save_item_categorization(
        self,
        item_id: int,
        result: ProductCategorizationResult,
    ) -> StoredItemCategorization:
        """Persiste ou atualiza atomicamente a categorização de um único item."""
        validated_item_id = _validate_positive_int(item_id, arg_name="item_id")
        if not isinstance(result, ProductCategorizationResult):
            raise TypeError("result deve ser uma instância de ProductCategorizationResult.")

        with self._db.transaction() as conn:
            repo = ProductCategorizationRepository(conn)
            return repo.upsert(validated_item_id, result)

    def save_batch(
        self,
        entries: Sequence[tuple[int, ProductCategorizationResult]],
    ) -> list[StoredItemCategorization]:
        """Persiste um lote de `(item_id, ProductCategorizationResult)` em transação única.

        Valida todos os argumentos e rejeita `item_id` duplicados antes de abrir
        a transação SQLite. Qualquer falha durante a escrita provoca rollback
        integral do lote.
        """
        if isinstance(entries, (str, bytes, bytearray)) or not isinstance(entries, Sequence):
            raise TypeError("entries deve ser uma Sequence de (item_id, ProductCategorizationResult).")

        validated_entries: list[tuple[int, ProductCategorizationResult]] = []
        seen_item_ids: set[int] = set()

        for entry in entries:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError(
                    "Cada elemento de entries deve ser uma tupla (item_id, ProductCategorizationResult)."
                )
            raw_item_id, raw_result = entry
            validated_id = _validate_positive_int(raw_item_id, arg_name="item_id")
            if not isinstance(raw_result, ProductCategorizationResult):
                raise TypeError(
                    "O segundo elemento de cada entrada deve ser ProductCategorizationResult."
                )
            if validated_id in seen_item_ids:
                raise ValueError(
                    f"item_id duplicado no lote: {validated_id}."
                )
            seen_item_ids.add(validated_id)
            validated_entries.append((validated_id, raw_result))

        if not validated_entries:
            return []

        with self._db.transaction() as conn:
            repo = ProductCategorizationRepository(conn)
            return [
                repo.upsert(item_id, result)
                for item_id, result in validated_entries
            ]

    def get_by_item_id(self, item_id: int) -> StoredItemCategorization | None:
        """Recupera a categorização atual de um item pelo `nfce_items.id`."""
        validated_item_id = _validate_positive_int(item_id, arg_name="item_id")
        with self._db.connection() as conn:
            repo = ProductCategorizationRepository(conn)
            return repo.get_by_item_id(validated_item_id)

    def list_by_document_id(self, document_id: int) -> list[StoredItemCategorization]:
        """Lista as categorizações persistidas para uma NFC-e."""
        validated_doc_id = _validate_positive_int(document_id, arg_name="document_id")
        with self._db.connection() as conn:
            repo = ProductCategorizationRepository(conn)
            return repo.list_by_document_id(validated_doc_id)

    def list_items_by_document_id(self, document_id: int) -> list[StoredItemRef]:
        """Recupera `StoredItemRef(item_id, document_id, NFCeItem)` de uma NFC-e."""
        validated_doc_id = _validate_positive_int(document_id, arg_name="document_id")
        with self._db.connection() as conn:
            repo = ProductCategorizationRepository(conn)
            return repo.list_items_by_document_id(validated_doc_id)

    def list_uncategorized_items(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoredItemRef]:
        """Lista itens sem categorização ou com `fallback_unavailable`."""
        with self._db.connection() as conn:
            repo = ProductCategorizationRepository(conn)
            return repo.list_uncategorized_items(limit=limit, offset=offset)
