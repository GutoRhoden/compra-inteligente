"""Repositório SQLite para persistência e recuperação de categorizações de itens NFC-e.

Opera exclusivamente sobre uma `sqlite3.Connection` aberta externamente, sem
abrir/fechar conexões ou executar `BEGIN`, `COMMIT` ou `ROLLBACK`.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

from src.models.nfce_document import DataProvenance, NFCeItem
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
    ProductCategory,
)
from src.repositories.nfce_repository import (
    NFCePersistenceError,
    PersistenceCorruptedDataError,
    PersistenceIntegrityError,
)


def _validate_positive_int(value: object, *, arg_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"'{arg_name}' deve ser um inteiro positivo.")
    return value


def _validate_non_negative_int(value: object, *, arg_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"'{arg_name}' deve ser um inteiro não negativo.")
    return value


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_datetime(raw: object, *, field_name: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise PersistenceCorruptedDataError(f"Timestamp inválido em '{field_name}'.")
    try:
        return datetime.fromisoformat(raw)
    except ValueError as exc:
        raise PersistenceCorruptedDataError(
            f"Timestamp ISO-8601 inválido em '{field_name}'."
        ) from exc


def _parse_optional_decimal(raw: object, *, field_name: str) -> Decimal | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise PersistenceCorruptedDataError(f"Campo '{field_name}' inválido no banco.")
    try:
        return Decimal(raw)
    except InvalidOperation as exc:
        raise PersistenceCorruptedDataError(
            f"Valor decimal inválido em '{field_name}'."
        ) from exc


def _parse_provenance_json(raw: object) -> dict[str, DataProvenance]:
    if not isinstance(raw, str):
        raise PersistenceCorruptedDataError("field_provenance_json inválido.")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PersistenceCorruptedDataError("JSON inválido em field_provenance_json.") from exc
    if not isinstance(parsed, dict):
        raise PersistenceCorruptedDataError("field_provenance_json deve ser um objeto.")
    result: dict[str, DataProvenance] = {}
    for k, v in parsed.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise PersistenceCorruptedDataError("Entrada inválida em field_provenance_json.")
        try:
            result[k] = DataProvenance(v)
        except ValueError as exc:
            raise PersistenceCorruptedDataError(
                f"Proveniência desconhecida '{v}' em field_provenance_json."
            ) from exc
    return result


@dataclass(frozen=True, slots=True)
class StoredItemCategorization:
    """Registro imutável de categorização persistida no SQLite."""

    categorization_id: int
    item_id: int
    document_id: int
    result: ProductCategorizationResult
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class StoredItemRef:
    """Associação determinística entre `nfce_items.id`, `document_id` e `NFCeItem`."""

    item_id: int
    document_id: int
    item: NFCeItem


_SELECT_CATEGORIZATION_BASE = """
SELECT
    c.id AS cat_id,
    c.item_id AS cat_item_id,
    i.document_id AS cat_document_id,
    c.category AS cat_category,
    c.status AS cat_status,
    c.method AS cat_method,
    c.confidence AS cat_confidence,
    c.justification AS cat_justification,
    c.classifier_version AS cat_classifier_version,
    c.created_at AS cat_created_at,
    c.updated_at AS cat_updated_at
FROM item_categorizations c
INNER JOIN nfce_items i ON i.id = c.item_id
"""


class ProductCategorizationRepository:
    """Repositório SQLite para `item_categorizations` e leitura de `nfce_items`."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        if not isinstance(conn, sqlite3.Connection):
            raise TypeError("conn deve ser uma instância válida de sqlite3.Connection.")
        self._conn = conn

    def upsert(
        self,
        item_id: int,
        result: ProductCategorizationResult,
    ) -> StoredItemCategorization:
        """Insere ou atualiza a categorização atual de `item_id`, preservando `created_at`."""
        validated_item_id = _validate_positive_int(item_id, arg_name="item_id")
        if not isinstance(result, ProductCategorizationResult):
            raise TypeError("result deve ser uma instância de ProductCategorizationResult.")

        now_iso = _utc_now_iso()
        category_val = result.category.value if result.category is not None else None

        try:
            self._conn.execute(
                """
                INSERT INTO item_categorizations (
                    item_id,
                    category,
                    status,
                    method,
                    confidence,
                    justification,
                    classifier_version,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    category = excluded.category,
                    status = excluded.status,
                    method = excluded.method,
                    confidence = excluded.confidence,
                    justification = excluded.justification,
                    classifier_version = excluded.classifier_version,
                    updated_at = excluded.updated_at
                """,
                (
                    validated_item_id,
                    category_val,
                    result.status.value,
                    result.method.value,
                    result.confidence.value,
                    result.justification,
                    result.classifier_version,
                    now_iso,
                    now_iso,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise PersistenceIntegrityError(
                "Violação de integridade ao persistir categorização do item."
            ) from exc

        stored = self.get_by_item_id(validated_item_id)
        if stored is None:
            raise NFCePersistenceError(
                "Não foi possível recuperar a categorização recém-persistida."
            )
        return stored

    def get_by_item_id(self, item_id: int) -> StoredItemCategorization | None:
        """Recupera a categorização atual de um item pelo `nfce_items.id`."""
        validated_item_id = _validate_positive_int(item_id, arg_name="item_id")
        row = self._conn.execute(
            f"{_SELECT_CATEGORIZATION_BASE} WHERE c.item_id = ?",
            (validated_item_id,),
        ).fetchone()
        if row is None:
            return None
        return self._reconstruct_categorization(row)

    def list_by_document_id(self, document_id: int) -> list[StoredItemCategorization]:
        """Lista as categorizações persistidas para uma NFC-e ordenadas por `item_id ASC`."""
        validated_doc_id = _validate_positive_int(document_id, arg_name="document_id")
        rows = self._conn.execute(
            f"{_SELECT_CATEGORIZATION_BASE} WHERE i.document_id = ? ORDER BY c.item_id ASC",
            (validated_doc_id,),
        ).fetchall()
        return [self._reconstruct_categorization(row) for row in rows]

    def list_items_by_document_id(self, document_id: int) -> list[StoredItemRef]:
        """Recupera `StoredItemRef(item_id, document_id, NFCeItem)` ordenados por `id ASC`."""
        validated_doc_id = _validate_positive_int(document_id, arg_name="document_id")
        rows = self._conn.execute(
            """
            SELECT
                id,
                document_id,
                item_number,
                description,
                code,
                ean,
                quantity,
                unit,
                unit_price,
                total_price,
                discount_amount,
                field_provenance_json
            FROM nfce_items
            WHERE document_id = ?
            ORDER BY id ASC
            """,
            (validated_doc_id,),
        ).fetchall()
        return [self._reconstruct_item_ref(row) for row in rows]

    def list_by_category(
        self,
        category: ProductCategory,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoredItemCategorization]:
        """Lista categorizações filtradas por `ProductCategory` com paginação SQL."""
        if not isinstance(category, ProductCategory):
            raise TypeError("category deve ser uma instância de ProductCategory.")
        validated_limit = _validate_positive_int(limit, arg_name="limit")
        validated_offset = _validate_non_negative_int(offset, arg_name="offset")

        rows = self._conn.execute(
            f"""
            {_SELECT_CATEGORIZATION_BASE}
            WHERE c.category = ?
            ORDER BY c.item_id ASC
            LIMIT ? OFFSET ?
            """,
            (category.value, validated_limit, validated_offset),
        ).fetchall()
        return [self._reconstruct_categorization(row) for row in rows]

    def list_uncategorized_items(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoredItemRef]:
        """Lista itens sem categorização ou com `fallback_unavailable`, ordenados por `id ASC`.

        Itens com `status = 'unclassified'` já avaliados pelo Gemini não são incluídos
        automaticamente.
        """
        validated_limit = _validate_positive_int(limit, arg_name="limit")
        validated_offset = _validate_non_negative_int(offset, arg_name="offset")

        rows = self._conn.execute(
            """
            SELECT
                i.id,
                i.document_id,
                i.item_number,
                i.description,
                i.code,
                i.ean,
                i.quantity,
                i.unit,
                i.unit_price,
                i.total_price,
                i.discount_amount,
                i.field_provenance_json
            FROM nfce_items i
            LEFT JOIN item_categorizations c ON c.item_id = i.id
            WHERE c.id IS NULL OR c.status = ?
            ORDER BY i.id ASC
            LIMIT ? OFFSET ?
            """,
            (CategorizationStatus.FALLBACK_UNAVAILABLE.value, validated_limit, validated_offset),
        ).fetchall()
        return [self._reconstruct_item_ref(row) for row in rows]

    @staticmethod
    def _reconstruct_categorization(row: sqlite3.Row) -> StoredItemCategorization:
        try:
            raw_cat = row["cat_category"]
            category = ProductCategory(raw_cat) if raw_cat is not None else None
            status = CategorizationStatus(row["cat_status"])
            method = CategorizationMethod(row["cat_method"])
            confidence = ConfidenceLevel(row["cat_confidence"])
            result = ProductCategorizationResult(
                category=category,
                status=status,
                method=method,
                confidence=confidence,
                justification=row["cat_justification"],
                classifier_version=row["cat_classifier_version"],
            )
        except (ValueError, TypeError) as exc:
            raise PersistenceCorruptedDataError(
                "Dados corrompidos ao reconstruir ProductCategorizationResult."
            ) from exc

        return StoredItemCategorization(
            categorization_id=int(row["cat_id"]),
            item_id=int(row["cat_item_id"]),
            document_id=int(row["cat_document_id"]),
            result=result,
            created_at=_parse_iso_datetime(row["cat_created_at"], field_name="created_at"),
            updated_at=_parse_iso_datetime(row["cat_updated_at"], field_name="updated_at"),
        )

    @staticmethod
    def _reconstruct_item_ref(row: sqlite3.Row) -> StoredItemRef:
        try:
            item = NFCeItem(
                description=row["description"],
                item_number=row["item_number"],
                code=row["code"],
                ean=row["ean"],
                quantity=_parse_optional_decimal(row["quantity"], field_name="quantity"),
                unit=row["unit"],
                unit_price=_parse_optional_decimal(
                    row["unit_price"], field_name="unit_price"
                ),
                total_price=_parse_optional_decimal(
                    row["total_price"], field_name="total_price"
                ),
                discount_amount=_parse_optional_decimal(
                    row["discount_amount"], field_name="discount_amount"
                ),
                field_provenance=_parse_provenance_json(row["field_provenance_json"]),
            )
        except (ValueError, TypeError) as exc:
            raise PersistenceCorruptedDataError(
                "Dados corrompidos ao reconstruir NFCeItem de nfce_items."
            ) from exc

        return StoredItemRef(
            item_id=int(row["id"]),
            document_id=int(row["document_id"]),
            item=item,
        )
