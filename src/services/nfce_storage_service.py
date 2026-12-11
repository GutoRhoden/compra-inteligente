"""Serviço de aplicação para persistência transacional e leitura de histórico de NFC-e.

Coordena `DatabaseManager` e `NFCeRepository` sem manter conexões SQLite abertas
entre chamadas e sem executar comandos transacionais (`BEGIN`/`COMMIT`/`ROLLBACK`)
manualmente.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from src.models.nfce_document import (
    NFCeConsultationResult,
    NFCeConsultationStatus,
    NFCeDocument,
)
from src.repositories.database import DatabaseManager
from src.repositories.nfce_repository import (
    DuplicateNFCeError,
    NFCePersistenceError,
    NFCeRepository,
    StoredNFCeRecord,
)

_PERSISTABLE_STATUSES: frozenset[NFCeConsultationStatus] = frozenset(
    {
        NFCeConsultationStatus.SUCCESS,
        NFCeConsultationStatus.PARTIAL_SUCCESS,
    }
)


class NonPersistableConsultationError(NFCePersistenceError):
    """Resultado de consulta sem documento válido ou com status não persistível."""


@dataclass(frozen=True, slots=True)
class NFCeStorageOutcome:
    """Resultado imutável da operação de persistência de uma consulta NFC-e."""

    record: StoredNFCeRecord
    already_exists: bool


class NFCeStorageService:
    """Serviço de aplicação que coordena a persistência transacional de NFC-e."""

    def __init__(self, database_manager: DatabaseManager) -> None:
        if not isinstance(database_manager, DatabaseManager):
            raise TypeError(
                "database_manager deve ser uma instância válida de DatabaseManager."
            )
        self._db = database_manager

    def save_consultation(
        self,
        result: NFCeConsultationResult,
    ) -> NFCeStorageOutcome:
        """Persiste atomicamente o documento de um `NFCeConsultationResult` válido.

        - Resultados com falha, status não persistível ou sem documento lançam
          `NonPersistableConsultationError` antes de abrir conexão/transação.
        - Se a chave de acesso já estiver persistida (`DuplicateNFCeError`),
          permite o rollback automático da transação e recupera o registro
          original em uma nova conexão, retornando `already_exists=True`.
        """
        document = self._validate_persistable_result(result)

        try:
            with self._db.transaction() as conn:
                repository = NFCeRepository(conn)
                record = repository.save_document(
                    document,
                    consultation_status=result.status,
                    source_url=result.source_url,
                )
        except DuplicateNFCeError:
            with self._db.connection() as conn:
                repository = NFCeRepository(conn)
                existing_record = repository.get_by_access_key(document.access_key)

            if existing_record is None:
                raise

            return NFCeStorageOutcome(
                record=existing_record,
                already_exists=True,
            )

        return NFCeStorageOutcome(
            record=record,
            already_exists=False,
        )

    def get_by_access_key(self, access_key: str) -> StoredNFCeRecord | None:
        """Recupera uma NFC-e persistida pela chave de acesso de 44 dígitos ASCII."""
        with self._db.connection() as conn:
            repository = NFCeRepository(conn)
            return repository.get_by_access_key(access_key)

    def list_documents(
        self,
        *,
        issuer_id: int | None = None,
        issued_from: datetime | None = None,
        issued_to: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoredNFCeRecord]:
        """Lista documentos persistidos delegando filtros e paginação ao repositório."""
        with self._db.connection() as conn:
            repository = NFCeRepository(conn)
            return repository.list_documents(
                issuer_id=issuer_id,
                issued_from=issued_from,
                issued_to=issued_to,
                limit=limit,
                offset=offset,
            )

    @staticmethod
    def _validate_persistable_result(result: object) -> NFCeDocument:
        if not isinstance(result, NFCeConsultationResult):
            raise NonPersistableConsultationError(
                "result deve ser uma instância válida de NFCeConsultationResult."
            )
        if (
            result.success is not True
            or result.status not in _PERSISTABLE_STATUSES
            or not isinstance(result.document, NFCeDocument)
        ):
            raise NonPersistableConsultationError(
                "Somente resultados SUCCESS ou PARTIAL_SUCCESS com documento válido podem ser persistidos."
            )
        return result.document
