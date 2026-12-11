"""Camada de aplicação responsável por orquestrar consulta e persistência de NFC-e.

Coordena exclusivamente `NFCeConsultaService` e `NFCeStorageService`, sem
dependência de Streamlit, HTTP direto, parsing HTML ou SQL direto.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from src.models.nfce_document import (
    NFCeConsultationResult,
    NFCeConsultationStatus,
    NFCeDocument,
)
from src.repositories.database import SchemaVersionError
from src.repositories.nfce_repository import (
    DuplicateNFCeError,
    IssuerConflictError,
    NFCePersistenceError,
    PersistenceCorruptedDataError,
    PersistenceIntegrityError,
    StoredNFCeRecord,
)
from src.services.nfce_consulta_service import NFCeConsultaService
from src.services.nfce_storage_service import (
    NFCeStorageOutcome,
    NFCeStorageService,
    NonPersistableConsultationError,
)
from src.services.qr_code_service import ImageInput

logger = logging.getLogger(__name__)

_ELIGIBLE_CONSULTATION_STATUSES: frozenset[NFCeConsultationStatus] = frozenset(
    {
        NFCeConsultationStatus.SUCCESS,
        NFCeConsultationStatus.PARTIAL_SUCCESS,
    }
)

_DEFAULT_CONSULTATION_FAILED_MSG = (
    "A consulta da NFC-e não produziu um documento elegível para persistência."
)
_UNEXPECTED_WORKFLOW_ERROR_MSG = "Erro interno inesperado ao processar a NFC-e."

_PERSISTENCE_FAILURE_MESSAGES: dict[type[Exception], str] = {
    IssuerConflictError: (
        "Conflito cadastral detectado para o emitente; a consulta foi concluída, "
        "mas o documento não foi salvo."
    ),
    PersistenceIntegrityError: (
        "Violação de integridade ao salvar os dados da NFC-e no banco local."
    ),
    PersistenceCorruptedDataError: (
        "Inconsistência detectada nos dados armazenados no banco local."
    ),
    DuplicateNFCeError: (
        "Não foi possível confirmar o registro existente desta NFC-e durante acesso concorrente."
    ),
    NonPersistableConsultationError: (
        "O resultado da consulta não atende aos critérios de persistência."
    ),
    SchemaVersionError: (
        "Versão do banco de dados local incompatível com esta versão da aplicação."
    ),
    NFCePersistenceError: (
        "Falha controlada na camada de persistência ao salvar a NFC-e."
    ),
    sqlite3.Error: (
        "Falha no banco de dados SQLite ao persistir a NFC-e."
    ),
}


class NFCeWorkflowStatus(str, Enum):
    """Estados finais possíveis do fluxo integrado consulta + persistência."""

    PERSISTED = "persisted"
    PARTIALLY_PERSISTED = "partially_persisted"
    ALREADY_EXISTS = "already_exists"
    CONSULTATION_FAILED = "consultation_failed"
    PERSISTENCE_FAILED = "persistence_failed"
    UNEXPECTED_ERROR = "unexpected_error"


def _is_eligible_consultation(consultation: NFCeConsultationResult) -> bool:
    return (
        consultation.success is True
        and consultation.status in _ELIGIBLE_CONSULTATION_STATUSES
        and isinstance(consultation.document, NFCeDocument)
    )


@dataclass(frozen=True, slots=True)
class NFCeWorkflowResult:
    """Resultado imutável e validado do fluxo integrado de consulta e persistência."""

    status: NFCeWorkflowStatus
    consultation: NFCeConsultationResult | None
    storage: NFCeStorageOutcome | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, NFCeWorkflowStatus):
            raise TypeError("status deve ser uma instância de NFCeWorkflowStatus.")
        if self.consultation is not None and not isinstance(
            self.consultation, NFCeConsultationResult
        ):
            raise TypeError(
                "consultation deve ser uma instância de NFCeConsultationResult ou None."
            )
        if self.storage is not None and not isinstance(self.storage, NFCeStorageOutcome):
            raise TypeError(
                "storage deve ser uma instância de NFCeStorageOutcome ou None."
            )
        if self.error_message is not None and not isinstance(self.error_message, str):
            raise TypeError("error_message deve ser str ou None.")

        if self.status is NFCeWorkflowStatus.PERSISTED:
            if (
                self.consultation is None
                or not _is_eligible_consultation(self.consultation)
                or self.consultation.status is not NFCeConsultationStatus.SUCCESS
            ):
                raise ValueError(
                    "PERSISTED exige consultation elegível com status SUCCESS."
                )
            if self.storage is None or self.storage.already_exists is not False:
                raise ValueError(
                    "PERSISTED exige storage preenchido com already_exists=False."
                )

        elif self.status is NFCeWorkflowStatus.PARTIALLY_PERSISTED:
            if (
                self.consultation is None
                or not _is_eligible_consultation(self.consultation)
                or self.consultation.status is not NFCeConsultationStatus.PARTIAL_SUCCESS
            ):
                raise ValueError(
                    "PARTIALLY_PERSISTED exige consultation elegível com status PARTIAL_SUCCESS."
                )
            if self.storage is None or self.storage.already_exists is not False:
                raise ValueError(
                    "PARTIALLY_PERSISTED exige storage preenchido com already_exists=False."
                )

        elif self.status is NFCeWorkflowStatus.ALREADY_EXISTS:
            if self.consultation is None or not _is_eligible_consultation(self.consultation):
                raise ValueError(
                    "ALREADY_EXISTS exige consultation elegível (SUCCESS ou PARTIAL_SUCCESS)."
                )
            if self.storage is None or self.storage.already_exists is not True:
                raise ValueError(
                    "ALREADY_EXISTS exige storage preenchido com already_exists=True."
                )

        elif self.status is NFCeWorkflowStatus.CONSULTATION_FAILED:
            if self.consultation is None or _is_eligible_consultation(self.consultation):
                raise ValueError(
                    "CONSULTATION_FAILED exige consultation presente e não elegível."
                )
            if self.storage is not None:
                raise ValueError("CONSULTATION_FAILED exige storage=None.")

        elif self.status is NFCeWorkflowStatus.PERSISTENCE_FAILED:
            if self.consultation is None or not _is_eligible_consultation(self.consultation):
                raise ValueError(
                    "PERSISTENCE_FAILED exige consultation presente e elegível."
                )
            if self.storage is not None:
                raise ValueError("PERSISTENCE_FAILED exige storage=None.")

        elif self.status is NFCeWorkflowStatus.UNEXPECTED_ERROR:
            if self.storage is not None:
                raise ValueError("UNEXPECTED_ERROR exige storage=None.")


class NFCeWorkflowService:
    """Serviço de aplicação que integra consulta NFC-e e persistência SQLite."""

    def __init__(
        self,
        consulta_service: NFCeConsultaService,
        storage_service: NFCeStorageService,
    ) -> None:
        if not isinstance(consulta_service, NFCeConsultaService):
            raise TypeError(
                "consulta_service deve ser uma instância válida de NFCeConsultaService."
            )
        if not isinstance(storage_service, NFCeStorageService):
            raise TypeError(
                "storage_service deve ser uma instância válida de NFCeStorageService."
            )
        self._consulta_service = consulta_service
        self._storage_service = storage_service

    def process_from_image(self, image_input: ImageInput) -> NFCeWorkflowResult:
        """Executa consulta a partir de imagem de QR Code e persiste se elegível."""
        try:
            consultation = self._consulta_service.consult_from_image(image_input)
        except Exception as exc:
            logger.error(
                "Falha inesperada no workflow NFC-e na etapa 'consultation_image' (%s).",
                type(exc).__name__,
            )
            return NFCeWorkflowResult(
                status=NFCeWorkflowStatus.UNEXPECTED_ERROR,
                consultation=None,
                storage=None,
                error_message=_UNEXPECTED_WORKFLOW_ERROR_MSG,
            )

        return self._handle_consultation_result(consultation)

    def process_from_url(self, url: str) -> NFCeWorkflowResult:
        """Executa consulta a partir de URL de QR Code e persiste se elegível."""
        try:
            consultation = self._consulta_service.consult_from_url(url)
        except Exception as exc:
            logger.error(
                "Falha inesperada no workflow NFC-e na etapa 'consultation_url' (%s).",
                type(exc).__name__,
            )
            return NFCeWorkflowResult(
                status=NFCeWorkflowStatus.UNEXPECTED_ERROR,
                consultation=None,
                storage=None,
                error_message=_UNEXPECTED_WORKFLOW_ERROR_MSG,
            )

        return self._handle_consultation_result(consultation)

    def list_history(
        self,
        *,
        issuer_id: int | None = None,
        issued_from: datetime | None = None,
        issued_to: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoredNFCeRecord]:
        """Delega a consulta de histórico persistido ao `NFCeStorageService`."""
        return self._storage_service.list_documents(
            issuer_id=issuer_id,
            issued_from=issued_from,
            issued_to=issued_to,
            limit=limit,
            offset=offset,
        )

    def get_stored_by_access_key(self, access_key: str) -> StoredNFCeRecord | None:
        """Delega a busca de documento persistido por chave de acesso ao storage."""
        return self._storage_service.get_by_access_key(access_key)

    def _handle_consultation_result(
        self,
        consultation: object,
    ) -> NFCeWorkflowResult:
        if not isinstance(consultation, NFCeConsultationResult):
            logger.error(
                "Contrato inválido retornado na etapa 'consultation' (%s).",
                type(consultation).__name__,
            )
            return NFCeWorkflowResult(
                status=NFCeWorkflowStatus.UNEXPECTED_ERROR,
                consultation=None,
                storage=None,
                error_message=_UNEXPECTED_WORKFLOW_ERROR_MSG,
            )

        if not _is_eligible_consultation(consultation):
            logger.info(
                "Workflow NFC-e encerrado sem persistência: consultation_status=%s.",
                consultation.status.value,
            )
            return NFCeWorkflowResult(
                status=NFCeWorkflowStatus.CONSULTATION_FAILED,
                consultation=consultation,
                storage=None,
                error_message=consultation.error_message or _DEFAULT_CONSULTATION_FAILED_MSG,
            )

        try:
            outcome = self._storage_service.save_consultation(consultation)
        except (NFCePersistenceError, SchemaVersionError, sqlite3.Error) as exc:
            logger.warning(
                "Falha controlada na etapa 'persistence' (%s).",
                type(exc).__name__,
            )
            return NFCeWorkflowResult(
                status=NFCeWorkflowStatus.PERSISTENCE_FAILED,
                consultation=consultation,
                storage=None,
                error_message=self._controlled_persistence_message(exc),
            )
        except Exception as exc:
            logger.error(
                "Falha inesperada no workflow NFC-e na etapa 'persistence' (%s).",
                type(exc).__name__,
            )
            return NFCeWorkflowResult(
                status=NFCeWorkflowStatus.UNEXPECTED_ERROR,
                consultation=consultation,
                storage=None,
                error_message=_UNEXPECTED_WORKFLOW_ERROR_MSG,
            )

        if not isinstance(outcome, NFCeStorageOutcome):
            logger.error(
                "Contrato inválido retornado na etapa 'persistence' (%s).",
                type(outcome).__name__,
            )
            return NFCeWorkflowResult(
                status=NFCeWorkflowStatus.UNEXPECTED_ERROR,
                consultation=consultation,
                storage=None,
                error_message=_UNEXPECTED_WORKFLOW_ERROR_MSG,
            )

        if outcome.already_exists:
            final_status = NFCeWorkflowStatus.ALREADY_EXISTS
        elif consultation.status is NFCeConsultationStatus.PARTIAL_SUCCESS:
            final_status = NFCeWorkflowStatus.PARTIALLY_PERSISTED
        else:
            final_status = NFCeWorkflowStatus.PERSISTED

        logger.info(
            "Workflow NFC-e concluído com status=%s.",
            final_status.value,
        )
        return NFCeWorkflowResult(
            status=final_status,
            consultation=consultation,
            storage=outcome,
            error_message=None,
        )

    @staticmethod
    def _controlled_persistence_message(exc: Exception) -> str:
        for exc_type, message in _PERSISTENCE_FAILURE_MESSAGES.items():
            if isinstance(exc, exc_type):
                return message
        return _PERSISTENCE_FAILURE_MESSAGES[NFCePersistenceError]
