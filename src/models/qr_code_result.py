"""Modelo de resultado da leitura e interpretação inicial de QR Code."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class QRCodeResult:
    """Representa o resultado da leitura e validação estrutural de um QR Code.

    Este modelo não representa resultado de consulta fiscal junto à SEFAZ
    nem comprova a autenticidade do documento fiscal.
    """

    success: bool
    raw_content: str | None = None
    url: str | None = None
    is_valid_url: bool = False
    error_message: str | None = None
    structured_data: dict[str, Any] = field(default_factory=dict)
