"""Modelos de domínio para categorização estruturada de produtos de NFC-e.

Define a taxonomia fechada de categorias, enums de status, método e nível de
confiança, além do value object imutável `ProductCategorizationResult` com
validação rigorosa de invariantes entre seus campos.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ProductCategory(str, Enum):
    """Taxonomia fechada de categorias de produtos de supermercado."""

    HORTIFRUTI = "Hortifruti"
    CARNES_E_PROTEINAS = "Carnes e proteínas"
    LATICINIOS = "Laticínios"
    CEREAIS_E_GRAOS = "Cereais e grãos"
    BEBIDAS = "Bebidas"
    PRODUTOS_INDUSTRIALIZADOS = "Produtos industrializados"
    LIMPEZA = "Limpeza"
    HIGIENE_PESSOAL = "Higiene pessoal"
    OUTROS = "Outros"


class CategorizationStatus(str, Enum):
    """Estado final da tentativa de categorização de um item."""

    CLASSIFIED = "classified"
    AMBIGUOUS = "ambiguous"
    UNCLASSIFIED = "unclassified"
    FALLBACK_UNAVAILABLE = "fallback_unavailable"


class CategorizationMethod(str, Enum):
    """Mecanismo responsável pelo resultado de categorização."""

    DETERMINISTIC_RULE = "deterministic_rule"
    GEMINI_SEMANTIC = "gemini_semantic"
    NONE = "none"


class ConfidenceLevel(str, Enum):
    """Grau de confiança atribuído à decisão de categorização."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


_ACTIVE_CLASSIFICATION_METHODS: frozenset[CategorizationMethod] = frozenset(
    {
        CategorizationMethod.DETERMINISTIC_RULE,
        CategorizationMethod.GEMINI_SEMANTIC,
    }
)

_CLASSIFIED_CONFIDENCE_LEVELS: frozenset[ConfidenceLevel] = frozenset(
    {
        ConfidenceLevel.HIGH,
        ConfidenceLevel.MEDIUM,
    }
)


@dataclass(frozen=True, slots=True)
class ProductCategorizationResult:
    """Resultado imutável, auditável e consistente da categorização de um produto."""

    category: ProductCategory | None
    status: CategorizationStatus
    method: CategorizationMethod
    confidence: ConfidenceLevel
    justification: str | None
    classifier_version: str

    def __post_init__(self) -> None:
        if self.category is not None and not isinstance(self.category, ProductCategory):
            raise TypeError(
                "O campo 'category' deve ser uma instância de ProductCategory ou None."
            )
        if not isinstance(self.status, CategorizationStatus):
            raise TypeError(
                "O campo 'status' deve ser uma instância de CategorizationStatus."
            )
        if not isinstance(self.method, CategorizationMethod):
            raise TypeError(
                "O campo 'method' deve ser uma instância de CategorizationMethod."
            )
        if not isinstance(self.confidence, ConfidenceLevel):
            raise TypeError(
                "O campo 'confidence' deve ser uma instância de ConfidenceLevel."
            )
        if self.justification is not None and not isinstance(self.justification, str):
            raise TypeError("O campo 'justification' deve ser str ou None.")
        if isinstance(self.justification, str) and not self.justification.strip():
            raise ValueError(
                "O campo 'justification' não pode ser vazio ou conter apenas espaços."
            )
        if not isinstance(self.classifier_version, str):
            raise TypeError("O campo 'classifier_version' deve ser str.")
        if not self.classifier_version.strip():
            raise ValueError(
                "O campo 'classifier_version' é obrigatório e não pode ser vazio."
            )

        if self.status is CategorizationStatus.CLASSIFIED:
            if self.category is None:
                raise ValueError(
                    "Status CLASSIFIED exige uma 'category' válida de ProductCategory."
                )
            if self.method not in _ACTIVE_CLASSIFICATION_METHODS:
                raise ValueError(
                    "Status CLASSIFIED exige método DETERMINISTIC_RULE ou GEMINI_SEMANTIC."
                )
            if self.confidence not in _CLASSIFIED_CONFIDENCE_LEVELS:
                raise ValueError(
                    "Status CLASSIFIED exige confiança HIGH ou MEDIUM (nunca LOW)."
                )
            if self.justification is None:
                raise ValueError(
                    "Status CLASSIFIED exige 'justification' identificando a evidência."
                )
            return

        # Estados não classificados: AMBIGUOUS, UNCLASSIFIED, FALLBACK_UNAVAILABLE
        if self.category is not None:
            raise ValueError(
                f"Status {self.status.value} exige category=None, recebeu {self.category.value!r}."
            )
        if self.confidence is not ConfidenceLevel.LOW:
            raise ValueError(
                f"Status {self.status.value} exige confidence=LOW, recebeu {self.confidence.value!r}."
            )

        if self.status is CategorizationStatus.AMBIGUOUS:
            if self.method not in _ACTIVE_CLASSIFICATION_METHODS:
                raise ValueError(
                    "Status AMBIGUOUS exige método DETERMINISTIC_RULE ou GEMINI_SEMANTIC."
                )
            if self.justification is None:
                raise ValueError(
                    "Status AMBIGUOUS exige 'justification' descrevendo a ambiguidade."
                )
        elif self.status is CategorizationStatus.UNCLASSIFIED:
            if self.method not in {
                CategorizationMethod.NONE,
                CategorizationMethod.GEMINI_SEMANTIC,
            }:
                raise ValueError(
                    "Status UNCLASSIFIED exige method NONE ou GEMINI_SEMANTIC, "
                    f"recebeu {self.method.value!r}."
                )
        elif self.status is CategorizationStatus.FALLBACK_UNAVAILABLE:
            if self.method is not CategorizationMethod.NONE:
                raise ValueError(
                    f"Status {self.status.value} exige method=NONE, recebeu {self.method.value!r}."
                )
