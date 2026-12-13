"""Modelos de domínio imutáveis para avaliação nutricional e cache de procedência."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum

_VALID_NUTRISCORE_GRADES: frozenset[str] = frozenset({"A", "B", "C", "D", "E"})


class NutritionSource(str, Enum):
    """Fonte de dados nutricionais."""

    OPEN_FOOD_FACTS = "open_food_facts"
    TACO = "taco"


class NutritionMatchStatus(str, Enum):
    """Status de correspondência e completude dos dados nutricionais."""

    MATCHED = "matched"
    PARTIAL_DATA = "partial_data"
    AMBIGUOUS = "ambiguous"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"


class NutritionReferenceBasis(str, Enum):
    """Base de referência dos valores nutricionais."""

    PER_100G = "100g"
    PER_100ML = "100ml"


def _validate_non_negative_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"'{field_name}' deve ser int, recebeu {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


def _validate_non_negative_decimal(value: object, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"'{field_name}' deve ser Decimal, recebeu {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"'{field_name}' deve ser um Decimal finito.")
    if value < Decimal("0"):
        raise ValueError(f"'{field_name}' não pode ser negativo.")
    return value


@dataclass(frozen=True, slots=True)
class NutritionProfile:
    """Perfil nutricional imutável com procedência explícita e nutrientes em `Decimal`."""

    canonical_key: str
    source: NutritionSource
    source_product_id: str | None
    match_method: str
    status: NutritionMatchStatus
    source_version: str | None
    nova_group: int | None
    nutriscore_grade: str | None
    reference_basis: NutritionReferenceBasis | None
    nutriments: tuple[tuple[str, Decimal], ...]
    fetched_at: datetime
    updated_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.canonical_key, str) or not self.canonical_key.strip():
            raise ValueError("canonical_key deve ser uma string não vazia.")
        if not isinstance(self.source, NutritionSource):
            raise TypeError("source deve ser NutritionSource.")
        if self.source_product_id is not None and (
            not isinstance(self.source_product_id, str) or not self.source_product_id.strip()
        ):
            raise ValueError("source_product_id deve ser string não vazia ou None.")
        if not isinstance(self.match_method, str) or not self.match_method.strip():
            raise ValueError("match_method deve ser uma string não vazia.")
        if not isinstance(self.status, NutritionMatchStatus):
            raise TypeError("status deve ser NutritionMatchStatus.")
        if self.source_version is not None and (
            not isinstance(self.source_version, str) or not self.source_version.strip()
        ):
            raise ValueError("source_version deve ser string não vazia ou None.")

        if self.nova_group is not None:
            if isinstance(self.nova_group, bool) or not isinstance(self.nova_group, int):
                raise TypeError("nova_group deve ser int entre 1 e 4 ou None.")
            if not (1 <= self.nova_group <= 4):
                raise ValueError("nova_group deve estar entre 1 e 4.")

        if self.nutriscore_grade is not None:
            if (
                not isinstance(self.nutriscore_grade, str)
                or self.nutriscore_grade not in _VALID_NUTRISCORE_GRADES
            ):
                raise ValueError("nutriscore_grade deve ser 'A', 'B', 'C', 'D', 'E' ou None.")

        if self.reference_basis is not None and not isinstance(
            self.reference_basis, NutritionReferenceBasis
        ):
            raise TypeError("reference_basis deve ser NutritionReferenceBasis ou None.")

        if not isinstance(self.nutriments, tuple):
            raise TypeError("nutriments deve ser uma tupla de pares (nome, Decimal).")
        for pair in self.nutriments:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError("Cada elemento de nutriments deve ser uma tupla (str, Decimal).")
            k, v = pair
            if not isinstance(k, str) or not k.strip():
                raise ValueError("Chave de nutriente deve ser string não vazia.")
            _validate_non_negative_decimal(v, field_name=f"nutriments[{k!r}]")

        if not isinstance(self.fetched_at, datetime) or not isinstance(self.updated_at, datetime):
            raise TypeError("fetched_at e updated_at devem ser instâncias de datetime.")

    @property
    def nutriments_dict(self) -> dict[str, Decimal]:
        """Retorna um novo dicionário com os nutrientes disponíveis."""
        return dict(self.nutriments)


@dataclass(frozen=True, slots=True)
class NutritionOverview:
    """Estrutura de domínio imutável para agregação futura de indicadores nutricionais."""

    total_food_items_count: int
    matched_items_count: int
    partial_data_items_count: int
    ambiguous_items_count: int
    not_found_items_count: int
    unavailable_items_count: int
    nova_counts: tuple[tuple[int, int], ...] = ()
    nutriscore_counts: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        total = _validate_non_negative_int(
            self.total_food_items_count,
            field_name="total_food_items_count",
        )
        matched = _validate_non_negative_int(
            self.matched_items_count,
            field_name="matched_items_count",
        )
        partial = _validate_non_negative_int(
            self.partial_data_items_count,
            field_name="partial_data_items_count",
        )
        ambiguous = _validate_non_negative_int(
            self.ambiguous_items_count,
            field_name="ambiguous_items_count",
        )
        not_found = _validate_non_negative_int(
            self.not_found_items_count,
            field_name="not_found_items_count",
        )
        unavailable = _validate_non_negative_int(
            self.unavailable_items_count,
            field_name="unavailable_items_count",
        )
        if matched + partial + ambiguous + not_found + unavailable != total:
            raise ValueError(
                "A soma das contagens por status deve igualar total_food_items_count."
            )
