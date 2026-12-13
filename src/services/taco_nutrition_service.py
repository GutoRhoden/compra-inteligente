"""Serviço offline de consulta conservadora à base local TACO (NEPA/Unicamp, 4ª Edição)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from src.models.nutrition import (
    NutritionMatchStatus,
    NutritionProfile,
    NutritionReferenceBasis,
    NutritionSource,
)
from src.services.deterministic_categorizer import normalize_fiscal_description

_DEFAULT_TACO_PATH = Path(__file__).resolve().parents[1] / "data" / "taco_foods.json"


@dataclass(frozen=True, slots=True)
class _TacoEntry:
    food_id: str
    description: str
    aliases: frozenset[str]
    reference_basis: NutritionReferenceBasis
    nutriments: tuple[tuple[str, Decimal], ...]


class TacoNutritionService:
    """Consulta local determinística e conservadora na tabela TACO embarcada."""

    def __init__(self, *, data_path: Path | None = None) -> None:
        target = data_path or _DEFAULT_TACO_PATH
        raw = json.loads(target.read_text(encoding="utf-8"))
        self._edition = str(raw["metadata"]["edition"])
        entries: list[_TacoEntry] = []
        for item in raw["foods"]:
            norm_aliases = frozenset(
                normalize_fiscal_description(alias).normalized for alias in item["aliases"]
            )
            nutriments = tuple(
                (k, Decimal(v))
                for k, v in item["nutriments"].items()
                if v is not None
            )
            entries.append(
                _TacoEntry(
                    food_id=str(item["id"]),
                    description=str(item["description"]),
                    aliases=norm_aliases,
                    reference_basis=NutritionReferenceBasis(item["reference_basis"]),
                    nutriments=nutriments,
                )
            )
        self._entries = tuple(entries)

    def lookup(self, raw_description: str) -> NutritionProfile:
        """Busca alimento na base TACO de forma conservadora (sem fuzzy irrestrito)."""
        now = datetime.now(timezone.utc)
        norm = normalize_fiscal_description(raw_description).normalized
        if not norm:
            return self._empty_profile(
                canonical_key="taco:empty",
                status=NutritionMatchStatus.NOT_FOUND,
                now=now,
            )

        exact_matches = [e for e in self._entries if norm in e.aliases]
        if len(exact_matches) == 1:
            entry = exact_matches[0]
            return NutritionProfile(
                canonical_key=f"taco:{self._edition}:{entry.food_id}",
                source=NutritionSource.TACO,
                source_product_id=entry.food_id,
                match_method="taco_exact_alias",
                status=NutritionMatchStatus.MATCHED,
                source_version=self._edition,
                nova_group=None,
                nutriscore_grade=None,
                reference_basis=entry.reference_basis,
                nutriments=entry.nutriments,
                fetched_at=now,
                updated_at=now,
            )

        if len(exact_matches) > 1:
            return self._empty_profile(
                canonical_key=f"taco:{self._edition}:ambiguous:{norm}",
                status=NutritionMatchStatus.AMBIGUOUS,
                now=now,
            )

        # Correspondência por prefixo de tokens apenas se houver exatamente 1 candidato
        norm_tokens = set(norm.split())
        token_matches = [
            e
            for e in self._entries
            if any(norm_tokens.issubset(set(alias.split())) for alias in e.aliases)
        ]
        if len(token_matches) > 1:
            return self._empty_profile(
                canonical_key=f"taco:{self._edition}:ambiguous:{norm}",
                status=NutritionMatchStatus.AMBIGUOUS,
                now=now,
            )
        if len(token_matches) == 1:
            entry = token_matches[0]
            return NutritionProfile(
                canonical_key=f"taco:{self._edition}:{entry.food_id}",
                source=NutritionSource.TACO,
                source_product_id=entry.food_id,
                match_method="taco_token_match",
                status=NutritionMatchStatus.MATCHED,
                source_version=self._edition,
                nova_group=None,
                nutriscore_grade=None,
                reference_basis=entry.reference_basis,
                nutriments=entry.nutriments,
                fetched_at=now,
                updated_at=now,
            )

        return self._empty_profile(
            canonical_key=f"taco:{self._edition}:not_found:{norm}",
            status=NutritionMatchStatus.NOT_FOUND,
            now=now,
        )

    def _empty_profile(
        self,
        *,
        canonical_key: str,
        status: NutritionMatchStatus,
        now: datetime,
    ) -> NutritionProfile:
        return NutritionProfile(
            canonical_key=canonical_key,
            source=NutritionSource.TACO,
            source_product_id=None,
            match_method="taco_conservative",
            status=status,
            source_version=self._edition,
            nova_group=None,
            nutriscore_grade=None,
            reference_basis=None,
            nutriments=(),
            fetched_at=now,
            updated_at=now,
        )
