"""Cliente HTTP seguro para consulta de produtos na API v3 do Open Food Facts.

Responsabilidades:
- Validar GTIN antes de qualquer chamada HTTP.
- Consultar `https://world.openfoodfacts.org/api/v3/product/{gtin}.json`.
- Mapear nutrientes, NOVA e Nutri-Score para `NutritionProfile` em `Decimal` puro.
- Tratar erros de rede, timeout, 429/503 e JSON inválido como `UNAVAILABLE`.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

import requests

from src.models.nutrition import (
    NutritionMatchStatus,
    NutritionProfile,
    NutritionReferenceBasis,
    NutritionSource,
)
from src.models.product_analysis import validate_gtin

logger = logging.getLogger(__name__)

OPEN_FOOD_FACTS_API_V3_URL = "https://world.openfoodfacts.org/api/v3/product/{gtin}.json"
DEFAULT_USER_AGENT = "CompraInteligente/1.0 (https://github.com/GutoRhoden/compra-inteligente)"
_VALID_NUTRISCORE_GRADES: frozenset[str] = frozenset({"A", "B", "C", "D", "E"})

_NUTRIMENT_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("energy-kcal_100g", "energy_kcal"),
    ("sugars_100g", "sugars_g"),
    ("sodium_100g", "sodium_g"),
    ("fat_100g", "fat_g"),
    ("saturated-fat_100g", "saturated_fat_g"),
    ("fiber_100g", "fiber_g"),
    ("proteins_100g", "proteins_g"),
    ("carbohydrates_100g", "carbohydrates_g"),
)


def _to_non_negative_decimal(raw: object) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        dec = Decimal(str(raw).strip())
    except (InvalidOperation, ValueError):
        return None
    if not dec.is_finite() or dec < Decimal("0"):
        return None
    return dec


def _parse_nova_group(raw: object) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw if 1 <= raw <= 4 else None


def _parse_nutriscore(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().upper()
    return cleaned if cleaned in _VALID_NUTRISCORE_GRADES else None


class OpenFoodFactsClient:
    """Cliente HTTP para API v3 do Open Food Facts com injeção de `requests.Session`."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        timeout: float = 5.0,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout deve ser um número positivo.")
        if not isinstance(user_agent, str) or not user_agent.strip():
            raise ValueError("user_agent deve ser uma string não vazia.")

        self._session = session or requests.Session()
        self._timeout = float(timeout)
        self._user_agent = user_agent.strip()

    def fetch_by_gtin(self, raw_gtin: str) -> NutritionProfile:
        """Consulta um produto pelo GTIN na API v3, sem retentativas ilimitadas."""
        now = datetime.now(timezone.utc)
        valid_gtin = validate_gtin(raw_gtin)
        if valid_gtin is None:
            return NutritionProfile(
                canonical_key=f"gtin_invalid:{str(raw_gtin).strip() or 'empty'}",
                source=NutritionSource.OPEN_FOOD_FACTS,
                source_product_id=None,
                match_method="gtin_invalid",
                status=NutritionMatchStatus.NOT_FOUND,
                source_version="v3",
                nova_group=None,
                nutriscore_grade=None,
                reference_basis=None,
                nutriments=(),
                fetched_at=now,
                updated_at=now,
            )

        canonical_key = f"gtin:{valid_gtin}"
        url = OPEN_FOOD_FACTS_API_V3_URL.format(gtin=valid_gtin)

        try:
            response = self._session.get(
                url,
                headers={"User-Agent": self._user_agent, "Accept": "application/json"},
                timeout=self._timeout,
            )
        except (requests.Timeout, requests.RequestException) as exc:
            logger.warning("Falha de rede ao consultar Open Food Facts (%s).", type(exc).__name__)
            return self._unavailable_profile(canonical_key=canonical_key, gtin=valid_gtin, now=now)

        if response.status_code == 404:
            return self._not_found_profile(canonical_key=canonical_key, gtin=valid_gtin, now=now)

        if response.status_code in {429, 500, 502, 503, 504} or response.status_code >= 400:
            logger.warning("Resposta HTTP %s do Open Food Facts.", response.status_code)
            return self._unavailable_profile(canonical_key=canonical_key, gtin=valid_gtin, now=now)

        try:
            payload: Any = response.json()
        except ValueError:
            logger.warning("Resposta JSON inválida do Open Food Facts.")
            return self._unavailable_profile(canonical_key=canonical_key, gtin=valid_gtin, now=now)

        if not isinstance(payload, dict):
            return self._unavailable_profile(canonical_key=canonical_key, gtin=valid_gtin, now=now)

        product = payload.get("product")
        if payload.get("status") == "failure" or not isinstance(product, dict):
            return self._not_found_profile(canonical_key=canonical_key, gtin=valid_gtin, now=now)

        nova_group = _parse_nova_group(product.get("nova_group"))
        nutriscore = _parse_nutriscore(product.get("nutriscore_grade"))

        raw_basis = str(product.get("nutrition_data_per") or "").strip().lower()
        reference_basis = (
            NutritionReferenceBasis.PER_100ML
            if raw_basis == "100ml"
            else NutritionReferenceBasis.PER_100G
        )

        raw_nutriments = product.get("nutriments")
        extracted: list[tuple[str, Decimal]] = []
        if isinstance(raw_nutriments, dict):
            for off_key, target_key in _NUTRIMENT_KEY_MAP:
                dec_val = _to_non_negative_decimal(raw_nutriments.get(off_key))
                if dec_val is not None:
                    extracted.append((target_key, dec_val))

        nutriments_tuple = tuple(extracted)
        status = (
            NutritionMatchStatus.MATCHED
            if nutriments_tuple and (nova_group is not None or nutriscore is not None)
            else NutritionMatchStatus.PARTIAL_DATA
        )

        return NutritionProfile(
            canonical_key=canonical_key,
            source=NutritionSource.OPEN_FOOD_FACTS,
            source_product_id=str(product.get("code") or valid_gtin),
            match_method="gtin_exact",
            status=status,
            source_version="v3",
            nova_group=nova_group,
            nutriscore_grade=nutriscore,
            reference_basis=reference_basis,
            nutriments=nutriments_tuple,
            fetched_at=now,
            updated_at=now,
        )

    @staticmethod
    def _not_found_profile(
        *,
        canonical_key: str,
        gtin: str,
        now: datetime,
    ) -> NutritionProfile:
        return NutritionProfile(
            canonical_key=canonical_key,
            source=NutritionSource.OPEN_FOOD_FACTS,
            source_product_id=gtin,
            match_method="gtin_exact",
            status=NutritionMatchStatus.NOT_FOUND,
            source_version="v3",
            nova_group=None,
            nutriscore_grade=None,
            reference_basis=None,
            nutriments=(),
            fetched_at=now,
            updated_at=now,
        )

    @staticmethod
    def _unavailable_profile(
        *,
        canonical_key: str,
        gtin: str,
        now: datetime,
    ) -> NutritionProfile:
        return NutritionProfile(
            canonical_key=canonical_key,
            source=NutritionSource.OPEN_FOOD_FACTS,
            source_product_id=gtin,
            match_method="gtin_exact",
            status=NutritionMatchStatus.UNAVAILABLE,
            source_version="v3",
            nova_group=None,
            nutriscore_grade=None,
            reference_basis=None,
            nutriments=(),
            fetched_at=now,
            updated_at=now,
        )
