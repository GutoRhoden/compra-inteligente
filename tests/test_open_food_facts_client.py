from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock

import requests

from src.models.nutrition import (
    NutritionMatchStatus,
    NutritionReferenceBasis,
    NutritionSource,
)
from src.services.open_food_facts_client import DEFAULT_USER_AGENT, OpenFoodFactsClient


def _mock_response(*, status_code: int = 200, json_data: object = None, json_error: bool = False) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    if json_error:
        resp.json.side_effect = ValueError("Invalid JSON")
    else:
        resp.json.return_value = json_data
    return resp


def test_off_invalid_gtin_does_not_call_http() -> None:
    session = MagicMock(spec=requests.Session)
    client = OpenFoodFactsClient(session=session)

    res = client.fetch_by_gtin("INVALIDO")

    assert res.status is NutritionMatchStatus.NOT_FOUND
    assert res.match_method == "gtin_invalid"
    session.get.assert_not_called()


def test_off_matched_complete_product_100g_and_100ml_with_user_agent() -> None:
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(
        status_code=200,
        json_data={
            "status": "success",
            "product": {
                "code": "7891000100103",
                "nova_group": 4,
                "nutriscore_grade": "d",
                "nutrition_data_per": "100ml",
                "nutriments": {
                    "energy-kcal_100g": 45.5,
                    "sugars_100g": "10.25",
                    "sodium_100g": 0.02,
                    "proteins_100g": None,  # ausente
                },
            },
        },
    )
    client = OpenFoodFactsClient(session=session)
    res = client.fetch_by_gtin("7891000100103")

    assert res.source is NutritionSource.OPEN_FOOD_FACTS
    assert res.status is NutritionMatchStatus.MATCHED
    assert res.nova_group == 4
    assert res.nutriscore_grade == "D"
    assert res.reference_basis is NutritionReferenceBasis.PER_100ML
    assert res.nutriments_dict["energy_kcal"] == Decimal("45.5")
    assert res.nutriments_dict["sugars_g"] == Decimal("10.25")
    assert "proteins_g" not in res.nutriments_dict

    _, kwargs = session.get.call_args
    assert kwargs["headers"]["User-Agent"] == DEFAULT_USER_AGENT


def test_off_partial_data_and_invalid_nova_nutriscore_ignored() -> None:
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(
        status_code=200,
        json_data={
            "status": "success",
            "product": {
                "code": "78910003",
                "nova_group": 99,  # inválido
                "nutriscore_grade": "Z",  # inválido
                "nutriments": {},
            },
        },
    )
    client = OpenFoodFactsClient(session=session)
    res = client.fetch_by_gtin("78910003")

    assert res.status is NutritionMatchStatus.PARTIAL_DATA
    assert res.nova_group is None
    assert res.nutriscore_grade is None
    assert res.reference_basis is NutritionReferenceBasis.PER_100G
    assert res.nutriments == ()


def test_off_not_found_and_network_http_errors() -> None:
    session = MagicMock(spec=requests.Session)
    client = OpenFoodFactsClient(session=session)

    # 404 -> NOT_FOUND
    session.get.return_value = _mock_response(status_code=404)
    assert client.fetch_by_gtin("78910003").status is NutritionMatchStatus.NOT_FOUND

    # 429, 503, JSON inválido, Timeout, ConnectionError -> UNAVAILABLE
    for resp in (
        _mock_response(status_code=429),
        _mock_response(status_code=503),
        _mock_response(status_code=200, json_error=True),
    ):
        session.get.return_value = resp
        assert client.fetch_by_gtin("78910003").status is NutritionMatchStatus.UNAVAILABLE

    for exc in (requests.Timeout("timeout"), requests.ConnectionError("conn")):
        session.get.side_effect = exc
        assert client.fetch_by_gtin("78910003").status is NutritionMatchStatus.UNAVAILABLE
