"""Testes unitários para o validador estrutural de URLs da NFC-e RS."""

import pytest

from src.utils.url_validator import (
    UrlValidationStatus,
    _is_valid_foreign_id,
    validate_nfce_url,
)

SYNTHETIC_CHAVE_RS = "43260100000000000000650010000000011000000010"
SYNTHETIC_HASH_40 = "A1B2C3D4E5F60718293A4B5C6D7E8F9012345678"
SYNTHETIC_DIGVAL = "4E5F60718293A4B5C6D7E8F90123456789ABCDEF0123456789ABCDEF"
SYNTHETIC_V3_SIG = "QWERTY123456=="


def test_valid_v2_online_url_production_and_homologation() -> None:
    prod_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}"
    )
    prod_result = validate_nfce_url(prod_url)

    assert prod_result.is_valid is True
    assert prod_result.status is UrlValidationStatus.VALID
    assert prod_result.version == "2.00"
    assert prod_result.emission_mode == "online"
    assert prod_result.url == prod_url
    assert prod_result.error_message is None
    assert prod_result.structured_data["chNFe"] == SYNTHETIC_CHAVE_RS
    assert prod_result.structured_data["uf_code"] == "43"
    assert prod_result.structured_data["document_model"] == "65"
    assert prod_result.structured_data["environment"] == "producao"

    homol_url = (
        "https://www.sefaz.rs.gov.br/nfce/nfce-com.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|2|1|{SYNTHETIC_HASH_40}"
    )
    homol_result = validate_nfce_url(homol_url)
    assert homol_result.is_valid is True
    assert homol_result.structured_data["environment"] == "homologacao"


def test_valid_v2_offline_url() -> None:
    url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|2|08|149.90|{SYNTHETIC_DIGVAL}|1|{SYNTHETIC_HASH_40}"
    )
    result = validate_nfce_url(url)

    assert result.is_valid is True
    assert result.status is UrlValidationStatus.VALID
    assert result.version == "2.00"
    assert result.emission_mode == "offline"
    assert result.structured_data["environment"] == "homologacao"
    assert result.structured_data["dia"] == "08"
    assert result.structured_data["vNF"] == "149.90"


def test_valid_v3_online_url() -> None:
    url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1"
    )
    result = validate_nfce_url(url)

    assert result.is_valid is True
    assert result.status is UrlValidationStatus.VALID
    assert result.version == "3.00"
    assert result.emission_mode == "online"
    assert result.structured_data["environment"] == "producao"


def test_valid_v3_offline_unidentified_consumer() -> None:
    url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1|08|89.50|||{SYNTHETIC_V3_SIG}"
    )
    result = validate_nfce_url(url)

    assert result.is_valid is True
    assert result.status is UrlValidationStatus.VALID
    assert result.version == "3.00"
    assert result.emission_mode == "offline"
    assert result.structured_data["consumer_identified"] is False
    assert "tp_idDest" not in result.structured_data
    assert "idDest" not in result.structured_data
    assert result.structured_data["assinatura"] == SYNTHETIC_V3_SIG


@pytest.mark.parametrize(
    ("tp_id_dest", "id_dest", "expected_type"),
    [
        ("1", "12345678000195", "cnpj"),
        ("2", "12345678901", "cpf"),
        ("3", "", "id_estrangeiro"),
    ],
)
def test_valid_v3_offline_identified_consumer(
    tp_id_dest: str,
    id_dest: str,
    expected_type: str,
) -> None:
    url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1|08|89.50|{tp_id_dest}|{id_dest}|{SYNTHETIC_V3_SIG}"
    )
    result = validate_nfce_url(url)

    assert result.is_valid is True
    assert result.status is UrlValidationStatus.VALID
    assert result.version == "3.00"
    assert result.emission_mode == "offline"
    assert result.structured_data["consumer_identified"] is True
    assert result.structured_data["tp_idDest"] == tp_id_dest
    assert result.structured_data["recipient_id_type"] == expected_type
    assert result.structured_data["idDest"] == id_dest


def test_valid_v1_query_string_with_and_without_cdest() -> None:
    base_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?chNFe={SYNTHETIC_CHAVE_RS}"
        "&nVersao=100"
        "&tpAmb=1"
        "&dhEmi=323032362D31322D3038"
        "&vNF=55.00"
        "&vICMS=0.00"
        f"&digVal={SYNTHETIC_DIGVAL}"
        "&cIdToken=000001"
        f"&cHashQRCode={SYNTHETIC_HASH_40}"
    )
    result_without_cdest = validate_nfce_url(base_url)
    assert result_without_cdest.is_valid is True
    assert result_without_cdest.version == "1.00"
    assert result_without_cdest.emission_mode == "v1"
    assert "cDest" not in result_without_cdest.structured_data

    url_with_cdest = f"{base_url}&cDest=12345678901"
    result_with_cdest = validate_nfce_url(url_with_cdest)
    assert result_with_cdest.is_valid is True
    assert result_with_cdest.structured_data["cDest"] == "12345678901"


@pytest.mark.parametrize(
    "content",
    [
        "",
        "   ",
        "texto arbitrario sem esquema",
        "43260100000000000000650010000000011000000010",
        "www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx",
    ],
)
def test_non_url_content_is_rejected(content: str) -> None:
    result = validate_nfce_url(content)

    assert result.is_valid is False
    assert result.status is UrlValidationStatus.NOT_A_URL
    assert result.url is None


@pytest.mark.parametrize(
    "url",
    [
        f"https://nfce.exemplo-malicioso.com/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}",
        f"https://www.sefaz.rs.gov.br.attacker.com/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}",
        f"https://sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}",
        f"https://www.nfce.fazenda.sp.gov.br/qrcode?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}",
        f"http://externo.exemplo.com/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}",
    ],
)
def test_unauthorized_domain_is_always_rejected(url: str) -> None:
    assert validate_nfce_url(url, allow_legacy_http=False).status is UrlValidationStatus.UNAUTHORIZED_DOMAIN
    assert validate_nfce_url(url, allow_legacy_http=True).status is UrlValidationStatus.UNAUTHORIZED_DOMAIN


def test_http_scheme_policy_default_vs_legacy() -> None:
    v2_http = (
        "http://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}"
    )
    v1_http = (
        "http://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?chNFe={SYNTHETIC_CHAVE_RS}"
        "&nVersao=100&tpAmb=1&dhEmi=323032362D31322D3038"
        f"&vNF=55.00&vICMS=0.00&digVal={SYNTHETIC_DIGVAL}"
        f"&cIdToken=1&cHashQRCode={SYNTHETIC_HASH_40}"
    )
    v3_http = (
        "http://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1"
    )

    assert validate_nfce_url(v2_http).status is UrlValidationStatus.INVALID_SCHEME
    assert validate_nfce_url(v1_http).status is UrlValidationStatus.INVALID_SCHEME
    assert validate_nfce_url(v3_http).status is UrlValidationStatus.INVALID_SCHEME

    v2_legacy = validate_nfce_url(v2_http, allow_legacy_http=True)
    assert v2_legacy.is_valid is True
    assert v2_legacy.version == "2.00"

    v1_legacy = validate_nfce_url(v1_http, allow_legacy_http=True)
    assert v1_legacy.is_valid is True
    assert v1_legacy.version == "1.00"

    v3_legacy = validate_nfce_url(v3_http, allow_legacy_http=True)
    assert v3_legacy.is_valid is True
    assert v3_legacy.version == "3.00"


@pytest.mark.parametrize(
    "url",
    [
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=12345|2|1|1|ABC",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|2|9|1|{SYNTHETIC_HASH_40}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|2|1|1|HASH_INVALIDO",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|2|1",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|2|1|32|10.00|{SYNTHETIC_DIGVAL}|1|{SYNTHETIC_HASH_40}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|2|1|08|10,50|{SYNTHETIC_DIGVAL}|1|{SYNTHETIC_HASH_40}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1|08|10.00|{SYNTHETIC_V3_SIG}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1|08|10.00||12345678901|{SYNTHETIC_V3_SIG}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1|08|10.00|1||{SYNTHETIC_V3_SIG}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1|08|10.00|1|12345|{SYNTHETIC_V3_SIG}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1|08|10.00|2|12345|{SYNTHETIC_V3_SIG}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1|08|10.00|3|PASS123456|{SYNTHETIC_V3_SIG}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1|08|10.00|4|12345678901|{SYNTHETIC_V3_SIG}",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|3|1|08|10.00|||",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?chNFe={SYNTHETIC_CHAVE_RS}&nVersao=100",
    ],
)
def test_official_domain_with_invalid_parameters_is_rejected(url: str) -> None:
    result = validate_nfce_url(url)

    assert result.is_valid is False
    assert result.status is UrlValidationStatus.INVALID_PARAMETERS
    assert result.url == url


@pytest.mark.parametrize(
    "url",
    [
        "https://www.sefaz.rs.gov.br/contato",
        f"https://www.sefaz.rs.gov.br/nfce/qrcode?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}",
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx",
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?foo=bar",
        f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p={SYNTHETIC_CHAVE_RS}|99|1",
        (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?chNFe={SYNTHETIC_CHAVE_RS}&nVersao=1.00&tpAmb=1&dhEmi=3230&vNF=10.00"
            f"&vICMS=0.00&digVal={SYNTHETIC_DIGVAL}&cIdToken=1&cHashQRCode={SYNTHETIC_HASH_40}"
        ),
    ],
)
def test_official_domain_with_unrecognized_format_is_rejected(url: str) -> None:
    result = validate_nfce_url(url)

    assert result.is_valid is False
    assert result.status is UrlValidationStatus.UNRECOGNIZED_FORMAT


def test_url_with_embedded_credentials_or_custom_port_is_invalid() -> None:
    creds_url = (
        f"https://user:pass@www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}"
    )
    port_url = (
        f"https://www.sefaz.rs.gov.br:8443/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}"
    )

    assert validate_nfce_url(creds_url).status is UrlValidationStatus.INVALID_URL
    assert validate_nfce_url(port_url).status is UrlValidationStatus.INVALID_URL


def test_v3_offline_base64_signature_with_plus_slash_and_equals() -> None:
    literal_sig = "AbC+DeF/12=="
    literal_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1|08|89.50|||{literal_sig}"
    )
    literal_result = validate_nfce_url(literal_url)

    assert literal_result.is_valid is True
    assert literal_result.status is UrlValidationStatus.VALID
    assert literal_result.structured_data["assinatura"] == literal_sig

    encoded_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}%7C3%7C1%7C08%7C89.50%7C%7C%7CAbC%2BDeF%2F12%3D%3D"
    )
    encoded_result = validate_nfce_url(encoded_url)

    assert encoded_result.is_valid is True
    assert encoded_result.status is UrlValidationStatus.VALID
    assert encoded_result.structured_data["consumer_identified"] is False
    assert encoded_result.structured_data["assinatura"] == literal_sig


def test_query_string_is_not_double_decoded() -> None:
    double_encoded_pipe_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}%257C3%257C1"
    )
    double_encoded_sig_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1|08|89.50|||AbC%252BDeF=="
    )

    assert (
        validate_nfce_url(double_encoded_pipe_url).status
        is UrlValidationStatus.INVALID_PARAMETERS
    )
    assert (
        validate_nfce_url(double_encoded_sig_url).status
        is UrlValidationStatus.INVALID_PARAMETERS
    )


@pytest.mark.parametrize(
    "url",
    [
        (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx;jsessionid=abc"
            f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}"
        ),
        (
            "https://www.sefaz.rs.gov.br/NFCE;x=1/NFCE-COM.aspx"
            f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}"
        ),
    ],
)
def test_matrix_parameters_in_path_are_rejected(url: str) -> None:
    result = validate_nfce_url(url)

    assert result.is_valid is False
    assert result.status is UrlValidationStatus.UNRECOGNIZED_FORMAT


def test_hostname_with_trailing_dot_is_rejected() -> None:
    url = (
        "https://www.sefaz.rs.gov.br./NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}"
    )
    result = validate_nfce_url(url)

    assert result.is_valid is False
    assert result.status is UrlValidationStatus.UNAUTHORIZED_DOMAIN


@pytest.mark.parametrize(
    "bad_foreign_id",
    [
        "AB\x00CDE",
        "AB\x7fCDE",
        "AB\u0085CDE",
        "AB\u009fCDE",
    ],
)
def test_control_characters_in_id_estrangeiro_are_rejected(bad_foreign_id: str) -> None:
    assert _is_valid_foreign_id(bad_foreign_id) is False


def test_v2_offline_digval_requires_56_hex_chars() -> None:
    short_digval = "A" * 55
    long_digval = "A" * 57
    non_hex_digval = "G" * 56

    for bad_digval in (short_digval, long_digval, non_hex_digval):
        url = (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?p={SYNTHETIC_CHAVE_RS}|2|1|08|10.00|{bad_digval}|1|{SYNTHETIC_HASH_40}"
        )
        assert validate_nfce_url(url).status is UrlValidationStatus.INVALID_PARAMETERS


@pytest.mark.parametrize("cid_token", ["1", "999999"])
def test_v2_cid_token_valid_boundaries(cid_token: str) -> None:
    url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{cid_token}|{SYNTHETIC_HASH_40}"
    )
    # 5-field online: chNFe|2|tpAmb|cIdToken|cHashQRCode
    online_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|{cid_token}|{SYNTHETIC_HASH_40}"
    )
    assert validate_nfce_url(online_url).is_valid is True


@pytest.mark.parametrize("bad_cid_token", ["0", "01", "000001", "1234567"])
def test_v2_cid_token_invalid_boundaries(bad_cid_token: str) -> None:
    online_url = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|{bad_cid_token}|{SYNTHETIC_HASH_40}"
    )
    assert validate_nfce_url(online_url).status is UrlValidationStatus.INVALID_PARAMETERS


def test_access_key_requires_uf_43_and_model_65() -> None:
    wrong_uf_key = "35" + SYNTHETIC_CHAVE_RS[2:]
    wrong_model_key = SYNTHETIC_CHAVE_RS[:20] + "55" + SYNTHETIC_CHAVE_RS[22:]

    for bad_key in (wrong_uf_key, wrong_model_key):
        url = (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?p={bad_key}|3|1"
        )
        assert validate_nfce_url(url).status is UrlValidationStatus.INVALID_PARAMETERS


@pytest.mark.parametrize(
    "url",
    [
        (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?p={SYNTHETIC_CHAVE_RS}|3|1&p={SYNTHETIC_CHAVE_RS}|3|2"
        ),
        (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?p={SYNTHETIC_CHAVE_RS}|3|1&%70={SYNTHETIC_CHAVE_RS}|3|2"
        ),
        (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?p={SYNTHETIC_CHAVE_RS}|3|1&extra=1"
        ),
        (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?p={SYNTHETIC_CHAVE_RS}|3|1#secao"
        ),
        (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?p={SYNTHETIC_CHAVE_RS}|3|1&"
        ),
        (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?&p={SYNTHETIC_CHAVE_RS}|3|1"
        ),
        (
            "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
            f"?p={SYNTHETIC_CHAVE_RS}|3|1&sem_igual"
        ),
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?=valor",
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=%ZZ",
    ],
)
def test_duplicate_extra_fragment_and_malformed_query_are_rejected(url: str) -> None:
    result = validate_nfce_url(url)

    assert result.is_valid is False
    assert result.status is UrlValidationStatus.INVALID_PARAMETERS
