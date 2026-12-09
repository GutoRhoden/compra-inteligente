"""Testes unitários para o serviço de leitura e decodificação de QR Codes."""

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
import zxingcpp

from src.services.qr_code_service import QRCodeService

SYNTHETIC_CHAVE_RS = "43260100000000000000650010000000011000000010"
SYNTHETIC_HASH_40 = "A1B2C3D4E5F60718293A4B5C6D7E8F9012345678"
SYNTHETIC_V3_SIG = "QWERTY123456=="


def _make_qr_matrix(payload: str, *, scale: int = 8) -> np.ndarray:
    """Gera uma matriz numpy em escala de cinza contendo um QR Code reproduzível."""
    barcode = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.QRCode)
    image = zxingcpp.write_barcode_to_image(
        barcode,
        scale=scale,
        add_quiet_zones=True,
    )
    return np.asarray(image)


def _make_qr_png_bytes(payload: str, *, scale: int = 8) -> bytes:
    """Gera uma imagem PNG sintética contendo um QR Code reproduzível."""
    matrix = _make_qr_matrix(payload, scale=scale)
    ok, encoded = cv2.imencode(".png", matrix)
    assert ok is True
    return encoded.tobytes()


def test_read_valid_nfce_rs_qr_code() -> None:
    service = QRCodeService()
    payload = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}"
    )
    image_bytes = _make_qr_png_bytes(payload)

    result = service.read_qr_code(image_bytes)

    assert result.success is True
    assert result.raw_content == payload
    assert result.url == payload
    assert result.is_valid_url is True
    assert result.error_message is None
    assert result.structured_data["chNFe"] == SYNTHETIC_CHAVE_RS
    assert result.structured_data["qr_version"] == "2.00"
    assert result.structured_data["emission_mode"] == "online"


def test_read_valid_v3_offline_unidentified_consumer_qr_code() -> None:
    service = QRCodeService()
    payload = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1|08|42.75|||{SYNTHETIC_V3_SIG}"
    )
    image_bytes = _make_qr_png_bytes(payload)

    result = service.read_qr_code(image_bytes)

    assert result.success is True
    assert result.raw_content == payload
    assert result.is_valid_url is True
    assert result.structured_data["qr_version"] == "3.00"
    assert result.structured_data["emission_mode"] == "offline"
    assert result.structured_data["consumer_identified"] is False


def test_read_valid_qr_code_from_stream_path_and_numpy(tmp_path: Path) -> None:
    service = QRCodeService()
    payload = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|2"
    )
    image_bytes = _make_qr_png_bytes(payload)

    stream_result = service.read_qr_code(io.BytesIO(image_bytes))
    assert stream_result.success is True
    assert stream_result.is_valid_url is True
    assert stream_result.structured_data["qr_version"] == "3.00"

    file_path = tmp_path / "qr_teste.png"
    file_path.write_bytes(image_bytes)
    path_result = service.read_qr_code(file_path)
    assert path_result.success is True
    assert path_result.is_valid_url is True
    assert path_result.raw_content == payload

    bgr_matrix = cv2.cvtColor(_make_qr_matrix(payload), cv2.COLOR_GRAY2BGR)
    array_result = service.read_qr_code(bgr_matrix)
    assert array_result.success is True
    assert array_result.is_valid_url is True


def test_read_image_without_qr_code() -> None:
    service = QRCodeService()
    blank_image = np.full((240, 240, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", blank_image)
    assert ok is True

    result = service.read_qr_code(encoded.tobytes())

    assert result.success is False
    assert result.raw_content is None
    assert result.url is None
    assert result.is_valid_url is False
    assert result.error_message == "Nenhum QR Code encontrado na imagem."
    assert result.structured_data["validation_status"] == "qr_not_found"


def test_read_invalid_or_corrupted_image() -> None:
    service = QRCodeService()

    corrupted_result = service.read_qr_code(b"not-a-valid-image-buffer")
    assert corrupted_result.success is False
    assert corrupted_result.is_valid_url is False
    assert corrupted_result.error_message is not None
    assert corrupted_result.structured_data["validation_status"] == "image_invalid"

    empty_result = service.read_qr_code(b"")
    assert empty_result.success is False
    assert empty_result.structured_data["validation_status"] == "image_invalid"

    missing_path_result = service.read_qr_code(Path("nao_existe_12345.png"))
    assert missing_path_result.success is False
    assert missing_path_result.structured_data["validation_status"] == "image_invalid"


def test_read_qr_code_with_arbitrary_text_content() -> None:
    service = QRCodeService()
    payload = "CUPOM-PROMOCIONAL-LOJA-12345"
    image_bytes = _make_qr_png_bytes(payload)

    result = service.read_qr_code(image_bytes)

    assert result.success is True
    assert result.raw_content == payload
    assert result.url is None
    assert result.is_valid_url is False
    assert result.error_message is not None
    assert result.structured_data["validation_status"] == "not_a_url"


def test_read_qr_code_from_another_service() -> None:
    service = QRCodeService()
    payload = "https://pix.bcb.gov.br/qr/v2/cobv/9d36b84f-c70b-478f-b95c-127f"
    image_bytes = _make_qr_png_bytes(payload)

    result = service.read_qr_code(image_bytes)

    assert result.success is True
    assert result.raw_content == payload
    assert result.url == payload
    assert result.is_valid_url is False
    assert result.structured_data["validation_status"] == "unauthorized_domain"


def test_read_qr_code_http_policy_in_service() -> None:
    v2_http = (
        "http://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|2|1|1|{SYNTHETIC_HASH_40}"
    )
    v2_bytes = _make_qr_png_bytes(v2_http)

    strict_service = QRCodeService()
    strict_result = strict_service.read_qr_code(v2_bytes)
    assert strict_result.success is True
    assert strict_result.is_valid_url is False
    assert strict_result.structured_data["validation_status"] == "invalid_scheme"

    legacy_service = QRCodeService(allow_legacy_http=True)
    legacy_result = legacy_service.read_qr_code(v2_bytes)
    assert legacy_result.success is True
    assert legacy_result.is_valid_url is True
    assert legacy_result.structured_data["qr_version"] == "2.00"

    v3_http = (
        "http://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1"
    )
    v3_bytes = _make_qr_png_bytes(v3_http)
    assert strict_service.read_qr_code(v3_bytes).structured_data["validation_status"] == "invalid_scheme"

    v3_result = legacy_service.read_qr_code(v3_bytes)
    assert v3_result.success is True
    assert v3_result.is_valid_url is True
    assert v3_result.structured_data["qr_version"] == "3.00"


def test_read_qr_code_with_official_domain_and_invalid_params() -> None:
    service = QRCodeService()
    payload = "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=CHAVE_CURTA|2|1|1|123"
    image_bytes = _make_qr_png_bytes(payload)

    result = service.read_qr_code(image_bytes)

    assert result.success is True
    assert result.raw_content == payload
    assert result.url == payload
    assert result.is_valid_url is False
    assert result.structured_data["validation_status"] == "invalid_parameters"


class _NonSeekableFlagStream:
    """Stream que expõe seekable() -> False e falha se seek() for chamado."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def seekable(self) -> bool:
        return False

    def seek(self, offset: int, whence: int = 0) -> int:
        raise io.UnsupportedOperation("Stream não suporta seek")

    def read(self) -> bytes:
        return self._data


class _SeekRaisesUnsupportedStream:
    """Stream sem seekable() cujo seek() lança io.UnsupportedOperation."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def seek(self, offset: int, whence: int = 0) -> int:
        raise io.UnsupportedOperation("seek não suportado")

    def read(self) -> bytes:
        return self._data


class _SeekRaisesOSErrorStream:
    """Stream cujo seek() lança OSError, mas read() funciona."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def seek(self, offset: int, whence: int = 0) -> int:
        raise OSError("seek falhou")

    def read(self) -> bytes:
        return self._data


class _SeekRaisesValueErrorStream:
    """Stream cujo seek() lança ValueError, mas read() funciona."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def seek(self, offset: int, whence: int = 0) -> int:
        raise ValueError("seek inválido")

    def read(self) -> bytes:
        return self._data


def test_read_qr_code_from_non_seekable_streams() -> None:
    service = QRCodeService()
    payload = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1"
    )
    image_bytes = _make_qr_png_bytes(payload)

    res_flag = service.read_qr_code(_NonSeekableFlagStream(image_bytes))
    assert res_flag.success is True
    assert res_flag.is_valid_url is True
    assert res_flag.raw_content == payload

    res_raises = service.read_qr_code(_SeekRaisesUnsupportedStream(image_bytes))
    assert res_raises.success is True
    assert res_raises.is_valid_url is True
    assert res_raises.raw_content == payload

    res_oserror = service.read_qr_code(_SeekRaisesOSErrorStream(image_bytes))
    assert res_oserror.success is True
    assert res_oserror.is_valid_url is True
    assert res_oserror.raw_content == payload

    res_valerror = service.read_qr_code(_SeekRaisesValueErrorStream(image_bytes))
    assert res_valerror.success is True
    assert res_valerror.is_valid_url is True
    assert res_valerror.raw_content == payload


def test_grayscale_image_avoids_duplicate_pass_and_uses_otsu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = QRCodeService()
    payload = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1"
    )
    gray_qr = _make_qr_matrix(payload)
    assert gray_qr.ndim == 2

    real_read_barcodes = zxingcpp.read_barcodes
    calls: list[int] = []

    def spy_read_barcodes(image: object, *args: object, **kwargs: object) -> list[zxingcpp.Barcode]:
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            return []
        return real_read_barcodes(image, *args, **kwargs)

    monkeypatch.setattr(zxingcpp, "read_barcodes", spy_read_barcodes)

    result = service.read_qr_code(gray_qr)

    assert len(calls) == 2
    assert result.success is True
    assert result.is_valid_url is True
    assert result.raw_content == payload


def test_bgra_image_and_invalid_numpy_dtype() -> None:
    service = QRCodeService()
    payload = (
        "https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx"
        f"?p={SYNTHETIC_CHAVE_RS}|3|1"
    )
    gray_qr = _make_qr_matrix(payload)
    bgra_qr = cv2.cvtColor(gray_qr, cv2.COLOR_GRAY2BGRA)

    bgra_result = service.read_qr_code(bgra_qr)
    assert bgra_result.success is True
    assert bgra_result.is_valid_url is True
    assert bgra_result.raw_content == payload

    float_image = gray_qr.astype(np.float32)
    invalid_dtype_result = service.read_qr_code(float_image)
    assert invalid_dtype_result.success is False
    assert invalid_dtype_result.is_valid_url is False
    assert invalid_dtype_result.structured_data["validation_status"] == "image_invalid"
