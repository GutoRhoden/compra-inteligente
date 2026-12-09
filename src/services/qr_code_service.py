"""Serviço de leitura e decodificação de QR Codes a partir de imagens."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

import cv2
import numpy as np
import zxingcpp

from src.models.qr_code_result import QRCodeResult
from src.utils.url_validator import validate_nfce_url

ImageInput = Union[bytes, bytearray, memoryview, str, Path, np.ndarray, BinaryIO]


class InvalidImageError(ValueError):
    """Erro lançado internamente quando a imagem fornecida é inválida ou ilegível."""


class QRCodeService:
    """Serviço responsável por ler QR Codes em imagens e validar URLs NFC-e RS."""

    def __init__(self, *, allow_legacy_http: bool = False) -> None:
        self._allow_legacy_http = allow_legacy_http

    def read_qr_code(self, image_input: ImageInput) -> QRCodeResult:
        """Lê um QR Code de uma imagem e executa validação estrutural da URL."""
        try:
            image = self._load_image(image_input)
        except InvalidImageError as exc:
            return QRCodeResult(
                success=False,
                error_message=str(exc),
                structured_data={"validation_status": "image_invalid"},
            )

        barcode = self._decode_qr(image)
        if barcode is None or not barcode.text:
            return QRCodeResult(
                success=False,
                error_message="Nenhum QR Code encontrado na imagem.",
                structured_data={"validation_status": "qr_not_found"},
            )

        raw_content = barcode.text
        validation = validate_nfce_url(
            raw_content,
            allow_legacy_http=self._allow_legacy_http,
        )

        structured_data = dict(validation.structured_data)
        structured_data["barcode_format"] = str(barcode.format)

        return QRCodeResult(
            success=True,
            raw_content=raw_content,
            url=validation.url,
            is_valid_url=validation.is_valid,
            error_message=validation.error_message,
            structured_data=structured_data,
        )

    def _load_image(self, image_input: ImageInput) -> np.ndarray:
        """Converte a entrada do usuário em matriz numpy válida sem depender de Streamlit."""
        if image_input is None:
            raise InvalidImageError("Nenhuma imagem foi fornecida.")

        if isinstance(image_input, np.ndarray):
            return self._validate_array_image(image_input)

        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                raise InvalidImageError(f"Arquivo de imagem não encontrado: {path}.")
            try:
                raw_bytes = path.read_bytes()
            except OSError as exc:
                raise InvalidImageError(f"Falha ao ler o arquivo de imagem: {exc}.") from exc
            return self._decode_bytes(raw_bytes)

        if isinstance(image_input, (bytes, bytearray, memoryview)):
            return self._decode_bytes(bytes(image_input))

        read_method = getattr(image_input, "read", None)
        if callable(read_method):
            try:
                self._try_rewind_stream(image_input)
                raw_bytes = read_method()
            except (OSError, ValueError) as exc:
                raise InvalidImageError(f"Falha ao ler stream de imagem: {exc}.") from exc
            if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
                raise InvalidImageError("Stream de imagem não retornou bytes válidos.")
            return self._decode_bytes(bytes(raw_bytes))

        raise InvalidImageError("Tipo de entrada de imagem não suportado.")

    @staticmethod
    def _try_rewind_stream(stream: object) -> None:
        seek_method = getattr(stream, "seek", None)
        if not callable(seek_method):
            return

        seekable_method = getattr(stream, "seekable", None)
        if callable(seekable_method):
            try:
                if not seekable_method():
                    return
            except (OSError, ValueError):
                return

        try:
            seek_method(0)
        except (OSError, ValueError):
            return

    @staticmethod
    def _validate_array_image(image: np.ndarray) -> np.ndarray:
        if image.size == 0 or image.ndim not in (2, 3):
            raise InvalidImageError("Imagem numpy inválida ou vazia.")
        if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
            raise InvalidImageError("Quantidade de canais de imagem não suportada.")
        if image.dtype != np.uint8:
            raise InvalidImageError("Tipo de dados da imagem não suportado (esperado uint8).")
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image

    def _decode_bytes(self, raw_bytes: bytes) -> np.ndarray:
        if not raw_bytes:
            raise InvalidImageError("Arquivo de imagem vazio.")
        buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
        try:
            image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise InvalidImageError("Falha ao decodificar os bytes da imagem.") from exc
        if image is None or image.size == 0:
            raise InvalidImageError("Imagem inválida ou corrompida.")
        return image

    def _decode_qr(self, image: np.ndarray) -> zxingcpp.Barcode | None:
        """Decodifica QR Code usando zxing-cpp e pré-processamento mínimo sob demanda."""
        barcode = self._find_first_valid_qr(image)
        if barcode is not None:
            return barcode

        is_already_gray = image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1)
        gray = self._to_grayscale(image)
        if gray is None:
            return None

        if not is_already_gray:
            barcode = self._find_first_valid_qr(gray)
            if barcode is not None:
                return barcode

        _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return self._find_first_valid_qr(thresholded)

    @staticmethod
    def _find_first_valid_qr(image: np.ndarray) -> zxingcpp.Barcode | None:
        try:
            results = zxingcpp.read_barcodes(
                image,
                formats=zxingcpp.BarcodeFormat.QRCode,
            )
        except (RuntimeError, ValueError, TypeError):
            return None

        for result in results:
            if result.valid and result.text:
                return result
        return None

    @staticmethod
    def _to_grayscale(image: np.ndarray) -> np.ndarray | None:
        if image.ndim == 2:
            return image
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3 and image.shape[2] == 1:
            return image[:, :, 0]
        return None
