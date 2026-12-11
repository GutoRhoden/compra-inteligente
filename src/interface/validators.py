"""Validação pura de arquivos de imagem enviados pela interface Streamlit.

Valida tipo de entrada, limites de tamanho (até 10 MiB), extensão, tipo MIME
reportado e assinatura mágica binária (PNG, JPEG, WEBP, BMP), garantindo
coerência tripla entre extensão, MIME e assinatura sem decodificar QR Code.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MiB

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {
        "png",
        "jpg",
        "jpeg",
        "webp",
        "bmp",
    }
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE = b"\xff\xd8\xff"
_WEBP_RIFF_MAGIC = b"RIFF"
_WEBP_FORMAT_MAGIC = b"WEBP"
_BMP_SIGNATURE = b"BM"
_BMP_MIN_HEADER_BYTES = 26  # 14 bytes BITMAPFILEHEADER + 12 bytes DIB mínimo

_FORMAT_EXTENSIONS: dict[str, frozenset[str]] = {
    "png": frozenset({"png"}),
    "jpeg": frozenset({"jpg", "jpeg"}),
    "webp": frozenset({"webp"}),
    "bmp": frozenset({"bmp"}),
}

_FORMAT_MIME: dict[str, str] = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "bmp": "image/bmp",
}


@dataclass(frozen=True, slots=True)
class UploadValidationResult:
    """Resultado imutável da validação preliminar de upload de imagem."""

    is_valid: bool
    error_message: str | None = None
    extension: str | None = None
    size_bytes: int = 0


def _extract_extension(filename: object) -> str | None:
    if not isinstance(filename, str):
        return None
    cleaned = filename.strip()
    if not cleaned or any(ord(ch) < 32 for ch in cleaned):
        return None
    basename = cleaned.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not basename or "." not in basename:
        return None
    stem, ext = basename.rsplit(".", 1)
    if not stem.strip() or not ext.strip():
        return None
    return ext.strip().lower()


def _detect_magic_format(view: memoryview) -> str | None:
    size = len(view)
    header = bytes(view[:16])

    if size >= 8 and header[:8] == _PNG_SIGNATURE:
        return "png"
    if size >= 3 and header[:3] == _JPEG_SIGNATURE:
        return "jpeg"
    if (
        size >= 12
        and header[:4] == _WEBP_RIFF_MAGIC
        and header[8:12] == _WEBP_FORMAT_MAGIC
    ):
        return "webp"
    if (
        size >= _BMP_MIN_HEADER_BYTES
        and header[:2] == _BMP_SIGNATURE
        and header[6:10] == b"\x00\x00\x00\x00"
    ):
        pixel_offset = int.from_bytes(header[10:14], "little")
        if 14 <= pixel_offset <= size:
            return "bmp"
    return None


def _normalize_mime_type(mime_type: object) -> tuple[bool, str | None]:
    if mime_type is None:
        return True, None
    if not isinstance(mime_type, str):
        return False, None
    base = mime_type.split(";", 1)[0].strip().lower()
    if not base or "/" not in base or any(ch.isspace() for ch in base):
        return False, None
    return True, base


def validate_uploaded_image(
    data: bytes | bytearray | memoryview,
    *,
    filename: str | None,
    mime_type: str | None = None,
) -> UploadValidationResult:
    """Valida se o arquivo enviado é uma imagem suportada dentro dos limites seguros."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return UploadValidationResult(
            is_valid=False,
            error_message="Formato de dados de upload inválido.",
            extension=None,
            size_bytes=0,
        )

    view = memoryview(data)
    if view.ndim != 1 or view.itemsize != 1:
        view = memoryview(bytes(data))
    size_bytes = len(view)

    if size_bytes == 0:
        return UploadValidationResult(
            is_valid=False,
            error_message="O arquivo enviado está vazio.",
            extension=None,
            size_bytes=0,
        )

    if size_bytes > MAX_UPLOAD_BYTES:
        return UploadValidationResult(
            is_valid=False,
            error_message="O arquivo excede o limite máximo permitido de 10 MiB.",
            extension=None,
            size_bytes=size_bytes,
        )

    extension = _extract_extension(filename)
    if extension is None:
        return UploadValidationResult(
            is_valid=False,
            error_message="Nome de arquivo ausente ou sem extensão válida.",
            extension=None,
            size_bytes=size_bytes,
        )

    if extension not in ALLOWED_EXTENSIONS:
        return UploadValidationResult(
            is_valid=False,
            error_message=(
                "Extensão de arquivo não permitida. Formatos aceitos: PNG, JPG, JPEG, WEBP e BMP."
            ),
            extension=extension,
            size_bytes=size_bytes,
        )

    mime_ok, normalized_mime = _normalize_mime_type(mime_type)
    if not mime_ok:
        return UploadValidationResult(
            is_valid=False,
            error_message="Tipo MIME informado é inválido.",
            extension=extension,
            size_bytes=size_bytes,
        )

    detected_format = _detect_magic_format(view)
    if detected_format is None:
        return UploadValidationResult(
            is_valid=False,
            error_message=(
                "O conteúdo do arquivo não corresponde a uma imagem válida ou está corrompido."
            ),
            extension=extension,
            size_bytes=size_bytes,
        )

    expected_extensions = _FORMAT_EXTENSIONS[detected_format]
    if extension not in expected_extensions:
        return UploadValidationResult(
            is_valid=False,
            error_message=(
                "A extensão do arquivo é incompatível com a assinatura real da imagem."
            ),
            extension=extension,
            size_bytes=size_bytes,
        )

    expected_mime = _FORMAT_MIME[detected_format]
    if normalized_mime is not None and normalized_mime != expected_mime:
        return UploadValidationResult(
            is_valid=False,
            error_message=(
                "O tipo MIME reportado é incompatível com o formato real da imagem."
            ),
            extension=extension,
            size_bytes=size_bytes,
        )

    return UploadValidationResult(
        is_valid=True,
        error_message=None,
        extension=extension,
        size_bytes=size_bytes,
    )
