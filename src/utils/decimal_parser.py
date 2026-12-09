"""Parser estrito de números no padrão brasileiro para `decimal.Decimal`.

Converte representações textuais de valores monetários (R$) e quantidades
comerciais sem utilizar `float` em nenhuma etapa e sem aplicar arredondamento
silencioso. Rejeita valores vazios, não finitos (`NaN`, `Infinity`), notação
científica, separadores malformados e formatos ambíguos (como ponto sem vírgula).
"""

from __future__ import annotations

import re
from decimal import Decimal

_ALLOWED_NUMBER_CHARS_RE = re.compile(r"^[0-9.,]+$")
_THOUSANDS_GROUP_RE = re.compile(r"^[1-9][0-9]{0,2}(\.[0-9]{3})+$")
_PLAIN_INTEGER_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$")


class DecimalParseError(ValueError):
    """Erro lançado quando uma string numérica brasileira é inválida ou ambígua."""


def _validate_scale_bounds(min_scale: int, max_scale: int, max_integer_digits: int) -> None:
    if isinstance(min_scale, bool) or not isinstance(min_scale, int) or min_scale < 0:
        raise ValueError("min_scale deve ser um inteiro não negativo.")
    if isinstance(max_scale, bool) or not isinstance(max_scale, int) or max_scale < min_scale:
        raise ValueError("max_scale deve ser um inteiro maior ou igual a min_scale.")
    if (
        isinstance(max_integer_digits, bool)
        or not isinstance(max_integer_digits, int)
        or max_integer_digits < 1
    ):
        raise ValueError("max_integer_digits deve ser um inteiro positivo.")


def _extract_sign_and_number(
    cleaned: str,
    *,
    allow_currency: bool,
) -> tuple[bool, str]:
    """Extrai sinal opcional e prefixo monetário opcional ('R$') sem aceitar espaços internos."""
    if not allow_currency and "R$" in cleaned.upper():
        raise DecimalParseError("Quantidades não devem conter símbolo monetário ('R$').")

    is_negative = False
    rest = cleaned

    if rest.startswith("-"):
        is_negative = True
        rest = rest[1:]
    elif rest.startswith("+"):
        raise DecimalParseError("Sinal '+' explícito não é permitido.")

    if allow_currency and rest.startswith("R$"):
        rest = rest[2:].lstrip(" \t\xa0")
        if rest.startswith("-"):
            if is_negative:
                raise DecimalParseError("Sinal negativo duplicado no valor monetário.")
            is_negative = True
            rest = rest[1:]
        elif rest.startswith("+"):
            raise DecimalParseError("Sinal '+' explícito não é permitido.")

    if not rest:
        raise DecimalParseError("Valor numérico ausente após símbolo ou sinal.")

    if any(ch.isspace() for ch in rest):
        raise DecimalParseError("Espaços internos não são permitidos entre dígitos ou separadores.")

    return is_negative, rest


def _parse_brl_decimal_core(
    raw_value: object,
    *,
    allow_currency: bool,
    allow_negative: bool,
    allow_zero: bool,
    min_scale: int,
    max_scale: int,
    max_integer_digits: int = 15,
) -> Decimal:
    _validate_scale_bounds(min_scale, max_scale, max_integer_digits)

    if not isinstance(raw_value, str):
        raise DecimalParseError(
            f"Entrada deve ser str, recebeu {type(raw_value).__name__} (conversão via float/numérico bloqueada)."
        )

    cleaned = raw_value.strip()
    if not cleaned:
        raise DecimalParseError("Valor numérico vazio.")

    lowered = cleaned.lower()
    if any(token in lowered for token in ("nan", "inf", "∞")):
        raise DecimalParseError("Representações não finitas (NaN/Infinity) não são permitidas.")

    is_negative, number_token = _extract_sign_and_number(
        cleaned,
        allow_currency=allow_currency,
    )

    if is_negative and not allow_negative:
        raise DecimalParseError("Valor negativo não é permitido neste contexto.")

    if not _ALLOWED_NUMBER_CHARS_RE.fullmatch(number_token):
        raise DecimalParseError(f"Caracteres inválidos no valor numérico: {raw_value!r}.")

    comma_count = number_token.count(",")
    if comma_count > 1:
        raise DecimalParseError("Múltiplas vírgulas decimais no valor numérico.")

    if comma_count == 1:
        int_part, frac_part = number_token.split(",", 1)
        if not int_part or not frac_part:
            raise DecimalParseError("Parte inteira ou decimal ausente ao redor da vírgula.")
        if "." in frac_part:
            raise DecimalParseError("Ponto separador inválido na parte decimal.")
        if not _ASCII_DIGITS_RE.fullmatch(frac_part):
            raise DecimalParseError("Dígitos inválidos na parte decimal.")

        if "." in int_part:
            if not _THOUSANDS_GROUP_RE.fullmatch(int_part):
                raise DecimalParseError(
                    f"Agrupamento de milhar inválido na parte inteira: {int_part!r}."
                )
            normalized_int = int_part.replace(".", "")
        else:
            if not _PLAIN_INTEGER_RE.fullmatch(int_part):
                raise DecimalParseError(
                    f"Parte inteira inválida (zeros à esquerda não significativos): {int_part!r}."
                )
            normalized_int = int_part

        scale = len(frac_part)
    else:
        if "." in number_token:
            raise DecimalParseError(
                f"Valor ambíguo ou em formato não brasileiro (ponto sem vírgula decimal): {raw_value!r}."
            )
        if not _PLAIN_INTEGER_RE.fullmatch(number_token):
            raise DecimalParseError(
                f"Parte inteira inválida (zeros à esquerda não significativos): {number_token!r}."
            )
        normalized_int = number_token
        frac_part = ""
        scale = 0

    if len(normalized_int) > max_integer_digits:
        raise DecimalParseError(
            f"Quantidade de dígitos inteiros ({len(normalized_int)}) excede o limite de {max_integer_digits}."
        )

    if scale < min_scale:
        raise DecimalParseError(
            f"Escala decimal insuficiente: esperado no mínimo {min_scale} casas, recebeu {scale}."
        )

    if scale > max_scale:
        raise DecimalParseError(
            f"Escala decimal ({scale}) excede o máximo permitido ({max_scale}) sem arredondamento implícito."
        )

    canonical = f"{'-' if is_negative else ''}{normalized_int}"
    if frac_part:
        canonical = f"{canonical}.{frac_part}"

    result = Decimal(canonical)

    if result == Decimal("0"):
        if is_negative:
            raise DecimalParseError("Sinal negativo inválido para valor zero.")
        if not allow_zero:
            raise DecimalParseError("Valor zero não é permitido neste contexto.")

    return result


def parse_brl_money(
    raw_value: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    min_scale: int = 2,
    max_scale: int = 2,
) -> Decimal:
    """Converte um valor monetário brasileiro (ex.: 'R$ 1.234,56', '0,00') em `Decimal`.

    Por padrão exige exatamente 2 casas decimais (centavos de Real), aceita zero,
    rejeita valores negativos e não realiza arredondamento implícito.
    """
    return _parse_brl_decimal_core(
        raw_value,
        allow_currency=True,
        allow_negative=allow_negative,
        allow_zero=allow_zero,
        min_scale=min_scale,
        max_scale=max_scale,
    )


def parse_brl_unit_price(
    raw_value: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    min_scale: int = 2,
    max_scale: int = 10,
) -> Decimal:
    """Converte preço unitário comercial de NFC-e (`vUnCom`, 2 a 10 casas decimais) em `Decimal`."""
    return _parse_brl_decimal_core(
        raw_value,
        allow_currency=True,
        allow_negative=allow_negative,
        allow_zero=allow_zero,
        min_scale=min_scale,
        max_scale=max_scale,
    )


def parse_brl_quantity(
    raw_value: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = False,
    min_scale: int = 0,
    max_scale: int = 4,
) -> Decimal:
    """Converte quantidade comercial brasileira (ex.: '2', '0,450', '1.000,500') em `Decimal`.

    Rejeita símbolo monetário ('R$'), rejeita zero e negativos por padrão e
    preserva a escala decimal exata informada (até 4 casas por padrão, conforme `qCom`).
    """
    return _parse_brl_decimal_core(
        raw_value,
        allow_currency=False,
        allow_negative=allow_negative,
        allow_zero=allow_zero,
        min_scale=min_scale,
        max_scale=max_scale,
    )
