import re

_NON_DIGIT = re.compile(r"\D")
_CNPJ_SEPARATORS = re.compile(r"[\s./\-\u2010-\u2015\u2212]")
_CNPJ_SHAPE = re.compile(r"[A-Z\d]{12}\d{2}")


def digits_only(value: str) -> str:
    return _NON_DIGIT.sub("", value)


def is_valid_cpf(value: str) -> bool:
    """Validate Brazilian CPF using its two check digits (mod 11)."""
    digits = digits_only(value)
    if len(digits) != 11 or len(set(digits)) == 1:
        return False

    for check_pos in (9, 10):
        total = sum(
            int(digits[idx]) * ((check_pos + 1) - idx)
            for idx in range(check_pos)
        )
        expected = (total * 10) % 11
        if expected == 10:
            expected = 0
        if int(digits[check_pos]) != expected:
            return False
    return True


def normalize_cnpj(value: str) -> str:
    """Strip CNPJ separators and uppercase letters (numeric and alphanumeric formats)."""
    return _CNPJ_SEPARATORS.sub("", value).upper()


def _cnpj_char_value(char: str) -> int:
    # Receita Federal rule: ASCII code minus 48 (digits keep their value, A=17 ... Z=42).
    return int(char) if char.isdecimal() else ord(char) - 48


def is_valid_cnpj(value: str) -> bool:
    """Validate a numeric or alphanumeric (issued since July 2026) CNPJ by its check digits."""
    chars = normalize_cnpj(value)
    if not _CNPJ_SHAPE.fullmatch(chars) or len(set(chars)) == 1:
        return False

    weights_1 = (5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)
    weights_2 = (6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)

    for weights, check_pos in ((weights_1, 12), (weights_2, 13)):
        total = sum(_cnpj_char_value(chars[idx]) * weights[idx] for idx in range(check_pos))
        rem = total % 11
        expected = 0 if rem < 2 else 11 - rem
        if int(chars[check_pos]) != expected:
            return False
    return True


def is_valid_luhn(value: str) -> bool:
    """Validate payment card numbers using the Luhn checksum."""
    digits = digits_only(value)
    if not (13 <= len(digits) <= 19) or len(set(digits)) == 1:
        return False

    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def is_valid_pis(value: str) -> bool:
    """Validate PIS/PASEP/NIS/NIT using its check digit (mod 11)."""
    digits = digits_only(value)
    if len(digits) != 11 or len(set(digits)) == 1:
        return False
    weights = (3, 2, 9, 8, 7, 6, 5, 4, 3, 2)
    rem = sum(int(d) * w for d, w in zip(digits, weights)) % 11
    return int(digits[10]) == (0 if rem < 2 else 11 - rem)


def is_valid_cns(value: str) -> bool:
    """Validate Brazilian Cartão Nacional de Saúde (15 digits, mod 11)."""
    digits = digits_only(value)
    if len(digits) != 15 or digits[0] not in "12789":
        return False
    total = sum(int(d) * (15 - idx) for idx, d in enumerate(digits))
    return total % 11 == 0
