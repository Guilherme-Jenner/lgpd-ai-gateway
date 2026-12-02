"""Structured identifiers: one pattern, one validator and one canonical form per kind."""

from collections.abc import Callable
import re
from typing import NamedTuple

from .validators import (
    digits_only,
    is_valid_cnpj,
    is_valid_cns,
    is_valid_cpf,
    is_valid_luhn,
    is_valid_pis,
    normalize_cnpj,
)

DASH = r"[-‐-―−]"
# Plain, no-break, figure, thin and narrow no-break spaces: LLMs and PDFs emit all of them
SP = r"[     ]"
_CONTEXT_CHARS = 48


class Rule(NamedTuple):
    kind: str
    pattern: re.Pattern[str]
    accepts: Callable[[str, re.Match[str]], bool]
    canonical: Callable[[str], str]


def _before(full: str, match: re.Match[str]) -> str:
    return full[max(0, match.start() - _CONTEXT_CHARS) : match.start()]


def _label(words: str) -> Callable[[str, re.Match[str]], bool]:
    """Accept only right after a label: "RG: ", "**RG:** ", "| RG | ", "RG nº ", "meu PIS é "."""
    regex = re.compile(
        rf"(?<!\w)(?:{words})(?!\w)[^\w\n<>]{{0,8}}(?:sob{SP}(?:o{SP})?)?"
        rf"(?:(?:n[uú]mero|n[º°o.]{{0,2}}|(?:correspondente{SP})?(?:é|eh))[^\w\n<>]{{0,4}})?$",
        re.IGNORECASE,
    )
    return lambda full, match: regex.search(_before(full, match)) is not None


_after_cpf = _label(r"cpf(?:/mf)?")
_after_cnpj = _label(r"cnpj(?:/mf)?|cnpj sob o")
_after_rg = _label(r"rg|registro geral(?: de identidade)?(?: \(rg\))?|(?:carteira|c[eé]dula) de identidade")
_after_cnh = _label(
    r"cnh|(?:carteira nacional de |carteira de )?habilita[cç][aã]o(?: \(cnh\))?"
)
_after_pis = _label(r"(?:pis|nis|nit|pasep)(?:/(?:pis|pasep|nis|nit))?\)?")
_after_voter = _label(r"t[ií]tulo(?: de eleitor| eleitoral)")
_after_cep = _label(r"cep|endere[cç]amento postal(?: \(cep\))?")
_after_account = _label(
    r"conta(?: corrente| poupan[cç]a)?|c/c|cc|ag[eê]ncia|ag\.?|ag[eê]ncia/conta"
)
_after_phone = _label(
    r"tel|telefone|fone|celular|whatsapp|(?:telefone|celular) (?:de|para) contato"
)
_after_plate = _label(r"placa(?: do ve[ií]culo)?")
_after_ip = _label(r"ip|endere[cç]o ip")
_after_cns = _label(r"cns|cart[aã]o (?:nacional de )?sa[uú]de|cart[aã]o sus|sus")
_after_cid = _label(r"cid(?:-?(?:10|11))?")
_BIRTH = re.compile(r"\b(?:nasc\w{0,8}|nasceu)\b[^\n\d<>]{0,36}$", re.IGNORECASE)
_PIX = re.compile(r"\b(pix|chave|evp|transfer[eê]ncia|pagamento)\b", re.IGNORECASE)
_PHONE = re.compile(
    r"(?<!\w)(tel|telefone|fone|cel|celular|whats|whatsapp|zap|contato|lig(?:ar|ue|uei|a)|"
    r"ramal|d[uú]vidas?)(?!\w)",
    re.IGNORECASE,
)
_NOT_PHONE = re.compile(
    r"\b(protocolo|pedido|rastreio|rastreamento|nota|nf|lote|c[oó]digo|ticket|chamado|"
    r"boleto|fatura|contrato|id)\W{0,3}(?:n[º°o.]?\W{0,2})?$",
    re.IGNORECASE,
)
# Area codes (DDD) in use in Brazil
_VALID_DDDS = frozenset(
    "11 12 13 14 15 16 17 18 19 21 22 24 27 28 31 32 33 34 35 37 38 41 42 43 44 45 46 47 48 49 "
    "51 53 54 55 61 62 63 64 65 66 67 68 69 71 73 74 75 77 79 81 82 83 84 85 86 87 88 89 "
    "91 92 93 94 95 96 97 98 99".split()
)


def _is_cnpj(full: str, match: re.Match[str]) -> bool:
    return is_valid_cnpj(match.group(0)) or _after_cnpj(full, match)


def _is_cpf(full: str, match: re.Match[str]) -> bool:
    # A mistyped CPF still identifies someone when the text says it is a CPF.
    return is_valid_cpf(match.group(0)) or _after_cpf(full, match)


def _is_card(_full: str, match: re.Match[str]) -> bool:
    raw = match.group(0)
    digits = digits_only(raw)
    # Length and prefix of real networks: Luhn alone accepts 1 in 10 random codes.
    network = {13: ("4",), 14: ("30", "36", "38"), 15: ("34", "37")}.get(
        len(digits), ("2", "3", "4", "5", "6")
    )
    return digits.startswith(network) and is_valid_luhn(raw) and not is_valid_cnpj(raw)


def _is_pis(full: str, match: re.Match[str]) -> bool:
    raw = match.group(0)
    return _after_pis(full, match) or (not raw.isdecimal() and is_valid_pis(raw))


def _is_cep(full: str, match: re.Match[str]) -> bool:
    return re.search(DASH, match.group(0)) is not None or _after_cep(full, match)


def _is_phone(full: str, match: re.Match[str]) -> bool:
    if _after_phone(full, match):
        return True
    raw = match.group(0)
    digits = digits_only(raw)
    if len(digits) > 11 and digits.startswith("55"):
        digits = digits[2:]
    if digits.startswith("0"):
        digits = digits[1:]
    if digits[:2] not in _VALID_DDDS:
        return False
    is_mobile = len(digits) == 11 and digits[2] == "9"
    is_landline = len(digits) == 10 and digits[2] in "2345"
    if not (is_mobile or is_landline):
        return False
    if not raw.isdecimal():
        return True

    # Bare digit runs are ambiguous with order/protocol numbers.
    before = _before(full, match)
    if _NOT_PHONE.search(before):
        return False
    return is_mobile or _PHONE.search(before) is not None


def _is_local_phone(full: str, match: re.Match[str]) -> bool:
    before = _before(full, match)
    if _NOT_PHONE.search(before):
        return False
    is_mobile = len(digits_only(match.group(0))) == 9
    return is_mobile or _PHONE.search(before.rsplit("\n", 1)[-1]) is not None


def _is_cns(full: str, match: re.Match[str]) -> bool:
    return is_valid_cns(match.group(0)) or _after_cns(full, match)


def _always(_full: str, _match: re.Match[str]) -> bool:
    return True


# Order matters: checksummed kinds first, ambiguous ones last.
RULES: tuple[Rule, ...] = (
    Rule(
        "CNPJ",
        # Any letter case when "/" is present; bare codes must be uppercase, as issued;
        # space-separated ones are digits only.
        re.compile(
            r"(?<!\w)(?:"
            rf"[A-Za-z\d]{{2}}\.?[A-Za-z\d]{{3}}\.?[A-Za-z\d]{{3}}/[A-Za-z\d]{{4}}{DASH}?\d{{2}}"
            rf"|[A-Z\d]{{2}}\.?[A-Z\d]{{3}}\.?[A-Z\d]{{7}}{DASH}?\d{{2}}"
            rf"|\d{{2}}(?:\.|{SP})\d{{3}}(?:\.|{SP})\d{{3}}(?:/|{SP})\d{{4}}(?:{DASH}|{SP})\d{{2}}"
            r")(?!\w)"
        ),
        _is_cnpj,
        normalize_cnpj,
    ),
    Rule(
        "CNS",
        re.compile(rf"\b[12789]\d{{2}}(?:{SP}|\.)?\d{{4}}(?:{SP}|\.)?\d{{4}}(?:{SP}|\.)?\d{{4}}\b"),
        _is_cns,
        digits_only,
    ),
    Rule(
        "CID",
        re.compile(r"\b(?:[A-TV-Z]\d{2}(?:\.\d{1,2})?|[0-9A-Z]{4}(?:\.[0-9A-Z]{1,2})?)\b"),
        _after_cid,
        str.upper,
    ),
    Rule(
        "HEALTH",
        re.compile(
            r"\b(?:diagn[oó]stic(?:o|ad[oa])\s+(?:de|com)|paciente\s+com|portador(?:a)?\s+de|"
            r"laudo\s+de|em\s+tratamento\s+(?:de|para)|hist[oó]rico\s+de)\s+"
            r"([^\n.;,!?]{2,60})(?=[.;,!?\n]|$)",
            re.IGNORECASE,
        ),
        _always,
        lambda s: " ".join(s.lower().split()),
    ),
    Rule(
        "HEALTH",
        re.compile(
            r"\b(?:HIV|AIDS|TEA|(?i:soropositiv[oa]|esquizofrenia|transtorno bipolar|"
            r"c[aâ]ncer|leucemia|quimioterapia|radioterapia|hemodi[aá]lise|"
            r"tuberculose|hepatite\s+[A-Ca-c]|s[ií]filis|epilepsia))\b"
        ),
        _always,
        lambda s: " ".join(s.lower().split()),
    ),
    Rule(
        "CARD",
        re.compile(rf"\b(?:\d(?:{SP}|-)?){{13,19}}\b"),
        _is_card,
        digits_only,
    ),
    Rule(
        "PIS",
        re.compile(rf"\b\d{{3}}(?:\.|{SP})?\d{{5}}(?:\.|{SP})?\d{{2}}(?:{DASH}|{SP})?\d\b"),
        _is_pis,
        digits_only,
    ),
    Rule(
        "CNH",
        re.compile(rf"\b\d{{9,11}}(?:{DASH}\d)?\b"),
        _after_cnh,
        digits_only,
    ),
    Rule(
        "VOTER_ID",
        re.compile(rf"\b\d{{4}}{SP}?\d{{4}}{SP}?\d{{4}}\b"),
        _after_voter,
        digits_only,
    ),
    Rule(
        "RG",
        re.compile(
            rf"\b(?:[A-Z]{{2}}{DASH})?\d{{1,2}}(?:\.|{SP})?\d{{3}}(?:\.|{SP})?\d{{3}}"
            rf"(?:(?:{DASH}|{SP})?[\dXx])?\b"
        ),
        _after_rg,
        lambda s: re.sub(r"\W", "", s).upper(),
    ),
    Rule(
        "CPF",
        re.compile(
            rf"\b\d{{3}}(?:\.|{SP})?\d{{3}}(?:\.|{SP})?\d{{3}}(?:{DASH}|{SP}|\.)?\d{{2}}\b"
        ),
        _is_cpf,
        digits_only,
    ),
    Rule(
        "EMAIL",
        # Bounded on purpose: an open-ended local part is quadratic on "a.a.a..." (ReDoS).
        re.compile(r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}"),
        _always,
        str.lower,
    ),
    Rule(
        "PIX_EVP",
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
        ),
        lambda full, m: _PIX.search(_before(full, m)[-40:]) is not None,
        str.lower,
    ),
    Rule(
        "PHONE",
        re.compile(
            rf"(?<!\d)(?:\+?55(?:{SP}|-)?)?\(?0?\d{{2}}\)?(?:{SP}|-)?(?:9(?:{SP}|\.)?\d{{4}}|\d{{4}})"
            rf"(?:{DASH}|{SP}|\.)?\d{{4}}\b"
        ),
        _is_phone,
        digits_only,
    ),
    Rule(
        "PHONE",
        re.compile(rf"(?<![\w.,/-])(?:9\d{{4}}|[2-5]\d{{3}}){DASH}\d{{4}}(?![\w-])"),
        _is_local_phone,
        digits_only,
    ),
    Rule(
        "CEP",
        re.compile(rf"\b\d{{2}}\.?\d{{3}}(?:{DASH}|{SP})?\d{{3}}\b"),
        _is_cep,
        digits_only,
    ),
    Rule(
        "BIRTH_DATE",
        re.compile(
            r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}(?:[/.-]\d{1,2}[/.-](?:\d{4}|\d{2})|[º°]? de [^\W\d]{4,9} de \d{4}))\b"
        ),
        lambda full, m: _BIRTH.search(_before(full, m)) is not None,
        str.lower,
    ),
    Rule(
        "BANK",
        re.compile(rf"\b(?:\d{{3,12}}|\d{{1,3}}(?:\.\d{{3}}){{1,3}})(?:{DASH}[\dXx])?\b"),
        _after_account,
        lambda s: re.sub(r"\W", "", s).upper(),
    ),
    Rule(
        "PLATE",
        re.compile(rf"\b[A-Za-z]{{3}}(?:{DASH}|{SP})?\d[A-Za-z\d]\d{{2}}\b"),
        _after_plate,
        lambda s: re.sub(r"\W", "", s).upper(),
    ),
    Rule(
        "IP",
        re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        _after_ip,
        str,
    ),
)
