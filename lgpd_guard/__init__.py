from typing import Any

from .protector import BrPiiProtector
from .stream_restorer import PiiStreamRestorer
from .validators import digits_only, is_valid_cnpj, is_valid_cpf, is_valid_luhn

__all__ = [
    "BrPiiProtector",
    "LgpdLiteLlmGuardrail",
    "PiiStreamRestorer",
    "digits_only",
    "is_valid_cnpj",
    "is_valid_cpf",
    "is_valid_luhn",
]


def __getattr__(name: str) -> Any:
    # Lazy: importing the masking core must not import LiteLLM.
    if name == "LgpdLiteLlmGuardrail":
        from .litellm_guardrail import LgpdLiteLlmGuardrail

        return LgpdLiteLlmGuardrail
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
