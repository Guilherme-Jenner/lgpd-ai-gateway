import hashlib
import math
import re

import httpx

from app.infrastructure.providers.http_pool import borrow_http_client

_PUNCT = re.compile(r"[^\w\s]")


class HashEmbeddingAdapter:
    """Lightweight deterministic character n-gram embedder for offline tests and fallback."""

    def __init__(self, dims: int = 64) -> None:
        self.dims = dims

    @property
    def name(self) -> str:
        return f"hash-3gram:{self.dims}"

    @property
    def billable_model(self) -> str | None:
        return None

    async def embed(self, text: str) -> list[float]:
        cleaned = _PUNCT.sub(" ", text.lower())
        normalized = " ".join(cleaned.split())
        vec = [0.0] * self.dims
        if not normalized:
            return vec

        padded = f" {normalized} "
        for idx in range(max(1, len(padded) - 2)):
            gram = padded[idx : idx + 3]
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:2], "big") % self.dims
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec


class GeminiEmbeddingAdapter:
    """Semantic embeddings via the Gemini API. Failures raise: the cache is then skipped."""

    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dims: int = 768,
        timeout_seconds: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._dims = dims
        self._timeout = timeout_seconds
        self._transport = transport

    @property
    def name(self) -> str:
        return f"{self._model_name}:{self._dims}"

    @property
    def billable_model(self) -> str | None:
        return self._model_name

    async def embed(self, text: str) -> list[float]:
        async with borrow_http_client(self._timeout, self._transport) as client:
            resp = await client.post(
                f"{self._BASE_URL}/{self._model_name}:embedContent",
                headers={"x-goog-api-key": self._api_key},
                json={
                    "content": {"parts": [{"text": text}]},
                    "outputDimensionality": self._dims,
                },
            )
        resp.raise_for_status()
        values = [float(v) for v in resp.json()["embedding"]["values"]]
        if len(values) != self._dims:
            raise ValueError("unexpected embedding size")
        return values
