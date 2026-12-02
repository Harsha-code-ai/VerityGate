
"""Embedding interfaces for local and Cloudflare Workers AI models."""

from __future__ import annotations

import logging
import math
from typing import Protocol

import httpx

log = logging.getLogger(__name__)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def embed_query(embedder: Embedder, text: str) -> list[float]:
    """Embed a search query."""
    fn = getattr(embedder, "embed_query", None)

    if callable(fn):
        return fn(text)

    vectors = embedder.embed([text])

    if not vectors:
        raise RuntimeError("Embedding provider returned no query vector.")

    return vectors[0]


class CloudflareEmbedder:
    """Generate normalized embeddings through Cloudflare Workers AI."""

    DIMENSION = 384
    BATCH_SIZE = 16

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model_name: str = "@cf/baai/bge-small-en-v1.5",
        base_url: str = "https://api.cloudflare.com/client/v4/accounts",
        query_prefix: str = "",
        document_prefix: str = "",
        timeout: float = 60.0,
    ):
        if not account_id or not api_token:
            raise RuntimeError(
                "Cloudflare embedding requires CF_ACCOUNT_ID and CF_API_TOKEN."
            )

        self.account_id = account_id.strip()
        self.api_token = api_token.strip()
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.timeout = timeout

        self.endpoint = (
            f"{self.base_url}/{self.account_id}/ai/v1/embeddings"
        )

        self.headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }

    @property
    def dim(self) -> int:
        return self.DIMENSION

    def warmup(self) -> None:
        """Check that Cloudflare embeddings are working."""
        self.embed(["VerityGate connection test"])

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        """Normalize a vector to unit length."""
        norm = math.sqrt(sum(value * value for value in vector))

        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(
                "Cloudflare returned an invalid embedding vector."
            )

        return [value / norm for value in vector]

    def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        payload = {
            "model": self.model_name,
            "input": texts,
        }

        try:
            response = httpx.post(
                self.endpoint,
                headers=self.headers,
                json=payload,
                timeout=self.timeout,
            )

            response.raise_for_status()
            result = response.json()

        except httpx.TimeoutException as exc:
            raise RuntimeError(
                "Cloudflare embedding request timed out."
            ) from exc

        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code

            log.error(
                "Cloudflare embedding API returned HTTP %s",
                status,
            )

            raise RuntimeError(
                f"Cloudflare embedding request failed (HTTP {status}). "
                "Check the API token, permissions, and model availability."
            ) from exc

        except httpx.HTTPError as exc:
            raise RuntimeError(
                "Could not connect to Cloudflare Workers AI."
            ) from exc

        except ValueError as exc:
            raise RuntimeError(
                "Cloudflare returned invalid JSON for embeddings."
            ) from exc

        if not isinstance(result, dict):
            raise RuntimeError(
                "Cloudflare returned an unexpected embedding response."
            )

        data = result.get("data")

        if not isinstance(data, list) or len(data) != len(texts):
            raise RuntimeError(
                "Cloudflare returned an unexpected number of embeddings."
            )

        # Validate and preserve the original input order.
        indexed_vectors: list[tuple[int, list[float]]] = []

        for position, item in enumerate(data):
            if not isinstance(item, dict):
                raise RuntimeError(
                    "Cloudflare returned an invalid embedding item."
                )

            index = item.get("index", position)

            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= len(texts)
            ):
                raise RuntimeError(
                    "Cloudflare returned an invalid embedding index."
                )

            vector = item.get("embedding")

            if (
                not isinstance(vector, list)
                or len(vector) != self.DIMENSION
            ):
                raise RuntimeError(
                    "Cloudflare returned an embedding with an "
                    "unexpected dimension."
                )

            try:
                values = [float(value) for value in vector]
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Cloudflare returned non-numeric embedding values."
                ) from exc

            if not all(math.isfinite(value) for value in values):
                raise RuntimeError(
                    "Cloudflare returned non-finite embedding values."
                )

            indexed_vectors.append((index, values))

        indices = [index for index, _ in indexed_vectors]

        if len(set(indices)) != len(texts):
            raise RuntimeError(
                "Cloudflare returned duplicate embedding indices."
            )

        indexed_vectors.sort(key=lambda item: item[0])

        return [
            self._normalize(vector)
            for _, vector in indexed_vectors
        ]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts in small batches and preserve their order."""
        if not texts:
            return []

        vectors: list[list[float]] = []

        for start in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[start:start + self.BATCH_SIZE]
            vectors.extend(self._encode_batch(batch))

        if len(vectors) != len(texts):
            raise RuntimeError(
                "Embedding provider returned an incorrect vector count."
            )

        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed document text."""
        prepared = (
            [self.document_prefix + text for text in texts]
            if self.document_prefix
            else texts
        )

        return self._encode(prepared)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        if not text.strip():
            raise ValueError("Cannot embed an empty search query.")

        prepared = self.query_prefix + text
        vectors = self._encode([prepared])

        if not vectors:
            raise RuntimeError(
                "Cloudflare returned no query embedding."
            )

        return vectors[0]


class SentenceTransformerEmbedder:
    """Existing low-memory local embedding implementation."""

    def __init__(
        self,
        model_name: str,
        query_prefix: str = "",
        document_prefix: str = "",
    ):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self._model = None
        self._lock = __import__("threading").Lock()
        self._dim: int | None = None

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    import torch
                    from sentence_transformers import SentenceTransformer
                except ImportError as exc:
                    raise RuntimeError(
                        "sentence-transformers is not installed."
                    ) from exc

                torch.set_num_threads(1)

                log.info(
                    "Loading embedding model %s (low-memory mode)",
                    self.model_name,
                )

                self._model = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                )

                self._model.eval()

                self._dim = int(
                    self._model.get_sentence_embedding_dimension()
                )

        return self._model

    def warmup(self) -> None:
        self._load()

    @property
    def dim(self) -> int:
        self._load()
        assert self._dim is not None
        return self._dim

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        model = self._load()

        vecs = model.encode(
            texts,
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        return [vector.tolist() for vector in vecs]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed document text."""
        prepared = (
            [self.document_prefix + text for text in texts]
            if self.document_prefix
            else texts
        )

        return self._encode(prepared)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        if not text.strip():
            raise ValueError("Cannot embed an empty search query.")

        return self._encode([self.query_prefix + text])[0]
