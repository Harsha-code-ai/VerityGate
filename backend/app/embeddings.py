
"""Low-memory embedding interface using Sentence Transformers."""
from __future__ import annotations

import logging
import threading
from typing import Protocol

log = logging.getLogger(__name__)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def embed_query(embedder: Embedder, text: str) -> list[float]:
    """Embed a search query."""
    fn = getattr(embedder, "embed_query", None)
    return fn(text) if callable(fn) else embedder.embed([text])[0]


class SentenceTransformerEmbedder:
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
        self._lock = threading.Lock()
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

                # Limit CPU thread usage to reduce memory overhead.
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)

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

        return [v.tolist() for v in vecs]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed document text."""
        prepared = (
            [self.document_prefix + t for t in texts]
            if self.document_prefix
            else texts
        )
        return self._encode(prepared)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        return self._encode([self.query_prefix + text])[0]
