
"""Service container + document ingestion pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .chunking import chunk_pages
from .config import Settings
from .db import Database, new_id
from .embeddings import (
    CloudflareEmbedder,
    Embedder,
    SentenceTransformerEmbedder,
)
from .llm import LLMClient, get_llm
from .pdf import ExtractionError, extract_document
from .retrieval import CrossEncoderReranker, Retriever
from .security import RateLimiter
from .vectorstore import QdrantStore, make_client
from .verifier import (
    ClaimVerifier,
    CloudflareNLI,
    NLIModel,
    TransformersNLI,
    VerifierConfig,
)
from .workflow import WorkflowConfig, build_graph

log = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    db: Database
    store: QdrantStore
    embedder: Embedder
    retriever: Retriever
    nli: NLIModel
    secret_key: str
    limiter: RateLimiter
    llm_factory: Callable[[], LLMClient] = field(default=None)  # type: ignore[assignment]
    ingest_slots: threading.Semaphore = field(
        default_factory=lambda: threading.Semaphore(1)
    )
    model_status: dict[str, str] = field(
        default_factory=lambda: {
            "embedding": "not loaded",
            "nli": "not loaded",
        }
    )

    def verifier_config(self) -> VerifierConfig:
        s = self.settings

        return VerifierConfig(
            entail_thr=s.entailment_threshold,
            contra_thr=s.contradiction_threshold,
            conflict_thr=s.conflict_threshold,
            max_units=s.verify_max_units,
            min_coverage=s.relevance_min_coverage,
            min_support_coverage=s.relevance_min_support_coverage,
            min_similarity=s.relevance_min_similarity,
        )

    def build_graph(self):
        llm = self.llm_factory()

        verifier = ClaimVerifier(
            self.nli,
            embedder=self.embedder,
            config=self.verifier_config(),
        )

        cfg = WorkflowConfig(
            self.settings.retrieval_top_k,
            self.settings.effective_max_retries,
            self.settings.llm_max_tokens,
        )

        return build_graph(self.retriever, llm, verifier, cfg), cfg

    def warm_models(self) -> None:
        """Warm configured inference services and record their status."""

        embedding_warmup = getattr(self.embedder, "warmup", None)

        if embedding_warmup is None:
            self.model_status["embedding"] = "ready (custom)"
        else:
            try:
                embedding_warmup()
                self.model_status["embedding"] = "ready"
            except Exception as exc:
                self.model_status["embedding"] = f"error: {str(exc)[:200]}"
                log.exception("Could not warm embedding provider")

        if isinstance(self.nli, CloudflareNLI):
            self.model_status["nli"] = "configured (remote, lazy)"
        else:
            loader = getattr(self.nli, "_load", None)

            if loader is None:
                self.model_status["nli"] = "ready (custom)"
            else:
                try:
                    loader()
                    self.model_status["nli"] = "ready"
                except Exception as exc:
                    self.model_status["nli"] = f"error: {str(exc)[:200]}"
                    log.exception("Could not load NLI model")


def build_services(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    nli: NLIModel | None = None,
    llm_factory: Callable[[], LLMClient] | None = None,
) -> Services:
    settings.ensure_dirs()

    db = Database(settings.db_path)

    interrupted = db.mark_interrupted_documents()

    if interrupted:
        log.warning(
            "Marked %d interrupted document(s) as failed",
            interrupted,
        )

    store = QdrantStore(
        make_client(settings),
        settings.qdrant_collection,
    )

    cloudflare_configured = bool(
        settings.cf_account_id and settings.cf_api_token
    )

    # Safe diagnostic: never log the actual credentials.
    log.info(
        "Cloudflare configuration check: account_id_present=%s, token_present=%s",
        bool(settings.cf_account_id),
        bool(settings.cf_api_token),
    )

    # In production, do not silently use local models when Cloudflare
    # credentials are missing. This prevents incompatible embeddings
    # from being written into the Cloudflare BGE collection.
    if (
        settings.app_env == "production"
        and not cloudflare_configured
        and (embedder is None or nli is None)
    ):
        raise RuntimeError(
            "APP_ENV=production requires CF_ACCOUNT_ID and CF_API_TOKEN. "
            "Refusing to fall back to local models, which could mix "
            "incompatible embeddings in the Qdrant collection."
        )

    # ---------------------------------------------------------
    # Embedding provider
    # ---------------------------------------------------------
    if embedder is None:
        if cloudflare_configured:
            log.info(
                "Using Cloudflare Workers AI embeddings: %s",
                settings.cf_embedding_model,
            )

            embedder = CloudflareEmbedder(
                account_id=settings.cf_account_id,
                api_token=settings.cf_api_token,
                model_name=settings.cf_embedding_model,
                base_url=settings.cf_base_url,
                query_prefix=settings.embedding_query_prefix,
                document_prefix=settings.embedding_document_prefix,
                timeout=settings.llm_timeout_seconds,
            )
        else:
            log.warning(
                "Cloudflare credentials are not configured. "
                "Using the local embedding model."
            )

            embedder = SentenceTransformerEmbedder(
                settings.embedding_model,
                settings.embedding_query_prefix,
                settings.embedding_document_prefix,
            )

    # ---------------------------------------------------------
    # NLI verification provider
    # ---------------------------------------------------------
    if nli is None:
        if cloudflare_configured:
            log.info(
                "Using Cloudflare Workers AI for claim verification: %s",
                settings.cf_chat_model,
            )

            nli = CloudflareNLI(
                account_id=settings.cf_account_id,
                api_token=settings.cf_api_token,
                model_name=settings.cf_chat_model,
                base_url=settings.cf_base_url,
                timeout=settings.llm_timeout_seconds,
            )
        else:
            log.warning(
                "Cloudflare credentials are not configured. "
                "Using the local Transformers NLI model."
            )

            nli = TransformersNLI(
                settings.nli_model,
                settings.nli_label_order,
            )

    # ---------------------------------------------------------
    # Optional reranker
    # ---------------------------------------------------------
    reranker = (
        CrossEncoderReranker(settings.reranker_model)
        if settings.reranker_enabled
        else None
    )

    # ---------------------------------------------------------
    # Retriever
    # ---------------------------------------------------------
    retriever = Retriever(
        db,
        store,
        embedder,
        candidates=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
        min_dense=settings.min_dense_score,
        min_bm25=settings.min_bm25_score,
        min_query_coverage=settings.min_query_coverage,
        reranker=reranker,
    )

    return Services(
        settings=settings,
        db=db,
        store=store,
        embedder=embedder,
        retriever=retriever,
        nli=nli,
        secret_key=settings.resolve_secret_key(),
        limiter=RateLimiter(settings.rate_limit_per_minute),
        llm_factory=(
            llm_factory
            if llm_factory is not None
            else lambda: get_llm(settings)
        ),
        ingest_slots=threading.Semaphore(
            max(1, settings.ingest_concurrency)
        ),
    )


def embedding_text(section: str | None, text: str) -> str:
    """Include the section heading in dense retrieval text."""
    return f"{section}\n{text}" if section else text


def ingest_document(svc: Services, doc_id: str) -> None:
    """Extract -> chunk -> embed -> index."""
    with svc.ingest_slots:
        _ingest(svc, doc_id)


def _ingest(svc: Services, doc_id: str) -> None:
    s = svc.settings

    doc = svc.db.one(
        "SELECT * FROM documents WHERE id=?",
        (doc_id,),
    )

    if not doc:
        return

    owner = doc["owner_id"]
    t0 = time.perf_counter()

    def fail(message: str) -> None:
        svc.db.execute(
            """
            UPDATE documents
            SET status='failed', error=?, updated_at=?
            WHERE id=?
            """,
            (message, time.time(), doc_id),
        )

        svc.db.audit(
            "document.failed",
            owner,
            doc_id,
            reason=message[:200],
        )

    try:
        svc.db.execute(
            """
            UPDATE documents
            SET status='processing', updated_at=?
            WHERE id=?
            """,
            (time.time(), doc_id),
        )

        data = (
            s.uploads_dir / doc["stored_name"]
        ).read_bytes()

        report = extract_document(
            data,
            s.min_extracted_chars,
            s.ocr_enabled,
            ocr_language=s.ocr_language,
            ocr_dpi=s.ocr_dpi,
            ocr_engine=s.ocr_engine,
        )

        chunks = chunk_pages(
            report.pages,
            s.chunk_words,
            s.chunk_overlap_words,
        )

        if not chunks:
            return fail("The PDF produced no text chunks.")

        ids = [new_id() for _ in chunks]

        vectors = svc.embedder.embed(
            [
                embedding_text(chunk.section, chunk.text)
                for chunk in chunks
            ]
        )

        if len(vectors) != len(chunks):
            raise RuntimeError(
                "Embedding provider returned an incorrect number "
                "of vectors."
            )

        if not svc.db.one(
            "SELECT 1 FROM documents WHERE id=?",
            (doc_id,),
        ):
            return

        svc.store.upsert(
            owner,
            doc_id,
            [
                (chunk_id, chunk.page, chunk.section)
                for chunk_id, chunk in zip(ids, chunks)
            ],
            vectors,
        )

        svc.db.replace_chunks(
            doc_id,
            owner,
            [
                (
                    chunk_id,
                    chunk.page,
                    chunk.idx,
                    chunk.section,
                    chunk.text,
                    chunk.kind,
                )
                for chunk_id, chunk in zip(ids, chunks)
            ],
        )

        svc.retriever.invalidate(doc_id)

        if not svc.db.one(
            "SELECT 1 FROM documents WHERE id=?",
            (doc_id,),
        ):
            svc.store.delete_document(owner, doc_id)

            svc.db.execute(
                "DELETE FROM chunks WHERE doc_id=?",
                (doc_id,),
            )
            return

        svc.db.execute(
            """
            UPDATE documents
            SET status='ready',
                error=NULL,
                pages=?,
                chunk_count=?,
                extraction_method=?,
                warnings=?,
                ocr_pages=?,
                updated_at=?
            WHERE id=?
            """,
            (
                len(report.pages),
                len(chunks),
                report.method,
                json.dumps(report.warnings),
                len(report.ocr_pages),
                time.time(),
                doc_id,
            ),
        )

        svc.db.audit(
            "document.ready",
            owner,
            doc_id,
            pages=len(report.pages),
            chunks=len(chunks),
            method=report.method,
            seconds=round(time.perf_counter() - t0, 2),
        )

    except ExtractionError as exc:
        fail(str(exc))

    except Exception as exc:
        log.exception("Ingestion failed for %s", doc_id)

        try:
            svc.store.delete_document(owner, doc_id)
        except Exception:
            log.exception(
                "Could not clean up Qdrant data for document %s",
                doc_id,
            )

        svc.db.execute(
            "DELETE FROM chunks WHERE doc_id=?",
            (doc_id,),
        )

        detail = f" {str(exc)[:200]}" if str(exc) else ""

        fail(
            f"Indexing failed ({type(exc).__name__}).{detail} "
            "Check Qdrant and the configured embedding provider; "
            "see the backend logs."
        )


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
