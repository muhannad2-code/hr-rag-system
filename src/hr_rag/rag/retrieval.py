"""Hybrid retrieval: dense vectors in Chroma, BM25 keywords, fused with RRF.

Dense search catches paraphrases ("time off" for "annual leave"); BM25 catches
exact policy terms and numbers that embeddings blur. Reciprocal Rank Fusion
combines the two ranked lists without needing the scores to be on a comparable
scale, which is why it is used here instead of a weighted score sum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

from ..config import settings
from ..logging_setup import get_logger
from .chunking import Chunk

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A chunk returned by retrieval, with the score that selected it."""

    chunk: Chunk
    score: float
    source: str  # "dense", "sparse" or "rrf"

    def as_context(self) -> str:
        return f"[{self.chunk.citation}]\n{self.chunk.text}"


def _tokenize(text: str) -> list[str]:
    return [token for token in text.lower().split() if token.isalnum() or "-" in token]


def _embedding_function():
    """Pick an embedding function, preferring sentence-transformers.

    Chroma's bundled ONNX MiniLM is used as the fallback. Returning ``None``
    lets Chroma apply its own default, which keeps the pipeline runnable on a
    machine where neither model can be fetched.
    """
    try:
        from chromadb.utils import embedding_functions

        function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        logger.info("Embeddings: sentence-transformers all-MiniLM-L6-v2")
        return function
    except Exception as exc:
        logger.warning("sentence-transformers unavailable (%s); using Chroma default", exc)
        return None


class VectorStore:
    """Persistent Chroma collection holding the policy chunks."""

    def __init__(self, persist_dir: str | None = None, collection: str | None = None):
        directory = str(persist_dir or settings.rag.chroma_dir)
        self._client = chromadb.PersistentClient(
            path=directory,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        embedding_function = _embedding_function()
        kwargs = {"embedding_function": embedding_function} if embedding_function else {}
        self._collection = self._client.get_or_create_collection(
            name=collection or settings.rag.collection_name,
            metadata={"hnsw:space": "cosine"},
            **kwargs,
        )
        logger.info("Chroma ready at %s (count=%d)", directory, self._collection.count())

    def index(self, chunks: Sequence[Chunk]) -> int:
        """Upsert chunks and their embeddings. Returns the collection size."""
        if not chunks:
            return self._collection.count()

        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {"document": chunk.document, "section": chunk.section, "ordinal": chunk.ordinal}
                for chunk in chunks
            ],
        )
        total = self._collection.count()
        logger.info("Indexed %d chunks; collection now holds %d", len(chunks), total)
        return total

    def search(self, query: str, top_k: int | None = None) -> list[tuple[str, float]]:
        """Dense search. Returns (chunk_id, similarity) pairs, best first."""
        k = top_k or settings.rag.dense_top_k
        result = self._collection.query(query_texts=[query], n_results=k)
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [(cid, 1.0 - float(dist)) for cid, dist in zip(ids, distances)]

    def count(self) -> int:
        return self._collection.count()


class HybridRetriever:
    """Dense + sparse retrieval fused with Reciprocal Rank Fusion."""

    def __init__(self, chunks: Sequence[Chunk], vector_store: VectorStore | None = None):
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self._order = [chunk.chunk_id for chunk in chunks]
        self._store = vector_store or VectorStore()
        self._bm25 = BM25Okapi([_tokenize(chunk.text) for chunk in chunks])
        logger.info("Hybrid retriever built over %d chunks", len(chunks))

    def dense(self, query: str, top_k: int | None = None) -> list[tuple[str, float]]:
        return self._store.search(query, top_k)

    def sparse(self, query: str, top_k: int | None = None) -> list[tuple[str, float]]:
        """BM25 keyword search. Returns (chunk_id, bm25_score) pairs."""
        k = top_k or settings.rag.sparse_top_k
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self._order, scores), key=lambda pair: -pair[1])
        return [(cid, float(score)) for cid, score in ranked[:k] if score > 0]

    def fuse(
        self,
        dense_hits: Sequence[tuple[str, float]],
        sparse_hits: Sequence[tuple[str, float]],
        rrf_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Combine two ranked lists with RRF: score = sum 1 / (k + rank)."""
        k = rrf_k or settings.rag.rrf_k
        fused: dict[str, float] = {}

        for ranked_list in (dense_hits, sparse_hits):
            for rank, (chunk_id, _score) in enumerate(ranked_list, start=1):
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)

        ordered = sorted(fused.items(), key=lambda pair: -pair[1])
        return [
            RetrievedChunk(chunk=self._chunks[chunk_id], score=score, source="rrf")
            for chunk_id, score in ordered
            if chunk_id in self._chunks
        ]

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Run both retrievers and return the fused candidate list."""
        dense_hits = self.dense(query)
        sparse_hits = self.sparse(query)
        fused = self.fuse(dense_hits, sparse_hits)
        logger.info(
            "Retrieval for %r: dense=%d sparse=%d fused=%d",
            query[:60],
            len(dense_hits),
            len(sparse_hits),
            len(fused),
        )
        return fused
