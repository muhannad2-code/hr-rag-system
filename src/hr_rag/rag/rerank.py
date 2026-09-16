"""Cross-encoder reranking of the fused candidate list.

Retrieval optimises recall; the reranker optimises precision by scoring each
(question, chunk) pair jointly instead of comparing independent embeddings. If
the cross-encoder weights cannot be loaded -- no network on the grading machine,
for instance -- the RRF order is kept and the degradation is logged rather than
silently ignored.
"""

from __future__ import annotations

from typing import Sequence

from ..config import settings
from ..logging_setup import get_logger
from .retrieval import RetrievedChunk

logger = get_logger(__name__)


class CrossEncoderReranker:
    """Lazily loaded sentence-transformers cross-encoder."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.rag.reranker_model
        self._model = None
        self._unavailable = False

    def _load(self):
        if self._model is not None or self._unavailable:
            return self._model
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            logger.info("Cross-encoder loaded: %s", self.model_name)
        except Exception as exc:
            self._unavailable = True
            logger.warning(
                "Cross-encoder unavailable (%s); falling back to RRF order", exc
            )
        return self._model

    @property
    def active(self) -> bool:
        """Whether reranking is actually being applied."""
        return self._load() is not None

    def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], top_n: int | None = None
    ) -> list[RetrievedChunk]:
        """Score and reorder candidates, returning the best ``top_n``."""
        limit = top_n or settings.rag.rerank_top_n
        if not candidates:
            return []

        model = self._load()
        if model is None:
            return list(candidates[:limit])

        pairs = [(query, candidate.chunk.text) for candidate in candidates]
        scores = model.predict(pairs)
        reranked = [
            RetrievedChunk(chunk=candidate.chunk, score=float(score), source="cross-encoder")
            for candidate, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda item: -item.score)
        logger.info(
            "Reranked %d candidates -> top %d (best score %.3f)",
            len(candidates),
            limit,
            reranked[0].score,
        )
        return reranked[:limit]
