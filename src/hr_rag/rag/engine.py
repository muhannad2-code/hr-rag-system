"""RAG engine: wires chunking, indexing, hybrid retrieval, reranking, answering."""

from __future__ import annotations

from typing import Any, Sequence

from ..logging_setup import get_logger
from .chunking import Chunk, chunk_documents, load_documents
from .generator import AnswerGenerator
from .rerank import CrossEncoderReranker
from .retrieval import HybridRetriever, VectorStore

logger = get_logger(__name__)


class RAGEngine:
    """Single entry point for the retrieval-and-generation stage."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._store = VectorStore()
        self._retriever: HybridRetriever | None = None
        self._reranker = CrossEncoderReranker()
        self._generator = AnswerGenerator()

    def build_index(self) -> dict[str, Any]:
        """Load the corpus, chunk it, embed it and build the hybrid retriever.

        Returns:
            Index statistics for the run report.
        """
        documents = load_documents()
        self.chunks = chunk_documents(documents)
        indexed = self._store.index(self.chunks)
        self._retriever = HybridRetriever(self.chunks, vector_store=self._store)
        return {
            "documents": len(documents),
            "chunks": len(self.chunks),
            "vectors_in_store": indexed,
        }

    def answer(self, question_id: str, question: str) -> dict[str, Any]:
        """Answer one question end to end.

        Raises:
            RuntimeError: if called before ``build_index``.
        """
        if self._retriever is None:
            raise RuntimeError("build_index() must run before answer()")

        candidates = self._retriever.retrieve(question)
        top = self._reranker.rerank(question, candidates)
        grounded = self._generator.generate(question_id, question, top)

        return {
            "question_id": question_id,
            "question": question,
            "answer": grounded.answer,
            "citations": grounded.citations,
            "chunk_ids": grounded.chunk_ids,
            "generator": grounded.generator,
            "candidates_considered": len(candidates),
            "reranked_to": len(top),
            "reranker_active": self._reranker.active,
        }

    def answer_batch(self, rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Answer every question in a Silver batch."""
        answers = [self.answer(row["question_id"], row["question"]) for row in rows]
        logger.info("Answered %d questions", len(answers))
        return answers
