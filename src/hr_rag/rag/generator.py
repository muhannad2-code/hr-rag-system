"""Grounded answer generation.

The prompt constrains the model to the retrieved context and requires inline
citations. When no API key is configured the extractive generator runs instead:
it returns the retrieved passages with their citations, which keeps answers
grounded and the pipeline demonstrable without network access.
"""

from __future__ import annotations

from typing import Sequence

from ..config import settings
from ..contracts import GroundedAnswer
from ..logging_setup import get_logger
from .retrieval import RetrievedChunk

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an HR policy assistant for a Saudi employer.
Answer using ONLY the numbered context passages provided. Rules:
1. Cite the passage number inline, like [1], for every factual claim.
2. If the context does not contain the answer, say so plainly and name the
   policy area the employee should ask HR about. Never invent a number.
3. Quote figures (days, percentages, hours) exactly as they appear.
4. Answer in the language of the question.
Keep the answer under 120 words."""

USER_TEMPLATE = """Question: {question}

Context passages:
{context}

Answer with inline citations."""


def _format_context(chunks: Sequence[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{index}] ({chunk.chunk.citation})\n{chunk.chunk.text}"
        for index, chunk in enumerate(chunks, start=1)
    )


class AnswerGenerator:
    """Produces a ``GroundedAnswer`` from a question and its retrieved context."""

    def __init__(self) -> None:
        self._client = None
        if settings.llm.enabled:
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    base_url=settings.llm.base_url, api_key=settings.llm.api_key
                )
                logger.info("LLM generation enabled: %s", settings.llm.model)
            except Exception as exc:
                logger.warning("LLM client unavailable (%s); using extractive mode", exc)
        else:
            logger.info("No OPENROUTER_API_KEY set; using extractive generation")

    def _extractive(
        self, question_id: str, question: str, chunks: Sequence[RetrievedChunk]
    ) -> GroundedAnswer:
        body = "\n\n".join(
            f"[{index}] {chunk.chunk.text}" for index, chunk in enumerate(chunks, start=1)
        )
        answer = (
            "Grounded extract from company policy (no generative model configured):\n\n"
            f"{body}"
        )
        return GroundedAnswer(
            question_id=question_id,
            question=question,
            answer=answer,
            citations=[chunk.chunk.citation for chunk in chunks],
            chunk_ids=[chunk.chunk.chunk_id for chunk in chunks],
            generator="extractive",
        )

    def generate(
        self, question_id: str, question: str, chunks: Sequence[RetrievedChunk]
    ) -> GroundedAnswer:
        """Generate an answer grounded in ``chunks``.

        Args:
            question_id: Business key of the question being answered.
            question: The question text.
            chunks: Reranked context passages.

        Returns:
            A ``GroundedAnswer`` carrying the answer and its citations.
        """
        if not chunks:
            return GroundedAnswer(
                question_id=question_id,
                question=question,
                answer="No relevant policy passage was retrieved for this question.",
                citations=[],
                chunk_ids=[],
                generator="no-context",
            )

        if self._client is None:
            return self._extractive(question_id, question, chunks)

        try:
            response = self._client.chat.completions.create(
                model=settings.llm.model,
                temperature=settings.llm.temperature,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": USER_TEMPLATE.format(
                            question=question, context=_format_context(chunks)
                        ),
                    },
                ],
            )
            content = (response.choices[0].message.content or "").strip()
            if not content:
                raise RuntimeError("model returned an empty completion")

            return GroundedAnswer(
                question_id=question_id,
                question=question,
                answer=content,
                citations=[chunk.chunk.citation for chunk in chunks],
                chunk_ids=[chunk.chunk.chunk_id for chunk in chunks],
                generator="llm",
            )
        except Exception as exc:
            logger.error("Generation failed (%s); returning extractive answer", exc)
            return self._extractive(question_id, question, chunks)
