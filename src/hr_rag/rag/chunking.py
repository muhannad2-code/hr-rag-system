"""Document loading and chunking for the HR policy corpus.

Chunks are cut on paragraph boundaries first and only split mid-paragraph when a
paragraph exceeds the target size, so a retrieved chunk usually reads as a
complete clause of the policy. Each chunk carries the section heading it came
from, which is what the answer cites.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from ..config import settings
from ..logging_setup import get_logger

logger = get_logger(__name__)

_HEADING = re.compile(r"^#{1,4}\s+(.*)$", re.MULTILINE)


@dataclass
class Chunk:
    """One retrievable unit of a policy document."""

    chunk_id: str
    document: str
    section: str
    text: str
    ordinal: int
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Human-readable source reference used in generated answers."""
        return f"{self.document} > {self.section}"


def load_documents(directory: Path | str | None = None) -> dict[str, str]:
    """Load every Markdown policy document in ``directory``.

    Args:
        directory: Folder holding the corpus. Defaults to the configured path.

    Returns:
        Mapping of document name (file stem) to raw Markdown text.

    Raises:
        FileNotFoundError: when the corpus folder is missing or empty.
    """
    root = Path(directory or settings.rag.documents_dir)
    if not root.exists():
        raise FileNotFoundError(f"Document corpus not found at {root}")

    documents = {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(root.glob("*.md"))
    }
    if not documents:
        raise FileNotFoundError(f"No .md policy documents in {root}")

    logger.info("Loaded %d policy documents from %s", len(documents), root)
    return documents


def _sections(text: str) -> list[tuple[str, str]]:
    """Split a Markdown document into (heading, body) pairs."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [("Overview", text.strip())]

    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((match.group(1).strip(), body))
    return sections


def _split_body(body: str, chunk_size: int, overlap: int) -> Iterable[str]:
    """Pack paragraphs into chunks of at most ``chunk_size`` characters."""
    paragraphs = [para.strip() for para in re.split(r"\n\s*\n", body) if para.strip()]
    buffer = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if buffer:
                yield buffer
                buffer = ""
            step = max(chunk_size - overlap, 1)
            for start in range(0, len(paragraph), step):
                window = paragraph[start : start + chunk_size]
                if window.strip():
                    yield window.strip()
            continue

        candidate = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            yield buffer
            buffer = paragraph

    if buffer:
        yield buffer


def chunk_documents(
    documents: dict[str, str],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    """Chunk a corpus into retrievable units with section-level provenance."""
    size = chunk_size or settings.rag.chunk_size
    lap = overlap if overlap is not None else settings.rag.chunk_overlap

    chunks: list[Chunk] = []
    for name, text in documents.items():
        ordinal = 0
        for section, body in _sections(text):
            for piece in _split_body(body, size, lap):
                chunks.append(
                    Chunk(
                        chunk_id=f"{name}::{ordinal:03d}",
                        document=name,
                        section=section,
                        text=piece,
                        ordinal=ordinal,
                        metadata={"document": name, "section": section},
                    )
                )
                ordinal += 1

    logger.info(
        "Chunked %d documents into %d chunks (size=%d overlap=%d)",
        len(documents),
        len(chunks),
        size,
        lap,
    )
    return chunks
