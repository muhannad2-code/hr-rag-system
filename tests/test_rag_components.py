"""Unit tests for chunking, topic classification and RRF fusion."""

from __future__ import annotations

from hr_rag.lakehouse.silver import classify_topic
from hr_rag.rag.chunking import chunk_documents

DOC = """# Leave Policy

## Annual Leave
Saudi employees accrue 21 working days of paid annual leave per year.

## Sick Leave
Employees are entitled to 15 days of fully paid sick leave per calendar year.
"""


def test_chunking_preserves_sections():
    chunks = chunk_documents({"leave_policy": DOC}, chunk_size=300, overlap=50)
    sections = {chunk.section for chunk in chunks}
    assert {"Annual Leave", "Sick Leave"} <= sections
    assert all(chunk.chunk_id.startswith("leave_policy::") for chunk in chunks)


def test_citation_includes_document_and_section():
    chunk = chunk_documents({"leave_policy": DOC})[0]
    assert "leave_policy" in chunk.citation
    assert ">" in chunk.citation


def test_topic_classification():
    assert classify_topic("how many annual leave days") == "leave"
    assert classify_topic("what is my salary increment") == "payroll"
    assert classify_topic("who won the football match") == "general"


def test_rrf_favours_documents_ranked_by_both_retrievers():
    from hr_rag.rag.retrieval import HybridRetriever

    chunks = chunk_documents({"leave_policy": DOC}, chunk_size=300, overlap=50)
    # Build the fusion maths without touching Chroma by calling the static path.
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever._chunks = {chunk.chunk_id: chunk for chunk in chunks}
    ids = list(retriever._chunks)

    dense = [(ids[0], 0.9), (ids[1], 0.5)]
    sparse = [(ids[1], 4.0), (ids[0], 1.0)]
    fused = HybridRetriever.fuse(retriever, dense, sparse, rrf_k=60)

    assert len(fused) == 2
    assert fused[0].score >= fused[1].score
