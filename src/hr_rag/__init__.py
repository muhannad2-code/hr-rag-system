"""HR Policy RAG platform -- SDAIA Academy capstone.

An end-to-end pipeline: Kafka ingestion with a Pydantic data contract, a Delta
Lake medallion lakehouse (Bronze/Silver/Gold with MERGE), a hybrid RAG stage
with reranking and citations, blocking Great Expectations gates, and
OpenLineage events per stage -- orchestrated by Airflow.
"""

__version__ = "1.0.0"
