# HR Policy RAG Platform

**An end-to-end data platform that answers employee HR questions from company policy, with every answer traceable to the clause it came from.**

Completed under **Modern Data Engineering for AI Systems** — certificate of achievement issued by the Saudi Data and AI Authority (**SDAIA**), 13–16 September 2026. Delivered through [SDAIA Academy](https://github.com/SDAIAAcademy).

---

## 1. The problem

HR teams answer the same questions hundreds of times a month: leave balances, overtime rates, end-of-service calculations, remote-work eligibility. The answers already exist in policy documents, but employees do not read policy documents — they ask a person, and that person answers from memory. Two failure modes follow: inconsistent answers, and answers that are confidently wrong about a number.

A general-purpose chatbot makes this worse, not better, because it will invent a figure that sounds plausible. What an HR assistant needs is the opposite property: it must only say what the policy says, and it must show where it read it.

## 2. What this project does

A question travels through a governed pipeline before it is answered:

1. It arrives on a **Kafka** topic and is checked against a **Pydantic data contract**. If it violates the contract it is routed to a quarantine table and a dead-letter topic, with the rejection reason recorded — it never reaches the warehouse.
2. Accepted questions land in a **Delta Lake** medallion warehouse: raw in **Bronze**, conformed and deduplicated in **Silver** via a real `MERGE` on the business key, and aggregated in **Gold** into a department × topic demand view that tells HR which policies actually generate confusion.
3. **Great Expectations** gates sit between the layers. They are blocking: a failed gate raises, and the orchestrator stops the run before Silver, Gold or the search index are touched.
4. The question is answered by a **hybrid RAG** stage — dense vector search plus BM25, fused with Reciprocal Rank Fusion, reranked by a cross-encoder — and the generated answer carries **citations** back to the policy section.
5. Every stage emits **OpenLineage** `START` / `COMPLETE` / `FAIL` events, and **Airflow** wires the whole thing together with dependencies that make the gates meaningful.

### Example

*Shown with LLM generation enabled (`OPENROUTER_API_KEY` set). Without a key, the extractive generator returns the same cited policy passages verbatim — see `logs/run_report.json`.*

> **Q:** How many paid sick leave days am I entitled to each year?
>
> **A:** You are entitled to 15 days of fully paid sick leave per calendar year [1]. A medical certificate is required for any absence of 3 or more consecutive days [1]. Beyond 15 days, the next 20 days are paid at 75% of basic salary [1].
>
> **Citations:** `leave_policy > Sick Leave`

---

## 3. Architecture

```
                    ┌──────────────────────────────────────────┐
                    │ scripts/generate_seed_data.py            │
                    │ 16 valid + 6 contract-violating records  │
                    └────────────────────┬─────────────────────┘
                                         │
                      Kafka topic  hr.questions.raw
                                         │
                    ┌────────────────────▼─────────────────────┐
                    │ ValidatingConsumer                       │
                    │ HRQuestion contract (extra="forbid")     │
                    └───────┬──────────────────────┬───────────┘
                    accepted│                      │rejected + reason
                            │                      │
              ┌─────────────▼──────┐   ┌───────────▼────────────────┐
              │ Delta BRONZE       │   │ Delta QUARANTINE           │
              │ append-only, raw   │   │ + DLQ topic hr.questions.dlq│
              └─────────┬──────────┘   └────────────────────────────┘
                        │
              ╔═════════▼═══════════════════════╗
              ║ GATE: bronze_gate (blocking)    ║  ← Great Expectations
              ╚═════════┬═══════════════════════╝
                        │                    └──────────────┐
              ┌─────────▼──────────┐          ┌─────────────▼──────────────┐
              │ Delta SILVER       │          │ schema-enforcement proof   │
              │ MERGE on           │          │ Delta refuses an invalid   │
              │ question_id        │          │ write to Bronze            │
              └─────────┬──────────┘          └────────────────────────────┘
                        │
              ╔═════════▼═══════════════════════╗
              ║ GATE: silver_gate (blocking)    ║
              ╚═════════┬═══════════════════════╝
                        ├──────────────────────────────┐
              ┌─────────▼──────────┐        ┌──────────▼───────────────────┐
              │ Delta GOLD         │        │ RAG INDEX                    │
              │ department × topic │        │ chunk → embed → Chroma       │
              │ demand aggregate   │        └──────────┬───────────────────┘
              └────────────────────┘                   │
                                            ┌──────────▼───────────────────┐
                                            │ dense + BM25 → RRF           │
                                            │ → cross-encoder rerank       │
                                            │ → cited answer               │
                                            └──────────────────────────────┘

   Every stage above emits OpenLineage START / COMPLETE / FAIL  →  Marquez or logs/lineage.jsonl
   Orchestrated by  dags/hr_rag_dag.py  (Airflow)
```

---

## 4. Repository layout

```
hr-rag-system/
├── src/hr_rag/
│   ├── config.py               Single source of truth for all settings
│   ├── contracts.py            Pydantic data contracts (HRQuestion, QuarantinedRecord)
│   ├── lineage.py              OpenLineage emitter with a per-stage context manager
│   ├── logging_setup.py        Structured logging to console + logs/pipeline.log
│   ├── pipeline.py             Stage functions shared by Airflow and the CLI runner
│   ├── ingestion/
│   │   ├── producer.py         Kafka producer (publishes untrusted payloads)
│   │   └── consumer.py         Validating consumer = the ingestion boundary
│   ├── lakehouse/
│   │   ├── tables.py           Explicit Arrow schemas for every Delta table
│   │   ├── bronze.py           Append-only landing + quarantine + enforcement proof
│   │   ├── silver.py           MERGE (upsert) on question_id, topic derivation
│   │   └── gold.py             department × topic aggregate
│   ├── quality/gate.py         Great Expectations suites + blocking gate
│   └── rag/
│       ├── chunking.py         Section-aware chunking with provenance
│       ├── retrieval.py        Chroma dense search, BM25, RRF fusion
│       ├── rerank.py           Cross-encoder reranking
│       ├── generator.py        Grounded generation with inline citations
│       └── engine.py           RAG entry point
├── dags/hr_rag_dag.py          Airflow DAG (gates upstream of what they protect)
├── scripts/
│   ├── generate_seed_data.py   Seed dataset incl. deliberate contract breaches
│   ├── run_pipeline.py         Run every stage in one process, capture evidence
│   └── land_seed_offline.py    Dev-only bypass when no broker is available
├── data/documents/             Six HR policy documents (the RAG corpus)
├── docker/docker-compose.yml   Kafka (KRaft) + Marquez
├── tests/                      Contract, lakehouse and RAG unit tests
├── requirements.txt            Runtime dependencies
└── requirements-airflow.txt    Airflow, installed with its constraints file
```

---

## 5. Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10 – 3.12 | 3.11 recommended |
| Docker Desktop | For Kafka and, optionally, Marquez |
| ~2 GB disk | Embedding and reranker model weights are cached locally |
| OpenRouter API key | Optional. Without one the extractive generator runs and answers stay grounded and cited |

No JVM or Spark installation is needed: the lakehouse uses the `deltalake` Rust bindings, which the rubric accepts alongside `pyspark + delta-spark`.

---

## 6. Setup

```bash
git clone https://github.com/muhannad2-code/hr-rag-system.git
cd hr-rag-system

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
```

Edit `.env` if you want LLM generation; every other value has a working default.

---

## 7. Running it

### 7.1 Start Kafka

```bash
docker compose -f docker/docker-compose.yml up -d kafka
```

### 7.2 Generate the seed dataset

```bash
python scripts/generate_seed_data.py
```

Writes 22 records to `data/seed/questions.json`: 16 valid questions (English and Arabic), one deliberate resubmission of an existing `question_id` (collapsed to one row on the way into Silver, so 16 Bronze rows become 15 unique keys), and 6 records that each break the contract in a different way.

### 7.3 Run the whole pipeline

```bash
python scripts/run_pipeline.py
```

Expected output, stage by stage:

```
STAGE 1/7  Kafka ingestion
  Published 22 records to hr.questions.raw
  Quarantined offset=16 reason=question_id: Field required
  Quarantined offset=17 reason=question: String should have at least 8 characters
  Quarantined offset=18 reason=department: Input should be 'engineering', 'finance', ...
  Quarantined offset=19 reason=salary_expectation: Extra inputs are not permitted
  Quarantined offset=20 reason=submitted_at: Value error, submitted_at cannot be in the future
  Quarantined offset=21 reason=question_id: String should have at least 3 characters
  Bronze: appended 16 rows | Quarantine: wrote 6 rejected records

STAGE 2/7  Quality gate on Bronze (blocking)
  [PASS] bronze_gate: 6/6 expectations met

STAGE 3/7  Delta MERGE into Silver
  Silver: initialised table with 15 rows                  # 16 Bronze rows → 15 unique keys
  # On later runs Silver already exists and the batch is MERGEd on question_id:
  # Silver MERGE: inserted=… updated=… source_rows=…

STAGE 4/7  Schema enforcement (failure path)
  Schema enforcement held. Delta refused the write: Cannot cast schema, number of fields does not match

STAGE 5/7  Quality gate on Silver (blocking)
  [PASS] silver_gate: 5/5 expectations met

STAGE 6/7  Gold aggregate
  Gold: wrote 10 aggregate rows from 15 Silver rows

STAGE 7/7  Hybrid RAG with citations
  Retrieval for 'how many paid sick leave days...': dense=8 sparse=8 fused=11
  Reranked 11 candidates -> top 4
  Citations: leave_policy > Sick Leave
```

Artefacts left behind as evidence of a real run:

| File | Contents |
|---|---|
| `logs/pipeline.log` | Full structured log of every stage |
| `logs/lineage.jsonl` | OpenLineage `START` / `COMPLETE` / `FAIL` events |
| `logs/run_report.json` | Machine-readable summary: counts, MERGE metrics, gate results, answers |
| `data/lakehouse/` | Bronze, Silver, Gold and quarantine Delta tables with their transaction logs |

### 7.4 Run it under Airflow

```bash
pip install -r requirements-airflow.txt \
  -c https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt

export AIRFLOW_HOME=$(pwd)/.airflow
export AIRFLOW__CORE__DAGS_FOLDER=$(pwd)/dags
airflow standalone
```

Open http://localhost:8080 and trigger `hr_policy_rag_pipeline`. On Windows, run the scheduler under WSL2 — the pipeline code itself is platform-independent.

### 7.5 No Docker available?

```bash
python scripts/land_seed_offline.py      # same contract, same quarantine routing
python scripts/run_pipeline.py --no-kafka
```

This applies the identical `HRQuestion` contract and quarantine logic without a broker. It is a convenience for demos, not a replacement for the Kafka path in `src/hr_rag/ingestion/`.

### 7.6 Tests

```bash
python -m pytest
```

14 tests covering contract acceptance and rejection, `MERGE` idempotency (a repeated key updates rather than duplicates), Gold actually aggregating rather than copying, schema enforcement refusing a bad write, and RRF fusion ordering.

---

## 8. Configuration

All settings are read once in `src/hr_rag/config.py` from the environment. The table lists what you are most likely to change.

| Variable | Default | Purpose |
|---|---|---|
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Broker address |
| `KAFKA_TOPIC` / `KAFKA_DLQ_TOPIC` | `hr.questions.raw` / `hr.questions.dlq` | Ingestion and dead-letter topics |
| `LAKEHOUSE_ROOT` | `./data/lakehouse` | Root of the Delta tables |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `120` | Chunking window, in characters |
| `DENSE_TOP_K` / `SPARSE_TOP_K` | `8` / `8` | Candidates from each retriever |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `RERANK_TOP_N` | `4` | Passages passed to the generator |
| `OPENROUTER_API_KEY` | *(empty)* | Enables LLM generation; extractive fallback otherwise |
| `OPENLINEAGE_URL` | *(empty)* | Marquez endpoint; empty writes to `logs/lineage.jsonl` |

---

## 9. Design decisions worth explaining

**Validation belongs at the boundary, not everywhere.** `HRQuestion` uses `extra="forbid"`, so an unexpected field is a rejection rather than a silently dropped column. Schema drift becomes visible at ingestion instead of three stages downstream. The producer deliberately does *not* validate: it stands in for an untrusted upstream system, which is what makes the quarantine path testable.

**Bronze permits duplicate business keys; Silver does not.** Bronze is append-only and replayable, so the same `question_id` can legitimately appear twice when an employee resubmits a corrected question. Uniqueness is asserted on Silver, *after* the `MERGE` has collapsed the duplicates — which is why `bronze_gate` checks nullability and `silver_gate` checks uniqueness.

**Gold answers a question Silver cannot.** A Gold table that mirrors Silver is just storage cost. This one collapses 15 questions into 10 `(department, topic)` rows with counts, distinct askers and average question length — the view that tells HR where its policy communication is failing.

**Hybrid retrieval, because the two retrievers fail differently.** Dense search handles paraphrase ("time off" → "annual leave") but blurs exact figures; BM25 nails policy terms and numbers but misses synonyms. RRF fuses the two ranked lists without requiring their scores to be comparable, which a weighted sum would.

**Reranking is a precision stage, not a second retrieval.** The cross-encoder scores each (question, passage) pair jointly instead of comparing independent embeddings, so it can tell that a passage mentioning "15 days" is about sick leave rather than public holidays.

**Gates are blocking or they are decoration.** Each gate raises `QualityGateFailed`, and in the DAG it is placed upstream of the layers it protects with the default `all_success` trigger rule. A failing `silver_gate` means Gold is never rebuilt and the search index is never refreshed.

**Degradation is logged, never hidden.** If the cross-encoder weights cannot be fetched, the RRF ordering is kept and a warning is emitted; if no LLM key is configured, the extractive generator returns the retrieved passages with their citations. The pipeline stays runnable and the report always states which generator produced each answer.

---

## 10. Capstone rubric mapping

| Deliverable | Where it lives | What proves it |
|---|---|---|
| **Ingestion** — Kafka producer/consumer, contract validation, quarantine with reason | `src/hr_rag/ingestion/`, `src/hr_rag/contracts.py` | 6 seeded records rejected with distinct reasons, written to the quarantine Delta table and the DLQ topic |
| **Delta Lakehouse** — Bronze/Silver/Gold, real MERGE on a business key, schema enforcement | `src/hr_rag/lakehouse/` | `Silver MERGE: inserted=… updated=…` metrics from Delta on every run after the first, and `test_merge_updates_instead_of_duplicating` shows a repeated key updates rather than duplicates; `prove_schema_enforcement()` shows the refused write; Gold is 10 rows from 15 |
| **RAG Pipeline** — chunking, embeddings, vector store, hybrid search + RRF, cross-encoder rerank, cited answers | `src/hr_rag/rag/` | `dense=8 sparse=8 fused=11 → reranked to 4`; every answer carries `document > section` citations |
| **Orchestration** — Airflow DAG with dependencies that halt on a failed gate | `dags/hr_rag_dag.py` | Gates sit upstream of Silver, Gold and the index; `all_success` trigger rule |
| **Quality Gate + Lineage** — Great Expectations gating, OpenLineage per stage | `src/hr_rag/quality/gate.py`, `src/hr_rag/lineage.py` | `[PASS] bronze_gate: 6/6`; `logs/lineage.jsonl` holds `START`/`COMPLETE`/`FAIL` per stage |

Libraries used, as required: `kafka-python`, `deltalake`, `great-expectations`, `openlineage-python`, `apache-airflow`, `chromadb`, `rank-bm25`, `sentence-transformers`, `pydantic`.

---

## 11. Limitations and next steps

- The topic classifier in Silver is keyword-based. It is transparent and cheap, but a fine-tuned classifier would handle mixed Arabic/English phrasing better.
- Retrieval quality is not yet measured. The next step is a labelled question → expected-clause set scored with recall@k and MRR, run as a gate of its own so a corpus change cannot silently degrade answers.
- Gold is a full recomputation. At production volume it should become an incremental `MERGE` keyed on `(department, topic)`.
- The corpus is six synthetic policy documents. Real deployment would read from the HR document management system, with per-department access control enforced at retrieval time.

---

## 12. Attribution

- **Training programme:** Modern Data Engineering for AI Systems — Saudi Data and AI Authority (SDAIA), 13–16 September 2026
- **Author:** Muhannad Aljuaid — [github.com/muhannad2-code](https://github.com/muhannad2-code)
- **SDAIA Academy on GitHub:** https://github.com/SDAIAAcademy
- **Policy corpus:** synthetic, written for this project...
