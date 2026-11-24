# CHRONOS — System Architecture & Implementation Blueprint

> **Project:** CHRONOS — Explainable Temporal Question Answering System  
> **Approach:** Hybrid Retrieval-Augmented Generation (RAG) + Structured Temporal Information Extraction + Deterministic Temporal Reasoning  
> **Version:** 1.0 · **Status:** Implementation blueprint  
> **Primary dataset:** [TimeQA — Time-Sensitive Question Answering](https://github.com/wenhuchen/Time-Sensitive-QA)  
> **Language:** Indonesian or English user queries; English TimeQA source corpus  
> **Primary goal:** A precise implementation contract for AI-assisted / vibe coding, not a claim that the system has already been built or benchmarked.

---

## 1. Project Overview

### 1.1 Problem statement

Traditional retrieval-based question answering retrieves semantically relevant passages but can select facts that were true at a different time. For example, a passage about a person's latest job may rank higher than the passage describing their job in 2015. Even when retrieved evidence contains time expressions, a generative model may overlook valid-time boundaries, confuse events with ongoing states, or invent an answer when evidence is insufficient.

**CHRONOS** answers time-sensitive factual questions by retrieving relevant text, extracting *structured facts with valid-time information*, and applying **deterministic Python temporal constraints** before composing an answer. The result includes traceable supporting evidence.

### 1.2 Primary research question

> Does explicit structured temporal fact extraction followed by deterministic temporal reasoning improve answer accuracy on TimeQA compared with conventional hybrid RAG, under otherwise comparable retrieval and generation settings?

### 1.3 Objectives

1. Build a reproducible BM25 + dense retrieval + Reciprocal Rank Fusion (RRF) pipeline.
2. Parse user questions into structured temporal queries with an LLM.
3. Extract grounded temporal facts from retrieved passages with an LLM.
4. Match facts against the query using **Python**, not LLM judgment.
5. Return answer(s), source quotations, reasoning status, and abstention when evidence is insufficient.
6. Measure performance on TimeQA **Easy** and **Hard**, plus component-level checks.

### 1.4 Scope and non-goals

**In scope (MVP):** TimeQA English Wikipedia contexts; questions referring to years, months, dates, and common temporal operators; answerable, unanswerable, and multi-answer cases; API and simple UI; baseline-vs-CHRONOS evaluation.

**Out of scope (MVP):** Live Wikipedia crawling; continuously updated real-world facts; complete temporal knowledge graph; arbitrary open-web research; fine-tuning BERT; production-scale search cluster; claims of reliable event-anchor reasoning without custom tests; automatic translation of the source corpus.

**Design principle:** Use LLMs for language understanding and fact extraction, but use **explicit temporal logic** for decisions. A syntactically valid fact extracted by an LLM is **not automatically a verified fact**.

---

## 2. Dataset Contract

### 2.1 Source

- Official repository: <https://github.com/wenhuchen/Time-Sensitive-QA>
- Public dataset mirror: <https://huggingface.co/datasets/hugosousa/TimeQA>
- Research paper: linked from the official repository, NeurIPS 2021.
- Approximate QA count in public mirror: **41,172 records**, with the original **train / dev / test** split.
- Official release files contain JSON Lines. The two train files are gzip-compressed. The loader derives `split` and `level` from filenames and identifies a QA row by `(split, level, idx)`.

| Field | Type | Meaning | CHRONOS usage |
|---|---|---|---|
| `question` | string | Time-sensitive natural-language question | Query / evaluation input |
| `context` | string | Historical Wikipedia text | Source corpus for passage indexing |
| `targets` | list[string] | Reference answer(s), sometimes effectively empty | **Evaluation only** |
| `idx` | string | Record/source identifier, commonly including a wiki path and Wikidata property | Provenance and grouping |
| `level` | string | `easy` or `hard` | Evaluation breakdown |

**Important:** The main QA records do **not** provide a complete `valid_from`, `valid_to`, or fact graph for each chunk. The repository also contains `annotated*` source files with temporal annotations, but these are **not** the same as ready-made metadata for each derived retrieval passage. The MVP relies on LLM extraction from raw retrieved text.

### 2.2 Evaluation protocol — mandatory

Implement **two explicit modes** and never silently mix their scores:

- **Mode A — `closed_context` (primary paper benchmark):** For each QA item, chunk and retrieve only from that item's supplied `context`. This isolates retrieval/reranking/reasoning from whole-corpus document discovery. Exact cosine ranking is sufficient for the per-context dense retriever.
- **Mode B — `corpus_rag` (required for the interactive demo):** Build one deduplicated corpus of allowed Wikipedia contexts with BM25 and FAISS. Users type a question, and CHRONOS searches this corpus without asking them to provide a source passage. Record the indexed splits. If an evaluation uses an index containing unlabeled test contexts, report it as **transductive / benchmark-corpus RAG**.

**Never** put `targets` into passage text, index metadata, few-shot examples drawn from test data, or production inference inputs. Test answers are for scoring only. Validation examples may be used for model selection, not final test tuning. Avoid using the same question/answer pairs as prompt examples and held-out evaluation samples.

### 2.3 Ingestion and indexing rules

- Read official split files and preserve `split`, `idx`, `level` internally.
- Derive a stable `document_id` from the original wiki page identifier where possible; fall back to a stable hash of normalized context.
- Deduplicate identical source contexts **without merging different document versions blindly**.
- Chunk by paragraphs/sentences: initial proposal **200–300 E5 tokenizer tokens**, **40–60 token overlap**, adjusted through validation.
- Preserve original exact passage text for citation validation. Normalize whitespace only in *search-facing copies* if necessary.
- Generate stable `passage_id` (e.g. `sha256(document_id + chunk_position + content_hash)`), and use the **same ID mapping** across all stores/indexes.
- Store provenance: `document_id`, `passage_id`, `source_url` if reconstructible and verified, `source_idx`, `chunk_index`, `text`, `content_hash`, `corpus_version`.
- **Do not** precompute temporal facts for the MVP; they are produced by the online Fact Extractor.

### 2.4 Example normalized passage record

```json
{
  "passage_id": "P001",
  "document_id": "wiki_Carl_Eric_Almgren",
  "chunk_index": 0,
  "text": "Almgren served as Chief of the Defence Staff from 1961 to 1967 ...",
  "source_idx": "/wiki/Carl_Eric_Almgren#P39#1",
  "split_origin": ["train"],
  "content_hash": "<computed_sha256>"
}
```

`split_origin` is diagnostic provenance, **not a query-time temporal filter**. A source may be shared by multiple question records.

---

## 3. High-Level Architecture

### 3.1 Offline pipeline — Data Preparation & Indexing

```mermaid
flowchart TD
    A["TimeQA Dataset"] --> B["Document Preprocessing"]
    B --> C["Passage Chunking"]

    C --> D["BM25 Indexing"]
    C --> E["Embedding Model"]
    C --> F[("Passage Store")]

    D --> G[("BM25 Index")]
    E --> H["Document Embeddings"]
    H --> I[("FAISS Index")]

    G --> J["Offline Retrieval Artifacts"]
    I --> J
    F --> J
```

**Offline outputs:** `Passage Store`, `BM25 Index`, `FAISS Index`, ID maps, model/config version metadata. No temporal metadata filtering layer is added.

### 3.2 Online pipeline — Temporal RAG Inference

```mermaid
flowchart TD
    Q["User Query"]

    Q --> P["LLM Query Parser"]
    P --> PJ["Structured Query JSON"]
    PJ --> PV["Schema Validation & Normalization"]

    Q --> BM["BM25 Retrieval"]
    Q --> EM["Embedding Model"]
    EM --> FA["FAISS Vector Search"]
    BM --> RF["Reciprocal Rank Fusion"]
    FA --> RF

    RF --> K["Top-K Passage IDs"]
    K --> PS["Passage Store Lookup"]
    PS --> PT["Top-K Relevant Passages"]

    PT --> FE["LLM Temporal Fact Extraction"]
    FE --> FJ["Structured Temporal Facts JSON"]
    FJ --> FV["Evidence & Schema Validation"]

    PV --> RE["Python Temporal Reasoning Engine"]
    FV --> RE
    RE --> EP["Evidence Package"]
    EP --> S{"Sufficient Evidence?"}

    S -->|"Yes"| GEN["Answer Composer / Optional LLM Generator"]
    S -->|"No"| NA["Abstain or Retrieve More"]
    Q --> GEN
    GEN --> OUT["Answer + Supporting Evidence"]
    NA --> OUT
```

**Parallel execution:** Query Parser and the two retrievers may run concurrently; reasoning waits for both validated outputs. The document embedding model (offline) and query embedding model (online) use **the same checkpoint**, but different E5 prefixes (`passage:` and `query:`).

### 3.3 Operational contracts

| Module | Input | Output | LLM? |
|---|---|---|---|
| Query Parser | Raw question | Validated `TemporalQuery` | Yes |
| BM25 Retriever | Raw question | Ranked passage IDs | No |
| Dense Retriever | Raw question | Ranked passage IDs | No; neural embedding encoder |
| RRF | Two ranked lists | Fused ranked passage IDs | No |
| Passage Lookup | IDs | Passage text and provenance | No |
| Fact Extractor | Retrieved passages | `TemporalFact[]` with exact quotations | Yes |
| Evidence Validator | Fact JSON + source text | Validated/rejected/uncertain facts | No |
| Temporal Reasoner | `TemporalQuery` + validated facts | Match / mismatch / unknown + candidates | **No — Python** |
| Answer Composer | Reasoning result + evidence | Answer / abstention | Template preferred; LLM optional |

---

## 4. Technical Stack and Defaults

| Layer | Selected MVP technology | Notes |
|---|---|---|
| Runtime | Python 3.11+ | Pin and lock dependencies |
| Data processing | Python standard library | Streaming JSON Lines, gzip, EDA, transformations |
| Embeddings | `intfloat/multilingual-e5-base` via `sentence-transformers` | 768-D vectors, same model offline/online |
| Vector search | `faiss-cpu` | Start with exact `IndexFlatIP` + normalized embeddings |
| Lexical search | SQLite FTS5 BM25 | Same tokenizer for per-context and global search |
| Passage store | SQLite | Exact source text, provenance, shared ordinal, and FTS5 index |
| Rank fusion | Custom Python RRF | Initial `k=60` |
| LLM access | Adapter layer (configurable OpenAI-compatible endpoint or local service) | Avoid vendor lock-in |
| JSON validation | Pydantic v2 | Strict types, retry on schema failure |
| Temporal logic | Python `datetime`, interval utilities | Pure functions and unit tests |
| Backend | FastAPI | Typed request/response models |
| Frontend | Streamlit (MVP) | Upgradeable to Next.js later, not required |
| Tests | pytest | Unit, integration, e2e, evaluation smoke tests |
| Configuration | `.env` + typed config | No secrets in git |
| Experiment tracking | Local JSON/CSV metrics | MLflow optional, not necessary initially |

**Embedding protocol:**

```python
embedding_model = SentenceTransformer("intfloat/multilingual-e5-base")
passage_vectors = embedding_model.encode(
    ["passage: " + text for text in passages],
    normalize_embeddings=True,
    convert_to_numpy=True,
)
query_vector = embedding_model.encode(
    ["query: " + query],
    normalize_embeddings=True,
    convert_to_numpy=True,
)
```

Using normalized embeddings with FAISS `IndexFlatIP` produces cosine-similarity rankings. Use passage-oriented E5 prefixes even for Indonesian/English text. All embedding vectors and indices must be rebuilt when the checkpoint, preprocessing, or prefix policy changes.

**Multilingual caveat:** BM25 is lexical and will underperform on Indonesian queries against English passages without query expansion/translation. Record query language; compare dense-only versus hybrid results for Indonesian; optionally introduce controlled query translation **as a separate experiment**, not a hidden default.

---

## 5. Retrieval Specification

### 5.1 Passage Store

The Passage Store looks up exact passage text, source, and stable IDs after ranking. SQLite persists the FTS5 BM25 index alongside passage text. FAISS rows and FTS5 row IDs use the same passage ordinals. Each immutable build publishes the SQLite file, FAISS file, ordinal map, and manifest together.

Minimum SQLite schema:

```sql
CREATE TABLE passages (
    passage_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    source_idx TEXT,
    source_url TEXT,
    content_hash TEXT NOT NULL,
    corpus_version TEXT NOT NULL
);
CREATE INDEX idx_passages_document_id ON passages(document_id);
```

### 5.2 Sparse retrieval (BM25)

- Index the same passages as the dense retriever.
- Use FTS5's `unicode61 remove_diacritics 0` tokenizer. Search for literal query terms with OR and break BM25 ties by passage ID.
- Return `[{ passage_id, bm25_score, bm25_rank }]`.

### 5.3 Dense retrieval (FAISS)

- Use the same E5 checkpoint for corpus and query embedding.
- Store an explicit `faiss_row_id -> passage_id` mapping; FAISS vector row positions are not automatically document IDs.
- Return `[{ passage_id, dense_score, dense_rank }]`.

### 5.4 Reciprocal Rank Fusion (RRF)

For a passage `d`:

\[
\operatorname{RRF}(d) = \sum_{r\in\{\text{BM25},\text{Dense}\}} \frac{1}{k+\operatorname{rank}_r(d)}
\]

- Default `k=60` (tunable on validation only).
- Passage absent from a list contributes `0` for that retriever.
- Combine ranks, not raw cosine/BM25 scores.
- Retrieve e.g. `top_n=30` from each retriever, fuse, then pass **Top-K=5** to extraction as initial defaults; vary in evaluation.
- Stable tie-break: fused score descending, then best original rank, then passage ID.
- Return `passage_id`, `rrf_score`, `bm25_rank`, `dense_rank`, `retrieval_rank`.

Retrieval ranking **does not prove** temporal correctness. That is evaluated downstream.

### 5.5 Retrieval strategies

| Mode | Candidate pool | Use |
|---|---|---|
| `closed_context` | Chunks from the current TimeQA row's supplied context | Primary paper benchmark |
| `corpus_rag` | Deduplicated allowed global contexts | Interactive demo with free-form questions |

Both must use the same downstream parser/extractor/reasoner to permit diagnosis. **Never publish one mode's scores as the other mode's scores.**

---

## 6. Query Parser — LLM to Structured JSON

### 6.1 Responsibility

Transform the **original question** into a structured query. The parser **must not answer the question** or invent dates absent from its text.

Example input:

> What position did Carl Eric Almgren hold in 1965?

Expected output (illustrative):

```json
{
  "subject": "Carl Eric Almgren",
  "relation": "position_held",
  "answer_type": "position",
  "temporal": {
    "operator": "AT",
    "start": "1965",
    "end": "1965",
    "precision": "year",
    "anchor_events": []
  }
}
```

### 6.2 Query JSON schema (logical)

| Field | Type | Allowed/meaning |
|---|---|---|
| `subject` | string/null | Main person/place/organization |
| `relation` | string | Canonical relation, e.g. `position_held`, `played_for`, `spouse`, `employer`, `located_in` |
| `answer_type` | string | Expected output type |
| `temporal.operator` | enum | `AT`, `BEFORE`, `AFTER`, `BETWEEN`, `BETWEEN_EVENTS`, `UNSPECIFIED` |
| `temporal.start` | string/null | ISO-like value at declared precision |
| `temporal.end` | string/null | ISO-like value at declared precision |
| `temporal.precision` | enum/null | `year`, `month`, `day`, `unknown` |
| `temporal.anchor_events` | list | Used for event-anchored conditions |

### 6.3 Parsing safeguards

- Request structured JSON output / JSON Schema when supported by the LLM provider.
- Validate with Pydantic; on error, retry **once** with error feedback, then return a typed failure.
- Normalize equivalent relation names with a mapping table; avoid strict unnormalized string equality.
- Keep raw query for retrieval and for display.
- Do **not** invent absolute dates for an event-anchor phrase such as “after leaving Real Madrid”. Preserve it as unresolved.
- For ambiguous phrases such as “before 2010”, annotate the intended semantics as an assumption and test them, rather than arbitrarily choosing full containment versus partial overlap.

Event-anchor example (advanced; requires supporting evidence not guaranteed by TimeQA):

```json
{
  "subject": "Cristiano Ronaldo",
  "relation": "played_for",
  "answer_type": "football_club",
  "temporal": {
    "operator": "BETWEEN_EVENTS",
    "start": null,
    "end": null,
    "precision": "unknown",
    "anchor_events": [
      {"event": "leaving Real Madrid", "role": "lower_bound", "inclusive": false},
      {"event": "joining Juventus", "role": "upper_bound", "inclusive": false}
    ]
  }
}
```

---

## 7. Temporal Fact Extractor — LLM to Grounded Facts

### 7.1 Responsibility

Extract *candidate* entity–relation–object facts, their time expressions/intervals, and exact supporting text **from Top-K passages**. Do **not** judge whether those facts satisfy the user's temporal constraint. That decision belongs to Python.

**Online MVP:** Run once on the batch of retrieved passages if they fit the LLM context window; otherwise split by passage and merge deduplicated facts. Extract only information supported by the provided passages and retain source IDs.

### 7.2 Extraction output example

Input passages (illustrative):

- `P001`: “Almgren served as Chief of the Defence Staff from 1961 to 1967.”
- `P002`: “He was Chief of the Army from 1969 to 1976.”

Output:

```json
{
  "facts": [
    {
      "fact_id": "F001",
      "source_id": "P001",
      "subject": "Carl Eric Almgren",
      "relation": "position_held",
      "object": "Chief of the Defence Staff",
      "temporal": {
        "kind": "INTERVAL",
        "start": "1961",
        "end": "1967",
        "precision": "year",
        "start_explicit": true,
        "end_explicit": true
      },
      "evidence_quote": "served as Chief of the Defence Staff from 1961 to 1967"
    },
    {
      "fact_id": "F002",
      "source_id": "P002",
      "subject": "Carl Eric Almgren",
      "relation": "position_held",
      "object": "Chief of the Army",
      "temporal": {
        "kind": "INTERVAL",
        "start": "1969",
        "end": "1976",
        "precision": "year",
        "start_explicit": true,
        "end_explicit": true
      },
      "evidence_quote": "Chief of the Army from 1969 to 1976"
    }
  ],
  "event_relations": []
}
```

### 7.3 Minimum fact schema

- `fact_id`, `source_id`: string identifiers.
- `subject`, `relation`, `object`: normalized fields (keep original text separately if needed).
- `temporal.kind`: `POINT`, `INTERVAL`, `DURATION`, `EVENT_RELATION`, `UNKNOWN`.
- `temporal.start`, `temporal.end`: nullable time values; **null means unknown**, never “ongoing forever” by default.
- `temporal.precision`: year/month/day/unknown.
- `temporal.start_explicit`, `temporal.end_explicit`: boolean where applicable.
- `evidence_quote`: exact source substring.
- Optional `event_relations`: `BEFORE`, `AFTER`, `MEETS`, etc., when explicitly inferable from source language.

**Do not require every fact to have both start and end.** For a passage saying “joined Juventus in 2018,” extract a **POINT** fact `joined(Juventus, 2018)`; do not transform it into a full `played_for` duration with an invented end year.

### 7.4 Grounding and validation

Perform all of the following before reasoning:

1. JSON Schema / Pydantic validation.
2. `source_id` exists in the returned Top-K passage set.
3. `evidence_quote` is a substring of that source text (normalize whitespace for matching, but preserve original quote).
4. Dates are syntactically valid and ordered when comparable.
5. Entity/relation values are canonicalized through controlled mappings; keep unresolved aliases marked uncertain.
6. Fact intervals are linked to the correct relation; detecting a date near a name is **not sufficient evidence** that the date bounds that relation.
7. Reject unsupported facts; retain rejected facts and validator reasons in debug logs without sending them as accepted evidence.

**Important limitation:** String-matching an evidence quote proves only that the words are present, not that the extraction is semantically faithful. Maintain an independently annotated sample to measure fact-level extraction accuracy.

---

## 8. Python Temporal Reasoning Engine

### 8.1 The engine's job

Input: validated `TemporalQuery` + validated `TemporalFact[]`.  
Output: classified candidate facts and one `EvidencePackage`.  
**No LLM calls, embedding operations, or generative scoring inside the reasoner.**

### 8.2 Processing stages

1. **Entity resolution:** match canonical person/place aliases; do not rely solely on exact raw strings.
2. **Relation matching:** match normalized predicates; do not assume `joined` and `played_for` are interchangeable without explicit inference rules.
3. **Time normalization:** parse year/month/day precision and interval boundaries.
4. **Anchor resolution (advanced):** convert event anchors into time constraints only where evidence supports an order or date; otherwise `UNKNOWN`.
5. **Temporal constraint evaluation:** implement precise operators.
6. **Three-valued classification:** `MATCH`, `MISMATCH`, or `UNKNOWN` (unknown is **not** mismatch).
7. **Candidate grouping:** group same answer object across sources; preserve citations, conflicts, and multiple valid answers.
8. **Evidence sufficiency:** return `SUPPORTED`, `NO_MATCH_SUPPORTED`, or `INSUFFICIENT_EVIDENCE`.

### 8.3 Operator semantics (must be explicit)

| Operator | Intended decision | Important detail |
|---|---|---|
| `AT` | Does fact hold at the target point or requested time period? | Treat month/year precision carefully; avoid assuming an entire boundary year. |
| `BEFORE` | Does fact meet chosen “before” semantics? | Specify fully-before vs at-least-partly-before; do not hide the choice. |
| `AFTER` | Analogous to BEFORE | Explicit boundary inclusivity. |
| `BETWEEN` | Interval overlap or containment | Choose interpretation according to question semantics / annotation policy. |
| `BETWEEN_EVENTS` | Does candidate lie strictly between two resolved event anchors? | May require multi-hop evidence; default MVP may return UNKNOWN. |

**Temporal truth is three-valued.** Missing end/start boundaries or coarse precision are **uncertainty**, not automatic match or mismatch.

**Granularity:** A textual interval `1961–1967` often lacks day-level precision. For a year **strictly inside** the interval (e.g. 1965), match can be confident. For a boundary year (e.g. 1967), without dates the fact may apply for only part of that year; return `UNKNOWN` if the question requires whole-year validity or precise-date certainty. Do not force a single answer if multiple roles can overlap.

### 8.4 Python example: conservative `AT` matcher

```python
from typing import Literal

TemporalStatus = Literal["MATCH", "MISMATCH", "UNKNOWN"]


def match_at_year(start_year: int | None,
                  end_year: int | None,
                  query_year: int) -> TemporalStatus:
    """Conservative year-granularity baseline, not complete interval algebra."""
    if start_year is not None and query_year < start_year:
        return "MISMATCH"
    if end_year is not None and query_year > end_year:
        return "MISMATCH"
    if start_year is None or end_year is None:
        return "UNKNOWN"
    if start_year == end_year == query_year:
        return "UNKNOWN"  # unknown coverage of that year
    if query_year in (start_year, end_year):
        return "UNKNOWN"  # boundary year may be partial
    return "MATCH"
```

For a source explicitly saying **the full year** is covered, or an exact date is available, a finer-grained matcher may yield `MATCH`. Unit tests must cover known boundary edge cases.

### 8.5 Example reasoning I/O

**Query input:**

```json
{
  "subject": "Carl Eric Almgren",
  "relation": "position_held",
  "answer_type": "position",
  "temporal": {"operator": "AT", "start": "1965", "end": "1965", "precision": "year", "anchor_events": []}
}
```

**Facts input:** The `F001` and `F002` facts from section 7.

**Output:**

```json
{
  "reasoning_status": "SUPPORTED",
  "matched_facts": [
    {
      "fact_id": "F001",
      "answer_candidate": "Chief of the Defence Staff",
      "temporal_status": "MATCH",
      "source_ids": ["P001"],
      "evidence_quotes": ["served as Chief of the Defence Staff from 1961 to 1967"]
    }
  ],
  "mismatched_facts": [
    {"fact_id": "F002", "temporal_status": "MISMATCH"}
  ],
  "unknown_facts": [],
  "warnings": []
}
```

### 8.6 Abstention vs no-answer

- `SUPPORTED`: At least one grounded, temporally compatible candidate; may be **multiple** answers.
- `NO_MATCH_SUPPORTED`: Strong enough evidence to establish no candidate can meet the constraint **within a demonstrably complete relevant record**. Be conservative; absence from Top-K alone does not prove nonexistence.
- `INSUFFICIENT_EVIDENCE`: Retrieval/extraction/temporal bounds do not justify a definite answer. This is the normal result when evidence is missing or ambiguous.

When insufficient, optionally retrieve more passages once (limited retry budget). Do not enter unbounded retrieval or LLM loops.

---

## 9. Answer Composition and Citation Policy

### 9.1 Preferred MVP mode: deterministic template

For `SUPPORTED`, generate an answer directly from selected candidate object(s), time range, and validated quotations. This keeps the core reasoning explainable and saves an LLM call.

Example:

> **Chief of the Defence Staff.** Based on the cited passage, Carl Eric Almgren held this position from 1961 to 1967, which includes 1965. [P001]

For `INSUFFICIENT_EVIDENCE`, say the evidence is inadequate rather than guessing. For `NO_MATCH_SUPPORTED`, distinguish a supported absence from insufficient evidence.

### 9.2 Optional LLM generation mode

If enabled, the LLM receives the original question and **only the validated EvidencePackage + supporting source passages**. It must not overwrite candidates, source IDs, or reasoning status. Reject responses that cite IDs outside the supplied set. Keep answer text and citations in structured response fields.

### 9.3 Public result contract

```json
{
  "question": "What position did Carl Eric Almgren hold in 1965?",
  "answer": "Chief of the Defence Staff",
  "status": "SUPPORTED",
  "answers": ["Chief of the Defence Staff"],
  "evidence": [
    {
      "passage_id": "P001",
      "quote": "served as Chief of the Defence Staff from 1961 to 1967",
      "temporal_match": "MATCH"
    }
  ],
  "retrieval_mode": "corpus_rag",
  "debug_trace_id": "<generated_request_id>"
}
```

---

## 10. API Design

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Service alive, index/model availability |
| `/api/v1/ask` | POST | Full online inference |
| `/api/v1/retrieve` | POST | Debug retriever + RRF rankings |
| `/api/v1/parse` | POST | Debug LLM parser JSON (development only) |
| `/api/v1/extract` | POST | Debug fact extractor (development only) |
| `/api/v1/reason` | POST | Run pure Python reasoner with supplied JSON |
| `/api/v1/benchmark/run` | POST / CLI preferred | Trigger evaluation on approved split |

Example `/api/v1/ask` request:

```json
{
  "question": "What position did Carl Eric Almgren hold in 1965?",
  "retrieval_mode": "corpus_rag",
  "top_k": 5,
  "include_debug": false
}
```

Production should disable debug endpoints and raw prompt/trace exposure by default. Expose model/index readiness in health checks; return structured error codes for invalid JSON, missing index, exhausted LLM quota, timeout, and insufficient evidence.

---

## 11. Project Directory Structure

```text
chronos/
├── README.md
├── CHRONOS_Architecture.md          # This file
├── .env.example
├── pyproject.toml
├── configs/
│   ├── default.yaml
│   └── experiments.yaml
├── data/
│   ├── raw/                         # TimeQA official files (usually gitignored)
│   ├── processed/                   # Normalized records and chunk manifest
│   └── eval/                        # Human-checked evaluation subsets
├── artifacts/
│   ├── faiss/
│   ├── bm25/
│   ├── passage_store/
│   └── manifests/
├── src/chronos/
│   ├── config.py
│   ├── data/
│   │   ├── load_timeqa.py
│   │   ├── preprocess.py
│   │   ├── chunking.py
│   │   └── build_indexes.py
│   ├── retrieval/
│   │   ├── embedder.py
│   │   ├── bm25_retriever.py
│   │   ├── faiss_retriever.py
│   │   ├── rrf.py
│   │   └── passage_store.py
│   ├── llm/
│   │   ├── client.py
│   │   ├── prompts.py
│   │   ├── query_parser.py
│   │   └── fact_extractor.py
│   ├── temporal/
│   │   ├── schemas.py
│   │   ├── normalize.py
│   │   ├── entity_linking.py
│   │   ├── intervals.py
│   │   ├── reasoner.py
│   │   └── evidence_validator.py
│   ├── answering/
│   │   ├── compose.py
│   │   └── schemas.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── benchmark.py
│   │   └── analysis.py
│   ├── pipeline.py                  # Coordinates all steps
│   └── api/
│       ├── main.py
│       ├── routes.py
│       └── schemas.py
├── app/
│   └── streamlit_app.py
├── scripts/
│   ├── inspect_dataset.py
│   ├── prepare_data.py
│   ├── build_indexes.py
│   ├── run_benchmark.py
│   └── smoke_test.py
├── tests/
│   ├── unit/
│   │   ├── test_rrf.py
│   │   ├── test_temporal_intervals.py
│   │   ├── test_schema_validation.py
│   │   └── test_evidence_validator.py
│   ├── integration/
│   │   ├── test_retrieval.py
│   │   └── test_pipeline_mock_llm.py
│   └── e2e/
│       └── test_api_smoke.py
└── reports/
    ├── metrics/
    └── error_analysis/
```

Keep generated indices, source data, logs with sensitive prompts, and secrets out of version control; use `.gitignore`.

---

## 12. Configuration Contract

```yaml
project:
  name: CHRONOS
  seed: 42
  language: multilingual

dataset:
  name: timeqa
  source: official
  benchmark_mode: closed_context   # closed_context | corpus_rag
  allowed_splits_for_index: [train, dev, test]  # corpus_rag ONLY; unlabeled context, no targets

chunking:
  chunk_tokens: 256
  overlap_tokens: 48
  preserve_sentence_boundaries: true

embedding:
  model: intfloat/multilingual-e5-base
  normalize: true
  query_prefix: "query: "
  passage_prefix: "passage: "

retrieval:
  bm25_candidates: 30
  dense_candidates: 30
  rrf_k: 60
  final_top_k: 5
  faiss_index_type: IndexFlatIP

llm:
  provider: configurable
  parser_model: configured_at_runtime
  extractor_model: configured_at_runtime
  composer_mode: template  # template | llm
  temperature: 0
  schema_retry_count: 1
  max_retrieval_retries: 1

temporal:
  unknown_policy: abstain
  require_grounded_evidence_quote: true
  preserve_time_precision: true

logging:
  store_debug_trace: true
  redact_credentials: true
```

**Implementation note:** `allowed_splits_for_index` is ignored in `closed_context`, since retrieval happens inside each row's given context. For `corpus_rag`, document explicitly that unlabeled test contexts in the index make it a benchmark-corpus setting. Config examples are **starting values**, not tuned optimum.

---

## 13. Evaluation and Experiments

### 13.1 Comparisons (ablations)

| Experiment ID | Retrieval | Parsing/extraction | Temporal decision | Answer |
|---|---|---|---|---|
| `E0_dense_rag` | Dense | None | None | LLM QA |
| `E1_hybrid_rag` | BM25 + Dense + RRF | None | None | Same LLM QA |
| `E2_llm_temporal` | Hybrid | LLM temporal extraction | LLM temporal judgment | Same answer policy |
| **`E3_chronos`** | **Hybrid** | **LLM Query Parser + LLM Fact Extractor** | **Python constraints** | **Template or fixed generator** |

**Primary comparison — `E1` vs `E3`.** Run both on the same `closed_context` questions and the same ranked Top-K passages. Use a fixed retrieval budget for both. Report the end-to-end difference in accuracy, abstentions, latency, and LLM cost.

**Secondary comparison — `E2` vs `E3`.** Reuse the validated parsed queries and extracted facts. Hold the answer composition and scoring rules fixed so the temporal decision is the variable under test. Pin model IDs, prompts, and decoding settings. Treat `E0` as an optional retrieval diagnostic.

### 13.2 Metrics

- **End-to-end QA.** Use the official TimeQA normalization and best-over-references EM and token F1 for one prediction per question. Freeze the rule for selecting a single benchmark prediction from multiple candidates. Document handling for empty targets and abstentions. Keep all supported candidates in the application output.
- **By difficulty:** EM/F1 for `easy` versus `hard`.
- **Uncertainty.** Report paired differences with 95% bootstrap confidence intervals, resampling by source page to account for questions sharing a source.
- **Retrieval:** Recall@K and MRR@K **only when reliable relevant-passage labels or manually curated evidence mappings are available**. Do not treat answer-string occurrence alone as perfect relevance gold.
- **LLM parser:** Field accuracy (subject, relation, operator, time) on a hand-labeled sample.
- **Fact extractor:** Fact triple correctness, interval boundary correctness, grounded quotation rate on a hand-labeled sample.
- **Temporal reasoner:** Unit-test accuracy / temporal constraint accuracy on synthetic and hand-checked facts.
- **Ops:** Average / p95 latency, LLM token usage, number of calls, abstention rate.

### 13.3 Evaluation splits and coverage

Use the official dev files to tune the system, check the scoring protocol, and estimate runtime and cost. Freeze configurations before running the primary comparison on every item in the official `test.easy` and `test.hard` files. Record the dataset revision, attempted and scored item counts, and failures by difficulty. Keep abstentions in the denominator and disclose any items whose runs remain incomplete.

Use a manually reviewed subset for component diagnostics. Cover `AT`, `BEFORE`, `AFTER`, `BETWEEN`, partial intervals, boundary years, no-answer, multiple answers, conflicting passages, and implicit event ordering. Publish the annotation rules and sample size.

### 13.4 Error taxonomy

`RETRIEVAL_MISS` · `PARSER_ERROR` · `EXTRACTION_ERROR` · `UNSUPPORTED_FACT` · `TIME_NORMALIZATION_ERROR` · `BOUNDARY_AMBIGUITY` · `REASONER_ERROR` · `MISSING_EVIDENCE` · `ANSWER_COMPOSITION_ERROR` · `SOURCE_CONFLICT`.

Every failed QA example should be attributable to one or more categories, with traceable passage IDs and intermediate JSON.

---

## 14. Implementation Milestones (Vibe-Coding Order)

### M0 — Repository and environment

**Tasks:** Scaffold package; setup FastAPI + Streamlit; config schema; structured logging; dependency lock; pytest CI.  
**Done when:** `pytest` passes and `/health` reports expected component status (including `not_ready` for absent indices).

### M1 — TimeQA Foundation and EDA

**Tasks:** Download official dataset; inspect schema; preserve splits; normalize empty targets; check duplicate contexts and length distributions; create source manifest.  
**Done when:** Each input record passes schema validation; split counts are reported; no answer labels leak into indexed documents.

### M2 — Offline Retrieval Artifacts

**Tasks:** Chunk contexts; build SQLite passage store; encode E5 passages; build FAISS and BM25 indices; persist versioned ID maps.  
**Done when:** Every indexed vector/term maps to a passage; fresh reload retrieves the same texts/IDs; duplicate passages are controlled.

### M3 — Hybrid Retrieval and RRF

**Tasks:** BM25 retrieval, dense retrieval, RRF, passage lookup; debug endpoint.  
**Done when:** Top-K passages return valid IDs/text/provenance; unit tests verify RRF and missing-list behavior.

### M4 — LLM Query Parser

**Tasks:** Prompt, schema, validation, retry policy; sample parsing tests.  
**Done when:** Structured queries are parseable and preserve dates/operator semantics; unsupported requests fail explicitly.

### M5 — LLM Temporal Fact Extraction

**Tasks:** Prompt, schema, ground quotes, source ID linkage, evidence validation, optional cache.  
**Done when:** No accepted fact has a nonexistent source ID or ungrounded quotation; unknown dates remain null.

### M6 — Python Temporal Reasoner

**Tasks:** Pure functions for `AT`, `BEFORE`, `AFTER`, `BETWEEN`; three-valued logic, ambiguity policy, multi-answer grouping, evidence package.  
**Done when:** All synthetic interval and boundary tests pass, including unknown endpoints. Add `BETWEEN_EVENTS` only with its own tests.

### M7 — End-to-End API and UI

**Tasks:** Orchestration, answer composer, source viewer, structured debug trace.  
**Done when:** A user can type a free-form question. CHRONOS searches the global TimeQA corpus and returns a grounded answer with inspectable evidence or an appropriate abstention.

### M8 — Evaluation and Research Report

**Tasks:** Run baselines/ablations; EM/F1 by Easy/Hard; manual component analysis; reproducibility report.  
**Done when:** The primary paired comparison covers the full official Easy and Hard test sets in `closed_context`. Save metrics, dataset revision, and configs, and classify failures for reproducibility.

---

## 15. Testing Scenarios and Acceptance Criteria

| Test case | Expected behavior |
|---|---|
| `AT 1965`, fact interval `1961–1967` | `MATCH` (interior year) |
| `AT 1950`, fact interval `1961–1967` | `MISMATCH` |
| `AT 1967`, year-precision boundary `1961–1967` | `UNKNOWN` if full-year certainty required |
| `AT 2015`, fact starts `2018`, end null | `MISMATCH` (known future start) |
| `AT 2015`, fact starts `2010`, end null | `UNKNOWN` |
| Missing passage ID | Reject extracted fact |
| Quote does not occur in passage | Reject/flag unsupported fact |
| Multiple simultaneous valid roles | Preserve multiple answers |
| Contradictory credible sources | Flag conflict; do not silently pick the highest RRF result |
| No fact found in Top-K | `INSUFFICIENT_EVIDENCE`, not automatic “did not happen” |
| Unsupported / unresolvable event anchor | `UNKNOWN` or abstain |
| RRF ranking tied | Deterministic tie-break |
| Indonesian query, English passage | Multilingual dense retrieval tested; BM25 limitations visible |
| Empty `targets` on evaluation | Evaluate as unanswerable under documented normalization |

### Global quality gates

- No test `targets` are visible during inference.
- No unsupported quote appears as accepted evidence.
- All final answers reference at least one valid source ID, except abstentions.
- No fabricated `valid_to` or falsely assumed `ongoing` intervals.
- Operator semantics and time precision are versioned and tested.
- LLM model IDs, prompts, index hashes, and corpus version are included in evaluation manifests.
- System can restart and reload persisted artifacts without re-embedding.

---

## 16. Guidance for AI Coding Assistants

These instructions should govern work performed from this document:

1. **Implement milestone by milestone.** Do not generate the entire platform in one uncontrolled change.
2. **Respect architecture boundaries.** LLM Query Parser returns JSON; LLM Fact Extractor returns grounded facts; **Python** alone decides temporal compatibility.
3. **Do not add implicit metadata filtering**, knowledge graphs, multi-agent orchestration, or BERT fine-tuning unless explicitly requested.
4. **Keep modules independently testable.** Use interfaces / dependency injection for LLM providers and retrieval stores.
5. **Build `closed_context` first** for debugability, then enable global `corpus_rag` mode.
6. **Create tests before claiming correctness** for any new temporal operator.
7. **Preserve evidence provenance** throughout retrieval, extraction, reasoning, and output.
8. **No fake confidence scores.** If probabilities are shown, define calibration and evaluation first.
9. **Prioritize reproducibility**: fixed seeds, pinned model revisions, index manifests, isolated validation/test protocols.
10. **Avoid silent assumptions.** If a source lacks a time boundary, return unknown rather than fill it from world knowledge.
11. **Expose intermediate debug information only in dev mode**; do not reveal credentials, full system prompts, or private secrets.
12. **Report completion as verified code/tests**, not as an assurance that a command would probably work.

### Suggested first implementation prompt

> Read `CHRONOS_Architecture.md` completely. Implement **Milestone M0 and M1 only**. Scaffold the Python package, configuration system, FastAPI health endpoint, unit test setup, and TimeQA loader/EDA script. Preserve `question`, `context`, `targets`, `idx`, `level` and official split labels. Produce a JSON dataset manifest and tests proving that `targets` are excluded from the retrieval-corpus transformation. Do not implement LLM calls, indexing, or UI beyond a health skeleton yet. At the end, report created files, commands executed, test results, and unresolved assumptions.

---

## 17. Design Decisions Log

| Decision | Status | Rationale |
|---|---|---|
| Primary dataset = TimeQA | Fixed | Task-specific temporal QA benchmark |
| LLM Query Parsing → Structured JSON | Fixed | Supports natural-language temporal constraints |
| Hybrid BM25 + Dense + RRF | Fixed | Combines lexical and semantic retrieval |
| Same E5 checkpoint offline/online | Fixed | Compatible vector space; prefixes differ by role |
| LLM extraction on Top-K passages | Fixed (MVP) | No per-chunk structured temporal metadata in primary QA records |
| Python deterministic temporal reasoning | Fixed | Central explainable NLP/logic contribution |
| No temporal metadata filter during retrieval | Fixed | User-selected simplified architecture |
| Passage Store retained | Fixed | Retrieve original source text by passage ID |
| Answer composer = template by default | Recommended | Avoid redundant generative dependency; LLM option later |
| `E1` vs `E3` on full official Easy and Hard tests in `closed_context` | Fixed | Primary paper benchmark with the same questions and Top-K passages |
| Free-form interactive demo in `corpus_rag` | Fixed | Users supply a question and CHRONOS searches TimeQA for evidence |
| `BETWEEN_EVENTS` comprehensive support | Later | Requires event-anchor evidence and extra test cases |
| Production web frontend | Later | Streamlit is enough for MVP |

---

## 18. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| TimeQA template patterns do not represent all free-form language | Additional manually checked paraphrase and event-anchor tests |
| Passage chunk splits time from relation | Sentence-aware chunking and tuned overlap; inspect retrieval misses |
| Wrong LLM extracted interval | Quote validation + manual extraction sample + conservative unknown handling |
| Mixed date precision (year/month/day) | Explicit time precision, partial-boundary uncertainty, unit tests |
| Dataset leakage through annotations | Test targets and answer-derived annotated facts never enter inference |
| Dense-only cross-lingual works better than BM25 | Compare retrievers by query language; optional separate translation experiment |
| Conflicting facts or multiple valid answers | Group sources, retain conflicts, multi-answer output |
| Cost/latency of two LLM calls | Batch extraction, cache on passage content hash + extraction prompt version, limit retries |
| Vendor/model changes | Provider adapter, pinned model ID, stored prompt/model versions |

---

## 19. References

1. Official TimeQA repository: <https://github.com/wenhuchen/Time-Sensitive-QA>
2. Public dataset mirror (record fields and split overview): <https://huggingface.co/datasets/hugosousa/TimeQA>
3. multilingual-e5-base model card and prefix protocol: <https://huggingface.co/intfloat/multilingual-e5-base>
4. FAISS project: <https://github.com/facebookresearch/faiss>
5. Sentence Transformers documentation: <https://www.sbert.net/>
6. Pydantic documentation: <https://docs.pydantic.dev/latest/>
7. FastAPI documentation: <https://fastapi.tiangolo.com/>

---

## 20. Definition of Done — CHRONOS MVP

CHRONOS MVP is complete when users can type a free-form question and the demo searches the global TimeQA corpus with BM25 + E5/FAISS + RRF. The pipeline uses a schema-validated query parser, grounded fact extractor, and Python temporal reasoner to return an answer with traceable passage citations or an evidence-based abstention. The pipeline must be covered by tests, and the paper must report the primary comparison against conventional hybrid RAG on the official Easy and Hard test sets in `closed_context`.

**Short architecture summary:**

`Offline: TimeQA → Preprocessing → Chunking → BM25 Index + E5 Embeddings/FAISS + Passage Store`

`Online: Query → (LLM Query Parser || BM25 + Dense + RRF) → Passage Lookup → LLM Fact Extraction → Evidence Validation → Python Temporal Reasoning → Answer + Evidence`
