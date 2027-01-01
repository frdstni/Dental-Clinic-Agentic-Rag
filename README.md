# Dental Clinic Agentic RAG

**A quality-focused, multi-stage Agentic Retrieval-Augmented Generation (RAG) system for dental clinic knowledge and general dentistry questions.**

Built with Python, LangGraph, OpenAI, and Qdrant, the project combines semantic document segmentation, query-aware retrieval, dense and sparse search, rank fusion, neural reranking, diversity-aware selection, and retrieval-quality assessment.

---

## Overview

### Online Jina v3 chat and comparison

Set `BM25_DOCUMENTS_DIRECTORY=clinic_docs` and add a [free Jina key](https://jina.ai/api-key/)
as `JINA_API_KEY` in the ignored `.env` file. Use a free OpenRouter chat model for
generation. When both the directory and Jina key are set, chat uses this profile
instead of the BM25-only profile below. It sends document sentences, queries and
reranking candidates to Jina. Use only approved, de-identified text.

Starting chat or the comparison automatically indexes sentences in a separate
Qdrant collection per corpus snapshot. Old collections are retained. Skip
`dental-rag-index` for this profile. It uses the older embedding configuration.
Stop chat before running the comparison to release the database lock.

```powershell
python -m dental_rag.evaluation.compare --report evaluation/reports/jina.json
```

The default `JINA_CHAT_STAGE=clinic` uses hybrid RRF with the clinic's existing
evidence checks applied to all candidates. Other choices are `hybrid_rrf`,
`hybrid_mmr`, `rerank`, and `mmr` (rerank then diversify). This setting takes
precedence over the legacy retrieval flags. Remove the Jina key to return to BM25.

Set `JINA_CHAT_STAGE=llm_mmr` to rank the filtered candidates with the configured
free OpenRouter chat model and then apply vector MMR. This mode replaces the
Jina rerank request. Jina still supplies embeddings. Each retrieval with two
or more candidates sends one extra request containing the query and passages.
Multi-part questions can trigger more than one retrieval. The ranking client
has a 25-second timeout and no automatic retries. It accepts only a complete
permutation of the candidate IDs. The blend uses 60% reciprocal LLM rank and
40% reciprocal retrieval rank, both computed as 2 / (1 + one-based rank).
These weights are provisional. Invalid output or a provider error leaves the
rule-based ordering in place.

If query embeddings are unavailable, `llm_mmr` applies the same LLM ranking
to BM25 candidates and uses indexed passage vectors for MMR. The comparison
CLI never enables LLM ranking implicitly, so chat settings do not spend extra
OpenRouter quota during benchmarks.

#### Adaptive reranking for a limited free quota

Set `JINA_CHAT_STAGE=adaptive_mmr` with a free OpenRouter chat model to
choose one ranker per retrieval before vector MMR. The router examines the
remaining candidates after evidence filtering and deduplication. If at least
two other candidates strictly beat the first hybrid hit in dense score or
in BM25 score, the free LLM ranks them. Otherwise Jina ranks them. Ties
do not count against the first hit. Fewer than two candidates skip ranking.
This heuristic can miss hard questions when both retrievers agree.

In chat, invalid LLM rankings and provider errors fall back to Jina.
An OpenRouter 429 pauses adaptive LLM ranking in that service instance until
the reported reset time, a numeric Retry-After interval, or 60 seconds when
neither is available. If Jina reranking also fails, the rules remain active.
When Jina query embeddings fail, adaptive chat uses BM25, rules and MMR
over indexed passage vectors. Intent routing and answer generation still
need chat quota.

Plan calls first, then use a separate report and a positive ceiling for
live evaluation. Planning may use Jina embeddings. It performs no remote
reranking or generation. Live evaluation also runs the Jina baselines.

```powershell
python -m dental_rag.evaluation.compare --suite --adaptive-max-calls 0 --report evaluation/reports/plan-new.json
python -m dental_rag.evaluation.compare --suite --adaptive-max-calls 2 --report evaluation/reports/adaptive-new.json
```

On the 78 development questions, 35 needed no ranker, 41 selected Jina,
and 2 selected the LLM (`options`, `appointment-data`). This would avoid
41 of 43 LLM ranking requests compared with `llm_mmr`. The first live LLM
request returned HTTP 429, so a complete adaptive quality score is pending.
With recorded Jina responses and a simulated daily limit, the chat fallback
attempted the LLM once, passed 78/78 retrieval checks and reproduced the
Jina + MMR baseline (MRR@5 0.971). No answers were generated.

#### Jina reranking and MMR

Set `JINA_CHAT_STAGE=mmr` to use the Jina neural reranker. The clinic, rule-based
ranking, reranker and MMR paths all request 2k hybrid candidates. For a
controlled comparison, compare `hybrid_rank` to `rerank` to measure Jina's
effect, then compare `rerank` to `mmr` to measure diversification.

The reranker checks explicit details, removes duplicate text and filters
redundant headings. It combines a retrieval prior (70%, 2 / (2 + zero-based
rank)) with the [Jina v3 relevance score](https://jina.ai/news/jina-reranker-v3-0-6b-listwise-reranker-for-sota-multilingual-retrieval/)
(30%, min-max scaled across this query's candidates). Equal or nearly equal
scores leave the prior unchanged. Original dense and sparse scores remain available
for acceptance. MMR normalizes the blended scores by the best result. It
retains the first hit, rewards coverage of new aspects such as distinct days
and penalizes vector similarity in proportion to already-covered content.
`JINA_MMR_LAMBDA=0.75` weights relevance. These weights are provisional.

In Jina reranking mode, if only reranking fails, chat retains hybrid results. If query embeddings
fail with an existing index, chat uses BM25 with rule-based ranking and
stored Jina vectors for MMR. HTTP 401, 402, 403 or 451 disables the failing
step until restart. Online benchmarks fail on provider errors. Both Jina
endpoints responded during the paired run below. Earlier attempts encountered
HTTP 451 and intermittent connection failures.

#### Paired online reranker comparison

The following command spends free quota. It sends the same filtered candidate
list to both providers once per eligible question, and reuses their rankings
to test MMR. It requires a free OpenRouter model and a Jina key. Use a new
report filename for each run. Results are saved after each completed question.

```powershell
python -m dental_rag.evaluation.paired --ids hours appointment-data multi rescheduling consult weekday-pair --report evaluation/reports/paired-new.json
```

Six selected answerable questions from the clinic evaluation files, k=5,
with a shared pool of up to ten hybrid hits per question. The raw rows use
the provider's order after shared filtering. The other rows include the
retrieval prior and heading penalty.

| Ordering | Recall@5 | MRR@5 | All evidence in top two |
|---|---:|---:|---:|
| Hybrid + rules | 1.000 | 0.806 | 4/6 |
| Hybrid + rules + MMR | 1.000 | 0.806 | 5/6 |
| Jina v3 raw | 1.000 | 0.889 | 5/6 |
| Jina v3 with original clipped blend | 1.000 | 0.806 | 4/6 |
| Jina v3 with original clipped blend + MMR | 1.000 | 0.806 | 5/6 |
| OpenRouter LLM raw | 1.000 | 1.000 | 6/6 |
| OpenRouter LLM with blend | 1.000 | 1.000 | 6/6 |
| OpenRouter LLM with blend + MMR | 1.000 | 1.000 | 6/6 |

Mean time per ranking request was 0.644 s for Jina and 15.647 s for
`nvidia/nemotron-3-ultra-550b-a55b:free` (six OpenRouter calls). These
times exclude candidate retrieval and answer generation. Both raw rankers
placed the requested registration details first for `appointment-data`.
The original Jina blend moved that passage to third. For `rescheduling`,
the raw Jina order placed the relevant passage third and the blend moved it
to second. MMR improved coverage for `weekday-pair` with rules alone.
This small sample tests evidence ordering only. It cannot establish answer
accuracy, abstention behavior or a general advantage for the LLM.

#### Online Jina ablation on the development suite

```powershell
python -m dental_rag.evaluation.compare --suite --report evaluation/reports/jina-suite-new.json
```

This run used Jina v3 online query embeddings, Qdrant passage vectors and
43 distinct Jina rerank responses. The same responses were reused to compare
scoring methods without additional API calls. The suite has 51 answerable
and 27 unsupported questions. Passes include correct abstentions. Recall,
MRR and top-two coverage use the answerable subset before the acceptance check.

| Stage | Retrieval passes | Recall@5 | MRR@5 | All evidence in top two |
|---|---:|---:|---:|---:|
| BM25 | 77/78 | 0.980 | 0.743 | 37/51 |
| Jina dense | 52/78 | 1.000 | 0.861 | 43/51 |
| Hybrid RRF | 76/78 | 1.000 | 0.943 | 46/51 |
| Hybrid + clinic evidence filter | 78/78 | 1.000 | 0.944 | 46/51 |
| Hybrid + rules | 78/78 | 1.000 | 0.967 | 48/51 |
| Hybrid + rules + MMR | 78/78 | 1.000 | 0.967 | 50/51 |
| Hybrid + rules + original Jina blend | 78/78 | 1.000 | 0.967 | 48/51 |
| Hybrid + rules + revised Jina blend | 78/78 | 1.000 | 0.971 | 50/51 |
| Hybrid + rules + revised Jina blend + MMR | 78/78 | 1.000 | 0.971 | 51/51 |

The original blend clipped 258 of 343 scores to zero because they were
negative. Per-query scaling moved the evidence for `appointment-data`
from third to second and also brought the second piece of evidence for
`double-intent` into the top two. MMR then moved the second requested day
in `weekday-pair` from third to second. The first result stayed fixed during
MMR. Scaling can amplify small differences, and a reciprocal rank blend
matched its aggregate metrics in this experiment. These results were used
for development. A fresh test set is needed to estimate generalization.

On the same six question IDs as the paired comparison, this separate run
scored 0.833 MRR@5 and 6/6 top-two coverage with revised Jina + MMR.
The LLM was only tested on the six paired questions. No answers were
generated in either ranking study.

#### Ranking with stored passage vectors

Run these comparisons with a matching Qdrant index. Both use BM25 candidates
and skip remote services, query embeddings and generation.

```powershell
python -m dental_rag.evaluation.compare --cached-only --suite
python -m dental_rag.evaluation.compare --cached-only --cases evaluation/holdout.json
```

The development suite uses 78 labeled questions against the private clinic
documents. Of these, 51 have supporting evidence. Pass counts include
correct abstentions. All three stages share Persian normalization and
evidence checks. Only the last stage uses cached Jina passage vectors.

| Stage | Retrieval passes | Recall@5 | MRR@5 | All evidence in top two |
|---|---:|---:|---:|---:|
| BM25 | 77/78 | 0.980 | 0.743 | 37/51 |
| BM25 + rule-based ranking | 78/78 | 1.000 | 0.962 | 47/51 |
| BM25 + rule-based ranking + MMR | 78/78 | 1.000 | 0.962 | 49/51 |

On the first run of 12 additional questions in `holdout.json`, MRR@5 rose
from 0.688 to 0.875 with ranking. MMR preserved that score. All three
passed 9/12. A time-of-day question was rejected and two unsupported
questions about deposits and walk-ins were accepted. The evidence rules
were subsequently revised using these failures. All three paths passed 12/12
on recheck. Treat that recheck as a regression test. These metrics measure
retrieval only. No answer generation was used for the cached comparison.
Add `--report <new-file.json>` to save per-question IDs and scores for the top
hits. No passage text, query text or raw vectors are included in these traces.

#### Historical online baseline before rank blending and MMR changes

Local clinic benchmark on 36 questions, with 23 answerable and 13 unanswerable.
All stages use identical sentences and k=5. The comparison reuses query vectors
and rankings, so timings do not represent end-to-end latency.

| Retrieval stage | Retrieval passes | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| BM25 | 36/36 | 1.000 | 0.733 |
| Jina v3 dense | 23/36 | 1.000 | 0.884 |
| Hybrid RRF | 35/36 | 1.000 | 0.971 |
| Hybrid RRF + MMR | 30/36 | 0.826 | 0.813 |
| Hybrid RRF + Jina reranking | 35/36 | 1.000 | 0.826 |
| Hybrid RRF + Jina reranking + MMR | 34/36 | 0.978 | 0.784 |
| Hybrid RRF + clinic evidence checks | 36/36 | 1.000 | 0.971 |

Recall measures evidence in the ranked list before acceptance. Dense retrieval
rejected 12 answerable queries at the default cutoff. The clinic variant was
added after inspecting a false acceptance for a missing phone number and was
retested on the same data. These are development results on private documents.

Add `--clinic-only --answer-ids hours multi` to compare BM25 and the default
clinic stage. This uses up to four logical OpenRouter calls. Answer-term checks
measure label inclusion only. Review factual accuracy separately.

For BM25 chat with online ranking, set `BM25_DOCUMENTS_DIRECTORY=clinic_docs`,
`CHAT_FREE_RERANK=true`, `OPENAI_BASE_URL=https://openrouter.ai/api/v1` and
an `OPENAI_CHAT_MODEL` ending in `:free`. With two or more candidates, each
retrieval sends the question and candidate texts to the chat provider for ranking.
This uses free quota. Invalid responses and API errors fall back to BM25 order.
With `MMR_ENABLED=true`, excess candidates are filtered using rank and token
Jaccard similarity. This path uses neither Qdrant nor the local cross-encoder.
Set `CHAT_FREE_RERANK=false` before switching to vector retrieval.

### Run the local clinic chat

From the repository root with Python 3.12, install with
`python -m pip install -e ".[ui]"`. Copy `.env.example` to `.env` and set
`OPENAI_API_KEY` there or in your environment.

Put UTF-8 `.txt` and `.md` clinic documents in `clinic_docs/` and run:

```text
dental-rag-index clinic_docs
dental-rag-chat
```

Open the local URL printed by Gradio. The chat answers clinic questions from
indexed documents and displays their filenames. For general dental questions,
it searches MedlinePlus and displays links to the health topics used as context.
Stop the chat before
running the index command again because embedded Qdrant is used by one process
at a time. For stores created before stable point IDs were introduced, set
`QDRANT_COLLECTION_NAME` to a fresh collection before reindexing.

The index command synchronizes the whole directory. After all files have been
indexed successfully, it removes obsolete clinic points for shortened, renamed
or deleted documents under that root. Other roots and unrecognized points
are left alone. An empty directory is rejected. A failed run may have updated
some documents before the failure. Fix the error and repeat the command.
Use a separate collection for each clinic. Keep `QDRANT_PATH` and the absolute
document location consistent between runs.

### Choose a retrieval mode

All three modes use the LangGraph chat workflow. Restart the chat after
changing the environment or updating documents.

| Mode | Configuration | Setup |
|---|---|---|
| Local BM25 | `BM25_DOCUMENTS_DIRECTORY=clinic_docs` | Reads text at startup and takes precedence over the vector modes |
| Dense | Leave the BM25 directory unset and use `HYBRID_ENABLED=false` | Run the index command first |
| Hybrid | Leave the BM25 directory unset and use `HYBRID_ENABLED=true` | Build a local BM25 index from the persisted semantic chunks at startup |

The hybrid path uses RRF to order results. Without a reranker, the quality
check looks for a dense score of at least 0.5 or a lexical score of at least
0.1. A configured reranker supplies its own score for the check. These
thresholds are heuristics. Validate them on questions from your clinic.
Set `HYDE_ENABLED=true` to retry weak dense or hybrid results once using
a generated search passage. This can incur additional API costs.

### Enable Redis conversation memory

Start the local Redis container with `docker compose up -d --wait redis`, then
set `REDIS_URL=redis://127.0.0.1:6379/0` in `.env` before launching the chat.
If port 6379 is unavailable, set `REDIS_PORT` to an available loopback port
and use the same port in `REDIS_URL`. For example, `REDIS_PORT=16380` pairs
with `REDIS_URL=redis://127.0.0.1:16380/0`.
Set `GRADIO_SERVER_PORT` to an available port if Gradio's default port range
is unavailable.
Redis retains the four most recent dental questions per chat to help interpret
follow-ups. The browser tab can reuse that context after a page reload or app
restart. Gradio still displays the current page's transcript separately.

Clear the chat to start a fresh conversation. Memory expires 24 hours after
the last dental question by default. Set `CHAT_MEMORY_TTL_SECONDS` to change
that interval. Docker keeps Redis data in a named volume.
If Redis is unreachable at startup, chat runs without memory until restarted.
With Redis active, `CHAT_INCLUDE_LAST_ANSWER=true` also sends up to 1,000
characters of the last visible assistant reply to the router for follow-up
questions. The reply is not stored in Redis. This option defaults to false.

Chat limits input to `CHAT_MAX_CHARS` characters (default 2,000) and masks
common email and phone patterns in user messages. Names, health details,
other identifiers and indexed document content may still reach model
providers. Keep patient records out of the document directory and chat.

Set `BM25_DOCUMENTS_DIRECTORY=clinic_docs` to build a local BM25 index when
`dental-rag-chat` starts. This mode reads the text and Markdown documents
directly and requires no embedding requests. The configured chat model
continues to classify questions and generate answers.

Dental Clinic Agentic RAG is a modular AI application that combines **multi-agent orchestration** with a retrieval pipeline designed to find relevant information from dental clinic documents.

An LLM-powered router classifies each incoming question and directs it to a specialized path:

- **Clinic Agent** — retrieves information from the clinic's own knowledge base, such as services, doctors, working hours, appointments, policies, and internal documents.
- **General Dental Agent** — delegates general dentistry questions to an interchangeable web-search provider.

Both paths converge on a shared answer-generation component. The answer generator is instructed to use the information collected by the selected agent, keeping responses grounded in retrieved context.

The project is designed around clear component boundaries, replaceable providers, and independently testable modules. It brings together document ingestion, semantic chunking, dense and sparse retrieval, result fusion, reranking, diversity selection, query processing, and graph-based agent orchestration.


## Retrieval Quality Engineering

**Retrieval quality is a core engineering focus of this project—not just a vector database lookup.** The RAG pipeline applies complementary retrieval and ranking techniques so that the answer-generation stage receives context selected for semantic relevance, lexical coverage, and diversity.

### Multi-stage retrieval strategy

| Stage | Technique | Quality contribution |
|---|---|---|
| **1. Document preparation** | Text normalization, sentence segmentation, embedding-based semantic chunking | Creates coherent, topic-aware passages instead of relying only on fixed character windows. |
| **2. Query understanding** | Query analysis, short-query expansion, long-query decomposition | Adapts retrieval to the shape of the user's question and can search across multiple query formulations. |
| **3. Semantic retrieval** | OpenAI embeddings + Qdrant | Finds passages that are semantically related even when they do not share the exact query wording. |
| **4. Lexical retrieval** | BM25 sparse search *(optional)* | Adds exact-term and keyword matching to complement semantic search. |
| **5. Rank fusion** | Reciprocal Rank Fusion (RRF) *(hybrid mode)* | Combines dense and sparse rankings into a unified candidate list without directly comparing their raw score scales. |
| **6. Neural reranking** | Sentence Transformers Cross-Encoder *(configurable)* | Re-scores query–passage pairs to improve the ordering of candidate context by relevance. |
| **7. Diversity selection** | Maximal Marginal Relevance (MMR) *(configurable)* | Balances query relevance with similarity between selected passages, helping reduce repetitive context. |
| **8. Quality assessment** | Retrieval quality checker | Evaluates the retrieved set against a configurable minimum score and reports a pass/fail result with a reason. |
| **9. Query refinement** | HyDE *(optional refinement path)* | Can generate a hypothetical dental document and use it for another retrieval attempt when the initial quality check fails. |

### Retrieval flow

```mermaid
flowchart TD
    Q[User Query] --> QP[Query Analysis and Processing]
    QP --> D[Dense Retrieval<br/>OpenAI Embeddings + Qdrant]
    QP --> S[Optional BM25 Retrieval]
    D --> F[Optional RRF Fusion]
    S --> F
    D -->|Dense-only mode| R[Candidate Results]
    F --> R
    R --> CE[Optional Cross-Encoder Reranking]
    CE --> M[Optional MMR Selection]
    M --> QC[Retrieval Quality Check]
    QC --> C[Selected Context for Answer Generation]
```

### What makes the retrieval stack valuable

- **Semantic + lexical coverage:** dense retrieval captures meaning, while BM25 can recover exact terminology and named entities.
- **Ranking at multiple levels:** RRF combines retrieval signals, then a Cross-Encoder can perform finer query-to-passage relevance scoring.
- **Less repetitive context:** MMR explicitly balances relevance and diversity when selecting passages for the final context.
- **Question-aware retrieval:** query processing can expand short questions or split longer questions into smaller retrieval units; duplicate result IDs are removed before returning the context.
- **Quality-aware operation:** the quality checker evaluates the strongest retrieved score against a configurable threshold (default: `0.5`). The optional `retrieve_with_refinement()` path can invoke HyDE and assess the refined retrieval results again.

**Configuration note:** dense retrieval is the base path. Hybrid retrieval is enabled when a `SparseIndex` is supplied to `create_rag_service()`. Cross-Encoder reranking and MMR are controlled by application settings. The default `ClinicAgent` uses `retrieve_with_quality()`; HyDE refinement is available through the separate `retrieve_with_refinement()` method and is not automatically triggered by the default agent workflow.


## Highlights

### Agentic RAG with LangGraph

- **LLM-based intent routing** between clinic-specific and general dentistry questions.
- **Specialized agents** with distinct responsibilities and retrieval strategies.
- **Conditional graph execution** using LangGraph's `StateGraph`.
- **Shared typed workflow state** passed between routing, retrieval, and answer-generation nodes.
- **Unified answer generation** from the context collected by the selected agent.

### Quality-Focused, Multi-Stage RAG Pipeline

- **Dense semantic retrieval** using OpenAI embeddings and Qdrant.
- **Sparse lexical retrieval** using BM25.
- **Hybrid retrieval** that combines dense and sparse rankings with Reciprocal Rank Fusion (RRF).
- **Cross-Encoder reranking** to refine the ordering of retrieved passages.
- **Maximal Marginal Relevance (MMR)** to balance relevance and result diversity.
- **Retrieval quality checks** that compare the strongest retrieved score with a configurable threshold and return an explicit quality result.
- **Optional HyDE refinement path** through `RagService.retrieve_with_refinement()` to attempt retrieval again when the initial quality check fails.

### Semantic Document Ingestion

- Text and Markdown document loading.
- Unicode normalization and whitespace cleanup.
- Sentence-level segmentation.
- **Embedding-based semantic chunking**, using cosine distance between adjacent sentence embeddings and a percentile-based breakpoint threshold.
- Metadata preservation, including source filename and chunk position.
- Vector embedding generation and storage in Qdrant.
- Optional in-memory BM25 index construction for hybrid retrieval.

### Query Understanding

- Query length analysis.
- Expansion of short queries into alternative retrieval-oriented formulations.
- Decomposition of longer queries into smaller sub-queries.
- Retrieval across processed queries with result de-duplication.

### Modular Engineering

- Protocol-based abstractions for LLMs, embeddings, vector stores, retrieval backends, query refiners, and web-search providers.
- Dependency injection and a centralized RAG service factory.
- Separate modules for domain models, ingestion, retrieval, reranking, query processing, agents, and application orchestration.
- Unit and integration test suites covering the major system components.

---

## Architecture

### Agent workflow

```mermaid
flowchart TD
    U[User Question] --> R[LLM Agent Router]

    R -->|Clinic-specific| C[Clinic Agent]
    R -->|General dentistry| G[General Dental Agent]

    C --> RP[Clinic RAG Service]
    RP --> QP[Query Processing]
    QP --> RET[Configurable Retrieval]
    RET --> DR[Dense Retrieval<br/>OpenAI Embeddings + Qdrant]
    RET -->|when a sparse index is supplied| SR[Optional Sparse Retrieval<br/>BM25]
    DR -->|hybrid disabled| DENSE[Dense-only results]
    DR -->|hybrid enabled| FU[Reciprocal Rank Fusion]
    SR --> FU
    DENSE --> RR[Optional Cross-Encoder Reranking]
    FU --> RR
    RR --> MMR[Optional MMR Selection]
    MMR --> QC[Retrieval Quality Check]
    QC --> CTX[Retrieved Clinic Context]

    G --> WS[Pluggable Web Search Provider]
    WS --> WCTX[Web Search Results]

    CTX --> A[Shared Answer Generator]
    WCTX --> A
    A --> LLM[OpenAI Chat Model]
    LLM --> OUT[Grounded Answer]
```

The retrieval pipeline is configurable: dense retrieval is the base path; hybrid retrieval adds BM25 and Reciprocal Rank Fusion when a sparse index is supplied. Cross-Encoder reranking and MMR are controlled through application settings. The default `ClinicAgent` calls `RagService.retrieve_with_quality()`. HyDE refinement is available as a separate quality-aware path through `RagService.retrieve_with_refinement()`; it is not automatically invoked by the default agent workflow.

### Document ingestion flow

```mermaid
flowchart TD
    DOC[Text / Markdown Document] --> LOAD[Document Loader]
    LOAD --> CLEAN[Text Normalization]
    CLEAN --> SENT[Sentence Segmentation]
    SENT --> EMB1[Sentence Embeddings]
    EMB1 --> SEM[Semantic Chunking]
    SEM --> EMB2[Chunk Embeddings]
    EMB2 --> QD[Qdrant Vector Store]
    SEM --> BM[Optional BM25 Index]
```

Semantic chunking compares embeddings of adjacent sentences. Large semantic distance changes are used as candidate boundaries, with the configured percentile determining the breakpoint threshold.

---

## Core Components

| Component | Responsibility | Main technologies |
|---|---|---|
| Agent Router | Classifies a question and selects the appropriate agent path | OpenAI LLM |
| Clinic Agent | Retrieves clinic-specific context | RAG Service |
| General Dental Agent | Retrieves general dentistry information through an injected provider | `WebSearchProvider` interface |
| Agent Workflow | Connects routing, conditional branches, and answer generation | LangGraph |
| Ingestion Pipeline | Loads, chunks, embeds, and indexes source documents | OpenAI Embeddings, Qdrant, BM25 |
| Semantic Chunker | Creates context-aware chunks from sentence embeddings | Cosine similarity and percentile thresholding |
| Dense Retriever | Finds semantically similar passages | OpenAI Embeddings, Qdrant |
| Sparse Retriever | Finds lexical matches | BM25 |
| Hybrid Retriever | Fuses dense and sparse rankings | Reciprocal Rank Fusion |
| Reranker | Reorders retrieved passages by query-document relevance | Sentence Transformers Cross-Encoder |
| MMR Selector | Selects relevant and diverse passages | Maximal Marginal Relevance |
| Query Pipeline | Analyzes, expands, and decomposes queries | Custom query-processing modules |
| HyDE Refiner | Generates a hypothetical dental document for optional query refinement when retrieval quality is insufficient | OpenAI LLM |
| Answer Generator | Produces a response from the gathered context | OpenAI LLM |

---

## Technology Stack

| Technology | Usage |
|---|---|
| **Python 3.12** | Core application language |
| **LangGraph** | Stateful, conditional agent workflow orchestration |
| **OpenAI API** | Chat completions and text embeddings |
| **Qdrant** | Vector storage and similarity search |
| **rank-bm25** | Sparse lexical retrieval |
| **Sentence Transformers** | Cross-Encoder reranking |
| **Transformers** | Model infrastructure used by the reranking stack |
| **pytest** | Unit and integration testing |
| **Ruff** | Linting and code-quality checks |
| **mypy** | Static type checking |

---

## Project Structure

```text
.
├── src/
│   └── dental_rag/
│       ├── agent/                 # Router, specialized agents, graph nodes and workflow
│       ├── application/           # RAG service, application models and dependency factory
│       ├── config/                # Application settings
│       ├── domain/                # Core document and chunk models
│       ├── embeddings/            # Embedding abstractions and OpenAI implementation
│       ├── ingestion/             # Loading, preprocessing, chunking and sparse indexing
│       ├── llm/                   # LLM abstraction and OpenAI implementation
│       ├── query_processing/      # Query analysis, expansion, decomposition and HyDE
│       ├── reranking/             # Cross-Encoder reranking
│       ├── retrieval/             # Dense, sparse, hybrid, RRF, MMR and quality checks
│       ├── vector_store/          # Vector-store abstraction and Qdrant implementation
│       └── web_search/            # Web-search provider contract and result model
├── tests/
│   ├── unit/                      # Component-level tests
│   └── integration/               # Ingestion, Qdrant and retrieval-flow tests
├── qdrant_data/                   # Local Qdrant persistence directory
└── pyproject.toml                 # Package metadata and development configuration
```

---

## Getting Started

### Requirements

- Python **3.12**
- An OpenAI API key
- A local environment with permission to create the Qdrant persistence directory

### 1. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. Install the project

```bash
python -m pip install --upgrade pip
pip install -e ".[dev,ui]"
```

### 3. Configure the OpenAI client

The OpenAI API key is read from the project settings object. Set it before creating the LLM or embedding clients:

```python
import os

from dental_rag.config.settings import settings

settings.openai_api_key = os.environ["OPENAI_API_KEY"]
```

The main model settings are:

| Setting | Default | Purpose |
|---|---|---|
| `openai_chat_model` | `gpt-4.1-mini` | Chat model used for routing, refinement, and answer generation |
| `openai_embedding_model` | `text-embedding-3-small` | Embedding model used for semantic retrieval and chunking |
| `qdrant_collection_name` | `dental_clinic` | Qdrant collection used by the application |
| `reranker_enabled` | `True` | Enables Cross-Encoder reranking in the factory-configured pipeline |
| `reranker_model_name` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-Encoder model identifier |
| `mmr_enabled` | `True` | Enables MMR selection in the factory-configured pipeline |
| `mmr_lambda` | `0.5` | Relevance/diversity balance for MMR |

---

## Usage

### Build a RAG service

The application factory assembles the LLM, embedding model, Qdrant vector store, query pipeline, quality checker, and configurable retrieval components. To enable hybrid retrieval, pass the in-memory `SparseIndex` built during ingestion with `create_rag_service(sparse_index=...)`.

```python
from dental_rag.application.factory import create_rag_service

rag_service = create_rag_service()

context = rag_service.retrieve_with_quality(
    query="What dental implant services are available?",
    limit=5,
)

for result in context.results:
    print(result.payload.get("content", ""))

print("Retrieval quality:", context.quality.passed)
```

### Ingest a clinic document

The ingestion components can be composed to load, normalize, semantically chunk, embed, and store a text document.

```python
from dental_rag.config.settings import settings
from dental_rag.embeddings.openai_embedding import OpenAIEmbeddingModel
from dental_rag.ingestion.loader import load_text_document
from dental_rag.ingestion.pipeline import IngestionPipeline
from dental_rag.ingestion.preprocessing import preprocess_document
from dental_rag.ingestion.semantic_chunker import SemanticChunker
from dental_rag.vector_store.qdrant_store import QdrantVectorStore

embedding_model = OpenAIEmbeddingModel()
vector_store = QdrantVectorStore(
    collection_name=settings.qdrant_collection_name,
    path=settings.qdrant_path,
)

# text-embedding-3-small uses 1536 dimensions by default.
if not vector_store.client.collection_exists(vector_store.collection_name):
    vector_store.create_collection(vector_size=1536)

document = preprocess_document(
    load_text_document("clinic_docs/hours.txt")
)

ingestion_pipeline = IngestionPipeline(
    chunker=SemanticChunker(
        embedding_model=embedding_model,
        breakpoint_percentile=90,
    ),
    embedding_model=embedding_model,
    vector_store=vector_store,
)

chunks = ingestion_pipeline.run(document)
vector_store.client.close()
print(f"Indexed {len(chunks)} semantic chunks")
```

The built-in loader currently accepts `.txt` and `.md` files. The `IngestionPipeline` can also receive a `SparseIndexBuilder` to construct an in-memory BM25 index from the same chunks for hybrid retrieval. The resulting index is available as `ingestion_pipeline.sparse_index` and can be passed to `create_rag_service(sparse_index=...)`.

### Run the Agentic workflow

The graph is assembled from injectable components. The general-dentistry path accepts any implementation of the `WebSearchProvider` protocol, allowing a search integration to be selected independently of the agent workflow.

```python
from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.clinic import ClinicAgent
from dental_rag.agent.general_dental import GeneralDentalAgent
from dental_rag.agent.nodes import AgentNodes
from dental_rag.agent.router import AgentRouter
from dental_rag.agent.workflow import create_agent_graph
from dental_rag.application.factory import create_rag_service
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.web_search.medlineplus import MedlinePlusSearch

llm = OpenAILLM()
rag_service = create_rag_service()

nodes = AgentNodes(
    router=AgentRouter(llm=llm),
    clinic_agent=ClinicAgent(rag_service=rag_service),
    general_dental_agent=GeneralDentalAgent(
        search_provider=MedlinePlusSearch(llm),
    ),
    answer_generator=AnswerGenerator(llm=llm),
)

agent = create_agent_graph(nodes)

result = agent.invoke(
    {"query": "What are the clinic's working hours?"}
)

print(result["answer"])
```

An alternative provider should implement `WebSearchProvider.search(query, limit)` and return `WebSearchResult` objects. Populate the Qdrant collection before running this example.

---

## Evaluate clinic retrieval

From the repository root, run the 24 Persian cases against the synthetic sample
or a matching local clinic directory. The default BM25 run is offline even
when credentials and hybrid retrieval are configured. Use a new report filename
for each run. Reinstall the editable package to use the `dental-rag-evaluate`
entry point, or run the module directly.

```powershell
python -m dental_rag.evaluation --documents evaluation/sample --strict
python -m dental_rag.evaluation --documents clinic_docs -k 5 --report evaluation/reports/local.json
```

Use `--cases path/to/cases.json` to supply a different benchmark. Each case
has a unique ID, a question and a list of required evidence. Each evidence
item identifies a filename and a phrase in a relevant chunk. Use distinct
filenames across subdirectories. Set `evidence` to an empty list when the
documents cannot answer the question. Adapt labels to the actual documents
before comparing systems. The sample is fictional. For a separate check on
new phrasing and missing details in the local clinic documents, run
`python -m dental_rag.evaluation --cases evaluation/additional.json`.

### Reading the report

- For answerable cases, precision@k counts relevant chunks divided by k,
  recall@k counts distinct required evidence found divided by required evidence,
  and MRR@k uses the reciprocal rank of the first relevant chunk, or zero
  for a miss. The report averages each metric across answerable cases.
  These are ranking metrics measured before the quality gate.
- False accepts and false rejects measure the gate on unanswerable and
  answerable cases respectively. A positive case passes when the gate accepts
  and all evidence is present in the first k results. A negative case passes
  when the gate rejects. With query expansion, only the first k merged
  results are evaluated. `--strict` returns exit code 1 on any failed case.
- Mean and nearest-rank p95 retrieval times exclude startup and answer
  generation. The report includes failure IDs, filenames and ranks.
  Reports in `evaluation/reports/` are ignored by Git.

### Optional live evaluation

These options can incur API charges and send content to the configured provider.
Use only approved, de-identified data. The evaluator bypasses the chat router,
Redis, chat input masking and web search.

- Stop the chat before selecting `--mode dense` or `--mode hybrid`. Both
  use the configured Qdrant collection, embedding API and configured reranking,
  MMR and HyDE options. The mode overrides the usual BM25 and hybrid flags.
  The `--documents` argument applies only to BM25.
- Add `--generate` to call the answer model on accepted, answerable cases.
  The answer term pass rate counts scored cases whose generated answer contains
  every required term. Rejections count as failures. The report lists provider
  errors and skipped generations separately. Retrieval metrics remain available
  if a model access, quota or connection error stops generation.
  Matching normalizes Persian digits, letter variants, punctuation
  and half-spaces. This lexical check cannot detect contradictions or verify
  factual accuracy. Inspect answers separately before drawing clinical conclusions.
- Supply `--rates INPUT OUTPUT EMBED` with the three model prices in USD
  per million tokens. Costs use reported prompt, completion and embedding tokens.
  Live estimates are null if prices or usage are missing. Estimates exclude
  indexing, hidden retries, discounts and local compute.

## Testing

The unit and integration suites use temporary storage and test doubles for remote services.

Coverage areas include:

- Agent routing and LangGraph workflow execution.
- Answer generation and specialized agent behavior.
- Query analysis, expansion, decomposition, and HyDE refinement.
- Semantic chunking and document ingestion.
- Dense, sparse, and hybrid retrieval.
- Reciprocal Rank Fusion, Cross-Encoder reranking, and MMR selection.
- Retrieval quality checks and RAG service behavior.
- Qdrant vector-store operations.

Run the complete test suite:

```bash
pytest
```

Run unit or integration tests separately:

```bash
pytest tests/unit
pytest tests/integration
```

Run code-quality checks:

```bash
ruff check src tests
mypy src
```

---

## Design Principles

- **Separation of concerns:** ingestion, retrieval, orchestration, and answer generation are independent modules.
- **Composable architecture:** core services are assembled through factories and dependency injection.
- **Replaceable integrations:** protocols keep provider-specific implementations outside core business logic.
- **Retrieval quality:** multiple retrieval and ranking strategies can be combined to improve relevance and context diversity.
- **Testability:** components expose focused interfaces and are covered by isolated unit tests as well as integration tests.

## Responsible Use

This project is an AI engineering demonstration for information retrieval and question answering in a dental domain. It is not a diagnostic system and should not replace assessment or treatment decisions made by qualified dental professionals.

---

## Skills Demonstrated

`Agentic RAG` · `Multi-Agent Systems` · `LangGraph` · `LLM Orchestration` · `Semantic Search` · `Hybrid Retrieval` · `Dense Retrieval` · `Sparse Retrieval` · `BM25` · `Reciprocal Rank Fusion` · `Semantic Chunking` · `Cross-Encoder Reranking` · `MMR` · `HyDE` · `Qdrant` · `OpenAI API` · `Python` · `pytest` · `Dependency Injection` · `Modular Architecture`
