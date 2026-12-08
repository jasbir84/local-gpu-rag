# local-gpu-rag

A fully local, open-source RAG (retrieval-augmented generation) system for learning about **NVIDIA and AMD GPU architectures**. It ingests the vendors' official architecture whitepapers, then lets you ask questions or compare the two companies side by side, with page-level citations.

Everything runs on a laptop. There are no cloud services and no API keys: the object store, vector database, LLM, embeddings and reranker all run locally. It was built and tested on an Apple Silicon MacBook (M1, 16 GB).

![stack](https://img.shields.io/badge/LLM-Ollama%20qwen2.5%207B-blue) ![stack](https://img.shields.io/badge/vectors-Qdrant-red) ![stack](https://img.shields.io/badge/storage-SeaweedFS%20(S3)-green) ![stack](https://img.shields.io/badge/UI-Streamlit-orange)

## What it does

- **Ask** questions about either vendor's GPUs, optionally filtered by vendor or by data center vs consumer.
- **Compare** NVIDIA and AMD on a topic. The system retrieves from each vendor separately, so both sides are always represented, then writes NVIDIA / AMD / key-differences table / takeaway.
- **Cite** every claim with the source document and page, with a link that opens the PDF at that page.
- **Route** questions that name a product (A100, RTX 4090, MI300X…) to that product's documents, so the larger whitepapers don't crowd out the smaller ones.
- **Guard** the pipeline: prompt-injection blocking, PII masking, refusal when the documents don't contain the answer, an optional grounding check, and an audit log of every question.

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Vendor sources (one-time download)"]
        NV["nvidia.com<br/>whitepaper PDFs"]
        AMD["amd.com · gpuopen.com<br/>whitepaper PDFs"]
        ROCM["rocm.docs.amd.com<br/>microarchitecture pages"]
    end

    subgraph Ingestion["Ingestion pipeline (python -m rag.ingest)"]
        LOAD["load_corpus.py<br/>manifest.json → download"]
        PARSE["Docling<br/>PDF/HTML → markdown<br/>tables + page numbers"]
        CHUNK["Chunker<br/>heading sections → chunks"]
        EMBED["Embeddings<br/>bge-m3 dense + BM25 sparse"]
    end

    subgraph Storage["Storage (Docker)"]
        S3[("SeaweedFS<br/>S3 bucket<br/>files + .meta.json")]
        QD[("Qdrant<br/>chunks, vectors,<br/>vendor/arch metadata")]
        PG[("Postgres<br/>sections, documents,<br/>audit log")]
    end

    subgraph Query["Query pipeline (rag/query.py)"]
        GUARD["Input guard<br/>injection check, PII mask"]
        REWRITE["Rewrite follow-ups"]
        ROUTE["Architecture routing<br/>+ vendor/segment filters"]
        SEARCH["Hybrid search<br/>dense + BM25, RRF fusion"]
        RERANK["Rerank<br/>bge-reranker-v2-m3"]
        GEN["LLM answer<br/>qwen2.5 7B via Ollama<br/>with [n] citations"]
        OUT["Output guard<br/>PII mask, grounding check"]
    end

    UI["Streamlit UI :8501"]
    API["FastAPI :8000<br/>/ask · /compare"]

    NV & AMD & ROCM --> LOAD --> S3
    S3 --> PARSE --> CHUNK --> EMBED
    EMBED --> QD
    CHUNK --> PG

    UI & API --> GUARD --> REWRITE --> ROUTE --> SEARCH
    SEARCH <--> QD
    SEARCH --> RERANK
    RERANK <-->|"expand to full section"| PG
    RERANK --> GEN --> OUT
    OUT -->|"audit"| PG
    OUT --> UI & API
```

### Components

| Layer | Tool | Role |
|---|---|---|
| Object store | [SeaweedFS](https://github.com/seaweedfs/seaweedfs) (S3 API) | Holds source files plus a `.meta.json` sidecar per file with vendor, architecture, segment, year and access groups. Any S3 client works, so the code ports to AWS S3 unchanged. |
| Parser | [Docling](https://github.com/docling-project/docling) | Converts PDFs and HTML to markdown, keeping headings and spec tables. Exports page by page so every chunk knows its page number. OCR is off because the whitepapers contain real text. |
| Chunking | `rag/chunking.py` | Two levels. **Sections** (up to 3,000 chars) follow the document's headings and are what the LLM reads. **Chunks** (up to 1,000 chars, 150 overlap) are what search matches. Each chunk is prefixed with vendor, architecture and heading path, e.g. `[AMD CDNA 3 \| … > Matrix Cores]`. |
| Embeddings | [bge-m3](https://huggingface.co/BAAI/bge-m3) via Ollama + BM25 via [fastembed](https://github.com/qdrant/fastembed) | Dense vectors capture meaning. Sparse BM25 vectors catch exact terms such as `MI300X`, `FP8` or `NVLink`. |
| Vector store | [Qdrant](https://qdrant.tech) | Stores both vector types per chunk with keyword-indexed metadata (`vendor`, `architecture`, `segment`, `acl_groups`). Runs both searches and fuses them with Reciprocal Rank Fusion. |
| Reranker | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Cross-encoder that scores the top 24 candidates against the question. Scores below 0.05 are dropped, and if nothing is left the assistant refuses. |
| Sections + audit | Postgres 16 | Full section text (for parent expansion), document metadata and the audit log. |
| LLM | [qwen2.5:7b-instruct](https://ollama.com/library/qwen2.5) via [Ollama](https://ollama.com) | Writes the answer from the retrieved sections only. Runs on the Mac GPU through Metal. The context window is capped at 8K tokens to fit in 16 GB. |
| Guardrails | [Presidio](https://github.com/microsoft/presidio) + rules + LLM judge | Blocks prompt-injection patterns, masks emails, phones and similar identifiers, and optionally scores how well the answer is supported by the sources. |
| Interfaces | Streamlit, FastAPI | UI for chatting, comparing, browsing the library and inspecting retrieval. REST API with `/ask` and `/compare`. |

### How a question is answered

1. **Input guard.** Regex checks block prompt-injection attempts. Presidio masks PII before anything is embedded, sent to the model or logged.
2. **Rewrite.** Follow-up questions ("what about AMD?") are rewritten into standalone search queries using the chat history.
3. **Route.** Product and architecture names in the question are matched against an alias table (`V100`, `RTX 3090`, `MI250X`, `CDNA 3`…). Search is then limited to those documents. If several are named, each gets its share of results. If routing finds nothing relevant, search falls back to the whole corpus.
4. **Hybrid search.** Qdrant runs dense and BM25 search with the metadata filters (and access groups) applied inside the query, then fuses the results.
5. **Rerank and expand.** The cross-encoder rescores candidates. The best chunk per section is kept, then expanded to the full section text from Postgres so the LLM sees complete context.
6. **Generate.** The LLM answers from numbered sections and cites them as `[n]`. In Compare mode, steps 3–5 run once per vendor and the prompt requires the NVIDIA / AMD / differences structure.
7. **Output guard and audit.** PII is masked in the answer, answers without citations are flagged, the optional grounding check scores support, and everything is written to the audit log.

### Design choices

| Decision | Why |
|---|---|
| Two-level chunks | Small chunks match precisely. Full sections give the LLM enough context to explain. |
| Hybrid search | GPU docs are full of exact identifiers that pure semantic search misses. |
| Architecture routing | The A100 whitepaper (82 pages) dominated searches about Volta (58 pages) before routing was added. |
| Per-vendor retrieval for Compare | A single search often returns only one vendor, so comparisons would be one-sided. |
| Filters inside the vector query | Access and vendor filters are applied before ranking, never after generation. |
| SeaweedFS instead of MinIO | MinIO stopped publishing free container images. SeaweedFS has an S3 API and an Apache 2.0 license. |

## The corpus

19 official documents from NVIDIA and AMD, listed in [`corpus/manifest.json`](corpus/manifest.json):

| | Data center | Consumer |
|---|---|---|
| **NVIDIA** | Fermi (2009), Kepler GK110 (2012), Pascal P100 (2016), Volta V100 (2017), Ampere A100 (2020) | Pascal GTX 1080 (2016), Turing (2018), Ampere GA102 (2020), Ada Lovelace (2022), Blackwell RTX (2025) |
| **AMD** | CDNA / MI100 (2020), CDNA 2 / MI200 (2021), CDNA 3 / MI300 (2023), CDNA 4 / MI350 (2025), each with a whitepaper and a ROCm microarchitecture page | RDNA (2019) |

The PDFs are **not included in this repository**; they belong to their publishers. `scripts/load_corpus.py` downloads them from the vendors' sites.

**Gaps:** NVIDIA's Hopper (H100) and data-center Blackwell (B200) whitepapers require registration, so they can't be downloaded by script. You can add them through the UI. AMD hasn't published architecture whitepapers for RDNA 2–4.

## Quick start

Requirements: Apple Silicon Mac with 16 GB RAM or more (Linux with a GPU should also work), Docker, [Ollama](https://ollama.com), [uv](https://github.com/astral-sh/uv), about 15 GB of disk.

```bash
git clone https://github.com/jasbir84/local-gpu-rag.git
cd local-gpu-rag

ollama pull qwen2.5:7b-instruct && ollama pull bge-m3

python3 scripts/init_env.py                 # creates .env with random secrets
docker compose up -d                        # SeaweedFS, Qdrant, Postgres

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -c constraints.txt -r requirements.txt

.venv/bin/python scripts/load_corpus.py     # download the 19 documents
.venv/bin/python -m rag.ingest              # index them (~15 min on an M1)
.venv/bin/python scripts/test_scenarios.py  # 21 retrieval/guardrail checks

./start.sh                                  # UI at http://localhost:8501
```

The full setup, a guided learning path, configuration and troubleshooting are in **[RUNBOOK.md](RUNBOOK.md)**.

**Performance note.** On a 16 GB Mac, set Docker Desktop's memory to about 3 GB (Settings → Resources). The default 8 GB makes macOS swap, and generation drops from about 20 to 2–5 tokens per second.

## Security

- **No secrets in the repository.** Credentials are generated into a git-ignored `.env` by `scripts/init_env.py`, and `config/s3.json` is rendered from it. There are no fallback passwords in the code.
- **Localhost only.** Every service binds to `127.0.0.1`.
- **No data leaves the machine** after the one-time model and document downloads.
- **Access control is wired in but simplified.** Chunks carry `acl_groups` and every search filters by the caller's groups, but identity comes from request headers. Put real authentication (e.g. OIDC via Keycloak) in front before sharing the service.

## Project layout

```
├── README.md · RUNBOOK.md
├── start.sh                one-command start
├── docker-compose.yml      SeaweedFS, Qdrant, Postgres
├── .env.example            configuration template (real .env is generated, git-ignored)
├── corpus/manifest.json    document list with vendor metadata and source URLs
├── rag/
│   ├── config.py           settings, loads .env
│   ├── chunking.py         heading-based sections, chunks, page tracking
│   ├── ingest.py           S3 → Docling → chunks → embeddings → Qdrant + Postgres
│   ├── retrieve.py         hybrid search, filters, architecture routing, rerank
│   ├── guardrails.py       injection check, PII masking, grounding judge
│   ├── query.py            Ask and Compare pipelines, audit log
│   └── api.py              FastAPI
├── ui/app.py               Streamlit UI
└── scripts/                init_env, load_corpus, smoke and scenario tests, CLI, profiling
```

## Limitations

- A 7B model sometimes mixes up which generation a fact belongs to, or misses details. Check the **Sources** panel, or turn on the grounding check for important answers.
- Comparisons are only as balanced as the corpus. Data-center comparisons currently pit AMD MI300/MI350 against NVIDIA A100 because Hopper isn't included.
- Comparison tables often lack citations inside cells.

## License

The code is released under the [MIT License](LICENSE). The license covers this repository's code only. The vendor documents are copyrighted by NVIDIA and AMD and are downloaded from their sites, not redistributed.
