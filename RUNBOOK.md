# GPU Architecture RAG: Runbook

A fully local, open-source RAG system for learning about NVIDIA and AMD GPU architectures. It ingests the vendors' official architecture whitepapers and lets you ask questions or compare the two companies side by side. Everything runs on a MacBook (Apple Silicon). The only internet traffic is the one-time download of models and PDFs.

## 1. What runs where

| Component | Tool | Runs as | Address |
|---|---|---|---|
| Object store (S3 API) | SeaweedFS | Docker | `127.0.0.1:8333` |
| Vector store | Qdrant | Docker | `127.0.0.1:6333` (dashboard: `/dashboard`) |
| Document metadata, sections, audit log | Postgres 16 | Docker | `127.0.0.1:5432` |
| LLM (`qwen2.5:7b-instruct`) and embeddings (`bge-m3`) | Ollama | macOS app (GPU via Metal) | `127.0.0.1:11434` |
| Reranker (`bge-reranker-v2-m3`) | sentence-transformers | in the Python process | — |
| PDF parsing (text, headings, tables, page numbers) | Docling | in the Python process | — |
| PII masking | Presidio + spaCy | in the Python process | — |
| UI | Streamlit | Python | `http://localhost:8501` |
| API | FastAPI | Python | `http://localhost:8000` |

All ports bind to `127.0.0.1`, so nothing is reachable from your network.

```
 corpus/manifest.json ─▶ download PDFs ─▶ S3 bucket "docs" (+ .meta.json: vendor, architecture, segment, year)
                                              │
                         Docling parse (per page) ─▶ heading-based sections ─▶ chunks
                                              │
                    embed (bge-m3 dense + BM25 sparse) ─▶ Qdrant (chunks + metadata)
                                                     └──▶ Postgres (full sections + page numbers)

 Ask:     question ─▶ injection check ─▶ PII mask ─▶ rewrite (follow-ups) ─▶ architecture routing
          ─▶ hybrid search + filters ─▶ rerank ─▶ sections ─▶ LLM answer with [n] citations ─▶ audit log
 Compare: same, but retrieves NVIDIA and AMD separately, then writes NVIDIA / AMD / differences table
```

**Architecture routing.** If a question names a product or architecture (V100, A100, Ada, RTX 4090, MI250X, MI300X, CDNA 3, RDNA…), retrieval searches only those documents. If it names several ("Volta vs Ampere"), each gets its share of the results. If routing finds nothing relevant, it falls back to the whole corpus. Without routing, the larger whitepapers (A100 is 82 pages) crowd out the smaller ones.

## 2. The corpus

Defined in `corpus/manifest.json`: 19 official documents, downloaded directly from nvidia.com, amd.com, gpuopen.com (AMD) and rocm.docs.amd.com (AMD). Sources were found via https://www.nvidia.com/en-us/technologies/ and https://rocm.docs.amd.com/en/latest/reference/gpu-arch/index.html.

| Vendor | Architecture | Segment | Year | Product | Type |
|---|---|---|---|---|---|
| NVIDIA | Fermi | Data center | 2009 | GF100 / Tesla 20 | Whitepaper |
| NVIDIA | Kepler | Data center | 2012 | GK110 / K20, K40, K80 | Whitepaper |
| NVIDIA | Pascal | Data center | 2016 | Tesla P100 | Whitepaper |
| NVIDIA | Pascal | Consumer | 2016 | GeForce GTX 1080 | Whitepaper |
| NVIDIA | Volta | Data center | 2017 | Tesla V100 | Whitepaper |
| NVIDIA | Turing | Consumer | 2018 | RTX 20 series | Whitepaper |
| NVIDIA | Ampere | Data center | 2020 | A100 | Whitepaper |
| NVIDIA | Ampere | Consumer | 2020 | GA102 / RTX 30 series | Whitepaper |
| NVIDIA | Ada Lovelace | Consumer | 2022 | RTX 40 series | Whitepaper |
| NVIDIA | Blackwell (RTX) | Consumer | 2025 | RTX 50 series | Whitepaper |
| AMD | RDNA | Consumer | 2019 | Radeon RX 5700 | Whitepaper |
| AMD | CDNA | Data center | 2020 | Instinct MI100 | Whitepaper + ROCm microarchitecture page |
| AMD | CDNA 2 | Data center | 2021 | Instinct MI200 / MI250 | Whitepaper + ROCm microarchitecture page |
| AMD | CDNA 3 | Data center | 2023 | Instinct MI300 | Whitepaper + ROCm microarchitecture page |
| AMD | CDNA 4 | Data center | 2025 | Instinct MI350 | Whitepaper + ROCm microarchitecture page |

The ROCm pages are HTML. `load_corpus.py` keeps only the page's `<article>` so site navigation isn't indexed.

**Known gaps**

- NVIDIA's **Hopper** (H100/H200) and data-center **Blackwell** (B200/GB200) whitepapers require a free registration on nvidia.com, so they can't be downloaded by script. Current data-center comparisons are therefore uneven (AMD MI300/MI350 vs NVIDIA A100). Download them in a browser and add them in the UI (section 6).
- AMD **RDNA 2, 3 and 4** have no public architecture whitepaper, only ISA references, so AMD consumer coverage stops at RDNA (2019).
- **ISA references were left out on purpose.** The ROCm page links ISA manuals for CDNA 1–4 and RDNA 1–4. They are 268–707 pages each (about 4,250 pages total) of instruction encodings, would take about 1.5 hours to ingest and would make up most of the index, crowding out architecture content. Add individual ones through the UI if you want to study a specific instruction set.
- The Vega and GCN ISA links on the ROCm page currently return an HTML page instead of a PDF.

## 3. Prerequisites

| Requirement | Check | Install |
|---|---|---|
| Apple Silicon Mac, 16 GB RAM or more | `uname -m` prints `arm64` | — |
| About 15 GB free disk | `df -h /` | — |
| Homebrew | `brew --version` | https://brew.sh |
| Docker Desktop (or Podman) | `docker compose version` | `brew install --cask docker` |
| Ollama | `ollama --version` | `brew install --cask ollama` |
| uv (Python manager) | `uv --version` | `brew install uv` |

**Memory settings for a 16 GB Mac (important).** Docker Desktop reserves 8 GB by default, but the containers use under 1 GB. Leaving the default makes macOS swap, and generation drops from about 20 tokens/s to 2–5 tokens/s.

- Docker Desktop → Settings → Resources → Memory: set **3 GB**, then click Apply & restart.
- Close memory-heavy apps (browsers with many tabs, Office) while you use it.

## 4. First-time setup

```bash
cd ~/awsinterview/local-rag
```

**4.1 Pull models (about 6 GB, one time)**

```bash
ollama pull qwen2.5:7b-instruct
ollama pull bge-m3
ollama pull qwen2.5:3b          # optional: faster, less accurate
```

**4.2 Create secrets and start the containers**

```bash
python3 scripts/init_env.py     # creates .env with random secrets and renders config/s3.json
docker compose up -d
docker compose ps               # all three should be "Up"
```

**4.3 Create the Python environment**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -c constraints.txt -r requirements.txt
```

`constraints.txt` pins `huggingface-hub<2`. Without it, `fastembed` and `transformers` request incompatible versions and the reranker fails to import.

**4.4 Smoke test the services**

```bash
.venv/bin/python scripts/smoke_test.py      # expect five OK lines
```

**4.5 Download the whitepapers and index them**

```bash
.venv/bin/python scripts/load_corpus.py --purge   # download 19 documents (~76 MB), upload to S3, remove anything else
.venv/bin/python -m rag.ingest --reset            # parse, chunk, embed, index (about 15 minutes)
```

Expected: 19 lines `indexed N parents / M chunks`. The first run downloads Docling's layout models. `--reset` drops the vector collection and section tables first; it keeps the bucket and the audit log.

**4.6 Run the automated checks**

```bash
.venv/bin/python scripts/test_scenarios.py          # retrieval, routing, filters, guardrails (~1 min)
.venv/bin/python scripts/test_scenarios.py --full   # also generates an Ask and a Compare answer (slow)
```

Expected: `0 failure(s)`.

## 5. Daily use

**Start everything**

```bash
./start.sh                      # Ollama + containers + UI at http://localhost:8501
```

Ctrl+C stops the UI and leaves the containers running.

**Stop everything**

```bash
pkill -f "streamlit run"; pkill -f "uvicorn rag.api"
docker compose stop             # keeps data
ollama stop qwen2.5:7b-instruct; ollama stop bge-m3
```

**API**

```bash
.venv/bin/uvicorn rag.api:app --host 127.0.0.1 --port 8000

curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "What is inside an A100 SM?", "check_grounding": false}' | python3 -m json.tool

curl -s localhost:8000/compare -H 'Content-Type: application/json' \
  -d '{"question": "Compare Tensor Cores and Matrix Cores", "segment": "datacenter", "check_grounding": false}' | python3 -m json.tool
```

`/ask` accepts optional `vendor` (`nvidia`/`amd`) and `segment` (`datacenter`/`consumer`). Docs: http://localhost:8000/docs

**Terminal**

```bash
.venv/bin/python scripts/ask.py "What is Infinity Fabric?" --no-grounding
```

## 6. Using the UI

| Tab | What it's for |
|---|---|
| **💬 Ask & Compare** | **Ask** mode answers one question, optionally filtered to one vendor or segment. **Compare** mode retrieves from both vendors and writes NVIDIA / AMD / key-differences table / takeaway. Suggested questions for each mode. Every answer shows sources with vendor, architecture, page and a link that opens the PDF at that page, plus a pipeline trace with per-stage timings and the routed architectures. |
| **📚 Library** | The documents with pages, sections and chunks; a timeline of each vendor's architectures; browse or keyword-filter any document's sections. |
| **🧪 Retrieval lab** | Runs one query against NVIDIA and AMD side by side without the LLM (fast). Shows what each vendor's documents say about a topic and where coverage is thin. |
| **📤 Add documents** | Upload more PDFs with vendor, architecture, segment and year, then **Run ingestion**. Unchanged files are skipped. |
| **📜 Audit log** | Every question with answer, flags and latency. |

**Suggested learning path**

1. **Building blocks:** Ask "What is a Streaming Multiprocessor and what is inside one on the A100?", then "What is a Compute Unit in CDNA 3?". Then Compare "NVIDIA SM vs AMD Compute Unit".
2. **AI math units:** Ask about Tensor Cores (Volta → Ampere), then Matrix Cores (CDNA 3 → CDNA 4). Compare "Tensor Cores vs Matrix Cores" and "low-precision formats FP8/FP6/FP4".
3. **Memory:** Compare "HBM capacity, bandwidth and caches". Ask about Infinity Cache in MI300.
4. **Scale-out:** Compare "NVLink vs Infinity Fabric". Ask about MIG and AMD's partitioning modes.
5. **Packaging:** Ask "How does the MI300X use chiplets and 3D stacking?". Compare monolithic vs chiplet.
6. **Graphics:** Set segment to *Consumer*. Ask about RT cores (Ada), DLSS (Blackwell RTX) and the RDNA compute unit vs GCN.

Turn on **Grounding check** in the sidebar when you want an automatic check that each claim is supported by the sources. It about doubles the response time.

## 7. Adding documents

- **UI:** 📤 Add documents → upload → set vendor/architecture/segment/year → Run ingestion.
- **Manifest:** add an entry to `corpus/manifest.json` with a direct PDF URL, then run `scripts/load_corpus.py` and `python -m rag.ingest`.
- To make a new architecture routable by name (e.g. "Hopper", "H100"), add it to `ARCH_ALIASES` in `rag/retrieve.py`. The name must match the `architecture` value you gave the document.

## 8. Configuration

All settings are in `rag/config.py`; most can be overridden with environment variables.

| Setting | Default | Effect |
|---|---|---|
| `GEN_MODEL` | `qwen2.5:7b-instruct` | Chat model (also selectable in the UI). |
| `GEN_NUM_CTX` | `8192` | Model context window. Higher uses more memory. |
| `EMBED_MODEL` | `bge-m3` | Changing it requires `python -m rag.ingest --reset`. |
| `TOP_N` / `COMPARE_TOP_N` | `4` / `3` per vendor | Sections sent to the LLM (UI sliders). |
| `MAX_CONTEXT_CHARS` | `16000` | Context budget split across sections. |
| `MIN_RERANK_SCORE` | `0.05` | Below this, sections are dropped; with none left the assistant refuses. |
| `GROUNDING_THRESHOLD` | `0.7` | Below this the answer gets a warning. |
| `PARENT_MAX_CHARS` / `CHILD_MAX_CHARS` | `3000` / `1000` | Section and chunk sizes. Re-ingest with `--reset` after changing. |

**Secrets.** S3 keys and the Postgres password live only in `.env`, which `scripts/init_env.py` creates with random values (mode `600`). `config/s3.json` is generated from `.env`. Both files are git-ignored and the code has no fallback passwords, so a missing `.env` fails with a clear message. To rotate secrets, run `docker compose down -v` (this deletes data), delete `.env` and `config/s3.json`, then run `init_env.py` again. Postgres only reads its password when its volume is first created.

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Answers take minutes; `tok/s` badge under 8 | Memory swapping | Lower Docker memory to 3 GB (section 3), close apps, or pick `qwen2.5:3b` in the sidebar. Check with `sysctl vm.swapusage`. |
| `ollama ps` shows CONTEXT 32768 | Model loaded by another client without the cap | `ollama stop qwen2.5:7b-instruct`, then ask again. |
| First question takes about a minute | Loading PII model, reranker and LLM | Normal once per process. |
| Answer only cites one architecture when you asked about another | Product name not in `ARCH_ALIASES` | Add the alias, or set the Vendor/Segment filter. The Pipeline trace shows `routed_architectures`. |
| Compare says "Not covered in the … documents" | That vendor's documents don't discuss the topic | Expected for gaps such as Hopper. Check the Retrieval lab. |
| `ImportError: huggingface-hub>=…` | Package conflict | `uv pip install --python .venv/bin/python -c constraints.txt -U transformers sentence-transformers fastembed` |
| 🔴 next to a service | Container or Ollama down | `docker compose ps`, `docker compose logs <service>`, `open -a Ollama` |
| `load_corpus.py` prints `SKIP … did not return a PDF` | The vendor moved or gated the file | Download it in a browser and add it through the UI. |
| Ingestion `FAILED` for a file | Parse error or no text | The message shows the error. Scanned PDFs need OCR (`do_ocr=True` in `rag/ingest.py`). |

## 10. Reset

```bash
.venv/bin/python -m rag.ingest --reset     # rebuild the index from the bucket
docker compose down -v                     # deletes ALL data: bucket, vectors, sections, audit log
```

After `down -v`, repeat steps 4.2 and 4.5.

## 11. Project layout

```
local-rag/
├── RUNBOOK.md            this file
├── start.sh              one-command start
├── docker-compose.yml    SeaweedFS, Qdrant, Postgres
├── config/s3.json        S3 credentials (local dev)
├── corpus/
│   ├── manifest.json     document list: vendor, architecture, segment, year, source URL
│   └── *.pdf             downloaded whitepapers
├── requirements.txt / constraints.txt
├── rag/
│   ├── config.py         settings
│   ├── chunking.py       heading-based sections with page numbers, chunk splitting
│   ├── ingest.py         S3 → Docling → chunk → embed → Qdrant + Postgres
│   ├── retrieve.py       hybrid search, filters, architecture routing, rerank
│   ├── guardrails.py     injection check, PII masking, grounding judge
│   ├── query.py          Ask and Compare pipelines + audit log
│   └── api.py            FastAPI (/ask, /compare)
├── ui/app.py             Streamlit console
└── scripts/
    ├── load_corpus.py    download whitepapers, upload with metadata
    ├── smoke_test.py     service checks
    ├── test_scenarios.py retrieval / routing / filter / guardrail tests
    ├── ask.py            CLI client
    ├── profile_query.py  per-stage timing
    └── ui_smoke.py       headless UI render check
```
