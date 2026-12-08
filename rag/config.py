"""Central settings. Values come from environment variables, with .env loaded first.

Secrets have no defaults: run `python3 scripts/init_env.py` to create .env with random values.
"""
import os
from pathlib import Path

_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
if _ENV_FILE.exists():
    for _line in _ENV_FILE.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value or value == "change-me":
        raise RuntimeError(f"{name} is not set. Run `python3 scripts/init_env.py` to create .env.")
    return value


S3_ENDPOINT = os.getenv("S3_ENDPOINT", "127.0.0.1:8333")
S3_ACCESS_KEY = _required("S3_ACCESS_KEY")
S3_SECRET_KEY = _required("S3_SECRET_KEY")
S3_BUCKET = os.getenv("S3_BUCKET", "docs")

QDRANT_HOST = os.getenv("QDRANT_HOST", "127.0.0.1")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "chunks")

PG_DSN = (f"host={os.getenv('POSTGRES_HOST', '127.0.0.1')} port={os.getenv('POSTGRES_PORT', '5432')} "
          f"user={os.getenv('POSTGRES_USER', 'rag')} password={_required('POSTGRES_PASSWORD')} "
          f"dbname={os.getenv('POSTGRES_DB', 'rag')}")

EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
EMBED_DIM = 1024
SPARSE_MODEL = "Qdrant/bm25"
GEN_MODEL = os.getenv("GEN_MODEL", "qwen2.5:7b-instruct")
# 8K context is enough for TOP_N parent sections and keeps the 7B model near 5 GB on a 16 GB Mac.
GEN_OPTIONS = {"num_ctx": int(os.getenv("GEN_NUM_CTX", "8192"))}
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# Retrieval: fetch CANDIDATES per retriever, rerank, keep TOP_N parent sections.
CANDIDATES = 24
TOP_N = 4
COMPARE_TOP_N = 3          # per vendor in compare mode
MAX_CONTEXT_CHARS = 16000  # about 4.5K tokens, leaves room in the 8K window for the prompt and answer
# Reranker scores are probabilities (0..1). Below this the assistant refuses instead of guessing.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0.05"))
GROUNDING_THRESHOLD = 0.7

# Chunk sizes in characters (about 4 characters per token).
PARENT_MAX_CHARS = 3000
CHILD_MAX_CHARS = 1000
CHILD_OVERLAP_CHARS = 150

DEFAULT_ACL = ["all"]
