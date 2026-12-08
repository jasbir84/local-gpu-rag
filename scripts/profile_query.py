"""Time each stage of the query pipeline separately to find slow steps."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ollama  # noqa: E402

from rag import config as C  # noqa: E402
from rag import retrieve as R  # noqa: E402
from rag.guardrails import mask_pii  # noqa: E402
from rag.query import SYSTEM, _context  # noqa: E402

Q = sys.argv[1] if len(sys.argv) > 1 else "How does the photo upload flow work with presigned URLs?"


def t(label, fn):
    s = time.time()
    out = fn()
    print(f"{label:22} {time.time() - s:6.1f}s", flush=True)
    return out


t("pii (load+run)", lambda: mask_pii(Q))
pts = t("hybrid search", lambda: R.search(Q, []))
t("reranker load", R._reranker)
hits = t("rerank + parents", lambda: R.retrieve(Q, []))
ctx = _context(hits)
print(f"context chars={len(ctx)}  top score={hits[0].score:.3f}")
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {Q}"}]
r = t("generate", lambda: ollama.chat(model=C.GEN_MODEL, messages=msgs, options={**C.GEN_OPTIONS, "temperature": 0.1}))
print(f"prompt_tokens={r.get('prompt_eval_count')} output_tokens={r.get('eval_count')}")
