"""Hybrid retrieval with ACL + metadata filtering, reranking and parent expansion."""
from dataclasses import dataclass
from functools import lru_cache

import ollama
import psycopg
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

from . import config as C

import re

FILTER_FIELDS = ("vendor", "segment", "architecture")

# Architecture names and product aliases used to detect which documents a question is about.
# Values must match the "architecture" field in corpus/manifest.json.
ARCH_ALIASES = {
    "Fermi": ("nvidia", r"fermi|gf1[01]0"),
    "Kepler": ("nvidia", r"kepler|gk110|gk210|k20x?|k40|k80"),
    "Pascal": ("nvidia", r"pascal|p100|gp10[0-9]|gtx\s?10[5-8]0(?:\s?ti)?"),
    "Volta": ("nvidia", r"volta|v100|gv100"),
    "Turing": ("nvidia", r"turing|tu10[0-9]|rtx\s?20[6-8]0(?:\s?ti)?"),
    "Ampere": ("nvidia", r"ampere|a100|ga10[0-9]|rtx\s?30[5-9]0(?:\s?ti)?"),
    "Ada Lovelace": ("nvidia", r"ada|lovelace|ad10[0-9]|rtx\s?40\d0"),
    "Blackwell (RTX)": ("nvidia", r"blackwell|gb20[0-9]|rtx\s?50\d0"),
    "CDNA": ("amd", r"cdna\s?1|mi100"),
    "CDNA 2": ("amd", r"cdna\s?2|mi2[0-9]{2}x?"),
    "CDNA 3": ("amd", r"cdna\s?3|mi3[0-2][0-9][xa]?"),
    "CDNA 4": ("amd", r"cdna\s?4|mi35[0-9]x?"),
    "RDNA": ("amd", r"rdna|navi|rx\s?5[67]00"),
}
_ARCH_RE = {a: re.compile(rf"\b(?:{p})\b", re.I) for a, (_, p) in ARCH_ALIASES.items()}


def detect_architectures(query: str, vendor: str | None = None) -> list[str]:
    """Architectures named in the query, optionally limited to one vendor."""
    return [a for a, rx in _ARCH_RE.items()
            if rx.search(query) and (vendor is None or ARCH_ALIASES[a][0] == vendor)]


@dataclass
class Hit:
    doc_key: str
    heading: str
    text: str          # parent section text given to the generator
    score: float       # reranker score (0..1)
    chunk: str         # the matched child chunk
    page: int | None = None
    vendor: str | None = None
    architecture: str | None = None
    title: str | None = None
    source_url: str | None = None

    @property
    def label(self) -> str:
        who = f"{(self.vendor or '').upper()} {self.architecture or ''}".strip() or self.doc_key
        return f"{who}, p.{self.page}" if self.page else who


@lru_cache(maxsize=1)
def _qdrant() -> QdrantClient:
    return QdrantClient(host=C.QDRANT_HOST, port=C.QDRANT_PORT)


@lru_cache(maxsize=1)
def _sparse() -> SparseTextEmbedding:
    return SparseTextEmbedding(C.SPARSE_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    import torch
    from sentence_transformers import CrossEncoder

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return CrossEncoder(C.RERANK_MODEL, device=device)


def build_filter(groups: list[str], where: dict | None = None) -> models.Filter:
    """ACL: chunk acl_groups must intersect the user's groups ('all' always allowed).
    where: optional {"vendor": "amd", "segment": ["datacenter"]} metadata filters."""
    allowed = sorted(set(groups) | {"all"})
    must = [models.FieldCondition(key="acl_groups", match=models.MatchAny(any=allowed))]
    for k, v in (where or {}).items():
        if k not in FILTER_FIELDS or v in (None, "", []):
            continue
        vals = v if isinstance(v, list) else [v]
        must.append(models.FieldCondition(key=k, match=models.MatchAny(any=vals)))
    return models.Filter(must=must)


def search(query: str, groups: list[str], k: int = C.CANDIDATES, where: dict | None = None):
    dense = ollama.embed(model=C.EMBED_MODEL, input=[query])["embeddings"][0]
    sp = next(iter(_sparse().query_embed(query)))
    flt = build_filter(groups, where)
    res = _qdrant().query_points(
        C.COLLECTION,
        prefetch=[
            models.Prefetch(query=dense, using="dense", limit=k, filter=flt),
            models.Prefetch(query=models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist()),
                            using="bm25", limit=k, filter=flt),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=k, with_payload=True,
    )
    return res.points


def retrieve(query: str, groups: list[str], top_n: int | None = None, where: dict | None = None) -> list[Hit]:
    top_n = top_n or C.TOP_N
    points = search(query, groups, where=where)
    if not points:
        return []
    scores = _reranker().predict([(query, p.payload["text"]) for p in points])
    ranked = sorted(zip(points, scores), key=lambda t: float(t[1]), reverse=True)

    # Keep one hit per parent section (best child), then expand to the parent text.
    seen, best = set(), []
    for p, s in ranked:
        if p.payload["parent_id"] in seen:
            continue
        seen.add(p.payload["parent_id"])
        best.append((p, float(s)))
        if len(best) == top_n:
            break

    ids = [p.payload["parent_id"] for p, _ in best]
    with psycopg.connect(C.PG_DSN) as conn:
        rows = conn.execute("select parent_id::text, text from parents where parent_id = any(%s::uuid[])",
                            (ids,)).fetchall()
    parent_text = dict(rows)
    out = []
    for p, s in best:
        pl = p.payload
        out.append(Hit(doc_key=pl["doc_key"], heading=pl["heading"], text=parent_text.get(pl["parent_id"], pl["text"]),
                       score=s, chunk=pl["text"], page=pl.get("page"), vendor=pl.get("vendor"),
                       architecture=pl.get("architecture"), title=pl.get("title"), source_url=pl.get("source_url")))
    return out


def smart_retrieve(query: str, groups: list[str], top_n: int | None = None,
                   where: dict | None = None) -> tuple[list[Hit], list[str]]:
    """retrieve() plus architecture routing. Returns (hits, architectures used for routing).

    If the query names architectures/products (e.g. "A100", "MI300X"), search only those documents,
    splitting top_n across them so each named architecture is represented. Falls back to an
    unrouted search when routing finds nothing relevant.
    """
    from .config import MIN_RERANK_SCORE, TOP_N

    top_n = top_n or TOP_N
    where = dict(where or {})
    archs = [] if where.get("architecture") else detect_architectures(query, where.get("vendor"))
    if archs:
        per = max(top_n // len(archs), 1) if len(archs) > 1 else top_n
        hits: list[Hit] = []
        for a in archs:
            hits += retrieve(query, groups, top_n=per, where={**where, "architecture": a})
        hits = [h for h in hits if h.score >= MIN_RERANK_SCORE]
        if hits:
            return sorted(hits, key=lambda h: h.score, reverse=True), archs
    return retrieve(query, groups, top_n=top_n, where=where), []
