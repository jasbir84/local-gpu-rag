"""Ingest documents from the S3 bucket into Qdrant (children) and Postgres (parents).

Run:  python -m rag.ingest
Optional sidecar per document: <key>.meta.json  e.g. {"acl_groups": ["engineering"], "department": "eng"}
"""
import hashlib
import json
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path

import ollama
import psycopg
from fastembed import SparseTextEmbedding
from minio import Minio
from qdrant_client import QdrantClient, models

from . import config as C
from .chunking import chunk_markdown

TEXT_EXT = {".md", ".markdown", ".txt"}
DOCLING_EXT = {".pdf", ".docx", ".pptx", ".html", ".htm", ".xlsx"}
NS = uuid.UUID("6f1c2f0e-2b7a-4a59-9d57-0d0a6c1e5a11")

SCHEMA = """
create table if not exists documents (
  doc_key text primary key, sha256 text not null, acl_groups text[] not null,
  n_chunks int not null, meta jsonb not null default '{}', ingested_at timestamptz not null default now());
create table if not exists parents (
  parent_id uuid primary key, doc_key text not null references documents(doc_key) on delete cascade,
  heading text not null, page int, text text not null);
"""
# Sidecar fields copied onto every chunk so retrieval can filter and cite by them.
META_FIELDS = ("vendor", "architecture", "segment", "year", "title", "source_url", "doc_type", "department")
KEYWORD_INDEXES = ("acl_groups", "doc_key", "vendor", "segment", "architecture")


def s3_client() -> Minio:
    return Minio(C.S3_ENDPOINT, access_key=C.S3_ACCESS_KEY, secret_key=C.S3_SECRET_KEY, secure=False)


def ensure_collection(q: QdrantClient) -> None:
    if q.collection_exists(C.COLLECTION):
        return
    q.create_collection(
        C.COLLECTION,
        vectors_config={"dense": models.VectorParams(size=C.EMBED_DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for f in KEYWORD_INDEXES:
        q.create_payload_index(C.COLLECTION, f, models.PayloadSchemaType.KEYWORD)


@lru_cache(maxsize=1)
def _converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # Whitepapers are born-digital PDFs: skip OCR (slow, memory hungry), keep table structure (spec tables).
    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def load_text(s3: Minio, key: str, data: bytes) -> str:
    ext = Path(key).suffix.lower()
    if ext in TEXT_EXT:
        return data.decode("utf-8", errors="replace")
    if ext in DOCLING_EXT:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / Path(key).name
            p.write_bytes(data)
            doc = _converter().convert(str(p)).document
        if not doc.pages:
            return doc.export_to_markdown()
        # Export page by page with markers so chunks can cite page numbers.
        return "\n\n".join(f"<!-- page: {n} -->\n{doc.export_to_markdown(page_no=n)}" for n in sorted(doc.pages))
    raise ValueError(f"unsupported file type: {ext}")


def read_meta(s3: Minio, key: str) -> dict:
    try:
        r = s3.get_object(C.S3_BUCKET, key + ".meta.json")
        try:
            return json.loads(r.read())
        finally:
            r.close()
            r.release_conn()
    except Exception:  # noqa: BLE001  (no sidecar is normal)
        return {}


def embed_dense(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), 16):
        out += ollama.embed(model=C.EMBED_MODEL, input=texts[i : i + 16])["embeddings"]
    return out


def ingest_document(s3, q, conn, sparse, key: str) -> str:
    resp = s3.get_object(C.S3_BUCKET, key)
    try:
        data = resp.read()
    finally:
        resp.close()
        resp.release_conn()
    meta = read_meta(s3, key)
    acl = meta.get("acl_groups") or C.DEFAULT_ACL
    sha = hashlib.sha256(data + json.dumps(meta, sort_keys=True).encode()).hexdigest()

    row = conn.execute("select sha256 from documents where doc_key=%s", (key,)).fetchone()
    if row and row[0] == sha:
        return "unchanged"

    # e.g. "NVIDIA Ampere": prefixed to each chunk so search can tell vendors apart.
    label = f"{meta['vendor'].upper()} {meta.get('architecture', '')}".strip() if meta.get("vendor") else None
    parents = chunk_markdown(load_text(s3, key, data), title=label)
    if not parents:
        raise ValueError("no text extracted")
    common = {k: meta[k] for k in META_FIELDS if meta.get(k) is not None}
    texts, payloads, parent_rows = [], [], []
    for pi, p in enumerate(parents):
        pid = str(uuid.uuid5(NS, f"{key}:{sha}:{pi}"))
        parent_rows.append((pid, key, p.heading, p.page, p.text))
        for ci, child in enumerate(p.children):
            texts.append(child)
            payloads.append({
                "doc_key": key, "parent_id": pid, "heading": p.heading, "page": p.page, "text": child,
                "chunk_idx": ci, "acl_groups": acl, **common,
            })

    dense = embed_dense(texts)
    sp = list(sparse.embed(texts))
    points = [
        models.PointStruct(
            id=str(uuid.uuid5(NS, f"{key}:{sha}:{i}")),
            vector={"dense": dense[i],
                    "bm25": models.SparseVector(indices=sp[i].indices.tolist(), values=sp[i].values.tolist())},
            payload=payloads[i],
        )
        for i in range(len(texts))
    ]

    # Replace any previous version of this document.
    delete_document(q, conn, key)
    for i in range(0, len(points), 64):
        q.upsert(C.COLLECTION, points=points[i : i + 64])
    conn.execute("insert into documents(doc_key, sha256, acl_groups, n_chunks, meta) values (%s,%s,%s,%s,%s)",
                 (key, sha, acl, len(points), json.dumps(meta)))
    with conn.cursor() as cur:
        cur.executemany("insert into parents(parent_id, doc_key, heading, page, text) values (%s,%s,%s,%s,%s)",
                        parent_rows)
    conn.commit()
    return f"indexed {len(parents)} parents / {len(points)} chunks"


def delete_document(q: QdrantClient, conn, key: str) -> None:
    q.delete(C.COLLECTION, points_selector=models.FilterSelector(
        filter=models.Filter(must=[models.FieldCondition(key="doc_key", match=models.MatchValue(value=key))])))
    conn.execute("delete from documents where doc_key=%s", (key,))  # parents cascade


def reset_index() -> None:
    """Drop the vector collection and document/parent tables (keeps the S3 bucket and audit log)."""
    q = QdrantClient(host=C.QDRANT_HOST, port=C.QDRANT_PORT)
    if q.collection_exists(C.COLLECTION):
        q.delete_collection(C.COLLECTION)
    with psycopg.connect(C.PG_DSN) as conn:
        conn.execute("drop table if exists parents; drop table if exists documents;")
    print("index reset")


def main() -> list[tuple[str, str]]:
    """Sync the bucket into the index. Returns (doc_key, status) for each document."""
    results: list[tuple[str, str]] = []

    def report(key: str, status: str) -> None:
        results.append((key, status))
        print(f"{key}: {status}", flush=True)

    s3 = s3_client()
    if not s3.bucket_exists(C.S3_BUCKET):
        s3.make_bucket(C.S3_BUCKET)
    q = QdrantClient(host=C.QDRANT_HOST, port=C.QDRANT_PORT)
    ensure_collection(q)
    sparse = SparseTextEmbedding(C.SPARSE_MODEL)

    with psycopg.connect(C.PG_DSN) as conn:
        conn.execute(SCHEMA)
        conn.commit()
        keys = [o.object_name for o in s3.list_objects(C.S3_BUCKET, recursive=True)
                if not o.object_name.endswith(".meta.json")]
        for key in keys:
            t = time.time()
            try:
                status = ingest_document(s3, q, conn, sparse, key)
                report(key, status if status == "unchanged" else f"{status} in {time.time() - t:.0f}s")
            except Exception as e:  # noqa: BLE001
                conn.rollback()
                report(key, f"FAILED {type(e).__name__}: {e}")
        # Remove documents that no longer exist in the bucket.
        for (k,) in conn.execute("select doc_key from documents").fetchall():
            if k not in keys:
                delete_document(q, conn, k)
                conn.commit()
                report(k, "removed")
    return results


if __name__ == "__main__":
    import sys

    if "--reset" in sys.argv:
        reset_index()
    main()
