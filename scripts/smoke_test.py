"""Smoke test: every local service answers a minimal request."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ollama  # noqa: E402
import psycopg
from minio import Minio
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402

from rag import config as C  # noqa: E402


def check(name, fn):
    t = time.time()
    try:
        detail = fn()
        print(f"OK   {name:10} {time.time() - t:5.1f}s  {detail}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {name:10} {type(e).__name__}: {e}")
        return False


def s3():
    c = Minio(C.S3_ENDPOINT, access_key=C.S3_ACCESS_KEY, secret_key=C.S3_SECRET_KEY, secure=False)
    if not c.bucket_exists("smoke"):
        c.make_bucket("smoke")
    return f"buckets={[b.name for b in c.list_buckets()]}"


def postgres():
    with psycopg.connect(C.PG_DSN) as conn:
        return conn.execute("select version()").fetchone()[0][:30]


def embed():
    r = ollama.embed(model="bge-m3", input=["hello world"])
    return f"dim={len(r['embeddings'][0])}"


def qdrant():
    dim = len(ollama.embed(model="bge-m3", input=["x"])["embeddings"][0])
    q = QdrantClient(host="127.0.0.1", port=6333)
    if q.collection_exists("smoke"):
        q.delete_collection("smoke")
    q.create_collection("smoke", vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
    v = ollama.embed(model="bge-m3", input=["cats are mammals"])["embeddings"][0]
    q.upsert("smoke", points=[PointStruct(id=1, vector=v, payload={"t": "cats"})])
    hit = q.query_points("smoke", query=v, limit=1).points[0]
    q.delete_collection("smoke")
    return f"score={hit.score:.2f}"


def generate():
    r = ollama.chat(model="qwen2.5:7b-instruct",
                    messages=[{"role": "user", "content": "Reply with the single word: ready"}])
    return repr(r["message"]["content"][:30])


results = [check(n, f) for n, f in
           [("s3", s3), ("postgres", postgres), ("embed", embed), ("qdrant", qdrant), ("generate", generate)]]
raise SystemExit(0 if all(results) else 1)
