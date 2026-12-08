"""Download the GPU architecture whitepapers in corpus/manifest.json and upload them to the S3 bucket.

Usage:
  python scripts/load_corpus.py            # download missing PDFs, upload all with metadata sidecars
  python scripts/load_corpus.py --purge    # also delete every object in the bucket that is not in the manifest
"""
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag import config as C  # noqa: E402
from rag.ingest import s3_client  # noqa: E402

CORPUS = ROOT / "corpus"
manifest = json.loads((CORPUS / "manifest.json").read_text())

s3 = s3_client()
if not s3.bucket_exists(C.S3_BUCKET):
    s3.make_bucket(C.S3_BUCKET)

def main_article(html: str) -> str:
    """Keep only the <article> body of a docs page (drops site navigation, sidebars, footer)."""
    m = re.search(r"<article\b.*?</article>", html, re.S | re.I)
    body = m.group(0) if m else html
    return f"<html><body>{body}</body></html>"


wanted = set()
for d in manifest:
    path = CORPUS / d["file"]
    is_html = path.suffix.lower() in (".html", ".htm")
    if not path.exists():
        print(f"downloading {d['file']} ...", flush=True)
        req = urllib.request.Request(d["source_url"], headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
        except Exception as e:  # noqa: BLE001
            print(f"  SKIP: {e}")
            continue
        if is_html:
            data = main_article(data.decode("utf-8", errors="replace")).encode()
        elif not data.startswith(b"%PDF"):
            print(f"  SKIP: {d['source_url']} did not return a PDF")
            continue
        path.write_bytes(data)

    key = f"{d['vendor']}/{d['file']}"
    meta = {k: v for k, v in d.items() if k != "file"} | {"acl_groups": ["all"]}
    mb = json.dumps(meta).encode()
    s3.fput_object(C.S3_BUCKET, key, str(path), content_type="text/html" if is_html else "application/pdf")
    s3.put_object(C.S3_BUCKET, key + ".meta.json", io.BytesIO(mb), len(mb), content_type="application/json")
    wanted |= {key, key + ".meta.json"}
    print(f"uploaded {key}  ({path.stat().st_size / 1e6:.1f} MB)")

if "--purge" in sys.argv:
    for o in s3.list_objects(C.S3_BUCKET, recursive=True):
        if o.object_name not in wanted:
            s3.remove_object(C.S3_BUCKET, o.object_name)
            print(f"purged {o.object_name}")
