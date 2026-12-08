"""CLI: python scripts/ask.py "question" [--groups engineering,finance] [--user alice] [--no-grounding]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.query import ask  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--user", default="cli-user")
ap.add_argument("--groups", default="")
ap.add_argument("--no-grounding", action="store_true")
a = ap.parse_args()

r = ask(a.question, user=a.user, groups=[g for g in a.groups.split(",") if g], check_grounding=not a.no_grounding)
print(f"\n{r.answer}\n")
for s in r.sources:
    print(f"  [{s['n']}] {s['doc']} | {s['section']}  (rerank {s['score']})")
print(f"\nflags={r.flags}  latency={r.latency_ms / 1000:.1f}s")
