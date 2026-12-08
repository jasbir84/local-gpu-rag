"""Hierarchical chunking: heading-based parents, paragraph-packed children.

PDF text arrives with '<!-- page: N -->' markers (see ingest.load_text); each parent records the
page it starts on so answers can cite page numbers.
"""
import re
from dataclasses import dataclass, field

from .config import CHILD_MAX_CHARS, CHILD_OVERLAP_CHARS, PARENT_MAX_CHARS

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
PAGE_MARKER = re.compile(r"^<!-- page: (\d+) -->$")


@dataclass
class Parent:
    heading: str
    text: str
    page: int | None = None
    children: list[str] = field(default_factory=list)


def _split_sections(markdown: str) -> list[tuple[str, str, int | None]]:
    """Split on markdown headings, ignoring '#' lines inside code fences."""
    sections: list[tuple[str, str, int | None]] = []
    path: list[str] = []
    buf: list[str] = []
    in_fence = False
    page: int | None = None
    sec_page: int | None = None

    def flush():
        text = "\n".join(buf).strip()
        if text:
            sections.append((" > ".join(path) or "(document)", text, sec_page))
        buf.clear()

    for line in markdown.splitlines():
        pm = PAGE_MARKER.match(line.strip())
        if pm:
            page = int(pm.group(1))
            continue
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        if not buf or not "\n".join(buf).strip():
            sec_page = page
        buf.append(line)
    flush()
    return sections


def _split_long(text: str, limit: int) -> list[str]:
    """Split text into pieces <= limit, preferring paragraph, then line, then hard breaks."""
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    cur = ""
    for para in re.split(r"\n\s*\n", text):
        if len(para) > limit:
            if cur:
                pieces.append(cur)
                cur = ""
            for i in range(0, len(para), limit):
                pieces.append(para[i : i + limit])
            continue
        if cur and len(cur) + len(para) + 2 > limit:
            pieces.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        pieces.append(cur)
    return pieces


def _children(text: str) -> list[str]:
    pieces = _split_long(text, CHILD_MAX_CHARS)
    out = []
    for i, p in enumerate(pieces):
        if i and CHILD_OVERLAP_CHARS:
            p = pieces[i - 1][-CHILD_OVERLAP_CHARS:] + "\n" + p
        out.append(p)
    return out


def chunk_markdown(markdown: str, title: str | None = None) -> list[Parent]:
    """title (e.g. 'NVIDIA Ampere') is prefixed to each child so chunks stay self-describing."""
    parents: list[Parent] = []
    for heading, text, page in _split_sections(markdown):
        # Skip tiny fragments such as a lone heading line or a figure caption.
        if len(text) < 80:
            continue
        label = f"{title} | {heading}" if title else heading
        for part in _split_long(text, PARENT_MAX_CHARS):
            kids = [f"[{label}]\n{c}" for c in _children(part)]
            parents.append(Parent(heading=heading, text=part, page=page, children=kids))
    return parents
