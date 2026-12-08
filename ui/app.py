"""GPU Architecture RAG console (NVIDIA vs AMD).  Run:  .venv/bin/streamlit run ui/app.py"""
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ollama  # noqa: E402
import pandas as pd  # noqa: E402
import psycopg  # noqa: E402
import streamlit as st  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from rag import config as C  # noqa: E402

st.set_page_config(page_title="GPU Architecture RAG", page_icon="🧠", layout="wide")

VENDOR_BADGE = {"nvidia": "🟩 NVIDIA", "amd": "🟥 AMD"}
SEGMENTS = {"All": None, "Data center": "datacenter", "Consumer / gaming": "consumer"}

LEARN_QUESTIONS = [
    "What is a Streaming Multiprocessor (SM) and what is inside one on the A100?",
    "What is a Compute Unit in AMD CDNA 3 and how is it organized?",
    "What are Tensor Cores and how did they change from Volta to Ampere?",
    "What are AMD Matrix Cores and which data types do they support in CDNA 3?",
    "How does the MI300X use chiplets and 3D stacking?",
    "What is NVLink and what bandwidth does the A100 support?",
    "What is Infinity Fabric and how is it used in MI300?",
    "What is Multi-Instance GPU (MIG)?",
    "What changed in the RDNA compute unit compared to GCN?",
    "What are the RT cores in Ada Lovelace and what do they accelerate?",
    "What is new for AI in CDNA 4 (MI350)?",
    "What is DLSS and which hardware does it use on Blackwell RTX?",
    "How did the NVIDIA SM evolve from Fermi to Kepler to Pascal?",
    "What did Turing introduce for real-time ray tracing?",
    "What are the main specs of the MI100 and how does it differ from MI250?",
    "What is NVLink on the P100 and why was HBM2 important for Pascal?",
]
COMPARE_QUESTIONS = [
    "Compare NVIDIA Tensor Cores with AMD Matrix Cores.",
    "Compare the basic compute building block: NVIDIA SM vs AMD Compute Unit.",
    "Compare memory systems: HBM capacity, bandwidth and caches.",
    "Compare GPU-to-GPU interconnects: NVLink vs Infinity Fabric.",
    "Compare support for low-precision AI formats such as FP8, FP6 and FP4.",
    "Compare how each vendor partitions one GPU for multiple users.",
    "Compare packaging: monolithic dies vs chiplets.",
    "Compare first-generation AI hardware: NVIDIA Volta Tensor Cores vs AMD MI100 Matrix Cores.",
    "Compare consumer ray tracing hardware: NVIDIA RT Cores vs AMD RDNA.",
]


# ---------------- helpers ----------------
def pg(sql: str, params=()):
    with psycopg.connect(C.PG_DSN) as conn:
        cur = conn.execute(sql, params)
        cols = [d.name for d in cur.description] if cur.description else []
        return pd.DataFrame(cur.fetchall(), columns=cols)


def health() -> dict[str, tuple[bool, str]]:
    out = {}
    try:
        from rag.ingest import s3_client
        n = sum(1 for o in s3_client().list_objects(C.S3_BUCKET, recursive=True)
                if not o.object_name.endswith(".meta.json"))
        out["S3 (SeaweedFS)"] = (True, f"{n} files")
    except Exception as e:  # noqa: BLE001
        out["S3 (SeaweedFS)"] = (False, type(e).__name__)
    try:
        q = QdrantClient(host=C.QDRANT_HOST, port=C.QDRANT_PORT, timeout=3)
        n = q.count(C.COLLECTION).count if q.collection_exists(C.COLLECTION) else 0
        out["Qdrant"] = (True, f"{n:,} chunks")
    except Exception as e:  # noqa: BLE001
        out["Qdrant"] = (False, type(e).__name__)
    try:
        n = pg("select count(*) as n from documents")["n"][0] if pg(
            "select to_regclass('documents') is not null as ok")["ok"][0] else 0
        out["Postgres"] = (True, f"{n} documents")
    except Exception as e:  # noqa: BLE001
        out["Postgres"] = (False, type(e).__name__)
    try:
        out["Ollama"] = (True, f"{len(ollama.list().models)} models")
    except Exception as e:  # noqa: BLE001
        out["Ollama"] = (False, type(e).__name__)
    return out


@st.cache_data(ttl=30)
def chat_models() -> list[str]:
    try:
        return [m.model for m in ollama.list().models if "bge" not in m.model and "embed" not in m.model]
    except Exception:  # noqa: BLE001
        return [C.GEN_MODEL]


def source_link(s: dict) -> str:
    if not s.get("url"):
        return ""
    return f"[open PDF{' p.' + str(s['page']) if s.get('page') else ''}]({s['url']}{'#page=' + str(s['page']) if s.get('page') else ''})"


def render_result(r: dict) -> None:
    f = r["flags"]
    badges = []
    if "blocked" in f:
        badges.append(f"⛔ blocked: {f['blocked']}")
    if f.get("no_relevant_context"):
        badges.append("🚫 no relevant context")
    for v in f.get("vendor_without_context", []):
        badges.append(f"⚠️ no {v.upper()} sections found")
    if f.get("no_citations"):
        badges.append("⚠️ no citations, check Sources")
    if "input_pii_masked" in f:
        badges.append(f"🕶️ PII masked: {', '.join(f['input_pii_masked'])}")
    if "grounding" in f:
        g = f["grounding"]
        badges.append(f"{'✅' if g >= C.GROUNDING_THRESHOLD else '⚠️'} grounding {g:.2f}")
    badges.append(f"⏱️ {r['latency_ms'] / 1000:.1f}s")
    if tok := r["trace"].get("tokens"):
        badges.append(f"⚡ {tok['tok_per_s']} tok/s")
    st.caption(" · ".join(badges))

    if r["sources"]:
        with st.expander(f"Sources ({len(r['sources'])})"):
            for s, h in zip(r["sources"], r["trace"].get("hits", [])):
                st.markdown(f"**[{s['n']}] {VENDOR_BADGE.get(s.get('vendor'), '')} {s['label']}** · "
                            f"{s['section']} · rerank `{s['score']}` {source_link(s)}")
                st.code(h["parent_text"][:1500], language="markdown")
    with st.expander("Pipeline trace"):
        stages = r["trace"].get("stages_ms", {})
        if stages:
            st.bar_chart(pd.DataFrame({"ms": stages}), horizontal=True)
        st.json({k: v for k, v in r["trace"].items() if k != "hits"} | {"flags": f})


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("🧠 GPU Architecture RAG")
    st.caption("NVIDIA vs AMD whitepapers · runs fully on this Mac")

    st.subheader("Services")
    for name, (ok, detail) in health().items():
        st.write(f"{'🟢' if ok else '🔴'} **{name}** · {detail}")
    if st.button("Refresh status"):
        st.rerun()

    st.subheader("Settings")
    models = chat_models()
    C.GEN_MODEL = st.selectbox("Chat model", models,
                               index=models.index(C.GEN_MODEL) if C.GEN_MODEL in models else 0)
    check_grounding = st.toggle("Grounding check", value=False,
                                help="Second LLM call that scores the answer against the sources. Doubles latency.")
    C.TOP_N = st.slider("Sections per answer (Ask)", 2, 8, C.TOP_N)
    C.COMPARE_TOP_N = st.slider("Sections per vendor (Compare)", 1, 4, C.COMPARE_TOP_N)

tab_chat, tab_library, tab_lab, tab_upload, tab_audit = st.tabs(
    ["💬 Ask & Compare", "📚 Library", "🧪 Retrieval lab", "📤 Add documents", "📜 Audit log"])

# ---------------- ask & compare ----------------
with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []

    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 0.6])
    with c1:
        mode = st.radio("Mode", ["Ask", "Compare NVIDIA vs AMD"], horizontal=True)
    with c2:
        vendor_label = st.selectbox("Vendor", ["Both", "NVIDIA", "AMD"], disabled=mode != "Ask")
    with c3:
        segment = SEGMENTS[st.selectbox("Segment", list(SEGMENTS))]
    with c4:
        st.write("")
        if st.button("Clear chat", width="stretch"):
            st.session_state.history = []
            st.rerun()
    vendor = None if vendor_label == "Both" or mode != "Ask" else vendor_label.lower()

    suggestions = LEARN_QUESTIONS if mode == "Ask" else COMPARE_QUESTIONS
    s1, s2 = st.columns([4, 1])
    with s1:
        picked = st.selectbox("Suggested questions", ["(type your own below)"] + suggestions)
    with s2:
        st.write("")
        run_pick = st.button("▶ Ask this", disabled=picked.startswith("("), width="stretch")

    for m in st.session_state.history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant" and m.get("result"):
                render_result(m["result"])

    typed = st.chat_input("Ask about NVIDIA or AMD GPU architecture…")
    question = typed or (picked if run_pick else None)
    if question:
        from rag.query import ask, compare, to_dict

        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.history]
        st.session_state.history.append({"role": "user", "content": question})
        with st.spinner(f"{mode} with {C.GEN_MODEL}… (the first question loads models)"):
            if mode == "Ask":
                res = ask(question, history=history, check_grounding=check_grounding, vendor=vendor, segment=segment)
            else:
                res = compare(question, history=history, check_grounding=check_grounding, segment=segment)
        st.session_state.history.append({"role": "assistant", "content": res.answer, "result": to_dict(res)})
        st.rerun()

# ---------------- library ----------------
with tab_library:
    try:
        docs = pg("""select d.doc_key, d.meta, d.n_chunks, count(p.*) as sections, max(p.page) as pages
                     from documents d left join parents p using (doc_key) group by 1,2,3 order by 1""")
    except Exception:  # noqa: BLE001
        docs = pd.DataFrame()
    if docs.empty:
        st.info("No documents indexed yet. Run ingestion (see the Add documents tab).")
    else:
        rows = [{"vendor": VENDOR_BADGE.get(m.get("vendor"), "—"), "architecture": m.get("architecture", "—"),
                 "segment": m.get("segment", "—"), "year": m.get("year"), "type": m.get("doc_type", "—"),
                 "title": m.get("title", k),
                 "pages": pg_, "sections": s, "chunks": n, "source": m.get("source_url")}
                for k, m, n, s, pg_ in docs.itertuples(index=False)]
        lib = pd.DataFrame(rows).sort_values(["vendor", "year"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Documents", len(lib))
        m2.metric("Pages parsed", int(lib["pages"].fillna(0).sum()))
        m3.metric("Searchable chunks", int(lib["chunks"].sum()))
        st.dataframe(lib, hide_index=True, width="stretch",
                     column_config={"source": st.column_config.LinkColumn("source", display_text="PDF")})

        st.subheader("Timeline")
        tl = lib.dropna(subset=["year"]).copy()
        tl["label"] = tl["architecture"] + " (" + tl["segment"] + ")"
        tl = tl[tl["type"] == "whitepaper"]  # one entry per architecture/segment
        for v in ("🟩 NVIDIA", "🟥 AMD"):
            items = tl[tl["vendor"] == v].sort_values("year")
            st.markdown(f"**{v}:** " + "  →  ".join(f"{int(y)} {a}" for y, a in zip(items["year"], items["label"])))

        st.subheader("Browse a document")
        pick = st.selectbox("Document", docs["doc_key"].tolist())
        parents = pg("select page, heading, length(text) as chars, text from parents where doc_key=%s "
                     "order by page nulls last, heading", (pick,))
        filt = st.text_input("Filter sections by keyword", "")
        if filt:
            parents = parents[parents["text"].str.contains(filt, case=False) | parents["heading"].str.contains(filt, case=False)]
        st.caption(f"{len(parents)} sections")
        for _, p in parents.head(80).iterrows():
            with st.expander(f"p.{p['page']} · {p['heading'].split(' > ')[-1][:90]} · {p['chars']} chars"):
                st.markdown(p["text"])

# ---------------- retrieval lab ----------------
with tab_lab:
    st.markdown("See what each vendor's documents return for the same query, **before** the LLM is involved. "
                "Useful to judge retrieval quality and coverage gaps.")
    q = st.text_input("Query", "matrix multiply units and supported data types")
    seg_lab = SEGMENTS[st.selectbox("Segment ", list(SEGMENTS), key="lab_seg")]
    if st.button("Search both vendors", type="primary") and q:
        from rag.retrieve import retrieve

        cols = st.columns(2)
        for col, v in zip(cols, ("nvidia", "amd")):
            with col:
                st.subheader(VENDOR_BADGE[v])
                t = time.time()
                hits = retrieve(q, [], top_n=6, where={"vendor": v, "segment": seg_lab})
                st.caption(f"hybrid search + rerank · {time.time() - t:.1f}s")
                if not hits:
                    st.warning("No results.")
                for h in hits:
                    ok = h.score >= C.MIN_RERANK_SCORE
                    st.markdown(f"{'🟢' if ok else '⚪'} `{h.score:.3f}` **{h.label}** · {h.heading.split(' > ')[-1][:70]}")
                    with st.expander("matched chunk"):
                        st.text(h.chunk[:1200])

# ---------------- add documents ----------------
with tab_upload:
    st.markdown("Add more whitepapers, for example NVIDIA **Hopper (H100)** or **Blackwell (B200)**, which require "
                "registration on nvidia.com and can't be downloaded automatically.")
    left, right = st.columns(2)
    with left:
        files = st.file_uploader("PDF, DOCX, PPTX, HTML, MD", accept_multiple_files=True)
        u_vendor = st.selectbox("Vendor ", ["nvidia", "amd"])
        u_arch = st.text_input("Architecture (e.g. Hopper, CDNA 3)", "")
        u_seg = st.selectbox("Segment  ", ["datacenter", "consumer"])
        u_year = st.number_input("Year", 2010, 2030, 2024)
        if st.button("Upload", disabled=not files or not u_arch):
            from rag.ingest import s3_client

            s3 = s3_client()
            for f in files:
                key = f"{u_vendor}/{f.name}"
                meta = {"vendor": u_vendor, "architecture": u_arch, "segment": u_seg, "year": int(u_year),
                        "title": f.name, "acl_groups": ["all"]}
                data, mb = f.getvalue(), json.dumps(meta).encode()
                s3.put_object(C.S3_BUCKET, key, io.BytesIO(data), len(data))
                s3.put_object(C.S3_BUCKET, key + ".meta.json", io.BytesIO(mb), len(mb), content_type="application/json")
                st.success(f"Uploaded {key}")
            st.info("Click **Run ingestion** to index it. A 60-page PDF takes a few minutes.")
        if st.button("Run ingestion", type="primary"):
            from rag.ingest import main as run_ingest

            with st.spinner("Parsing (Docling), chunking, embedding… unchanged files are skipped"):
                t = time.time()
                res = run_ingest()
            st.success(f"Done in {time.time() - t:.0f}s")
            st.dataframe(pd.DataFrame(res, columns=["document", "status"]), hide_index=True, width="stretch")
    with right:
        st.subheader("Bucket contents")
        try:
            from rag.ingest import s3_client

            objs = [{"key": o.object_name, "MB": round(o.size / 1e6, 2)}
                    for o in s3_client().list_objects(C.S3_BUCKET, recursive=True)
                    if not o.object_name.endswith(".meta.json")]
            st.dataframe(pd.DataFrame(objs), hide_index=True, width="stretch")
            delete_key = st.selectbox("Delete a document", ["—"] + [o["key"] for o in objs])
            if st.button("Delete", disabled=delete_key == "—"):
                s3 = s3_client()
                s3.remove_object(C.S3_BUCKET, delete_key)
                s3.remove_object(C.S3_BUCKET, delete_key + ".meta.json")
                st.warning(f"Deleted {delete_key}. Run ingestion to remove it from the index.")
        except Exception as e:  # noqa: BLE001
            st.error(f"S3 unavailable: {e}")

# ---------------- audit ----------------
with tab_audit:
    try:
        log = pg("select ts, question, answer, flags, latency_ms from audit_log order by id desc limit 200")
        if log.empty:
            st.info("No questions yet.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Questions", len(log))
            m2.metric("p50 latency", f"{log['latency_ms'].median() / 1000:.1f}s")
            m3.metric("No answer", int(log["flags"].apply(lambda f: bool((f or {}).get("no_relevant_context"))).sum()))
            log["flags"] = log["flags"].apply(json.dumps)
            st.dataframe(log, hide_index=True, width="stretch")
    except Exception:  # noqa: BLE001
        st.info("No audit log yet.")
