"""Streamlit frontend for VeritasRAG — a Corrective RAG (CRAG) portfolio app."""

from __future__ import annotations

import html
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

import config
from rag_graph import (
    build_crag_graph,
    get_embeddings,
    get_llm,
    load_documents_from_path,
    load_documents_from_url,
    split_and_index_documents,
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background-color: #1E293B;
        border-right: 1px solid #334155;
    }
    .crag-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1rem;
        color: #F8FAFC;
    }
    .crag-subcard {
        background-color: #334155;
        border: 1px solid #475569;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        color: #F8FAFC;
    }
    .hero-title {
        margin: 0 0 0.35rem 0;
        font-size: 1.95rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
    }
    .hero-pill {
        display: inline-block;
        background-color: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        font-size: 0.76rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .stepper {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.4rem 0 0.9rem 0;
    }
    .step-pill {
        padding: 0.25rem 0.65rem;
        border-radius: 8px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid #475569;
        background-color: #1E293B;
        color: #94A3B8;
    }
    .step-active {
        border-color: rgba(56, 189, 248, 0.5);
        background-color: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
    }
    .step-fallback {
        border-color: rgba(251, 191, 36, 0.5);
        background-color: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
    }
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
        gap: 0.65rem;
        margin-bottom: 1rem;
    }
    .metric-box {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
    }
    .metric-label {
        color: #94A3B8;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        color: #F8FAFC;
        font-size: 1.15rem;
        font-weight: 700;
        margin-top: 0.15rem;
    }
    .badge {
        display: inline-block;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .badge-local {
        background-color: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.45);
    }
    .badge-fallback {
        background-color: rgba(245, 158, 11, 0.16);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.45);
    }
    .badge-muted {
        background-color: rgba(148, 163, 184, 0.16);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.35);
    }
    .badge-relevant {
        background-color: rgba(16, 185, 129, 0.18);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.4);
        font-size: 0.75rem;
        padding: 0.18rem 0.55rem;
    }
    .badge-irrelevant {
        background-color: rgba(244, 63, 94, 0.18);
        color: #FB7185;
        border: 1px solid rgba(251, 113, 133, 0.4);
        font-size: 0.75rem;
        padding: 0.18rem 0.55rem;
    }
    .rewrite-box {
        background-color: #334155;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.75rem 0;
        color: #F8FAFC;
    }
    .citation-chip {
        display: inline-block;
        background-color: #334155;
        border: 1px solid #475569;
        border-radius: 8px;
        padding: 0.35rem 0.65rem;
        margin: 0.25rem 0.4rem 0.25rem 0;
        font-size: 0.84rem;
        color: #F8FAFC;
    }
    .citation-chip a {
        color: #38BDF8;
        text-decoration: none;
    }
    .citation-chip a:hover {
        text-decoration: underline;
    }
    .muted-text {
        color: #94A3B8;
        font-size: 0.88rem;
    }
</style>
"""


@st.cache_resource(show_spinner="Loading local embedding model...")
def load_cached_embeddings(provider: str, google_api_key: str) -> Any:
    """Cache the embedding model across Streamlit reruns."""
    return get_embeddings(provider=provider, google_api_key=google_api_key or None)


def init_session_state() -> None:
    """Initialize Streamlit session state keys cleanly."""
    defaults = {
        "vectorstore": None,
        "indexed_source_key": None,
        "indexed_source_label": None,
        "chunk_count": 0,
        "last_result": None,
        "last_duration_s": None,
        "question_input": "",
        "auto_run": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def index_sample_document(embeddings: Any, force: bool = False) -> None:
    """Load and index the preloaded sample document into FAISS."""
    sample_key = f"sample::{config.SAMPLE_DOC_PATH}"
    if not force and st.session_state.indexed_source_key == sample_key and st.session_state.vectorstore is not None:
        return

    docs = load_documents_from_path(config.SAMPLE_DOC_PATH, display_name=config.SAMPLE_DOC_LABEL)
    vectorstore, chunk_count = split_and_index_documents(docs, embeddings)
    st.session_state.vectorstore = vectorstore
    st.session_state.indexed_source_key = sample_key
    st.session_state.indexed_source_label = config.SAMPLE_DOC_LABEL
    st.session_state.chunk_count = chunk_count


def render_route_badge(route_taken: str) -> str:
    """Return HTML badge for the CRAG routing outcome."""
    safe_route = html.escape(route_taken)
    if route_taken == "Answered from Local Docs":
        return f'<span class="badge badge-local">● {safe_route}</span>'
    if "Web Search Fallback" in route_taken:
        return f'<span class="badge badge-fallback">↻ {safe_route}</span>'
    return f'<span class="badge badge-muted">○ {safe_route}</span>'


def render_groundedness_badge(groundedness: Dict[str, str]) -> str:
    """Return HTML badge for the groundedness verification result."""
    status = groundedness.get("status", "Skipped")
    safe_status = html.escape(status)
    if status == "Grounded":
        cls = "badge-local"
    elif status == "Partially Grounded":
        cls = "badge-fallback"
    elif status == "Ungrounded":
        cls = "badge-irrelevant"
    else:
        cls = "badge-muted"
    return f'<span class="badge {cls}">Groundedness: {safe_status}</span>'


def render_pipeline_stepper(used_web: bool) -> None:
    """Render visual indicator of which LangGraph stages executed."""
    fallback_cls = "step-pill step-fallback" if used_web else "step-pill"
    fallback_label = "4. Rewrite & Web Search ✓" if used_web else "4. Web Fallback (Skipped)"
    st.markdown(
        f"""
        <div class="stepper">
            <span class="step-pill step-active">1. Retrieve ✓</span>
            <span class="step-pill step-active">2. Grade Chunks ✓</span>
            <span class="step-pill step-active">3. Conditional Router ✓</span>
            <span class="{fallback_cls}">{fallback_label}</span>
            <span class="step-pill step-active">5. Generate ✓</span>
            <span class="step-pill step-active">6. Groundedness ✓</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_citations(citations: List[Dict[str, Any]]) -> None:
    """Render clickable source citations for local PDFs/docs and web results."""
    if not citations:
        st.caption("No citations recorded for this response.")
        return

    chips_html: List[str] = []
    for item in citations:
        label = html.escape(str(item.get("label", "Source")))
        title = html.escape(str(item.get("title", "Document")))
        url = str(item.get("url") or "").strip()
        page = item.get("page")

        if url:
            safe_url = html.escape(url, quote=True)
            page_suffix = f" (p.{html.escape(str(page))})" if page else ""
            chips_html.append(
                f'<span class="citation-chip"><strong>{label}</strong> · '
                f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">{title}{page_suffix} ↗</a></span>'
            )
        else:
            page_suffix = f" — Page {html.escape(str(page))}" if page else ""
            chips_html.append(
                f'<span class="citation-chip"><strong>{label}</strong> · {title}{page_suffix}</span>'
            )

    st.markdown("".join(chips_html), unsafe_allow_html=True)


def render_execution_trace(result: Dict[str, Any], duration_s: float | None) -> None:
    """Render the Live Execution Trace / Routing Status Panel."""
    route_taken = result.get("route_taken", "Answered from Local Docs")
    rewritten_query = result.get("rewritten_query", "")
    chunk_grades = result.get("chunk_grades", [])
    citations = result.get("citations", [])
    trace_steps = result.get("trace_steps", [])
    relevance_ratio = result.get("relevance_ratio", 0.0)
    used_web = bool(result.get("used_web_search", False))
    relevant_count = sum(1 for c in chunk_grades if c.get("score") == "Relevant")
    latency_label = f"{duration_s:.2f}s" if duration_s is not None else "—"

    st.markdown("### 🔎 Live Execution Trace & Routing Status")
    render_pipeline_stepper(used_web)

    st.markdown(
        f"""
        <div class="crag-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>{render_route_badge(route_taken)}</div>
                <div class="muted-text">Threshold: <strong>{config.RELEVANCE_THRESHOLD:.0%}</strong></div>
            </div>
        </div>
        <div class="metric-grid">
            <div class="metric-box">
                <div class="metric-label">Execution Time</div>
                <div class="metric-value">{html.escape(latency_label)}</div>
            </div>
            <div class="metric-box">
                <div class="metric-label">Chunks Relevant</div>
                <div class="metric-value">{relevant_count} / {len(chunk_grades)}</div>
            </div>
            <div class="metric-box">
                <div class="metric-label">Relevance Ratio</div>
                <div class="metric-value">{relevance_ratio:.0%}</div>
            </div>
            <div class="metric-box">
                <div class="metric-label">Sources Cited</div>
                <div class="metric-value">{len(citations)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if rewritten_query:
        st.markdown(
            f"""
            <div class="rewrite-box">
                <div class="muted-text" style="margin-bottom:0.2rem;">Rewritten Web Search Query</div>
                <strong>{html.escape(rewritten_query)}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_grades, col_sources = st.columns([3, 2], gap="medium")

    with col_grades:
        st.markdown("#### Per-Chunk Relevance Grades")
        if not chunk_grades:
            st.info("No local document chunks were evaluated.")
        else:
            for chunk in chunk_grades:
                is_rel = chunk.get("score") == "Relevant"
                pill_cls = "badge-relevant" if is_rel else "badge-irrelevant"
                score_text = html.escape(str(chunk.get("score", "Not Relevant")))
                source_text = html.escape(str(chunk.get("source", "Doc")))
                page_text = html.escape(str(chunk.get("page", "?")))
                reason_text = html.escape(str(chunk.get("reason", "")))
                preview_text = html.escape(str(chunk.get("preview", "")))

                st.markdown(
                    f"""
                    <div class="crag-subcard">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.35rem;">
                            <span><strong>Chunk #{chunk.get("chunk_index")}</strong> · <span class="muted-text">{source_text} (p.{page_text})</span></span>
                            <span class="badge {pill_cls}">{score_text}</span>
                        </div>
                        <div style="font-size:0.88rem; margin-bottom:0.35rem;"><em>{reason_text}</em></div>
                        <div class="muted-text" style="font-size:0.80rem;">“{preview_text}…”</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_sources:
        st.markdown("#### Source Citations")
        render_citations(citations)

        if trace_steps:
            with st.expander("LangGraph Node Log", expanded=False):
                for step_num, step_msg in enumerate(trace_steps, start=1):
                    st.markdown(f"`{step_num}.` {step_msg}")


def execute_query(
    question: str,
    llm_provider: str,
    api_key_input: str,
    model_name: str,
    top_k: int,
    web_fallback_enabled: bool,
) -> None:
    """Execute the LangGraph CRAG pipeline and store observability state."""
    if not question.strip():
        st.warning("Please enter a question.")
        return
    if not api_key_input.strip():
        st.error(
            f"Missing API key for `{llm_provider}`. Enter it in the sidebar or set it in `.env` / `st.secrets`."
        )
        return

    with st.spinner("Running Retrieve → Grade → Route → Generate → Groundedness Check..."):
        t0 = time.perf_counter()
        try:
            llm = get_llm(provider=llm_provider, api_key=api_key_input.strip(), model_name=model_name.strip())
            graph = build_crag_graph(
                vectorstore=st.session_state.vectorstore,
                llm=llm,
                top_k=top_k,
                relevance_threshold=config.RELEVANCE_THRESHOLD,
                tavily_api_key=config.get_setting("TAVILY_API_KEY"),
            )
            result = graph.invoke(
                {
                    "question": question.strip(),
                    "web_fallback_enabled": web_fallback_enabled,
                    "trace_steps": [],
                }
            )
            st.session_state.last_result = result
            st.session_state.last_duration_s = time.perf_counter() - t0
        except Exception as exc:
            err_str = str(exc)
            if "429" in err_str or "rate limit" in err_str.lower():
                st.error(
                    f"Rate limit reached for `{llm_provider}` (`429`). "
                    "OpenRouter's free tier allows 50 requests/day & 20/min. "
                    "Switch **LLM Provider** in the sidebar to **Google Gemini (Free Tier)** "
                    "(free key at aistudio.google.com/apikey) or retry after reset."
                )
            else:
                st.error(f"Pipeline execution error: {exc}")


def main() -> None:
    st.set_page_config(
        page_title=f"{config.APP_TITLE} — Corrective RAG",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    with st.sidebar:
        st.title(f"🧭 {config.APP_TITLE}")
        st.caption("Free-tier, zero-DB Corrective RAG portfolio studio.")

        provider_options = ["gemini", "openrouter"]
        default_idx = 0 if config.LLM_PROVIDER not in provider_options else provider_options.index(config.LLM_PROVIDER)
        llm_provider = st.selectbox(
            "LLM Provider",
            options=provider_options,
            index=default_idx,
            format_func=lambda p: "Google Gemini (Free Tier)" if p == "gemini" else "OpenRouter",
        )

        if llm_provider == "gemini":
            api_key_input = st.text_input(
                "Google API Key",
                value=config.get_setting("GOOGLE_API_KEY"),
                type="password",
                help="Required for Gemini LLM. Set GOOGLE_API_KEY in .env or st.secrets for 1-click demos.",
            )
            model_name = st.text_input("Gemini Model", value=config.GEMINI_MODEL)
        else:
            api_key_input = st.text_input(
                "OpenRouter API Key",
                value=config.get_setting("OPENROUTER_API_KEY"),
                type="password",
                help="Set OPENROUTER_API_KEY in .env, st.secrets, or enter here.",
            )
            model_name = st.text_input("OpenRouter Model", value=config.OPENROUTER_MODEL)

        st.divider()
        st.subheader("Retrieval & Routing")
        top_k = st.slider(
            "Top-K Chunks",
            min_value=config.MIN_TOP_K,
            max_value=config.MAX_TOP_K,
            value=config.DEFAULT_TOP_K,
        )
        web_fallback_enabled = st.toggle(
            "Web Fallback Toggle",
            value=True,
            help="When enabled, low local relevance triggers query rewriting and DuckDuckGo/Tavily search.",
        )

        st.divider()
        st.subheader("Active Document Source")
        doc_source_mode = st.radio(
            "Select source",
            options=["Sample Doc (Preloaded)", "Upload PDF / TXT / MD", "Document URL"],
            label_visibility="collapsed",
        )

        google_emb_key = api_key_input if llm_provider == "gemini" else config.get_setting("GOOGLE_API_KEY")
        embeddings = load_cached_embeddings(config.EMBEDDING_PROVIDER, google_emb_key)

        if doc_source_mode == "Sample Doc (Preloaded)":
            sample_key = f"sample::{config.SAMPLE_DOC_PATH}"
            force_reset = st.button("Load / Reset Sample Doc", use_container_width=True)
            if force_reset or st.session_state.indexed_source_key != sample_key or st.session_state.vectorstore is None:
                with st.spinner("Indexing preloaded sample document..."):
                    index_sample_document(embeddings, force=force_reset)

        elif doc_source_mode == "Upload PDF / TXT / MD":
            uploaded_file = st.file_uploader("Upload file", type=["pdf", "txt", "md"])
            if uploaded_file is not None:
                upload_key = f"upload::{uploaded_file.name}::{uploaded_file.size}"
                if st.session_state.indexed_source_key != upload_key:
                    with st.spinner(f"Indexing {uploaded_file.name}..."):
                        suffix = Path(uploaded_file.name).suffix
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(uploaded_file.getvalue())
                            tmp_path = tmp.name
                        try:
                            docs = load_documents_from_path(tmp_path, display_name=uploaded_file.name)
                            vectorstore, chunk_count = split_and_index_documents(docs, embeddings)
                            st.session_state.vectorstore = vectorstore
                            st.session_state.indexed_source_key = upload_key
                            st.session_state.indexed_source_label = uploaded_file.name
                            st.session_state.chunk_count = chunk_count
                        except Exception as exc:
                            st.error(f"Failed to index upload: {exc}")
                        finally:
                            if os.path.exists(tmp_path):
                                os.unlink(tmp_path)

        else:
            doc_url = st.text_input("Document or Web URL", placeholder="https://arxiv.org/pdf/2307.09288.pdf")
            if st.button("Fetch & Index URL", use_container_width=True) and doc_url.strip():
                with st.spinner("Fetching and indexing URL..."):
                    try:
                        docs = load_documents_from_url(doc_url.strip())
                        vectorstore, chunk_count = split_and_index_documents(docs, embeddings)
                        st.session_state.vectorstore = vectorstore
                        st.session_state.indexed_source_key = f"url::{doc_url.strip()}"
                        st.session_state.indexed_source_label = doc_url.strip()
                        st.session_state.chunk_count = chunk_count
                    except Exception as exc:
                        st.error(f"Failed to load URL: {exc}")

        if st.session_state.vectorstore is not None:
            st.success(
                f"Indexed: **{st.session_state.indexed_source_label}** ({st.session_state.chunk_count} chunks)"
            )
        else:
            st.warning("No document indexed yet.")

    # Main Workspace Header
    st.markdown(
        f"""
        <div class="crag-card">
            <span class="hero-pill">LangGraph · FAISS · Self-Reflective RAG</span>
            <h1 class="hero-title">🧭 {html.escape(config.APP_TITLE)}</h1>
            <p class="muted-text" style="margin:0;">{html.escape(config.APP_SUBTITLE)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1-Click Recruiter / Visitor Quick Prompts
    col_q1, col_q2 = st.columns(2)
    with col_q1:
        if st.button("📄 1-Click Demo: Local Doc Query", use_container_width=True):
            st.session_state.question_input = "How does Corrective RAG decide when to trigger web search fallback?"
            st.session_state.auto_run = True
    with col_q2:
        if st.button("🌐 1-Click Demo: Web Search Fallback", use_container_width=True):
            st.session_state.question_input = "What are the latest highlights of LangGraph and Python 3.13?"
            st.session_state.auto_run = True

    with st.form("crag_query_form", clear_on_submit=False):
        question = st.text_input(
            "Ask a question against the active document (with automatic web fallback if local relevance is low):",
            key="question_input",
            placeholder="e.g., What chunk size and embedding model does this CRAG pipeline use?",
        )
        col_submit, col_clear = st.columns([4, 1])
        with col_submit:
            submitted = st.form_submit_button("Run VeritasRAG", type="primary", use_container_width=True)
        with col_clear:
            cleared = st.form_submit_button("Clear", use_container_width=True)

    if cleared:
        st.session_state.last_result = None
        st.session_state.last_duration_s = None
        st.session_state.auto_run = False
    elif submitted or st.session_state.auto_run:
        st.session_state.auto_run = False
        execute_query(
            question=question,
            llm_provider=llm_provider,
            api_key_input=api_key_input,
            model_name=model_name,
            top_k=top_k,
            web_fallback_enabled=web_fallback_enabled,
        )

    if st.session_state.last_result:
        res = st.session_state.last_result
        groundedness = res.get("groundedness", {"status": "Skipped", "reason": ""})

        st.markdown("### 💡 Answer")
        st.markdown(
            f"""
            <div class="crag-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    {render_groundedness_badge(groundedness)}
                    <span class="muted-text">{html.escape(groundedness.get("reason", ""))}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown(res.get("generation", "No answer generated."))
        st.divider()
        render_execution_trace(res, st.session_state.last_duration_s)


if __name__ == "__main__":
    main()
