"""Centralized configuration for the Corrective RAG (CRAG) portfolio app.

Edit this single file to switch LLM/embedding providers, adjust chunking and
retrieval parameters, or customize system prompts before redeploying.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure Transformers skips TensorFlow imports if an incompatible TF build is installed globally.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USER_AGENT", "VeritasRAG/1.0")

APP_TITLE: str = "VeritasRAG"
APP_SUBTITLE: str = (
    "Self-Correcting Document & Web Intelligence — LangGraph CRAG with per-chunk relevance grading, "
    "autonomous web fallback, and groundedness verification."
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def get_setting(key: str, default: str = "") -> str:
    """Read a configuration value from environment variables or Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val.strip()

    try:
        import streamlit as st  # Local import keeps CLI/smoke_test usage lightweight.

        if key in st.secrets:
            secret_val = st.secrets[key]
            return str(secret_val).strip()
    except Exception:
        pass

    return default


# ---------------------------------------------------------------------------
# Provider & Model Configuration
# ---------------------------------------------------------------------------
# Supported values: "gemini" | "openrouter"
LLM_PROVIDER: str = get_setting("LLM_PROVIDER", "gemini").lower()

GEMINI_MODEL: str = get_setting("GEMINI_MODEL", "gemini-2.5-flash")
OPENROUTER_BASE_URL: str = get_setting("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL: str = get_setting("OPENROUTER_MODEL", "openrouter/free")

LLM_TEMPERATURE: float = float(get_setting("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS: int = int(get_setting("LLM_MAX_TOKENS", "1024"))

# Supported values: "huggingface" (local, zero-key) | "gemini"
EMBEDDING_PROVIDER: str = get_setting("EMBEDDING_PROVIDER", "huggingface").lower()
HF_EMBEDDING_MODEL: str = get_setting("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_EMBEDDING_MODEL: str = get_setting("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")

# ---------------------------------------------------------------------------
# Retrieval, Chunking & Routing Thresholds
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 100
DEFAULT_TOP_K: int = 4
MIN_TOP_K: int = 1
MAX_TOP_K: int = 8

# Minimum fraction of retrieved chunks that must be graded "Relevant" to skip web fallback.
RELEVANCE_THRESHOLD: float = 0.5
WEB_SEARCH_MAX_RESULTS: int = 4

# Preloaded sample document for instant 1-click demos
SAMPLE_DOC_PATH: Path = BASE_DIR / "sample_docs" / "crag_architecture_brief.md"
SAMPLE_DOC_LABEL: str = "CRAG Architecture Brief (Preloaded)"

# ---------------------------------------------------------------------------
# System Prompts
# ---------------------------------------------------------------------------
GRADER_PROMPT: str = """You are a strict yet fair retrieval relevance grader.
Given a user question and numbered document chunks, grade EACH chunk on whether it contains information useful for answering the question.

Return ONLY a valid JSON array with one object per chunk, in the exact order provided:
[
  {{"chunk_index": 1, "score": "yes" or "no", "reason": "concise 1-sentence explanation (max 20 words)"}}
]

Question: {question}

Document Chunks:
{chunks}

JSON Array Response:"""

REWRITE_PROMPT: str = """You are a search query optimizer.
Rewrite the following user question into a concise, keyword-rich web search query that preserves the core intent.
Return ONLY the rewritten search query with no quotes or extra commentary.

Original Question: {question}

Optimized Search Query:"""

GENERATE_PROMPT: str = """You are a helpful, precise AI assistant in a Corrective RAG system.
Answer the user's question using ONLY the provided context snippets.
- Cite sources inline using their labels (e.g., [Local p.1] or [Web 1]).
- If the context does not contain enough information to fully answer, explicitly state what is missing rather than guessing.
- Keep the answer well-structured and concise.

Context:
{context}

Question: {question}

Answer:"""

GROUNDEDNESS_PROMPT: str = """You are an answer verification auditor.
Compare the generated answer against the provided source context and determine whether every factual claim in the answer is supported by the context.

Return ONLY a valid JSON object with two keys:
- "grounded": "yes" (fully supported), "partial" (mostly supported with minor extrapolations), or "no" (unsupported/hallucinated)
- "reason": a concise 1-sentence explanation (max 25 words)

Context:
{context}

Generated Answer:
{answer}

JSON Response:"""
