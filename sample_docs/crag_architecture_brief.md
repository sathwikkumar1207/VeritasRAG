# Corrective Retrieval-Augmented Generation (CRAG): Architecture & Portfolio Guide

## 1. Overview
Corrective Retrieval-Augmented Generation (CRAG) is a self-reflective RAG architecture designed to prevent hallucinations when a local vector store returns incomplete, outdated, or irrelevant context. Instead of blindly passing retrieved chunks to a generator LLM, CRAG introduces an explicit **document relevance evaluation step** and a **conditional fallback router** that rewrites the query and performs live web search whenever local knowledge falls short.

## 2. Core Pipeline Stages

### Stage 1: Document Ingestion & FAISS Vector Indexing
Documents (PDF, Markdown, plain text, or web URLs) are split into overlapping chunks using `RecursiveCharacterTextSplitter` with a default chunk size of 500 characters and 100-character overlap. Each chunk is embedded into dense vectors using the lightweight local HuggingFace model `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) or Google Gemini embeddings, then stored in an in-memory **FAISS** index requiring zero external database infrastructure.

### Stage 2: Top-K Semantic Retrieval
When a user submits a query, the FAISS retriever fetches the `Top-K` most semantically similar chunks (default `K = 4`). Metadata such as source filename, section heading, or PDF page number is preserved on every chunk for downstream citation rendering.

### Stage 3: Per-Chunk Relevance Grading
Each retrieved chunk is evaluated independently by the grader LLM (`Gemini` or `OpenRouter`). The grader outputs structured JSON containing:
- `score`: `"yes"` (Relevant) or `"no"` (Not Relevant)
- `reason`: A concise justification explaining why the chunk supports or misses the user's question.

Irrelevant chunks are filtered out before generation, eliminating noisy context injection.

### Stage 4: Conditional Routing & Query Rewriting
CRAG computes the **relevance ratio** (`relevant_chunks / total_retrieved_chunks`) and compares it against `RELEVANCE_THRESHOLD` (default `0.50`):
- **High Local Relevance** (`relevant_chunks > 0` and `ratio >= RELEVANCE_THRESHOLD`): The graph routes directly to **Generate Answer** using the verified local chunks (`Answered from Local Docs`).
- **Low Local Relevance** (`relevant_chunks == 0` or `ratio < RELEVANCE_THRESHOLD`): If Web Fallback is enabled, the graph routes to **Rewrite Query** to transform the conversational question into a focused search-engine query, then executes **Web Search Fallback** via DuckDuckGo (zero-key default) or Tavily (optional API key).

### Stage 5: Answer Generation & Groundedness Verification
The generator synthesizes a concise answer from the surviving local chunks and any web search results, attaching inline citations (`[Local p.X]` or `[Web Source]`). Finally, a **Groundedness Check** node verifies whether the generated claims are actually supported by the provided context, returning a `Grounded`, `Partially Grounded`, or `Ungrounded` status badge for full pipeline transparency.

## 3. Why CRAG Matters for Production AI
1. **Resilience to Corpus Gaps**: Standard RAG fails silently or hallucinates when a document lacks recent facts; CRAG detects the gap and falls back to live search.
2. **Zero-Infrastructure Portability**: Using in-memory FAISS and local `all-MiniLM-L6-v2` embeddings removes paid vector DB dependencies, enabling 1-click deployment on Streamlit Community Cloud.
3. **Full Observability**: Exposing route decisions, per-chunk grades, rewritten queries, and groundedness checks makes the system auditable for recruiters, engineers, and end users.
