# Project Report: VeritasRAG — Self-Correcting Document & Web Intelligence

**Repository:** `https://github.com/sathwikkumar1207/VeritasRAG`  
**Stack:** Python 3.11 · LangGraph · LangChain · FAISS · HuggingFace `all-MiniLM-L6-v2` · DuckDuckGo (`ddgs`) · Google Gemini / OpenRouter · Streamlit

---

## 1. Executive Summary
**VeritasRAG** is a production-structured Corrective Retrieval-Augmented Generation (CRAG) application designed to solve one of the primary failure modes of naive RAG systems: **unverified context injection and hallucination when a local knowledge base lacks the answer**.

The system was refactored from a tightly coupled, paid-service prototype (originally dependent on OpenAI embeddings, Anthropic Claude, Qdrant, and Tavily) into a modular, zero-infrastructure portfolio application that deploys cleanly on free-tier cloud hosting in minutes while providing complete pipeline observability to end users.

---

## 2. Problem Statement & Motivation
Standard RAG pipelines follow a linear `Retrieve → Generate` pattern:
1. If a user asks a question outside the uploaded document's scope, vector similarity still returns the "least dissimilar" chunks.
2. Passing irrelevant chunks directly to the generator LLM produces confident hallucinations or unhelpful refusals.
3. Users and reviewers cannot see *why* an answer was produced, which chunks were actually relevant, or whether claims were grounded in retrieved evidence.

**VeritasRAG** addresses these gaps by introducing an explicit **self-reflection loop** powered by a LangGraph state machine (`CRAGState`), paired with a **Live Execution Trace** UI.

---

## 3. System Architecture & LangGraph Workflow

### 3.1 Decoupled 3-Layer Module Design
| Layer | File | Responsibility |
| :--- | :--- | :--- |
| **Configuration** | `config.py` | Centralizes provider switches, model identifiers, chunking/retrieval hyperparameters, sample document path, and all four system prompts. Reads from `.env` and Streamlit `st.secrets`. |
| **Orchestration** | `rag_graph.py` | Stateless LangGraph builder (`build_crag_graph`), document loaders (`PyPDFLoader`, `TextLoader`, `WebBaseLoader`), `FAISS` indexing, LLM/embedding factories, and web search fallback. Contains zero UI code. |
| **Presentation** | `app.py` | Dark-mode Streamlit interface managing session state, document ingestion, sidebar runtime controls, 1-click demos, and the Live Execution Trace panel. |

### 3.2 State Machine Execution Flow
1. **`retrieve`:** Queries the in-memory `FAISS` index for `top_k` chunks (`k = 1..8`, default `4`) using normalized `all-MiniLM-L6-v2` embeddings.
2. **`grade_documents`:** Evaluates all retrieved chunks in a **single batched LLM call** (`GRADER_PROMPT`), producing structured JSON grades (`"Relevant"` / `"Not Relevant"` plus a concise justification per chunk) and filtering out irrelevant chunks.
3. **`route_after_grading` (Conditional Edge):** Computes `relevance_ratio = relevant_chunks / total_chunks`.
   - If `relevant_chunks > 0` and `relevance_ratio >= RELEVANCE_THRESHOLD` (`0.50`), routes directly to **`generate`** (`Answered from Local Docs`).
   - Otherwise, if `web_fallback_enabled` is `True`, routes to **`rewrite_query`** (`Low Local Relevance -> Query Rewritten -> Web Search Fallback`).
   - If `web_fallback_enabled` is `False`, skips web search and routes to **`generate`** (`Low Local Relevance (Web Fallback Disabled)`).
4. **`rewrite_query`:** Transforms the conversational user prompt into a concise, keyword-optimized search query (`REWRITE_PROMPT`).
5. **`web_search`:** Executes live search via `ddgs` (`DDGS().text`) as a zero-key default, or `TavilySearchResults` when `TAVILY_API_KEY` is supplied.
6. **`generate`:** Synthesizes the answer strictly from surviving local chunks and/or web snippets (`GENERATE_PROMPT`), attaching deduplicated source metadata (`[Local p.X]` and clickable `[Web N]` URLs).
7. **`groundedness_check`:** Audits the generated answer against the final context (`GROUNDEDNESS_PROMPT`), classifying the output as `Grounded`, `Partially Grounded`, `Ungrounded`, or `Skipped`.

---

## 4. Key Engineering Decisions & Optimizations

### 4.1 Zero-Infrastructure Portability
- **In-Memory FAISS + Local CPU Embeddings:** Eliminates external Qdrant/Pinecone clusters and paid OpenAI embedding calls. `sentence-transformers/all-MiniLM-L6-v2` (384-d) is cached via `@st.cache_resource` across Streamlit reruns.
- **TensorFlow/NumPy Conflict Guard:** Both `config.py` and `rag_graph.py` set `TRANSFORMERS_NO_TF=1` and `USE_TF=0` prior to importing HuggingFace components, preventing `transformers` from loading incompatible TensorFlow builds in mixed Python environments.

### 4.2 Batched Chunk Grading (API Quota & Latency Optimization)
- **Initial Implementation:** Graded chunks sequentially in a loop (`k` separate LLM calls per query), resulting in **6–7 LLM calls per query**—quickly exhausting OpenRouter's 50 requests/day free tier.
- **Optimization:** Consolidated chunk grading into a single structured JSON-array prompt (`GRADER_PROMPT`), reducing total LLM calls per query to **3 calls** on the local path (or **4 calls** with web fallback)—cutting API usage and grading latency by ~50% while retaining per-chunk traceability.

### 4.3 Error Isolation & Resilience
- **Distinguishing Parse Errors from Transport/API Errors:** `grade_documents` and `groundedness_check` isolate JSON parsing fallbacks (`ValueError`, `json.JSONDecodeError`) from upstream LLM HTTP errors (`404`, `429`, `401`), surfacing actionable UI errors (including a tailored `429` rate-limit guidance banner) rather than silently misclassifying chunks as `"Not Relevant"`.
- **Upgraded DuckDuckGo Client:** Migrated from deprecated `duckduckgo-search==8.1.1` (which returned empty results on live DuckDuckGo endpoints) to `ddgs==9.16.1`, restoring reliable structured title/URL/snippet retrieval.

---

## 5. Verification & Testing Methodology

| Verification Layer | Mechanism | What Was Validated |
| :--- | :--- | :--- |
| **Offline Smoke Test (`python smoke_test.py`)** | `FakeListChatModel` + mock web search + real `FAISS` & `all-MiniLM-L6-v2` | Module imports, chunking of `sample_docs/crag_architecture_brief.md` (12 chunks), `Answered from Local Docs` route, and `Low Local Relevance -> Query Rewritten -> Web Search Fallback` route. |
| **Live LLM Smoke Test (`python smoke_test.py --live`)** | Real OpenRouter (`openrouter/free`) inference | End-to-end grading, generation, `[Local p.1]` citations, and `Grounded` verdict. |
| **Live Web Search Check** | `ddgs==9.16.1` (`DDGS().text`) | Verified structured URLs, titles, and snippets returned for live queries. |
| **Server Health Check** | Headless `streamlit run app.py` + `/_stcore/health` probe | Verified clean startup and HTTP `200 ok` response without runtime import errors. |

---

## 6. Security & Secret Management
- API keys are loaded via `config.get_setting()`, checking `.env` first and `st.secrets` second so the same codebase runs identically locally and on Streamlit Community Cloud.
- `.gitignore` excludes `.env`, `.env.*` (except `.env.example`), `.streamlit/secrets.toml`, virtual environments, and cache artifacts.
- Dynamic text rendered in HTML trace cards (`question`, `rewritten_query`, `chunk_preview`, `reason`, `url`, `title`) is escaped with `html.escape()` to prevent markup injection.

---

## 7. Known Limitations & Future Enhancements
- **Free-Tier Rate Limits:** OpenRouter's unpaid `:free` tier is capped at 50 requests/day and 20 requests/minute; Google Gemini's free tier (`aistudio.google.com/apikey`) is recommended for sustained interactive demos.
- **Ephemeral Vector Index:** In-memory `FAISS` resets when a Streamlit session/container restarts; persisting indices to disk or adding multi-document collections is a straightforward extension.
- **Future Work:** Add streaming token output in `app.py`, conversational memory across follow-up turns, and automated evaluation metrics (RAGAS faithfulness/context recall) in `smoke_test.py`.
