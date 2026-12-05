# 🧭 VeritasRAG — Self-Correcting Document & Web Intelligence

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.4-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.46-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS%20(In--Memory)-0467DF)](https://github.com/facebookresearch/faiss)

**VeritasRAG** is a standalone, zero-infrastructure **Corrective Retrieval-Augmented Generation (CRAG)** application engineered with **LangGraph**, **FAISS**, **HuggingFace Sentence-Transformers**, and **Streamlit**.

Unlike standard RAG pipelines that blindly pass irrelevant retrieved chunks to an LLM—causing silent hallucinations—VeritasRAG evaluates retrieval quality *before* generation, automatically rewrites low-relevance queries, falls back to live web search (**DuckDuckGo** zero-key default or optional **Tavily**), and audits its final answer for groundedness with full UI observability.

> 📄 Read the full architectural breakdown in **[PROJECT_REPORT.md](PROJECT_REPORT.md)**.

---

## ✨ Key Features

- **Self-Reflective LangGraph State Machine (`rag_graph.py`):** Implements `Retrieve → Batch Grade Chunks → Conditional Router → Query Rewrite & Web Search Fallback → Generate Answer → Groundedness Check`.
- **Single-Call Batched Relevance Grading:** Evaluates all retrieved `Top-K` chunks in one structured JSON LLM call, cutting per-query API usage roughly in half compared to per-chunk loops while preserving per-chunk scores and reasoning.
- **Zero-Infrastructure Free-Tier Stack:**
  - **LLM Switch (`LLM_PROVIDER`):** Supports **Google Gemini** (`langchain-google-genai`) and **OpenRouter** (`langchain-openai` custom `base_url`) via a single setting in `config.py`.
  - **Embeddings & Vector Store:** Local CPU `sentence-transformers/all-MiniLM-L6-v2` embeddings + in-memory `FAISS` (no Qdrant, Pinecone, or external DB server required).
  - **Web Search Fallback:** Zero-key `ddgs` DuckDuckGo search by default, with automatic upgrade to Tavily if `TAVILY_API_KEY` is provided.
- **Dark-Mode Observability UI (`app.py`):**
  - **1-Click Visitor Demos:** Preloaded `sample_docs/crag_architecture_brief.md` + 1-click sample buttons for both Local Doc and Web Fallback routes.
  - **Live Execution Trace Panel:** Displays the 6-step pipeline stepper, route badge, 4-metric summary bar (execution time, relevant chunk count, relevance ratio, citations), rewritten search query banner, per-chunk relevance cards, and clickable citations.
  - **Runtime Controls:** Adjust `LLM Provider`, `Top-K Chunks`, `Web Fallback Toggle`, and `Active Document Source` (`Sample Doc`, `Upload PDF / TXT / MD`, or `Document URL`) live in the sidebar.

---

## 🏗️ Architecture Flow

```text
User Query
   │
   ▼
[1. Retrieve] ──────────► In-memory FAISS index (all-MiniLM-L6-v2, Top-K chunks)
   │
   ▼
[2. Batch Grade Chunks] ► Single LLM call returns per-chunk "Relevant" / "Not Relevant" + reason
   │
   ▼
[3. Conditional Router] ─ Relevant ratio >= RELEVANCE_THRESHOLD (0.50)?
   │
   ├── YES ("Answered from Local Docs") ───────────────────────────────┐
   │                                                                   │
   └── NO  ("Low Local Relevance -> Query Rewritten -> Web Fallback")  │
         │                                                             │
         ▼                                                             ▼
   [4. Rewrite Query] ──► [5. Web Search (DuckDuckGo / Tavily)] ──► [6. Generate Answer]
                                                                       │
                                                                       ▼
                                                            [7. Groundedness Check]
                                                                       │
                                                                       ▼
                                                     Answer + Live Execution Trace UI
```

---

## 📁 Project Structure

```text
VeritasRAG/
├── .streamlit/
│   └── config.toml                # Custom dark theme (#0F172A / #1E293B / #F8FAFC)
├── sample_docs/
│   └── crag_architecture_brief.md # Preloaded document for instant 1-click demos
├── .env.example                   # Environment variable template
├── .gitignore                     # Excludes .env, secrets, caches, and temp files
├── app.py                         # Streamlit frontend, sidebar controls & trace UI
├── config.py                      # Centralized models, thresholds, chunking & prompts
├── rag_graph.py                   # LangGraph pipeline, loaders, FAISS & web search
├── requirements.txt               # Clean pinned dependencies
├── smoke_test.py                  # Offline & live (--live) end-to-end verification
├── PROJECT_REPORT.md              # Detailed engineering & architecture report
└── README.md                      # Setup, testing & deployment documentation
```

---

## 🚀 Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sathwikkumar1207/VeritasRAG.git
   cd VeritasRAG
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add **one** free-tier LLM key:
   - **Google Gemini (Recommended for higher free daily quota):** Get a key at [Google AI Studio](https://aistudio.google.com/apikey) and set `LLM_PROVIDER=gemini` + `GOOGLE_API_KEY=...`.
   - **OpenRouter:** Get a key at [OpenRouter Keys](https://openrouter.ai/keys) and set `LLM_PROVIDER=openrouter` + `OPENROUTER_API_KEY=...` + `OPENROUTER_MODEL=openrouter/free`.

   *(No key is needed for local embeddings or DuckDuckGo web search.)*

4. **Run the smoke test:**
   ```bash
   # Fast offline verification (imports, FAISS indexing, local & fallback routes):
   python smoke_test.py

   # Live API verification using your configured key:
   python smoke_test.py --live
   ```

5. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ 1-Click Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (`.env` is automatically ignored by `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your `VeritasRAG` repository, branch `main`, and **Main file path**: `app.py`.
4. Open **Advanced settings → Secrets** and add your TOML credentials:
   ```toml
   LLM_PROVIDER = "gemini"
   GOOGLE_API_KEY = "your-google-api-key"

   # Or for OpenRouter:
   # LLM_PROVIDER = "openrouter"
   # OPENROUTER_API_KEY = "sk-or-v1-..."
   # OPENROUTER_MODEL = "openrouter/free"
   ```
5. Click **Deploy** — visitors can immediately test the preloaded sample document in one click without uploading any files.

---

## ⚙️ Quick Customization (`config.py`)

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `"gemini"` | Switch between `"gemini"` and `"openrouter"` |
| `GEMINI_MODEL` | `"gemini-2.5-flash"` | Default Gemini chat model |
| `OPENROUTER_MODEL` | `"openrouter/free"` | OpenRouter model slug |
| `EMBEDDING_PROVIDER` | `"huggingface"` | `"huggingface"` (local CPU) or `"gemini"` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | Text splitter window and overlap |
| `DEFAULT_TOP_K` | `4` | Default chunks retrieved from FAISS |
| `RELEVANCE_THRESHOLD` | `0.5` | Minimum relevant chunk ratio to skip web fallback |

##DEPLOY LINK :https://veritasrag-7jfbbsubhjywl66wjnc9vn.streamlit.app/
