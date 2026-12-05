"""LangGraph state machine and RAG helpers for Corrective RAG (CRAG)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypedDict
from urllib.parse import urlparse

# Avoid TensorFlow auto-import issues when Transformers runs alongside NumPy 2.x.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph

import config


class CRAGState(TypedDict, total=False):
    """State passed across Corrective RAG LangGraph nodes."""

    question: str
    rewritten_query: str
    documents: List[Document]
    chunk_grades: List[Dict[str, Any]]
    relevance_ratio: float
    web_fallback_enabled: bool
    used_web_search: bool
    route_taken: str
    citations: List[Dict[str, Any]]
    generation: str
    groundedness: Dict[str, str]
    trace_steps: List[str]


# ---------------------------------------------------------------------------
# Document Loading & In-Memory FAISS Indexing
# ---------------------------------------------------------------------------
def load_documents_from_path(file_path: str | Path, display_name: Optional[str] = None) -> List[Document]:
    """Load a local PDF, Markdown, or text file into LangChain Documents."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
    elif ext in {".txt", ".md"}:
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Please upload PDF, TXT, or MD.")

    docs = loader.load()
    label = display_name or path.name
    for idx, doc in enumerate(docs, start=1):
        doc.metadata["source"] = label
        doc.metadata["source_type"] = "local"
        if "page" in doc.metadata and isinstance(doc.metadata["page"], int):
            # PyPDFLoader uses 0-indexed pages; normalize to 1-indexed for UI display.
            doc.metadata["page_display"] = doc.metadata["page"] + 1
        else:
            doc.metadata["page_display"] = idx
    return docs


def load_documents_from_url(url: str) -> List[Document]:
    """Load a remote PDF or web page URL into LangChain Documents."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Please enter a valid http:// or https:// URL.")

    if parsed.path.lower().endswith(".pdf"):
        loader = PyPDFLoader(url.strip())
    else:
        loader = WebBaseLoader(url.strip())
        loader.requests_per_second = 1

    docs = loader.load()
    non_empty_docs = [doc for doc in docs if doc.page_content and doc.page_content.strip()]
    if not non_empty_docs:
        raise ValueError("No readable text could be extracted from that URL (it may require JavaScript or block scraping).")

    for idx, doc in enumerate(non_empty_docs, start=1):
        doc.metadata["source"] = url.strip()
        doc.metadata["url"] = url.strip()
        doc.metadata["source_type"] = "local"
        if "page" in doc.metadata and isinstance(doc.metadata["page"], int):
            doc.metadata["page_display"] = doc.metadata["page"] + 1
        else:
            doc.metadata["page_display"] = idx
    return non_empty_docs


def split_and_index_documents(
    docs: List[Document],
    embeddings: Any,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> tuple[FAISS, int]:
    """Chunk documents and build an in-memory FAISS vector store."""
    if not docs:
        raise ValueError("No document content was extracted to index.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    splits = splitter.split_documents(docs)
    if not splits:
        raise ValueError("Document splitting produced zero chunks.")

    for idx, chunk in enumerate(splits, start=1):
        chunk.metadata["chunk_id"] = idx

    vectorstore = FAISS.from_documents(splits, embeddings)
    return vectorstore, len(splits)


# ---------------------------------------------------------------------------
# Free-Tier / Lightweight Provider Factories
# ---------------------------------------------------------------------------
def get_embeddings(
    provider: Optional[str] = None,
    google_api_key: Optional[str] = None,
) -> Any:
    """Instantiate the configured embedding model (HuggingFace local default or Gemini)."""
    chosen = (provider or config.EMBEDDING_PROVIDER).lower()
    if chosen == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        api_key = google_api_key or config.get_setting("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is required when EMBEDDING_PROVIDER='gemini'.")
        return GoogleGenerativeAIEmbeddings(
            model=config.GEMINI_EMBEDDING_MODEL,
            google_api_key=api_key,
        )

    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=config.HF_EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> BaseChatModel:
    """Instantiate the configured chat LLM ('gemini' or 'openrouter')."""
    chosen = (provider or config.LLM_PROVIDER).lower()

    if chosen == "openrouter":
        from langchain_openai import ChatOpenAI

        resolved_key = api_key or config.get_setting("OPENROUTER_API_KEY")
        if not resolved_key:
            raise ValueError("OPENROUTER_API_KEY is required for the OpenRouter provider.")
        return ChatOpenAI(
            model=model_name or config.OPENROUTER_MODEL,
            api_key=resolved_key,
            base_url=config.OPENROUTER_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )

    if chosen == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        resolved_key = api_key or config.get_setting("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError("GOOGLE_API_KEY is required for the Gemini provider.")
        return ChatGoogleGenerativeAI(
            model=model_name or config.GEMINI_MODEL,
            google_api_key=resolved_key,
            temperature=config.LLM_TEMPERATURE,
            max_output_tokens=config.LLM_MAX_TOKENS,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: '{chosen}'. Expected 'gemini' or 'openrouter'.")


# ---------------------------------------------------------------------------
# Helper Utilities
# ---------------------------------------------------------------------------
def _parse_json_value(raw_text: str) -> Any:
    """Extract and parse a JSON object or array from an LLM response."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"(\[.*\]|\{.*\})", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object or array found in response: {raw_text[:120]}")
    return json.loads(match.group())


def _parse_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from an LLM response."""
    parsed = _parse_json_value(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def _default_web_search(
    query: str,
    max_results: int = config.WEB_SEARCH_MAX_RESULTS,
    tavily_api_key: Optional[str] = None,
) -> List[Document]:
    """Search the web via Tavily (if key provided) or DuckDuckGo (zero-key default)."""
    resolved_tavily = tavily_api_key or config.get_setting("TAVILY_API_KEY")
    if resolved_tavily:
        try:
            from langchain_community.tools import TavilySearchResults

            tool = TavilySearchResults(
                api_key=resolved_tavily,
                max_results=max_results,
                search_depth="basic",
            )
            results = tool.invoke({"query": query}) or []
            docs: List[Document] = []
            for item in results:
                url = item.get("url", "")
                title = item.get("title") or url or "Tavily Web Result"
                content = item.get("content", "")
                docs.append(
                    Document(
                        page_content=f"Title: {title}\nURL: {url}\nSnippet: {content}",
                        metadata={
                            "source": title,
                            "title": title,
                            "url": url,
                            "source_type": "web",
                        },
                    )
                )
            return docs
        except ImportError:
            pass  # Fall back to zero-key DuckDuckGo when tavily-python is not installed.

    try:
        import warnings

        try:
            from ddgs import DDGS
        except ImportError:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                from duckduckgo_search import DDGS

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw_results = list(DDGS().text(query, max_results=max_results))
        docs = []
        for item in raw_results:
            url = item.get("href", "")
            title = item.get("title") or url or "DuckDuckGo Result"
            snippet = item.get("body", "")
            docs.append(
                Document(
                    page_content=f"Title: {title}\nURL: {url}\nSnippet: {snippet}",
                    metadata={
                        "source": title,
                        "title": title,
                        "url": url,
                        "source_type": "web",
                    },
                )
            )
        return docs
    except Exception:
        from langchain_community.tools import DuckDuckGoSearchRun

        search_tool = DuckDuckGoSearchRun()
        summary = search_tool.invoke(query)
        if not summary:
            return []
        return [
            Document(
                page_content=str(summary),
                metadata={
                    "source": "DuckDuckGo Search",
                    "title": f"DuckDuckGo Search: {query}",
                    "url": f"https://duckduckgo.com/?q={query.replace(' ', '+')}",
                    "source_type": "web",
                },
            )
        ]


def _format_context_and_citations(documents: List[Document]) -> tuple[str, List[Dict[str, Any]]]:
    """Format context blocks with labels and extract deduplicated citations."""
    context_blocks: List[str] = []
    citations: List[Dict[str, Any]] = []
    seen_keys = set()
    web_idx = 0

    for doc in documents:
        source_type = doc.metadata.get("source_type", "local")
        preview = " ".join(doc.page_content.split())[:180]
        if source_type == "web":
            web_idx += 1
            label = f"Web {web_idx}"
            title = doc.metadata.get("title") or doc.metadata.get("source") or label
            url = doc.metadata.get("url", "")
            dedup_key = ("web", url or title)
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                citations.append(
                    {
                        "label": label,
                        "type": "web",
                        "title": title,
                        "page": None,
                        "url": url,
                        "snippet": preview,
                    }
                )
        else:
            page = doc.metadata.get("page_display") or doc.metadata.get("page", 1)
            source = doc.metadata.get("source", "Local Document")
            url = doc.metadata.get("url", "")
            label = f"Local p.{page}"
            dedup_key = ("local", source, page)
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                citations.append(
                    {
                        "label": label,
                        "type": "local",
                        "title": source,
                        "page": page,
                        "url": url,
                        "snippet": preview,
                    }
                )

        context_blocks.append(f"[{label}] {doc.page_content}")

    return "\n\n".join(context_blocks), citations


# ---------------------------------------------------------------------------
# LangGraph Builder
# ---------------------------------------------------------------------------
def build_crag_graph(
    vectorstore: Optional[FAISS],
    llm: BaseChatModel,
    top_k: int = config.DEFAULT_TOP_K,
    relevance_threshold: float = config.RELEVANCE_THRESHOLD,
    tavily_api_key: Optional[str] = None,
    web_search_fn: Optional[Callable[[str], List[Document]]] = None,
):
    """Compile the Corrective RAG LangGraph state machine."""

    grader_prompt = PromptTemplate.from_template(config.GRADER_PROMPT)
    rewrite_prompt = PromptTemplate.from_template(config.REWRITE_PROMPT)
    generate_prompt = PromptTemplate.from_template(config.GENERATE_PROMPT)
    groundedness_prompt = PromptTemplate.from_template(config.GROUNDEDNESS_PROMPT)

    def retrieve(state: CRAGState) -> CRAGState:
        question = state["question"]
        trace = list(state.get("trace_steps", []))
        if vectorstore is None:
            trace.append("Retrieve: No local index loaded; 0 chunks retrieved.")
            return {"documents": [], "trace_steps": trace}

        docs = vectorstore.similarity_search(question, k=top_k)
        trace.append(f"Retrieve: Fetched {len(docs)} chunk(s) from FAISS (top_k={top_k}).")
        return {"documents": docs, "trace_steps": trace}

    def grade_documents(state: CRAGState) -> CRAGState:
        question = state["question"]
        documents = state.get("documents", [])
        trace = list(state.get("trace_steps", []))
        chain = grader_prompt | llm | StrOutputParser()

        relevant_docs: List[Document] = []
        chunk_grades: List[Dict[str, Any]] = []

        if documents:
            formatted_chunks = "\n\n".join(
                f"[Chunk {idx}]\n{doc.page_content}"
                for idx, doc in enumerate(documents, start=1)
            )
            raw = chain.invoke({"question": question, "chunks": formatted_chunks})
            parsed_by_idx: Dict[int, Dict[str, Any]] = {}
            parse_error_note = ""
            try:
                parsed = _parse_json_value(raw)
                items = parsed if isinstance(parsed, list) else [parsed]
                for pos, item in enumerate(items, start=1):
                    if isinstance(item, dict):
                        c_idx = int(item.get("chunk_index", pos))
                        parsed_by_idx[c_idx] = item
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                parse_error_note = f"Grader parse fallback ({type(exc).__name__})."

            for idx, doc in enumerate(documents, start=1):
                source = doc.metadata.get("source", "Document")
                page = doc.metadata.get("page_display") or doc.metadata.get("page", idx)
                preview = " ".join(doc.page_content.split())[:160]
                entry = parsed_by_idx.get(idx)

                if entry is not None:
                    is_relevant = str(entry.get("score", "")).strip().lower() == "yes"
                    reason = str(entry.get("reason", "")).strip() or (
                        "Matches query intent." if is_relevant else "Off-topic for query."
                    )
                else:
                    is_relevant = False
                    reason = parse_error_note or "Chunk omitted by grader; treated as not relevant."

                if is_relevant:
                    relevant_docs.append(doc)

                chunk_grades.append(
                    {
                        "chunk_index": idx,
                        "source": source,
                        "page": page,
                        "preview": preview,
                        "score": "Relevant" if is_relevant else "Not Relevant",
                        "reason": reason,
                    }
                )

        total = len(documents)
        ratio = (len(relevant_docs) / total) if total > 0 else 0.0
        trace.append(
            f"Grade Documents: {len(relevant_docs)}/{total} relevant (ratio={ratio:.2f}, threshold={relevance_threshold:.2f})."
        )
        return {
            "documents": relevant_docs,
            "chunk_grades": chunk_grades,
            "relevance_ratio": ratio,
            "trace_steps": trace,
        }

    def route_after_grading(state: CRAGState) -> str:
        relevant_docs = state.get("documents", [])
        ratio = state.get("relevance_ratio", 0.0)
        web_enabled = state.get("web_fallback_enabled", True)

        low_relevance = len(relevant_docs) == 0 or ratio < relevance_threshold
        if low_relevance and web_enabled:
            return "rewrite_query"
        return "generate"

    def rewrite_query(state: CRAGState) -> CRAGState:
        question = state["question"]
        trace = list(state.get("trace_steps", []))
        chain = rewrite_prompt | llm | StrOutputParser()

        try:
            rewritten = chain.invoke({"question": question}).strip().strip('"')
            if not rewritten:
                rewritten = question
        except Exception:
            rewritten = question

        trace.append(f"Rewrite Query: '{question}' -> '{rewritten}'.")
        return {
            "rewritten_query": rewritten,
            "route_taken": "Low Local Relevance -> Query Rewritten -> Web Search Fallback",
            "trace_steps": trace,
        }

    def web_search(state: CRAGState) -> CRAGState:
        query = state.get("rewritten_query") or state["question"]
        documents = list(state.get("documents", []))
        trace = list(state.get("trace_steps", []))

        try:
            if web_search_fn is not None:
                web_docs = web_search_fn(query)
            else:
                web_docs = _default_web_search(
                    query,
                    max_results=config.WEB_SEARCH_MAX_RESULTS,
                    tavily_api_key=tavily_api_key,
                )
            documents.extend(web_docs)
            trace.append(f"Web Search: Retrieved {len(web_docs)} web result(s) for '{query}'.")
        except Exception as exc:
            trace.append(f"Web Search: Failed ({exc}); continuing with existing context.")

        return {
            "documents": documents,
            "used_web_search": True,
            "trace_steps": trace,
        }

    def generate(state: CRAGState) -> CRAGState:
        question = state["question"]
        documents = state.get("documents", [])
        trace = list(state.get("trace_steps", []))
        used_web = state.get("used_web_search", False)
        route_taken = state.get("route_taken")

        if not route_taken:
            if used_web:
                route_taken = "Low Local Relevance -> Query Rewritten -> Web Search Fallback"
            elif documents:
                route_taken = "Answered from Local Docs"
            else:
                route_taken = "Low Local Relevance (Web Fallback Disabled)"

        if not documents:
            generation = (
                "No relevant local chunks were found, and web search returned no context. "
                "Try enabling Web Search Fallback or uploading a relevant document."
            )
            trace.append("Generate: Returned fallback notice (empty context).")
            return {
                "generation": generation,
                "citations": [],
                "route_taken": route_taken,
                "trace_steps": trace,
            }

        context_str, citations = _format_context_and_citations(documents)
        chain = generate_prompt | llm | StrOutputParser()
        generation = chain.invoke({"context": context_str, "question": question}).strip()
        trace.append(f"Generate: Produced answer using {len(documents)} context document(s).")
        return {
            "generation": generation,
            "citations": citations,
            "route_taken": route_taken,
            "trace_steps": trace,
        }

    def groundedness_check(state: CRAGState) -> CRAGState:
        documents = state.get("documents", [])
        generation = state.get("generation", "")
        trace = list(state.get("trace_steps", []))

        if not documents or not generation:
            result = {"status": "Skipped", "reason": "No context documents available for grounding check."}
            trace.append("Groundedness Check: Skipped (no context).")
            return {"groundedness": result, "trace_steps": trace}

        context_str, _ = _format_context_and_citations(documents)
        raw = groundedness_prompt | llm | StrOutputParser()
        raw_text = raw.invoke({"context": context_str, "answer": generation})
        try:
            parsed = _parse_json_object(raw_text)
            verdict = str(parsed.get("grounded", "partial")).strip().lower()
            status_map = {
                "yes": "Grounded",
                "partial": "Partially Grounded",
                "no": "Ungrounded",
            }
            status = status_map.get(verdict, "Partially Grounded")
            reason = str(parsed.get("reason", "")).strip() or "Verified against retrieved context."
        except (ValueError, json.JSONDecodeError) as exc:
            status = "Partially Grounded"
            reason = f"Groundedness parse fallback ({type(exc).__name__})."

        trace.append(f"Groundedness Check: {status} — {reason}")
        return {
            "groundedness": {"status": status, "reason": reason},
            "trace_steps": trace,
        }

    workflow = StateGraph(CRAGState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("web_search", web_search)
    workflow.add_node("generate", generate)
    workflow.add_node("groundedness_check", groundedness_check)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "rewrite_query": "rewrite_query",
            "generate": "generate",
        },
    )
    workflow.add_edge("rewrite_query", "web_search")
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", "groundedness_check")
    workflow.add_edge("groundedness_check", END)

    return workflow.compile()
