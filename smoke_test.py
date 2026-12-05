"""Lightweight end-to-end smoke test for the Corrective RAG (CRAG) pipeline.

Verifies:
1. Module imports (`config`, `rag_graph`, `app`)
2. Sample document loading, chunking, and in-memory FAISS indexing
3. End-to-end LangGraph execution for both:
   - Local document route (`Answered from Local Docs`)
   - Fallback route (`Low Local Relevance -> Query Rewritten -> Web Search Fallback`)

Run:
    python smoke_test.py
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel


def run_smoke_tests(live: bool = False) -> None:
    print("[1/4] Verifying imports...")
    import config
    import rag_graph
    import app  # noqa: F401

    assert config.SAMPLE_DOC_PATH.exists(), f"Missing sample document: {config.SAMPLE_DOC_PATH}"
    print("  -> Imports OK.")

    print("[2/4] Loading sample document & building FAISS index...")
    docs = rag_graph.load_documents_from_path(
        config.SAMPLE_DOC_PATH, display_name=config.SAMPLE_DOC_LABEL
    )
    embeddings = rag_graph.get_embeddings("huggingface")
    vectorstore, chunk_count = rag_graph.split_and_index_documents(docs, embeddings)
    assert chunk_count > 0, "Expected at least 1 chunk from sample document."
    hits = vectorstore.similarity_search("How does Corrective RAG handle low relevance?", k=2)
    assert len(hits) > 0, "FAISS similarity_search returned 0 hits."
    print(f"  -> Indexed {chunk_count} chunks into FAISS; retrieved {len(hits)} hits.")

    print("[3/4] Running deterministic Local Route graph check...")
    local_responses = [
        (
            '[{"chunk_index": 1, "score": "yes", "reason": "Explains CRAG relevance grading and routing."}, '
            '{"chunk_index": 2, "score": "yes", "reason": "Describes FAISS indexing and local retrieval."}]'
        ),
        "Corrective RAG grades retrieved chunks and routes directly to generation when local relevance meets the threshold [Local p.1].",
        '{"grounded": "yes", "reason": "Directly supported by retrieved local chunks."}',
    ]
    local_llm = FakeListChatModel(responses=local_responses)
    local_graph = rag_graph.build_crag_graph(
        vectorstore=vectorstore,
        llm=local_llm,
        top_k=2,
        relevance_threshold=config.RELEVANCE_THRESHOLD,
    )
    local_result = local_graph.invoke(
        {
            "question": "How does Corrective RAG decide when to use local docs?",
            "web_fallback_enabled": True,
            "trace_steps": [],
        }
    )
    assert local_result["route_taken"] == "Answered from Local Docs", local_result
    assert local_result["groundedness"]["status"] == "Grounded", local_result
    assert len(local_result["chunk_grades"]) == 2
    assert len(local_result["citations"]) >= 1
    print(f"  -> Local Route OK: {local_result['route_taken']}")

    print("[4/4] Running deterministic Web Fallback Route graph check...")
    fallback_responses = [
        (
            '[{"chunk_index": 1, "score": "no", "reason": "Chunk covers CRAG architecture, not current releases."}, '
            '{"chunk_index": 2, "score": "no", "reason": "Chunk is unrelated to the external query."}]'
        ),
        "latest langgraph python release highlights",
        "LangGraph provides stateful multi-actor agent orchestration with conditional routing [Web 1].",
        '{"grounded": "yes", "reason": "Supported by the retrieved web search snippet."}',
    ]
    fallback_llm = FakeListChatModel(responses=fallback_responses)

    def mock_web_search(query: str):
        return [
            Document(
                page_content=f"Title: Mock Web Result\nURL: https://example.com/langgraph\nSnippet: Results for {query}.",
                metadata={
                    "source": "Mock Web Result",
                    "title": "Mock Web Result",
                    "url": "https://example.com/langgraph",
                    "source_type": "web",
                },
            )
        ]

    fallback_graph = rag_graph.build_crag_graph(
        vectorstore=vectorstore,
        llm=fallback_llm,
        top_k=2,
        relevance_threshold=config.RELEVANCE_THRESHOLD,
        web_search_fn=mock_web_search,
    )
    fallback_result = fallback_graph.invoke(
        {
            "question": "What are the latest LangGraph release highlights?",
            "web_fallback_enabled": True,
            "trace_steps": [],
        }
    )
    assert (
        fallback_result["route_taken"]
        == "Low Local Relevance -> Query Rewritten -> Web Search Fallback"
    ), fallback_result
    assert fallback_result["used_web_search"] is True
    assert fallback_result["rewritten_query"] == "latest langgraph python release highlights"
    assert any(c["type"] == "web" for c in fallback_result["citations"])
    print(f"  -> Fallback Route OK: {fallback_result['route_taken']}")

    if live:
        print("[LIVE] Running live LLM check...")
        live_llm = rag_graph.get_llm()
        live_graph = rag_graph.build_crag_graph(
            vectorstore=vectorstore,
            llm=live_llm,
            top_k=2,
            relevance_threshold=config.RELEVANCE_THRESHOLD,
        )
        live_res = live_graph.invoke(
            {
                "question": "What embedding model and vector store does this CRAG pipeline use?",
                "web_fallback_enabled": True,
                "trace_steps": [],
            }
        )
        assert live_res["groundedness"]["status"] != "Skipped", live_res
        assert len(live_res["citations"]) > 0, live_res
        print(f"  -> Live Route: {live_res['route_taken']}")
        print(f"  -> Live Groundedness: {live_res['groundedness']}")
        print(f"  -> Live Answer: {live_res['generation'][:160]}...")

    print("\nALL SMOKE TESTS PASSED.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test the Corrective RAG pipeline.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also run a live LLM call using configured API keys.",
    )
    args = parser.parse_args()
    try:
        run_smoke_tests(live=args.live)
    except Exception as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
