"""LangChain integration: every retrieval strategy is exposed as a LangChain `BaseRetriever`
returning `Document`s, and the optional LLM prompt is a LangChain `ChatPromptTemplate`.

The ranking logic itself (BM25 written from scratch, dense, LSA, graph, adaptive weighted RRF) stays in
`retrieval/engine.py`; LangChain provides the standard interface, so the retrievers can be plugged into any
LangChain/LangGraph chain (they are used by the LangGraph orchestration in `agent_graph.py`).
"""
from __future__ import annotations

from typing import Any, List

try:
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.retrievers import BaseRetriever

    LANGCHAIN_AVAILABLE = True
except ImportError:  # pragma: no cover - the app still runs with the plain pipeline
    LANGCHAIN_AVAILABLE = False
    BaseRetriever = object  # type: ignore

_RES_KEYS = ("query", "strategy", "weights", "analysis", "timings_ms", "latency_ms")


if LANGCHAIN_AVAILABLE:

    class FinRetriever(BaseRetriever):
        """LangChain retriever over the FinInvestigator engine.

        strategy: adaptive | hybrid_rrf | bm25 | tfidf | lsa | dense | dense_ivf | graph
        Each Document's metadata carries chunk/document ids, source, filing date, the fused score and
        the rank assigned by every individual retriever (for evidence inspection)."""

        engine: Any
        strategy: str = "adaptive"
        k: int = 8
        qa: Any = None  # optional pre-computed QueryAnalysis (sub-question context: company/period filters)

        model_config = {"arbitrary_types_allowed": True}

        def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None) -> List[Document]:
            res = self.engine.search(query, strategy=self.strategy, k=self.k, qa=self.qa)
            head = {k: res.get(k) for k in _RES_KEYS}
            docs = []
            for i, h in enumerate(res["hits"]):
                meta = {k: v for k, v in h.items() if k != "text"}
                if i == 0:
                    meta["_search"] = head  # search-level trace (router weights, timings) travels with the first document
                docs.append(Document(page_content=h["text"], metadata=meta))
            return docs

    ANSWER_PROMPT = ChatPromptTemplate.from_messages([
        ("system", "You are a careful financial analyst. Answer ONLY from the evidence. Quote figures exactly as written in "
                   "the evidence and cite sources like [1]. If the evidence does not contain the answer, say that it is not "
                   "in the documents."),
        ("human", "Evidence:\n{evidence}\n\nQuestion: {question}\nAnswer in at most 3 sentences."),
    ])


def documents_to_search_result(docs, query: str, strategy: str) -> dict:
    """Convert LangChain Documents back to the engine's result format used by the extractors."""
    hits = []
    head = {"query": query, "strategy": strategy, "weights": {}, "analysis": {}, "timings_ms": {}, "latency_ms": None}
    for d in docs:
        m = dict(d.metadata)
        if "_search" in m:
            head.update(m.pop("_search"))
        hits.append({**m, "text": d.page_content})
    return {**head, "hits": hits}


def prompt_messages(question: str, passages: list[str]) -> list[dict] | None:
    """LangChain ChatPromptTemplate -> list of {role, content} for a Hugging Face chat template."""
    if not LANGCHAIN_AVAILABLE:
        return None
    ev = "\n".join(f"[{i + 1}] {p[:700]}" for i, p in enumerate(passages))
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": roles.get(m.type, m.type), "content": m.content} for m in ANSWER_PROMPT.format_messages(evidence=ev, question=question)]
