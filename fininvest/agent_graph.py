"""LangGraph orchestration of the investigation pipeline.

                ┌─────────┐   ┌──────┐   ┌───────────────┐  skip (dependency unanswered)
     START ───► │ analyze │──►│ plan │──►│ next_subquery │──────────────────────────────┐
                └─────────┘   └──────┘   └───────┬───────┘                              │
                                                 ▼                                      ▼
                                          ┌────────────┐   ┌────────┐  supported / ┌─────────┐ more  ┌───────────────┐
                                    ┌────►│  retrieve  │──►│ verify │─────────────►│ advance │──────►│ next_subquery │
                                    │     └────────────┘   └───┬────┘  last round  └────┬────┘       └───────────────┘
                                    │        ┌───────┐  unsupported & rounds left       │ done
                                    └────────┤ retry │◄────────┘                        ▼
                                             └───────┘                           ┌──────────┐
                                                                                 │ finalize │──► END
                                                                                 └──────────┘
Nodes reuse the Investigator's step functions, so the LangGraph run and the plain-Python loop produce the
same answers (checked by scripts/check_langgraph.py). Retrieval inside the graph goes through the
LangChain `FinRetriever` interface. The value LangGraph adds is an explicit, inspectable control flow:
the verify -> retry loop and the per-sub-question iteration are graph edges, and every node visit is traced.
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

try:
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:  # pragma: no cover
    LANGGRAPH_AVAILABLE = False

from .lc_components import LANGCHAIN_AVAILABLE, documents_to_search_result
from .nlu.query import analyze


class InvestigationState(TypedDict, total=False):
    query: str
    settings: dict
    t0: float
    qa: Any
    subs: list
    plan_notes: list
    idx: int
    round: int
    skip: bool
    current: dict
    results: dict
    rounds: dict
    trace: list
    answer: dict


class InvestigationGraph:
    def __init__(self, investigator):
        if not LANGGRAPH_AVAILABLE:
            raise ImportError("langgraph is not installed (pip install langgraph langchain-core)")
        self.inv = investigator
        self.graph = self._build()

    # ------------------------------------------------------------------ nodes
    def _analyze(self, s: InvestigationState):
        return {"qa": analyze(s["query"], self.inv.classifier), "trace": s.get("trace", []) + ["analyze"]}

    def _plan(self, s):
        subs, notes = self.inv.plan(s["qa"], s["settings"]["decompose"])
        return {"subs": subs, "plan_notes": notes, "idx": 0, "results": {}, "rounds": {},
                "trace": s["trace"] + [f"plan({len(subs)} sub-questions)"]}

    def _next_subquery(self, s):
        sq = s["subs"][s["idx"]]
        missing = self.inv.resolve_dependency(sq, s["results"], s["settings"]["verify"])
        if missing is not None:
            s["results"][sq.id] = missing
            return {"skip": True, "results": s["results"], "trace": s["trace"] + [f"{sq.id}:dependency-missing"]}
        return {"skip": False, "round": 1, "trace": s["trace"] + [f"{sq.id}:start"]}

    def _retrieve(self, s):
        sq = s["subs"][s["idx"]]
        r = self.inv.execute_sub(sq, s["qa"], s["settings"], s["round"])
        return {"current": r, "trace": s["trace"] + [f"{sq.id}:retrieve(round {s['round']})"]}

    def _verify(self, s):
        r = self.inv.verify_sub(s["current"], s["settings"]["verify"])
        sq = s["subs"][s["idx"]]
        return {"current": r, "trace": s["trace"] + [f"{sq.id}:verify({len(r['supported_claims'])}/{len(r['claims'])} supported)"]}

    def _retry(self, s):
        rnd = s["round"]
        s["current"].setdefault("notes", []).append(f"round {rnd}: no supported claim -> expanded retrieval (k x{rnd + 1}, reformulated query)")
        return {"round": rnd + 1, "current": s["current"], "trace": s["trace"] + ["retry"]}

    def _advance(self, s):
        sq = s["subs"][s["idx"]]
        if not s.get("skip"):
            s["results"][sq.id] = s["current"]
            s["rounds"][sq.id] = s["round"]
        return {"idx": s["idx"] + 1, "results": s["results"], "rounds": s["rounds"]}

    def _finalize(self, s):
        ans = self.inv.finalize(s["query"], s["qa"], s["plan_notes"], s["results"], s["rounds"], s["settings"], s["t0"])
        trace = s["trace"] + ["finalize"]
        ans["orchestration"] = {"framework": "LangGraph + LangChain retrievers", "trace": trace, "steps": len(trace)}
        return {"answer": ans, "trace": trace}

    # ------------------------------------------------------------------ edges
    @staticmethod
    def _after_next(s):
        return "advance" if s.get("skip") else "retrieve"

    def _after_verify(self, s):
        return "retry" if self.inv.needs_retry(s["current"], s["round"], s["settings"]) else "advance"

    @staticmethod
    def _after_advance(s):
        return "next_subquery" if s["idx"] < len(s["subs"]) else "finalize"

    def _build(self):
        g = StateGraph(InvestigationState)
        for name, fn in (("analyze", self._analyze), ("plan", self._plan), ("next_subquery", self._next_subquery),
                         ("retrieve", self._retrieve), ("verify", self._verify), ("retry", self._retry),
                         ("advance", self._advance), ("finalize", self._finalize)):
            g.add_node(name, fn)
        g.add_edge(START, "analyze")
        g.add_edge("analyze", "plan")
        g.add_conditional_edges("plan", lambda s: "next_subquery" if s["subs"] else "finalize",
                                {"next_subquery": "next_subquery", "finalize": "finalize"})
        g.add_conditional_edges("next_subquery", self._after_next, {"advance": "advance", "retrieve": "retrieve"})
        g.add_edge("retrieve", "verify")
        g.add_conditional_edges("verify", self._after_verify, {"retry": "retry", "advance": "advance"})
        g.add_edge("retry", "retrieve")
        g.add_conditional_edges("advance", self._after_advance, {"next_subquery": "next_subquery", "finalize": "finalize"})
        g.add_edge("finalize", END)
        return g.compile()

    # ------------------------------------------------------------------ public
    def _langchain_search(self, text, qa, strategy, k):
        from .lc_components import FinRetriever

        docs = FinRetriever(engine=self.inv.engine, strategy=strategy, k=k, qa=qa).invoke(text)
        res = documents_to_search_result(docs, text, strategy)
        if not res["analysis"] and qa is not None:
            res["analysis"] = qa.to_dict()
        return res

    def invoke(self, query: str, **kw) -> dict:
        st = self.inv.settings(**kw)
        prev = self.inv.search_backend
        if LANGCHAIN_AVAILABLE:
            self.inv.search_backend = self._langchain_search
        try:
            out = self.graph.invoke({"query": query, "settings": st, "t0": time.perf_counter(), "trace": []},
                                    config={"recursion_limit": 250})
        finally:
            self.inv.search_backend = prev
        return out["answer"]

    def mermaid(self) -> str:
        try:
            return self.graph.get_graph().draw_mermaid()
        except Exception as e:  # pragma: no cover
            return f"%% could not render: {e}"
