"""Wires all components together (used by the web app, scripts and notebooks)."""
from __future__ import annotations

from pathlib import Path

from .config import load_config
from .ingest.pipeline import Ingestor
from .nlu import models
from .nlu.query import load_query_classifier
from .reasoning.investigator import Investigator
from .retrieval.engine import RetrievalEngine
from .store import Store


class System:
    def __init__(self, cfg: dict | None = None, load_neural: bool = True, classifier: str = "transformer"):
        self.cfg = cfg or load_config()
        self.store = Store(Path(self.cfg["paths"]["index_dir"]) / "kb.sqlite")
        self.ingestor = Ingestor(self.store, self.cfg)
        self.classifier = load_query_classifier(self.cfg, classifier)
        self.engine = RetrievalEngine(self.store, self.cfg, classifier=self.classifier)
        self.nli = models.nli(self.cfg["models"]["nli"]) if load_neural else None
        if self.nli is not None and not self.nli.available():
            self.nli = None
        self.investigator = Investigator(self.store, self.engine, self.cfg, self.nli, self.classifier)
        self.graph = None
        if self.cfg.get("orchestration", "langgraph") == "langgraph":
            try:
                from .agent_graph import InvestigationGraph

                self.graph = InvestigationGraph(self.investigator)
            except ImportError as e:
                print(f"[system] LangGraph unavailable ({e}); using the plain Python orchestration")

    def add_document(self, path, meta: dict | None = None) -> dict:
        """Incremental ingestion: process one file and append it to all indexes (no rebuild)."""
        rep = self.ingestor.add_file(path, meta)
        if rep.get("new_chunks"):
            self.engine.add(rep["new_chunks"], rep["doc_id"])
        self.ingestor.save_state()
        rep["new_chunks"] = len(rep.get("new_chunks", []))
        return rep

    def ask(self, query: str, orchestrator: str | None = None, **kw) -> dict:
        """orchestrator: 'langgraph' (default when installed) or 'python' (identical logic, plain loop)."""
        use_graph = (orchestrator or ("langgraph" if self.graph else "python")) == "langgraph" and self.graph is not None
        if use_graph:
            return self.graph.invoke(query, **kw)
        ans = self.investigator.answer(query, **kw)
        ans["orchestration"] = {"framework": "plain Python loop", "trace": [], "steps": None}
        return ans

    def search(self, query: str, strategy: str = "adaptive", k: int = 8) -> dict:
        return self.engine.search(query, strategy=strategy, k=k)
