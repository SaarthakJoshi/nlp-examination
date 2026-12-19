"""Adaptive retrieval engine: six retrievers + query-dependent fusion.

Retrievers
  bm25       lexical, from scratch (lexical.py)
  tfidf      lexical, cosine on the same inverted index (from scratch)
  lsa        latent semantic analysis (TF-IDF -> truncated SVD), semantic, CPU-cheap
  dense      bi-encoder embeddings, exact inner-product search (semantic)
  dense_ivf  same embeddings, IVF approximate search (from scratch)
  graph      entity/relation graph built at ingestion (relationship-oriented)

Adaptive selection ("adaptive" strategy)
  The query analyser (nlu/query.py) outputs multi-label type probabilities p_type. Each
  retriever r gets a weight  w_r = base_r + sum_type p_type * delta[type][r]  (table ROUTING),
  so exact-term queries lean on BM25, paraphrased/semantic ones on dense/LSA, relationship
  questions activate the graph, and multi-type queries blend them. Rankings are fused with
  weighted Reciprocal Rank Fusion:  score(d) = sum_r w_r / (k_rrf + rank_r(d))  (Cormack et al.
  2009). RRF uses ranks only, so the incomparable score scales of BM25, cosine and graph do not
  need calibration. Metadata then applies: company filter (chunks of other tracked companies are
  down-weighted when the query names companies) and a temporal boost for chunks whose reporting
  period matches the query period.
"""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..nlu.query import LABELS, QueryAnalysis, analyze
from ..store import Store
from ..textutil import COMPANIES, Period
from .lexical import InvertedIndex, top_k
from .semantic import DenseIndex, LSAIndex

BASE = {"bm25": 1.0, "tfidf": 0.3, "lsa": 0.3, "dense": 1.0, "graph": 0.0}
ROUTING = {  # additive weight changes per query type (scaled by the type probability)
    "exact": {"bm25": 0.8, "tfidf": 0.3, "dense": -0.3, "lsa": -0.2},
    "semantic": {"dense": 0.8, "lsa": 0.4, "bm25": -0.3},
    "temporal": {"bm25": 0.2},
    "relational": {"graph": 2.0, "bm25": 0.2},
    "multihop": {"dense": 0.2, "bm25": 0.2},
    "contradiction": {"bm25": 0.3, "dense": 0.2},
}
STRATEGIES = ["adaptive", "hybrid_rrf", "bm25", "tfidf", "lsa", "dense", "dense_ivf", "graph"]


def calendar_to_fiscal(ticker: str | None, year: int) -> int:
    fye = COMPANIES[ticker].fye_month if ticker in COMPANIES else 12
    return year + 1 if fye <= 3 else year


class GraphIndex:
    """Knowledge graph: (subject)-[relation]->(object) edges, each linked to its source chunk,
    plus entity->chunk mention edges. Scores chunks by relation/entity matches with 2-hop expansion."""

    def __init__(self):
        self.edges: list[dict] = []
        self.mentions: dict[str, set] = defaultdict(set)

    def add(self, relations: list[dict], entities: list[dict]):
        self.edges.extend({"subj": r["subj"], "rel": r["rel"], "obj": r["obj"], "chunk_id": r["chunk_id"]}
                          for r in relations)
        for e in entities:
            if e["label"] in ("ORG", "PERSON"):
                self.mentions[e["norm"].lower()].add(e["chunk_id"])

    def neighbours(self, names: set[str]) -> set[str]:
        out = set()
        for e in self.edges:
            s, o = e["subj"].lower(), e["obj"].lower()
            if any(n in s for n in names):
                out.add(o)
            if any(n in o for n in names):
                out.add(s)
        return out - names

    def scores(self, qa: QueryAnalysis, id_pos: dict[str, int]) -> np.ndarray:
        sc = np.zeros(len(id_pos), dtype=np.float32)
        names = {COMPANIES[t].name.lower() for t in qa.companies} | {o.lower() for o in qa.orgs}
        names |= {a for t in qa.companies for a in COMPANIES[t].aliases if len(a) > 4}
        rels = qa.relations
        hop2 = self.neighbours(names) if names else set()

        def bump(cid, v):
            i = id_pos.get(cid)
            if i is not None:
                sc[i] += v

        for e in self.edges:
            s, o = e["subj"].lower(), e["obj"].lower()
            rel_ok = any(e["rel"].startswith(r) for r in rels) if rels else False
            ent_ok = any(n in s or n in o for n in names)
            if rel_ok and ent_ok:
                bump(e["chunk_id"], 3.0)
            elif rel_ok and not names:
                bump(e["chunk_id"], 0.5)
            elif rel_ok and any(n in s or n in o for n in hop2):
                bump(e["chunk_id"], 1.5)
            elif ent_ok and not rels:
                bump(e["chunk_id"], 0.5)
        for n in names:
            for cid in self.mentions.get(n, ()):
                bump(cid, 0.2)
        return sc


class RetrievalEngine:
    def __init__(self, store: Store, cfg: dict, classifier=None, load: bool = True):
        self.store, self.cfg, self.classifier = store, cfg, classifier
        r = cfg["retrieval"]
        self.dir = Path(cfg["paths"]["index_dir"])
        self.inv = InvertedIndex(r["bm25_k1"], r["bm25_b"])
        self.lsa = LSAIndex(r["lsa_dims"])
        self.dense = DenseIndex(cfg["models"]["embedding"])
        self.graph = GraphIndex()
        self.meta: dict[str, dict] = {}
        if load and (self.dir / "inverted.pkl").exists():
            self.load()

    # ------------------------------------------------------------ build / incremental
    def _rows(self, chunk_rows):
        return [(c["chunk_id"], c["text"]) for c in chunk_rows]

    def _remember(self, chunk_rows):
        for c in chunk_rows:
            self.meta[c["chunk_id"]] = {"ticker": c.get("ticker"), "doc_id": c["doc_id"],
                                        "periods": [tuple(p) for p in json.loads(c.get("periods_json") or "[]")]}

    def build(self, show_progress: bool = True):
        chunks = self.store.all_indexed_chunks()
        rows = self._rows(chunks)
        t = time.time()
        self.inv = InvertedIndex(self.cfg["retrieval"]["bm25_k1"], self.cfg["retrieval"]["bm25_b"])
        self.inv.add_many(rows)
        print(f"[index] inverted index: {len(rows)} chunks, {len(self.inv.postings)} terms ({time.time() - t:.1f}s)")
        t = time.time()
        self.lsa.fit(rows)
        print(f"[index] LSA {self.lsa.Z.shape} ({time.time() - t:.1f}s)")
        t = time.time()
        self.dense = DenseIndex(self.cfg["models"]["embedding"])
        self.dense.add_many(rows, show_progress=show_progress)
        if len(self.dense.ids):
            self.dense.build_ivf(self.cfg["retrieval"]["ivf_nlist"])
        print(f"[index] dense {self.dense.emb.shape} + IVF ({time.time() - t:.1f}s)")
        self.graph = GraphIndex()
        self.graph.add(self.store.q("SELECT * FROM relations"), self.store.q("SELECT * FROM entities WHERE label IN ('ORG','PERSON')"))
        self.meta = {}
        self._remember(chunks)
        self.save()

    def add(self, new_chunks: list[dict], doc_id: str | None = None):
        """Incremental update: append to every index without rebuilding."""
        rows = self._rows(new_chunks)
        self.inv.add_many(rows)
        self.lsa.add_many(rows)
        self.dense.add_many(rows)
        if doc_id:
            self.graph.add(self.store.q("SELECT * FROM relations WHERE doc_id=?", (doc_id,)),
                           self.store.q("SELECT * FROM entities WHERE doc_id=? AND label IN ('ORG','PERSON')", (doc_id,)))
        self._remember(new_chunks)
        self.save()

    def save(self):
        self.inv.save(self.dir / "inverted.pkl")
        self.lsa.save(self.dir / "lsa.pkl")
        if len(self.dense.ids):
            self.dense.save(self.dir / "dense")

    def load(self):
        self.inv = InvertedIndex.load(self.dir / "inverted.pkl")
        if (self.dir / "lsa.pkl").exists():
            self.lsa = LSAIndex.load(self.dir / "lsa.pkl")
        if (self.dir / "dense.pkl").exists():
            self.dense = DenseIndex.load(self.dir / "dense")
        self.graph = GraphIndex()
        self.graph.add(self.store.q("SELECT * FROM relations"), self.store.q("SELECT * FROM entities WHERE label IN ('ORG','PERSON')"))
        self.meta = {}
        self._remember(self.store.all_indexed_chunks())

    # ------------------------------------------------------------ scoring helpers
    def _aligned(self, ids_src: list[str], scores: np.ndarray) -> np.ndarray:
        """Map scores of an index whose id order may differ onto the inverted-index order."""
        if ids_src is self.inv.ids or ids_src == self.inv.ids:
            return scores
        pos = {cid: i for i, cid in enumerate(ids_src)}
        out = np.full(self.inv.N, -np.inf, dtype=np.float32)
        for j, cid in enumerate(self.inv.ids):
            i = pos.get(cid)
            if i is not None:
                out[j] = scores[i]
        return out

    def raw_scores(self, name: str, qa: QueryAnalysis, qv=None) -> np.ndarray | None:
        q = qa.text
        if name == "bm25":
            return self.inv.bm25_scores(q)
        if name == "tfidf":
            return self.inv.tfidf_scores(q)
        if name == "lsa":
            return self._aligned(self.lsa.ids, self.lsa.scores(q)) if self.lsa.ids else None
        if name in ("dense", "dense_ivf"):
            if not len(self.dense.ids):
                return None
            qv = self.dense.encode_query(q) if qv is None else qv
            if qv is None:
                return None
            s = self.dense.scores_exact(qv) if name == "dense" else self.dense.scores_ivf(qv, self.cfg["retrieval"]["ivf_nprobe"])
            return self._aligned(self.dense.ids, s)
        if name == "graph":
            return self.graph.scores(qa, {cid: i for i, cid in enumerate(self.inv.ids)})
        raise ValueError(name)

    def route_weights(self, qa: QueryAnalysis) -> dict:
        w = dict(BASE)
        for t, p in qa.type_probs.items():
            for r, d in ROUTING.get(t, {}).items():
                w[r] = w.get(r, 0) + p * d
        if not qa.companies and not qa.orgs:
            w["graph"] = min(w["graph"], 0.5)
        return {k: round(max(0.0, v), 3) for k, v in w.items()}

    def _metadata_multiplier(self, qa: QueryAnalysis) -> np.ndarray:
        mult = np.ones(self.inv.N, dtype=np.float32)
        if qa.companies:
            for i, cid in enumerate(self.inv.ids):
                t = self.meta.get(cid, {}).get("ticker")
                if t and t in COMPANIES and t not in qa.companies:
                    mult[i] = 0.35
        if qa.periods:
            want = set()
            for p in qa.periods:
                fys = {p.fy} if not p.calendar else {calendar_to_fiscal(t, p.fy) for t in (qa.companies or [None])}
                for fy in fys:
                    want.add((fy, p.fq))
            for i, cid in enumerate(self.inv.ids):
                ps = self.meta.get(cid, {}).get("periods", [])
                if any((fy, fq) in want or ((fy, 0) in want) for fy, fq in ps):
                    mult[i] *= 1.4
        return mult

    # ------------------------------------------------------------ search
    def search(self, query: str, strategy: str = "adaptive", k: int | None = None, qa: QueryAnalysis | None = None,
               use_metadata: bool = True, weights: dict | None = None) -> dict:
        k = k or self.cfg["retrieval"]["default_k"]
        ck = self.cfg["retrieval"]["candidate_k"]
        t0 = time.perf_counter()
        qa = qa or analyze(query, self.classifier)
        timings, rankings = {}, {}
        if strategy in ("adaptive", "hybrid_rrf"):
            w = weights or (self.route_weights(qa) if strategy == "adaptive" else {"bm25": 1.0, "dense": 1.0, "tfidf": 0.0, "lsa": 0.0, "graph": 0.0})
            qv = self.dense.encode_query(query) if w.get("dense", 0) > 0 and len(self.dense.ids) else None
            fused = np.zeros(self.inv.N, dtype=np.float32)
            rrf_k = self.cfg["retrieval"]["rrf_k"]
            for name, wt in w.items():
                if wt <= 0:
                    continue
                ts = time.perf_counter()
                s = self.raw_scores(name, qa, qv)
                timings[name] = round((time.perf_counter() - ts) * 1000, 1)
                if s is None:
                    continue
                ranked = top_k(s, ck)
                ranked = [(i, sc) for i, sc in ranked if sc > 0 and np.isfinite(sc)]
                rankings[name] = {self.inv.ids[i]: r + 1 for r, (i, _) in enumerate(ranked)}
                for r, (i, _) in enumerate(ranked):
                    fused[i] += wt / (rrf_k + r + 1)
            final = fused * (self._metadata_multiplier(qa) if use_metadata else 1.0)
            mask = final > 0
        else:
            w = {strategy: 1.0}
            ts = time.perf_counter()
            s = self.raw_scores(strategy, qa)
            timings[strategy] = round((time.perf_counter() - ts) * 1000, 1)
            if s is None:
                s = np.zeros(self.inv.N, dtype=np.float32)
            final = s.copy()
            if use_metadata and strategy != "graph":  # metadata applied as a re-ranking multiplier on positive scores
                mult = self._metadata_multiplier(qa)
                pos = final > 0
                final[pos] = final[pos] * mult[pos]
            mask = np.isfinite(final) & (final > (0 if strategy != "dense_ivf" else -0.5))
            ranked = top_k(np.where(mask, final, -np.inf), ck)
            rankings[strategy] = {self.inv.ids[i]: r + 1 for r, (i, _) in enumerate(ranked)}
        hits = top_k(np.where(mask, final, -np.inf), k)
        ids = [self.inv.ids[i] for i, _ in hits]
        rows = self.store.chunks_by_ids(ids)
        docs = {}
        out = []
        for i, sc in hits:
            cid = self.inv.ids[i]
            c = rows.get(cid)
            if not c:
                continue
            d = docs.get(c["doc_id"]) or self.store.doc(c["doc_id"]) or {}
            docs[c["doc_id"]] = d
            out.append({"chunk_id": cid, "score": round(float(sc), 5), "text": c["text"], "doc_id": c["doc_id"],
                        "title": d.get("title"), "doc_type": d.get("doc_type"), "ticker": c.get("ticker"),
                        "section": c.get("section"), "source_url": d.get("source_url"), "filing_date": d.get("filing_date"),
                        "ranks": {n: rk.get(cid) for n, rk in rankings.items()}})
        return {"query": query, "strategy": strategy, "weights": w, "analysis": qa.to_dict(), "hits": out,
                "timings_ms": timings, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
