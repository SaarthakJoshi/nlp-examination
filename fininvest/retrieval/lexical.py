"""Lexical retrieval implemented from scratch on an incremental inverted index.

BM25 (Robertson & Zaragoza, 2009) — probabilistic relevance framework:

    score(D, Q) = sum_{t in Q}  IDF(t) * f(t,D) * (k1 + 1) / ( f(t,D) + k1 * (1 - b + b * |D| / avgdl) )
    IDF(t)      = ln( (N - n(t) + 0.5) / (n(t) + 0.5) + 1 )

  f(t,D): term frequency of t in chunk D; |D|: chunk length in tokens; avgdl: mean chunk length;
  N: number of chunks; n(t): chunks containing t.
  * k1 controls term-frequency saturation (tf contributes at most (k1+1) times IDF), so repeating
    "revenue" 20 times does not dominate a chunk that mentions it twice.
  * b controls length normalisation (b=1 full normalisation, b=0 none); long boilerplate chunks
    are penalised relative to short, focused ones.
  * The +1 inside the log keeps IDF positive for very common terms (Lucene variant).

TF-IDF cosine (Salton & Buckley, 1988) — vector space model, used as a second lexical baseline:
    w(t,D) = (1 + ln f(t,D)) * (ln((1+N)/(1+n(t))) + 1),  score = cos(w_Q, w_D)

Incremental updates: adding a chunk only appends to the postings lists and updates N, n(t)
and the total length; IDF and avgdl are computed from these counters at query time, so the
scores after an incremental add are identical to a full rebuild (verified in tests).
"""
from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict

import numpy as np

from ..textutil import tokenize


class InvertedIndex:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.doc_len: list[int] = []
        self.total_len = 0
        self._norms: np.ndarray | None = None  # tf-idf norms cache (invalidated on add)

    # ------------------------------------------------------------- build
    def add(self, chunk_id: str, text: str):
        idx = len(self.ids)
        self.ids.append(chunk_id)
        toks = tokenize(text)
        tf = Counter(toks)
        for t, c in tf.items():
            self.postings[t][idx] = c
        self.doc_len.append(len(toks))
        self.total_len += len(toks)
        self._norms = None

    def add_many(self, rows: list[tuple[str, str]]):
        for cid, text in rows:
            self.add(cid, text)

    @property
    def N(self) -> int:
        return len(self.ids)

    # ------------------------------------------------------------- BM25
    def idf_bm25(self, t: str) -> float:
        n = len(self.postings.get(t, ()))
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)

    def bm25_scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float32)
        if not self.N:
            return scores
        avgdl = self.total_len / self.N
        dl = np.asarray(self.doc_len, dtype=np.float32)
        for t, qtf in Counter(tokenize(query)).items():
            post = self.postings.get(t)
            if not post:
                continue
            idf = self.idf_bm25(t)
            idx = np.fromiter(post.keys(), dtype=np.int64, count=len(post))
            f = np.fromiter(post.values(), dtype=np.float32, count=len(post))
            denom = f + self.k1 * (1 - self.b + self.b * dl[idx] / avgdl)
            scores[idx] += idf * f * (self.k1 + 1) / denom
        return scores

    # ------------------------------------------------------------- TF-IDF cosine
    def idf_tfidf(self, t: str) -> float:
        n = len(self.postings.get(t, ()))
        return math.log((1 + self.N) / (1 + n)) + 1.0

    def _doc_norms(self) -> np.ndarray:
        if self._norms is None or len(self._norms) != self.N:
            sq = np.zeros(self.N, dtype=np.float64)
            for t, post in self.postings.items():
                idf = self.idf_tfidf(t)
                idx = np.fromiter(post.keys(), dtype=np.int64, count=len(post))
                f = np.fromiter(post.values(), dtype=np.float64, count=len(post))
                sq[idx] += ((1 + np.log(f)) * idf) ** 2
            self._norms = np.sqrt(np.maximum(sq, 1e-12)).astype(np.float32)
        return self._norms

    def tfidf_scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float32)
        if not self.N:
            return scores
        q = Counter(tokenize(query))
        qw = {t: (1 + math.log(c)) * self.idf_tfidf(t) for t, c in q.items() if t in self.postings}
        qn = math.sqrt(sum(w * w for w in qw.values())) or 1.0
        for t, w in qw.items():
            post = self.postings[t]
            idx = np.fromiter(post.keys(), dtype=np.int64, count=len(post))
            f = np.fromiter(post.values(), dtype=np.float32, count=len(post))
            scores[idx] += w * (1 + np.log(f)) * self.idf_tfidf(t)
        return scores / (self._doc_norms() * qn)

    # ------------------------------------------------------------- io
    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump({"k1": self.k1, "b": self.b, "ids": self.ids, "postings": dict(self.postings),
                         "doc_len": self.doc_len, "total_len": self.total_len}, fh)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        obj = cls(d["k1"], d["b"])
        obj.ids, obj.doc_len, obj.total_len = d["ids"], d["doc_len"], d["total_len"]
        obj.postings = defaultdict(dict, d["postings"])
        return obj


def top_k(scores: np.ndarray, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
    s = scores if mask is None else np.where(mask, scores, -np.inf)
    k = min(k, int(np.isfinite(s).sum()), len(s))
    if k <= 0:
        return []
    idx = np.argpartition(-s, k - 1)[:k]
    idx = idx[np.argsort(-s[idx])]
    return [(int(i), float(s[i])) for i in idx if s[i] > 0 or mask is not None]
