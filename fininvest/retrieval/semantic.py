"""Semantic retrieval: dense bi-encoder (exact + IVF approximate) and LSA.

Dense retrieval: chunks and query are embedded with a sentence-transformer bi-encoder into
L2-normalised vectors, so cosine similarity = dot product.
  * Exact search: brute-force matrix-vector product, O(N d).
  * Approximate search (IVF, implemented here): k-means partitions the vectors into `nlist`
    cells; each vector is stored in the inverted list of its nearest centroid. A query scores
    the centroids, visits only the `nprobe` closest cells and scans their members exactly:
    O(nlist d + (nprobe/nlist) N d). Recall drops when a relevant vector lies in an unvisited
    cell; nprobe trades recall for speed (measured in experiments).
  * Incremental: new vectors are appended and assigned to their nearest existing centroid.

LSA (Deerwester et al., 1990): TF-IDF matrix X ~= U_k S_k V_k^T (truncated SVD). Chunks and
queries are compared in the k-dimensional latent space where co-occurring terms (e.g. "net
sales" and "revenue") are merged into shared dimensions. New chunks are *folded in* by projecting
their TF-IDF vector with the existing V_k, avoiding a full SVD recomputation.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

from ..nlu import models


class DenseIndex:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.ids: list[str] = []
        self.emb = np.zeros((0, 384), dtype=np.float32)
        self.centroids = None
        self.assign = None
        self.lists: list[np.ndarray] | None = None

    def available(self) -> bool:
        return models.embedder(self.model_name) is not None

    def add_many(self, rows: list[tuple[str, str]], batch_size: int = 32, show_progress: bool = False):
        if not rows:
            return
        vecs = models.embed(self.model_name, [t for _, t in rows], batch_size, show_progress)
        if vecs is None:
            return
        if self.emb.shape[0] == 0:
            self.emb = vecs
        else:
            self.emb = np.vstack([self.emb, vecs])
        start = len(self.ids)
        self.ids.extend(cid for cid, _ in rows)
        if self.centroids is not None:  # incremental IVF assignment
            a = np.argmax(vecs @ self.centroids.T, axis=1)
            self.assign = np.concatenate([self.assign, a])
            for j, c in enumerate(a):
                self.lists[c] = np.append(self.lists[c], start + j)

    def build_ivf(self, nlist: int = 32, seed: int = 0):
        from sklearn.cluster import KMeans

        nlist = max(1, min(nlist, len(self.ids) // 20 or 1))
        km = KMeans(n_clusters=nlist, n_init=1, random_state=seed, max_iter=50).fit(self.emb)
        c = km.cluster_centers_.astype(np.float32)
        self.centroids = c / np.linalg.norm(c, axis=1, keepdims=True)
        self.assign = np.argmax(self.emb @ self.centroids.T, axis=1)
        self.lists = [np.where(self.assign == i)[0] for i in range(nlist)]

    def encode_query(self, query: str) -> np.ndarray | None:
        v = models.embed(self.model_name, [query])
        return None if v is None else v[0]

    def scores_exact(self, qv: np.ndarray) -> np.ndarray:
        return self.emb @ qv

    def scores_ivf(self, qv: np.ndarray, nprobe: int = 6) -> np.ndarray:
        if self.centroids is None:
            return self.scores_exact(qv)
        s = np.full(len(self.ids), -1.0, dtype=np.float32)
        cells = np.argsort(-(self.centroids @ qv))[:nprobe]
        idx = np.concatenate([self.lists[c] for c in cells]) if len(cells) else np.array([], dtype=int)
        if idx.size:
            s[idx] = self.emb[idx] @ qv
        return s

    def save(self, path: Path):
        np.save(str(path) + ".npy", self.emb)
        with open(str(path) + ".pkl", "wb") as fh:
            pickle.dump({"model": self.model_name, "ids": self.ids, "centroids": self.centroids,
                         "assign": self.assign}, fh)

    @classmethod
    def load(cls, path: Path):
        with open(str(path) + ".pkl", "rb") as fh:
            d = pickle.load(fh)
        obj = cls(d["model"])
        obj.ids, obj.centroids, obj.assign = d["ids"], d["centroids"], d["assign"]
        obj.emb = np.load(str(path) + ".npy")
        if obj.centroids is not None:
            obj.lists = [np.where(obj.assign == i)[0] for i in range(len(obj.centroids))]
        return obj


class LSAIndex:
    def __init__(self, dims: int = 200):
        self.dims = dims
        self.vec = None
        self.svd = None
        self.ids: list[str] = []
        self.Z = None

    def fit(self, rows: list[tuple[str, str]]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        from ..textutil import tokenize

        texts = [t for _, t in rows]
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True,
                                   min_df=2, max_df=0.5)
        X = self.vec.fit_transform(texts)
        k = max(2, min(self.dims, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0)
        Z = self.svd.fit_transform(X)
        self.Z = (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
        self.ids = [cid for cid, _ in rows]

    def add_many(self, rows: list[tuple[str, str]]):
        if self.vec is None or not rows:
            return
        Z = self.svd.transform(self.vec.transform([t for _, t in rows]))  # folding-in
        Z = (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
        self.Z = np.vstack([self.Z, Z])
        self.ids.extend(cid for cid, _ in rows)

    def scores(self, query: str) -> np.ndarray:
        if self.vec is None:
            return np.zeros(len(self.ids), dtype=np.float32)
        q = self.svd.transform(self.vec.transform([query]))[0]
        q = q / (np.linalg.norm(q) + 1e-9)
        return self.Z @ q.astype(np.float32)

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self.__dict__, fh)

    @classmethod
    def load(cls, path):
        obj = cls()
        with open(path, "rb") as fh:
            obj.__dict__.update(pickle.load(fh))
        return obj
