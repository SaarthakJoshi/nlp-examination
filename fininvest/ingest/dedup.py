"""Exact and near-duplicate detection, implemented from scratch.

Exact duplicates: SHA-256 of a normalised text (lower-case, collapsed whitespace).

Near duplicates: MinHash + Locality-Sensitive Hashing (Broder 1997; Leskovec et al.,
Mining of Massive Datasets, ch. 3).
  * A document is represented by its set S of word 5-shingles.
  * For a random hash function h, P[min h(S1) == min h(S2)] = J(S1,S2) (Jaccard similarity),
    so the fraction of agreeing positions in two signatures of `num_perm` min-hashes is an
    unbiased estimator of J.
  * Hash functions are universal hashes h_i(x) = (a_i * x + b_i) mod p, p = 2^31 - 1.
  * LSH: the signature is split into b bands of r rows; two items become candidates if they
    agree on all rows of at least one band. P[candidate] = 1 - (1 - J^r)^b, an S-curve whose
    threshold is ~ (1/b)^(1/r). Candidates are then confirmed with the estimated Jaccard.
Signatures and buckets are kept, so new documents are checked incrementally (O(b) lookups).
"""
from __future__ import annotations

import hashlib
import re
import zlib
from collections import defaultdict

import numpy as np

_P = (1 << 31) - 1


def normalize_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def sha256(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def shingles(text: str, k: int = 5) -> set[int]:
    words = re.findall(r"[a-z0-9$%.,]+", text.lower())
    if len(words) < k:
        return {zlib.crc32(" ".join(words).encode())} if words else set()
    return {zlib.crc32(" ".join(words[i:i + k]).encode()) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


class MinHashLSH:
    def __init__(self, num_perm: int = 128, bands: int = 32, shingle_size: int = 5, seed: int = 13):
        assert num_perm % bands == 0, "num_perm must be divisible by bands"
        self.num_perm, self.bands, self.rows, self.k = num_perm, bands, num_perm // bands, shingle_size
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _P, size=num_perm, dtype=np.int64)
        self.b = rng.integers(0, _P, size=num_perm, dtype=np.int64)
        self.buckets: list[dict] = [defaultdict(list) for _ in range(bands)]
        self.sigs: dict[str, np.ndarray] = {}

    def signature(self, text: str) -> np.ndarray:
        sh = np.fromiter(shingles(text, self.k), dtype=np.int64)
        if sh.size == 0:
            return np.full(self.num_perm, _P, dtype=np.int64)
        sh = sh % _P
        # (num_perm x n_shingles) matrix of hashes; min over shingles
        hv = (np.outer(self.a, sh) + self.b[:, None]) % _P
        return hv.min(axis=1)

    @staticmethod
    def estimate(s1: np.ndarray, s2: np.ndarray) -> float:
        return float(np.mean(s1 == s2))

    def _band_keys(self, sig: np.ndarray):
        for i in range(self.bands):
            yield i, sig[i * self.rows:(i + 1) * self.rows].tobytes()

    def query(self, sig: np.ndarray, threshold: float) -> list[tuple[str, float]]:
        cands = set()
        for i, key in self._band_keys(sig):
            cands.update(self.buckets[i].get(key, ()))
        res = [(c, self.estimate(sig, self.sigs[c])) for c in cands]
        return sorted([r for r in res if r[1] >= threshold], key=lambda x: -x[1])

    def add(self, key: str, sig: np.ndarray):
        self.sigs[key] = sig
        for i, bk in self._band_keys(sig):
            self.buckets[i][bk].append(key)

    def candidate_probability(self, j: float) -> float:
        return 1 - (1 - j ** self.rows) ** self.bands
