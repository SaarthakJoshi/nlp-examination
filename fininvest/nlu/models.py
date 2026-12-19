"""Lazy loaders for the pretrained transformer components (CPU).

* Bi-encoder (semantic similarity / dense retrieval): sentence-transformers/all-MiniLM-L6-v2
  (6-layer MiniLM, 384-d, 22.7M parameters) — chosen in the embedding-model experiment as the
  best quality/latency trade-off on CPU.
* Cross-encoder NLI (entailment / contradiction): cross-encoder/nli-deberta-v3-xsmall
  (DeBERTa-v3-xsmall fine-tuned on SNLI+MultiNLI, 22M backbone parameters).

Both are cached once per process. If a model cannot be loaded (e.g. offline), callers fall back
to non-neural methods and `available()` reports it, so the app still runs.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np

_LOCK = threading.Lock()
_CACHE: dict = {}
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _torch_threads():
    try:
        import torch

        torch.set_num_threads(max(1, min(8, os.cpu_count() or 2)))
    except Exception:
        pass


def embedder(name: str):
    with _LOCK:
        key = ("emb", name)
        if key not in _CACHE:
            try:
                from sentence_transformers import SentenceTransformer

                _torch_threads()
                t = time.time()
                _CACHE[key] = SentenceTransformer(name, device="cpu")
                print(f"[models] loaded embedder {name} in {time.time() - t:.1f}s")
            except Exception as e:  # pragma: no cover
                print(f"[models] embedder {name} unavailable: {e}")
                _CACHE[key] = None
        return _CACHE[key]


def embed(name: str, texts: list[str], batch_size: int = 32, show_progress: bool = False) -> np.ndarray | None:
    m = embedder(name)
    if m is None:
        return None
    return m.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                    show_progress_bar=show_progress).astype(np.float32)


class NLI:
    """Wraps a cross-encoder NLI model; returns P(entailment), P(contradiction), P(neutral)."""

    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.labels = None
        try:
            from sentence_transformers import CrossEncoder

            _torch_threads()
            t = time.time()
            self.model = CrossEncoder(name, device="cpu")
            id2label = getattr(self.model.model.config, "id2label", None) or {0: "contradiction", 1: "entailment", 2: "neutral"}
            self.labels = [id2label[i].lower() for i in range(len(id2label))]
            print(f"[models] loaded NLI {name} in {time.time() - t:.1f}s labels={self.labels}")
        except Exception as e:  # pragma: no cover
            print(f"[models] NLI {name} unavailable: {e}")

    def available(self) -> bool:
        return self.model is not None

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[dict]:
        if not pairs:
            return []
        if self.model is None:
            return [heuristic_nli(p, h) for p, h in pairs]
        logits = self.model.predict(pairs, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
        logits = np.atleast_2d(np.asarray(logits, dtype=np.float64))
        already_probs = np.all(logits >= -1e-6) and np.all(logits <= 1 + 1e-6) and np.allclose(logits.sum(axis=1), 1.0, atol=1e-3)
        if already_probs:  # some sentence-transformers versions apply softmax inside predict()
            probs = logits
        else:
            ex = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = ex / ex.sum(axis=1, keepdims=True)
        out = []
        for row in probs:
            d = {lab: float(p) for lab, p in zip(self.labels, row)}
            out.append({"entailment": d.get("entailment", 0.0), "contradiction": d.get("contradiction", 0.0),
                        "neutral": d.get("neutral", 0.0)})
        return out


def nli(name: str) -> NLI:
    with _LOCK:
        key = ("nli", name)
        if key not in _CACHE:
            _CACHE[key] = NLI(name)
        return _CACHE[key]


_NEG = {"not", "no", "never", "decline", "declined", "decrease", "decreased", "loss", "lower", "fell", "down"}


def heuristic_nli(premise: str, hypothesis: str) -> dict:
    """Lexical-overlap baseline used when no NLI model is available and as the baseline in the
    verifier evaluation: entailment ~ fraction of hypothesis content words found in premise;
    polarity mismatch (negation / direction words) -> contradiction."""
    from ..textutil import tokenize

    p, h = set(tokenize(premise)), set(tokenize(hypothesis))
    if not h:
        return {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0}
    cover = len(p & h) / len(h)
    pol = bool(p & _NEG) != bool(h & _NEG)
    if pol and cover > 0.5:
        return {"entailment": 0.1, "contradiction": 0.7, "neutral": 0.2}
    return {"entailment": cover, "contradiction": 0.0, "neutral": 1 - cover}
