"""Unit tests for the from-scratch components. Run:  .venv\\Scripts\\python -m pytest tests  (or python tests/test_core.py)"""
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fininvest.ingest.dedup import MinHashLSH, jaccard, shingles  # noqa: E402
from fininvest.reasoning.conflicts import classify_pair  # noqa: E402
from fininvest.reasoning.verify import Verifier  # noqa: E402
from fininvest.retrieval.lexical import InvertedIndex  # noqa: E402
from fininvest.textutil import Period, fiscal_period_from_dates, parse_money, parse_periods, tokenize  # noqa: E402

DOCS = [("a", "Revenue increased to $60.9 billion driven by data center revenue."),
        ("b", "Net income was $29.8 billion. Revenue grew strongly."),
        ("c", "The company relies on TSMC to manufacture wafers."),
        ("d", "Revenue revenue revenue repeated boilerplate text about revenue recognition policies and more words here.")]


def bm25_reference(docs, query, k1=1.5, b=0.75):
    toks = [tokenize(t) for _, t in docs]
    N, avgdl = len(docs), sum(map(len, toks)) / len(docs)
    out = []
    for d in toks:
        tf = Counter(d)
        s = 0.0
        for t in set(tokenize(query)):
            n = sum(1 for x in toks if t in x)
            if not n:
                continue
            idf = math.log((N - n + 0.5) / (n + 0.5) + 1)
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avgdl))
        out.append(s)
    return np.array(out)


def test_bm25_matches_formula_and_incremental():
    full = InvertedIndex()
    full.add_many(DOCS)
    inc = InvertedIndex()
    inc.add_many(DOCS[:2])
    inc.add_many(DOCS[2:])
    q = "data center revenue"
    ref = bm25_reference(DOCS, q)
    assert np.allclose(full.bm25_scores(q), ref, atol=1e-5)
    assert np.allclose(inc.bm25_scores(q), ref, atol=1e-5)
    assert np.argmax(full.bm25_scores(q)) == 0  # saturation + length norm: 'a' beats the repetitive 'd'


def test_minhash_estimates_jaccard():
    a = "the quick brown fox jumps over the lazy dog " * 5 + "alpha beta gamma delta epsilon zeta eta theta"
    b = a.replace("epsilon", "omega")
    lsh = MinHashLSH(num_perm=256, bands=64)
    sa, sb = lsh.signature(a), lsh.signature(b)
    true = jaccard(shingles(a), shingles(b))
    assert abs(MinHashLSH.estimate(sa, sb) - true) < 0.12
    lsh.add("a", sa)
    assert lsh.query(sb, 0.5) and lsh.query(sb, 0.5)[0][0] == "a"


def test_fiscal_periods():
    assert fiscal_period_from_dates("NVDA", "2023-01-30", "2024-01-28") == Period(2024, 0)
    assert fiscal_period_from_dates("AAPL", "2022-09-25", "2022-12-31") == Period(2023, 1)
    assert fiscal_period_from_dates("MSFT", "2024-04-01", "2024-06-30") == Period(2024, 4)
    assert fiscal_period_from_dates("AVGO", "2023-10-30", "2024-11-03") == Period(2024, 0)
    assert Period(2024, 3) in parse_periods("revenue in the third quarter of fiscal 2024")
    assert parse_money("$60.9 billion")[0].value == 60.9e9


def test_conflict_types():
    base = {"ticker": "NVDA", "metric": "revenue", "value": 60.922e9, "unit": "USD", "fy": 2024, "fq": 0,
            "period_label": "FY2024", "scope": "GAAP consolidated", "source_kind": "xbrl", "filed": "2024-02-21"}
    assert classify_pair(base, {**base, "value": 60.9e9, "source_kind": "text", "scope": "GAAP/unspecified"})[0] == "consistent"
    assert classify_pair(base, {**base, "fy": 2023, "period_label": "FY2023", "value": 27e9})[0] == "different_period"
    assert classify_pair(base, {**base, "scope": "non-GAAP", "value": 61.5e9, "source_kind": "text", "quality": "clean"})[0] == "different_scope"
    assert classify_pair(base, {**base, "value": 0.97e9, "source_kind": "text", "quality": "loose"})[0] == "unclear_reference"
    assert classify_pair(base, {**base, "value": 60.0e9, "filed": "2025-02-26"})[0] == "restatement"
    assert classify_pair(base, {**base, "value": 70e9, "source_kind": "text", "scope": "GAAP/unspecified", "quality": "clean",
                                "sentence": "Total revenue was $70 billion"})[0] == "genuine_contradiction"


def test_verifier_numeric_grounding():
    v = Verifier(None, use_nli=False)
    ev = [{"text": "NVIDIA reported revenue of $60.92 billion for FY2024", "value": 60.922e9, "fy": 2024, "fq": 0, "ticker": "NVDA"}]
    good = {"text": "NVIDIA Corporation reported revenue of $60.92 billion for FY2024.", "kind": "fact", "ticker": "NVDA", "fy": 2024, "fq": 0}
    bad = {**good, "text": "NVIDIA Corporation reported revenue of $65.19 billion for FY2024."}
    wrong_period = {**good, "fy": 2023}
    assert v.check_claim(good, ev)["supported"]
    assert not v.check_claim(bad, ev)["supported"]
    assert not v.check_claim(wrong_period, ev)["supported"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
