"""Contradiction and evidence intelligence.

Two values reported for "the same" metric are only a genuine contradiction if they refer to the
same entity, the same reporting period, the same scope (GAAP consolidated vs non-GAAP/segment)
and the same concept (terminology). The classifier below checks these explanations in order and
only labels a pair `genuine_contradiction` when none applies:

  rounding_or_unit      |a-b| within prose rounding precision           -> consistent
  different_entity      different companies                             -> not a contradiction
  different_period      fiscal year / quarter differ, or FY vs quarter  -> not a contradiction
  different_scope       GAAP vs non-GAAP, segment vs consolidated       -> not a contradiction
  different_terminology narrower concept wording (e.g. "product revenue", "services net sales") vs total
  restatement           same everything, later filing reports a revised value -> discrepancy explained by revision
  unclear_reference     a loosely-extracted text figure (no explicit period / level pattern) -> not evidence of conflict
  genuine_contradiction none of the above explains the difference

Textual (non-numeric) statements are compared with the NLI cross-encoder (P(contradiction)).
"""
from __future__ import annotations

import re

from ..textutil import close, company_name, fmt_money, metric_label

NARROW_TERMS = r"\b(product|products|services|service|subscription|license|licensing|hardware|software|cloud|advertising|recurring|segment|data center|gaming|professional visualization|automotive|iphone|mac|ipad|wearables|semiconductor solutions|infrastructure software|intelligent cloud|more personal computing|productivity and business processes|activision|blizzard|king)\b"


def _narrow(f: dict) -> str | None:
    s = (f.get("sentence") or "").lower()
    if f.get("source_kind") == "xbrl":
        return None
    m = re.search(NARROW_TERMS + r"[^.]{0,25}\b(revenue|revenues|net sales|sales|income)\b", s)
    return m.group(1) if m else None


def _scope(f: dict) -> str:
    sc = (f.get("scope") or "").lower()
    if "non-gaap" in sc:
        return "non-GAAP"
    if "segment" in sc:
        return "segment"
    return "GAAP"


def classify_pair(a: dict, b: dict, tol: float = 0.005) -> tuple[str, str]:
    va, vb = float(a["value"]), float(b["value"])
    if a.get("unit") and b.get("unit") and a["unit"] != b["unit"]:
        return "different_terminology", f"different units ({a['unit']} vs {b['unit']})"
    if a.get("ticker") != b.get("ticker"):
        return "different_entity", f"{company_name(a.get('ticker'))} vs {company_name(b.get('ticker'))}"
    if (a.get("fy"), a.get("fq") or 0) != (b.get("fy"), b.get("fq") or 0):
        return "different_period", f"{a.get('period_label')} vs {b.get('period_label')}"
    both_exact = a.get("source_kind") == b.get("source_kind") == "xbrl"
    if close(va, vb, 1e-4 if both_exact else max(tol, 0.006)):
        return "consistent", "same value (within rounding)"
    if "outlook" in ((a.get("scope") or "") + (b.get("scope") or "")).lower():
        return "different_scope", "forward-looking outlook vs reported figure"
    if (a.get("source_kind") != "xbrl" and a.get("quality") != "clean") or (b.get("source_kind") != "xbrl" and b.get("quality") != "clean"):
        return "unclear_reference", "a text figure may describe a different quantity (component, customer, prior period) - not treated as a contradiction"
    sa, sb = _scope(a), _scope(b)
    if sa != sb:
        return "different_scope", f"{sa} vs {sb} figure"
    na, nb = _narrow(a), _narrow(b)
    if na != nb:
        return "different_terminology", f"'{na or 'total'}' vs '{nb or 'total'}' {metric_label(a['metric'])}"
    if a.get("source_kind") == b.get("source_kind") == "xbrl" and a.get("filed") != b.get("filed"):
        return "restatement", f"value revised between filings of {min(a['filed'], b['filed'])} and {max(a['filed'], b['filed'])}"
    return "genuine_contradiction", f"{fmt_money(va, a.get('unit', 'USD'))} vs {fmt_money(vb, b.get('unit', 'USD'))}"


NOT_CONFLICT = { "consistent", "different_entity", "different_period" }


def analyse_facts(facts: list[dict], tol: float = 0.005) -> list[dict]:
    """Pairwise analysis of candidate facts for one (company, metric, period) slot.
    Returns only pairs that differ in value; consistent pairs are summarised, not listed."""
    out, seen = [], set()
    for i in range(len(facts)):
        for j in range(i + 1, len(facts)):
            a, b = facts[i], facts[j]
            label, why = classify_pair(a, b, tol)
            if label in NOT_CONFLICT:
                continue
            key = (label, round(float(a["value"]), -3), round(float(b["value"]), -3))
            if key in seen:
                continue
            seen.add(key)
            out.append({"type": label, "explanation": why, "genuine": label == "genuine_contradiction",
                        "facts": [_fact_brief(a), _fact_brief(b)]})
    order = {"genuine_contradiction": 0, "restatement": 1, "different_scope": 2, "different_terminology": 3, "unclear_reference": 8}
    return sorted(out, key=lambda c: order.get(c["type"], 9))


def _fact_brief(f: dict) -> dict:
    return {"value": f["value"], "display": fmt_money(f["value"], f.get("unit", "USD")), "period": f.get("period_label"),
            "scope": f.get("scope"), "source_kind": f.get("source_kind"), "form": f.get("form"),
            "filed": f.get("filed"), "doc_id": f.get("doc_id"), "chunk_id": f.get("chunk_id"),
            "sentence": (f.get("sentence") or "")[:300]}


def text_conflicts(sentences: list[dict], nli_model, threshold: float = 0.7, max_pairs: int = 20) -> list[dict]:
    """NLI over statements from *different documents* about the same company."""
    pairs, meta = [], []
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            a, b = sentences[i], sentences[j]
            if a["doc_id"] == b["doc_id"] or a.get("ticker") != b.get("ticker"):
                continue
            pairs.append((a["text"], b["text"]))
            meta.append((a, b))
            if len(pairs) >= max_pairs:
                break
    if not pairs:
        return []
    res = nli_model.predict(pairs)
    out = []
    for (a, b), r in zip(meta, res):
        if r["contradiction"] >= threshold:
            out.append({"type": "textual_contradiction", "genuine": True,
                        "explanation": f"NLI P(contradiction)={r['contradiction']:.2f}",
                        "facts": [{"sentence": a["text"][:300], "chunk_id": a["chunk_id"], "doc_id": a["doc_id"]},
                                  {"sentence": b["text"][:300], "chunk_id": b["chunk_id"], "doc_id": b["doc_id"]}]})
    return out
