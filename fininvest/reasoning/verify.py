"""Claim verification (self-evaluating response generation).

Every claim produced by the answer composer (or by the optional LLM) is checked against the
evidence it cites — independently of whatever produced it — with four signals:

  1. evidence_present  the claim cites at least one retrieved chunk / structured fact
  2. numeric_grounded  every number in the claim appears (after unit normalisation and rounding
                       tolerance) in the cited evidence, or equals a cited structured XBRL value
  3. entity_period_ok  cited evidence belongs to the claimed company and reporting period
  4. entailment        NLI cross-encoder P(evidence entails claim) >= threshold

Decision rule: numeric claims need (1) & (2) & (3); relation claims need the answer entity and a relation
cue in the cited sentence; other non-numeric claims need (1) & (4). (An NLI veto on numeric/relation claims
was removed after the first evaluation showed it rejected correct claims - see technical report.) Derived inferences (growth, differences, comparisons) are re-computed from their
verified inputs. The answer-level check then measures coverage (does every sub-question have a
supported claim?) and decides: answer / retrieve more / partial answer / abstain.

Asking an LLM "is your answer correct?" is NOT used; the checks above are external to the
generator and are evaluated on their own labelled set (scripts/run_eval.py -> verifier section).
"""
from __future__ import annotations

import re

from ..textutil import COMPANIES, approx_in, numbers_in, parse_money, parse_percents, years_in


def _rel_precision(num_text: str, value: float) -> float:
    """Half a unit of the last written digit, relative to the value: '$22.1 billion' -> 0.05/22.1."""
    digits = re.sub(r"[^\d.]", "", num_text)
    if not digits or value == 0:
        return 0.006
    dec = len(digits.split(".")[1]) if "." in digits else 0
    base = float(digits.replace(",", "")) if digits.replace(".", "", 1).isdigit() else None
    if not base:
        return 0.006
    return max(0.006, 0.5 * 10 ** (-dec) / base)


def claim_numbers(text: str) -> list[tuple[float, float]]:
    """(value, relative tolerance) for every number asserted by a claim, excluding years/ordinals."""
    out = [(m.value, _rel_precision(m.text, m.value)) for m in parse_money(text)]
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s?(?:%|percent)", text):
        out.append((float(m.group(1)), _rel_precision(m.group(1), float(m.group(1)))))
    txt = re.sub(r"\$\s?[\d,.]+\s*(?:trillion|billion|million|thousand|bn|mn|[bmk])?\b", " ", text, flags=re.I)
    txt = re.sub(r"-?\d+(?:\.\d+)?\s?(?:%|percent)", " ", txt)
    yrs = set(years_in(text))
    for n in numbers_in(txt):
        if n in yrs or (float(n).is_integer() and n <= 4):
            continue
        out.append((n, 0.006))
    return out


def evidence_numbers(evidence: list[dict]) -> list[float]:
    vals = []
    for e in evidence:
        txt = e.get("text") or e.get("sentence") or ""
        vals += numbers_in(txt) + parse_percents(txt)
        # tables are usually "in millions": add scaled variants of plain numbers
        if "|" in txt or re.search(r"in millions", txt, re.I):
            vals += [v * 1e6 for v in numbers_in(txt) if v < 1e7]
        if e.get("value") is not None:
            vals.append(float(e["value"]))
    return vals


class Verifier:
    def __init__(self, nli_model=None, entail_threshold: float = 0.5, numeric_tol: float = 0.006,
                 use_nli: bool = True):
        self.nli, self.thr, self.tol, self.use_nli = nli_model, entail_threshold, numeric_tol, use_nli

    def check_claim(self, claim: dict, evidence: list[dict], derived_inputs_ok: bool | None = None) -> dict:
        res = {"evidence_present": bool(evidence)}
        if claim.get("kind") == "inference":
            res.update({"numeric_grounded": bool(derived_inputs_ok), "entity_period_ok": True, "entailment": None,
                        "supported": bool(derived_inputs_ok), "method": "recomputed from verified inputs"})
            return res
        nums = claim_numbers(claim["text"])
        ev_nums = evidence_numbers(evidence)
        # rounding tolerance: prose like "$22.1 billion" vs 22,103 million -> 0.5% relative
        res["numeric_grounded"] = all(approx_in(n, ev_nums, max(self.tol, tol)) for n, tol in nums) if nums else None
        tk = claim.get("ticker")
        ent_ok = True
        if tk and evidence:
            names = [tk.lower()] + [a for a in COMPANIES[tk].aliases] if tk in COMPANIES else [tk.lower()]
            ent_ok = any((e.get("ticker") == tk) or any(n in (e.get("text") or e.get("sentence") or "").lower() for n in names)
                         for e in evidence)
        fy = claim.get("fy")
        per_ok = True
        if fy and evidence and claim.get("kind") == "fact":
            per_ok = any(e.get("fy") == fy and (e.get("fq") or 0) == (claim.get("fq") or 0) for e in evidence if e.get("fy"))
            if not any(e.get("fy") for e in evidence):
                per_ok = any(str(fy) in (e.get("text") or "") for e in evidence)
        res["entity_period_ok"] = ent_ok and per_ok
        ent = None
        if self.use_nli and self.nli is not None and evidence:
            prem = [((e.get("sentence") or e.get("text") or "")[:1500]) for e in evidence[:4]]
            scores = self.nli.predict([(p, claim["text"]) for p in prem])
            best = max(scores, key=lambda s: s["entailment"])
            ent = {"entailment": round(best["entailment"], 3), "contradiction": round(max(s["contradiction"] for s in scores), 3)}
        res["entailment"] = ent
        if not evidence:
            sup = False
        elif claim.get("kind") == "relation":
            ans = (claim.get("answer_entity") or "").lower()
            key = ans.split(",")[0].split()[0] if ans else ""
            def mentions(e):
                txt = (e.get("text") or e.get("sentence") or "").lower()
                if key and key in txt:
                    return True
                tk_ = e.get("ticker")  # first-person filings: "we" = the filing company
                return bool(tk_ in COMPANIES and key and key in COMPANIES[tk_].name.lower() and re.search(r"\b(we|our)\b", txt))
            in_ev = [e for e in evidence if mentions(e)]
            cue = claim.get("relation_cue")
            cue_ok = any(re.search(cue, (e.get("text") or "").lower()) for e in in_ev) if cue else bool(in_ev)
            res["entity_period_ok"] = bool(in_ev)
            sup = bool(in_ev) and cue_ok
            res["method"] = "relation: answer entity + relation cue in cited sentence (NLI score reported, no veto)"
        elif nums:
            # numbers are verified by exact grounding; small NLI models are unreliable on figures (E7), so no NLI veto
            sup = bool(res["numeric_grounded"]) and res["entity_period_ok"]
        else:
            sup = (ent["entailment"] >= self.thr) if ent else bool(claim.get("extractive"))
            sup = sup and ent_ok
        res["supported"] = bool(sup)
        if "method" not in res:
            res["method"] = "numeric+entity+period+NLI" if nums else ("NLI entailment" if ent else "extractive span")
        return res

    def answer_level(self, subresults: list[dict], claims: list[dict]) -> dict:
        unsupported = [c for c in claims if not c["verification"]["supported"]]
        missing = [s for s in subresults if not s.get("supported_claims")]
        n = max(1, len(claims))
        coverage = 1 - len(missing) / max(1, len(subresults))
        support_rate = 1 - len(unsupported) / n
        if not claims or coverage == 0:
            decision = "abstain"
        elif missing or unsupported:
            decision = "partial"
        else:
            decision = "answer"
        return {"coverage": round(coverage, 3), "support_rate": round(support_rate, 3), "decision": decision,
                "unsupported_claims": [c["text"] for c in unsupported],
                "missing_subquestions": [s["subquery"]["text"] for s in missing]}
