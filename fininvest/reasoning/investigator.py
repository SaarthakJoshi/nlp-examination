"""Multi-step investigation pipeline: plan -> retrieve per sub-question -> extract -> analyse
conflicts -> compose claims -> verify -> (retrieve more | abstain) -> structured answer.

Query decomposition (plan):
  * fact grid       metric x company x period  (e.g. "Compare Apple's and Microsoft's revenue in
                    FY2023" -> 2 sub-questions). Growth/change wording adds the prior period.
  * bridge chain    "Who is the CEO of the company that acquired VMware?" -> S1 acquired(?, VMware)
                    -> S2 has_role:ceo(?, <answer of S1>). S2's text is only known after S1.
  * relation        role / acquisition / supplier / competitor / subsidiary look-ups
  * semantic        descriptive questions, split per company when several are named
Every sub-question runs its own retrieval; derived inferences (growth, comparison, chain result)
are computed only from verified sub-answers, so the final answer depends on combined evidence.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from ..nlu import models
from ..nlu.query import QueryAnalysis, analyze
from ..textutil import (COMPANIES, METRIC_QUERY_SYNONYMS, Period, company_name, find_companies, fmt_money,
                        metric_label, split_sentences, tokenize)
from .conflicts import analyse_facts, text_conflicts
from .verify import Verifier

ROLE_WORDS = {"ceo": "Chief Executive Officer", "cfo": "Chief Financial Officer", "chair": "Chair of the Board",
              "president": "President", "coo": "Chief Operating Officer", "cto": "Chief Technology Officer"}
REL_PHRASE = {"acquired": "acquired", "supplier_of": "is a supplier/manufacturing partner of",
              "competes_with": "competes with", "subsidiary_of": "is a subsidiary of"}
_GROWTH = r"\bgrowth\b|\bgrew\b|\bincrease[ds]?\b|\bdecrease[ds]?\b|\bchange[ds]?\b|\byear[- ]over[- ]year\b|\byoy\b|\bcompared (?:to|with) (?:the )?prior\b"


@dataclass
class SubQuery:
    id: str
    text: str
    kind: str  # fact | relation | semantic
    ticker: str | None = None
    metric: str | None = None
    period: Period | None = None
    relation: str | None = None
    entity: str | None = None
    entity_is_object: bool = True
    depends_on: str | None = None

    def to_dict(self):
        return {"id": self.id, "text": self.text, "kind": self.kind, "ticker": self.ticker, "metric": self.metric,
                "period": self.period.label if self.period else None, "relation": self.relation,
                "entity": self.entity, "depends_on": self.depends_on}


class Investigator:
    def __init__(self, store, engine, cfg, nli_model=None, classifier=None):
        self.store, self.engine, self.cfg = store, engine, cfg
        self.classifier = classifier or engine.classifier
        self.nli = nli_model
        v = cfg["verification"]
        self.verifier = Verifier(nli_model, v["nli_entail_threshold"], v["numeric_tolerance"])
        self.search_backend = None  # set by the LangGraph orchestration to route retrieval through LangChain retrievers

    # ================================================================ planning
    def plan(self, qa: QueryAnalysis, decompose: bool = True) -> tuple[list[SubQuery], list[str]]:
        notes: list[str] = []
        q, low = qa.text, qa.text.lower()
        subs: list[SubQuery] = []
        if not decompose:
            kind = "fact" if qa.metrics else ("relation" if qa.relations else "semantic")
            return [SubQuery("S1", q, kind, qa.companies[0] if qa.companies else None,
                             qa.metrics[0] if qa.metrics else None, qa.periods[0] if qa.periods else None,
                             qa.relations[0] if qa.relations else None,
                             company_name(qa.companies[0]) if qa.companies else (qa.orgs[0] if qa.orgs else None))], notes
        ents = [company_name(t) for t in qa.companies] + qa.orgs
        bridge = re.search(r"\b(?:the )?(?:company|firm|acquirer|buyer|parent) (?:that|which|who)\b|\bacquirer of\b|\bbuyer of\b|\bthat acquired\b|\bwhich acquired\b", low)
        if bridge and "acquired" in qa.relations and ents:
            target = ents[-1] if len(ents) > 1 and re.search(r"acquired\s+\w", low) else ents[0]
            m = re.search(r"acqui\w+\s+([A-Z][\w&.\- ]+?)(?:\?|,|\.|\s+(?:in|and|for|during)\b|$)", q)
            if m:
                cand = find_companies(m.group(1))
                target = company_name(cand[0]) if cand else next((o for o in qa.orgs if o.lower() in m.group(1).lower()), target)
            subs.append(SubQuery("S1", f"Which company acquired {target}?", "relation", relation="acquired",
                                 entity=target, entity_is_object=True))
            roles = [r for r in qa.relations if r.startswith("has_role:")]
            if roles:
                role = roles[0]
                subs.append(SubQuery("S2", f"Who is the {ROLE_WORDS.get(role.split(':')[1], role)} of {{S1}}?", "relation",
                                     relation=role, entity="{S1}", depends_on="S1"))
            for i, mt in enumerate(qa.metrics):
                per = qa.periods[0] if qa.periods else None
                subs.append(SubQuery(f"S{len(subs) + 1}", f"What was the {metric_label(mt)} of {{S1}}"
                                     + (f" in {per.label}?" if per else " (latest fiscal year)?"), "fact", metric=mt,
                                     period=per, entity="{S1}", depends_on="S1"))
            notes.append("bridge question: the second step depends on the entity found in the first step")
            return subs, notes
        if qa.unknown_entities and not qa.companies and not qa.orgs:
            notes.append(f"no tracked company named in the question; entity not in the knowledge base: {', '.join(qa.unknown_entities)}")
            return [SubQuery("S1", q, "fact" if qa.metrics else "semantic", metric=qa.metrics[0] if qa.metrics else None,
                             period=qa.periods[0] if qa.periods else None, entity=qa.unknown_entities[0])], notes
        if qa.metrics:
            tickers = qa.companies
            if not tickers:
                notes.append("no tracked company named in the question - cannot resolve which entity the figure refers to")
                subs.append(SubQuery("S1", q, "fact", metric=qa.metrics[0], period=qa.periods[0] if qa.periods else None))
            periods = list(qa.periods) or [None]
            if len(periods) == 1 and periods[0] is not None and re.search(_GROWTH, low):
                p = periods[0]
                periods = [Period(p.fy - 1, p.fq, p.calendar), p]
                notes.append(f"growth/change question: added prior period {periods[0].label}")
            for t in tickers:
                for mt in qa.metrics:
                    for p in periods:
                        txt = f"What was {company_name(t)}'s {metric_label(mt)}" + (f" in {p.label}?" if p else " in the latest fiscal year?")
                        subs.append(SubQuery(f"S{len(subs) + 1}", txt, "fact", ticker=t, metric=mt, period=p))
        rel_only = [r for r in qa.relations if not (r == "acquired" and qa.metrics)]
        if qa.type_probs.get("relational", 1.0) < 0.5 and qa.type_probs.get("semantic", 0) >= 0.5:
            rel_only = []  # e.g. "What does Apple say about its suppliers?" is a descriptive, not a look-up question
        if rel_only and not qa.metrics:
            targets = ents or [None]
            for r in rel_only[:2]:
                if r == "has_role" and any(x.startswith("has_role:") for x in rel_only):
                    continue
                for e in targets[:3]:
                    obj = True
                    if r == "acquired" and e:
                        # "What did Microsoft acquire" -> entity is the buyer (subject)
                        obj = not re.search(re.escape(e.split()[0].lower()) + r"\W+(?:\w+\W+){0,3}(?:acquire|buy|purchase)", low)
                    if r == "competes_with" or r == "has_role" or r.startswith("has_role:") or r == "supplier_of":
                        obj = True
                    label = r.split(":")[1] if ":" in r else r
                    subs.append(SubQuery(f"S{len(subs) + 1}", f"{ROLE_WORDS.get(label, label)} — {e or 'any entity'}",
                                         "relation", relation=r, entity=e, entity_is_object=obj,
                                         ticker=find_companies(e)[0] if e and find_companies(e) else None))
        if not subs:
            tickers = qa.companies or [None]
            for t in tickers[:4]:
                txt = q if len(tickers) == 1 else f"{q} [{company_name(t)}]"
                subs.append(SubQuery(f"S{len(subs) + 1}", txt, "semantic", ticker=t))
        return subs, notes

    # ================================================================ execution
    def _search(self, text, qa_override, strategy, k):
        qa = analyze(text, self.classifier)
        if qa_override:
            for key, val in qa_override.items():
                setattr(qa, key, val)
        if self.search_backend is not None:
            return self.search_backend(text, qa, strategy, k)
        return self.engine.search(text, strategy=strategy, k=k, qa=qa)

    def _latest_period(self, ticker, metric) -> Period | None:
        r = self.store.q("SELECT fy FROM facts WHERE ticker=? AND metric=? AND fq=0 AND fy IS NOT NULL AND source_kind='xbrl' "
                         "ORDER BY fy DESC LIMIT 1", (ticker, metric))
        if not r:
            r = self.store.q("SELECT fy FROM facts WHERE ticker=? AND metric=? AND fy IS NOT NULL ORDER BY fy DESC LIMIT 1",
                             (ticker, metric))
        return Period(r[0]["fy"], 0) if r else None

    def run_fact(self, sq: SubQuery, strategy: str, k: int, structured: bool = True, round_no: int = 1) -> dict:
        notes = []
        if sq.period is None and sq.ticker:
            sq.period = self._latest_period(sq.ticker, sq.metric)
            if sq.period:
                notes.append(f"no period given - assumed latest available {sq.period.label}")
        per = sq.period
        if per is not None and per.calendar and sq.ticker:
            from ..retrieval.engine import calendar_to_fiscal

            fy = calendar_to_fiscal(sq.ticker, per.fy)
            fye = COMPANIES[sq.ticker].fye_month if sq.ticker in COMPANIES else 12
            notes.append(f"calendar {per.fy} mapped to fiscal {fy} ({company_name(sq.ticker)}'s fiscal year ends in month {fye}); "
                         f"the periods overlap but are not identical")
            per = sq.period = Period(fy, per.fq)
        qtext = sq.text if round_no == 1 else self._reformulate(sq)
        res = self._search(qtext, {"companies": [sq.ticker] if sq.ticker else [], "periods": [per] if per else [],
                                   "metrics": [sq.metric]}, strategy, k * round_no)
        hit_ids = [h["chunk_id"] for h in res["hits"]]
        cands = []
        if per and sq.ticker:
            # facts inside retrieved chunks (text + xbrl statements)
            for f in self.store.facts(chunk_ids=hit_ids):
                if f["ticker"] == sq.ticker and f["metric"] == sq.metric and f["fy"] == per.fy and (f["fq"] or 0) == per.fq:
                    f["retrieved"] = True
                    cands.append(f)
            if structured:  # structured retrieval over the XBRL fact table
                have = {f["fact_id"] for f in cands}
                for f in self.store.facts(sq.ticker, sq.metric, per.fy, per.fq):
                    if f["fact_id"] not in have:
                        f["retrieved"] = False
                        cands.append(f)
        conflicts = analyse_facts(cands) if cands else []
        primary = self._choose_primary(cands)
        claims = []
        if primary:
            ev = self._fact_evidence(primary)
            unit = primary.get("unit") or "USD"
            txt = (f"{company_name(sq.ticker)} reported {metric_label(sq.metric)} of {fmt_money(primary['value'], unit)} "
                   f"for {per.label}" + (f" ({primary['scope']})" if primary.get("scope") else "") + ".")
            claims.append({"text": txt, "kind": "fact", "ticker": sq.ticker, "fy": per.fy, "fq": per.fq,
                           "value": primary["value"], "unit": unit, "metric": sq.metric, "evidence": ev,
                           "sub_id": sq.id})
        return {"subquery": sq.to_dict(), "retrieval": self._trace(res), "candidates": len(cands),
                "conflicts": conflicts, "claims": claims, "notes": notes, "hits": res["hits"]}

    @staticmethod
    def _choose_primary(cands):
        if not cands:
            return None
        def key(f):
            xbrl = f.get("source_kind") == "xbrl"
            gaap = "non-gaap" not in (f.get("scope") or "").lower() and "segment" not in (f.get("scope") or "").lower()
            clean = xbrl or f.get("quality") == "clean"
            return (gaap and clean, xbrl, clean, f.get("filed") or "", f.get("retrieved", False))
        return sorted(cands, key=key, reverse=True)[0]

    def _fact_evidence(self, f) -> list[dict]:
        ev = [{"chunk_id": f.get("chunk_id"), "doc_id": f.get("doc_id"), "text": f.get("sentence"), "value": f["value"],
               "fy": f.get("fy"), "fq": f.get("fq"), "ticker": f.get("ticker"), "source_kind": f.get("source_kind"),
               "form": f.get("form"), "filed": f.get("filed")}]
        return ev

    def _reformulate(self, sq: SubQuery) -> str:
        syn = " ".join(METRIC_QUERY_SYNONYMS.get(sq.metric, [])[:4]) if sq.metric else ""
        per = ""
        if sq.period:
            per = f"fiscal {sq.period.fy} FY{str(sq.period.fy)[2:]}" + (f" Q{sq.period.fq} quarter" if sq.period.fq else " full year")
        return f"{company_name(sq.ticker) if sq.ticker else sq.entity or ''} {syn} {per} {sq.text}"

    def run_relation(self, sq: SubQuery, strategy: str, k: int, round_no: int = 1) -> dict:
        ent = sq.entity or ""
        res = self._search(sq.text if round_no == 1 else f"{sq.text} {ent} {sq.relation}", {
            "companies": find_companies(ent), "relations": [sq.relation]}, strategy, k * round_no)
        hit_ids = {h["chunk_id"] for h in res["hits"]}
        pairs = []  # (answer string, relation row)
        if ent:
            key = re.sub(r",?\s+(?:inc\.?|corporation|corp\.?)$", "", ent.lower()).strip()
            if sq.entity_is_object or sq.relation == "competes_with":
                pairs += [(r["subj"], r) for r in self.store.relations(rel=sq.relation, obj=key)]
            if not sq.entity_is_object or sq.relation == "competes_with":
                pairs += [(r["obj"], r) for r in self.store.relations(subj=key, rel=sq.relation)]
        else:
            pairs = [(r["subj"], r) for r in self.store.relations(rel=sq.relation)]
        # rank candidate answers: support count, bonus if found in retrieved chunks
        agg: dict[str, dict] = {}

        def norm_key(name: str) -> str:  # "Hock E. Tan" == "Hock Tan"; "Robert A. Kotick" ~ "Bobby Kotick" only by surname for roles
            toks = [t for t in re.findall(r"[A-Za-z][A-Za-z'\-]+", name) if len(t) > 1]
            if sq.relation.startswith("has_role") and len(toks) >= 2:
                return toks[-1].lower()
            return name.lower()
        for ans, r in pairs:
            ans = ans.strip(" ,.")
            if not ans or (ent and ans.lower() in ent.lower()) or len(ans) < 3:
                continue
            a = agg.setdefault(norm_key(ans), {"answer": ans, "support": 0, "retrieved": 0, "evidence": [], "latest": ""})
            a["support"] += 1
            d_ = self.store.doc(r["doc_id"]) or {}
            a["latest"] = max(a["latest"], d_.get("filing_date") or "")
            a["retrieved"] += int(r["chunk_id"] in hit_ids)
            if len(a["evidence"]) < 3:
                d = self.store.doc(r["doc_id"]) or {}
                a["evidence"].append({"chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "text": r["sentence"],
                                      "ticker": d.get("ticker"), "filed": d.get("filing_date")})
        latest = lambda a: a["latest"]
        if sq.relation.startswith("has_role"):  # offices change over time: the most recent filing is authoritative
            ranked = sorted(agg.values(), key=lambda a: (latest(a), a["support"]), reverse=True)
        elif sq.relation == "supplier_of":  # prefer sentences that actually talk about making the product
            cue = lambda a: sum(bool(re.search(r"foundr|wafer|manufactur|to produce|assembl|fabricat", (e["text"] or "").lower())) for e in a["evidence"])
            ranked = sorted(agg.values(), key=lambda a: (cue(a) > 0, a["retrieved"] > 0, a["support"], latest(a)), reverse=True)
        else:
            ranked = sorted(agg.values(), key=lambda a: (a["retrieved"] > 0, a["support"], latest(a)), reverse=True)
        role_changes = []
        if sq.relation.startswith("has_role") and len(ranked) > 1:
            for other in ranked[1:3]:
                if other["support"] >= 1 and latest(other) < latest(ranked[0]):
                    role_changes.append({"type": "different_period", "genuine": False,
                                         "explanation": f"office holder changed over time: {other['answer']} (in filings up to {latest(other)}) "
                                                        f"vs {ranked[0]['answer']} (filing of {latest(ranked[0])})",
                                         "facts": [{"sentence": (other["evidence"][0]["text"] or "")[:300], "chunk_id": other["evidence"][0]["chunk_id"],
                                                    "doc_id": other["evidence"][0]["doc_id"], "filed": latest(other)},
                                                   {"sentence": (ranked[0]["evidence"][0]["text"] or "")[:300], "chunk_id": ranked[0]["evidence"][0]["chunk_id"],
                                                    "doc_id": ranked[0]["evidence"][0]["doc_id"], "filed": latest(ranked[0])}]})
        claims = []
        ent = ent.rstrip(".")
        for a in ranked[:6 if sq.relation == "competes_with" else (3 if sq.relation == "supplier_of" else 1)]:
            if sq.relation.startswith("has_role"):
                role = sq.relation.split(":")[1] if ":" in sq.relation else "executive"
                txt = f"{a['answer']} is the {ROLE_WORDS.get(role, role)} of {ent}."
            elif sq.entity_is_object:
                txt = f"{a['answer']} {REL_PHRASE.get(sq.relation, sq.relation)} {ent}."
            else:
                txt = f"{ent} {REL_PHRASE.get(sq.relation, sq.relation)} {a['answer']}."
            from ..nlu.query import REL_HINTS
            cue = REL_HINTS.get(sq.relation) or (REL_HINTS["has_role"] if sq.relation.startswith("has_role") else None)
            if sq.relation == "competes_with":
                cue = r"compet"
            claims.append({"text": txt, "kind": "relation", "relation_cue": cue,
                           "ticker": find_companies(ent)[0] if find_companies(ent) else None,
                           "answer_entity": a["answer"], "evidence": a["evidence"], "sub_id": sq.id, "support": a["support"]})
        return {"subquery": sq.to_dict(), "retrieval": self._trace(res), "candidates": len(ranked), "conflicts": role_changes,
                "claims": claims, "notes": [] if ranked else ["no relation of this type found in the knowledge graph"],
                "hits": res["hits"]}

    def run_semantic(self, sq: SubQuery, strategy: str, k: int, round_no: int = 1) -> dict:
        if sq.entity and not sq.ticker and not find_companies(sq.entity):
            res = self._search(sq.text, None, strategy, k)
            return {"subquery": sq.to_dict(), "retrieval": self._trace(res), "candidates": 0, "conflicts": [], "claims": [],
                    "notes": [f"'{sq.entity}' is not in the knowledge base"], "hits": res["hits"]}
        res = self._search(sq.text, {"companies": [sq.ticker] if sq.ticker else []} if sq.ticker else None, strategy,
                           k * round_no)
        sents = []
        for h in res["hits"][:k]:
            for s in split_sentences(h["text"]):
                if 8 <= len(s.split()) <= 80 and "|" not in s:
                    sents.append({"text": s, "chunk_id": h["chunk_id"], "doc_id": h["doc_id"], "ticker": h["ticker"],
                                  "title": h["title"]})
        claims, rel = [], []
        if sents:
            qv = models.embed(self.cfg["models"]["embedding"], [sq.text.split(" [")[0]])
            if qv is not None:
                S = models.embed(self.cfg["models"]["embedding"], [s["text"] for s in sents])
                sims = S @ qv[0]
            else:
                qt = set(tokenize(sq.text))
                sims = np.array([len(qt & set(tokenize(s["text"]))) / (len(qt) or 1) for s in sents])
                S = None
            chosen = []
            cand = list(np.argsort(-sims))
            # Maximal Marginal Relevance (lambda=0.7) for diverse, non-redundant evidence
            while cand and len(chosen) < 3:
                best, best_v = None, -9
                for i in cand[:30]:
                    red = max((float(S[i] @ S[j]) for j in chosen), default=0.0) if S is not None else 0.0
                    v = 0.7 * float(sims[i]) - 0.3 * red
                    if v > best_v:
                        best, best_v = i, v
                chosen.append(best)
                cand.remove(best)
            thr = self.cfg["verification"]["min_relevance"]
            for i in chosen:
                rel.append(float(sims[i]))
                if sims[i] < thr:
                    continue
                s = sents[i]
                claims.append({"text": s["text"], "kind": "extractive", "extractive": True, "ticker": s["ticker"],
                               "relevance": round(float(sims[i]), 3), "evidence": [s], "sub_id": sq.id})
        notes = [] if claims else ["no sufficiently relevant passage found"]
        return {"subquery": sq.to_dict(), "retrieval": self._trace(res), "candidates": len(sents), "conflicts": [],
                "claims": claims, "notes": notes, "hits": res["hits"], "_sents": sents[:12]}

    @staticmethod
    def _trace(res):
        return {"strategy": res["strategy"], "weights": res["weights"], "latency_ms": res["latency_ms"],
                "analysis": res["analysis"],
                "top": [{"chunk_id": h["chunk_id"], "title": h["title"], "score": h["score"], "ranks": h["ranks"]}
                        for h in res["hits"][:5]]}

    # ================================================================ inferences
    def infer(self, subres: list[dict], qa: QueryAnalysis) -> list[dict]:
        facts = [c for s in subres for c in s["claims"] if c["kind"] == "fact" and c["verification"]["supported"]]
        out = []
        by_cm = {}
        for f in facts:
            by_cm.setdefault((f["ticker"], f["metric"]), []).append(f)
        for (t, m), fs in by_cm.items():
            fs = sorted(fs, key=lambda f: (f["fy"], f["fq"]))
            for a, b in zip(fs, fs[1:]):
                if a["value"]:
                    g = (b["value"] - a["value"]) / abs(a["value"]) * 100
                    out.append({"text": f"{company_name(t)}'s {metric_label(m)} changed by {g:+.1f}% from "
                                        f"{Period(a['fy'], a['fq']).label} to {Period(b['fy'], b['fq']).label} "
                                        f"({fmt_money(a['value'], a['unit'])} -> {fmt_money(b['value'], b['unit'])}).",
                                "kind": "inference", "inputs": [a["text"], b["text"]],
                                "computation": f"({b['value']:.0f} - {a['value']:.0f}) / {abs(a['value']):.0f}"})
        by_mp = {}
        for f in facts:
            by_mp.setdefault((f["metric"], f["fy"], f["fq"]), []).append(f)
        for (m, fy, fq), fs in by_mp.items():
            if len({f["ticker"] for f in fs}) >= 2:
                fs = sorted(fs, key=lambda f: -f["value"])
                hi, lo = fs[0], fs[-1]
                ratio = hi["value"] / lo["value"] if lo["value"] else float("inf")
                fye = {COMPANIES[f["ticker"]].fye_month for f in fs if f["ticker"] in COMPANIES}
                caveat = " Note: the companies' fiscal years end in different months, so the periods are not identical." if len(fye) > 1 else ""
                out.append({"text": f"{company_name(hi['ticker'])} had the higher {metric_label(m)} in {Period(fy, fq).label}: "
                                    f"{fmt_money(hi['value'], hi['unit'])} vs {fmt_money(lo['value'], lo['unit'])} for "
                                    f"{company_name(lo['ticker'])} ({ratio:.2f}x).{caveat}",
                            "kind": "inference", "inputs": [f["text"] for f in fs],
                            "computation": f"max over {len(fs)} verified figures; ratio {hi['value']:.0f}/{lo['value']:.0f}",
                            "cross_fiscal": len(fye) > 1})
        return out

    # ================================================================ main entry
    # ------------------------------------------------------------------ step functions
    # Shared by the plain Python loop (answer) and the LangGraph orchestration (fininvest/agent_graph.py),
    # so both produce identical answers.
    def resolve_dependency(self, sq: SubQuery, results: dict, verify: bool) -> dict | None:
        """Bridge questions: insert the entity found by the sub-question this one depends on.
        Returns a 'missing' result if that sub-question has no (verified) answer, else None."""
        if not sq.depends_on:
            return None
        dep = results.get(sq.depends_on)
        ans = next((c.get("answer_entity") for c in (dep or {}).get("claims", []) if c.get("answer_entity")), None)
        if not ans or (verify and not any(c["verification"]["supported"] for c in dep["claims"])):
            return {"subquery": sq.to_dict(), "claims": [], "conflicts": [], "candidates": 0,
                    "notes": [f"depends on {sq.depends_on}, which could not be answered"], "hits": [], "retrieval": {}}
        sq.text = sq.text.replace("{" + sq.depends_on + "}", ans)
        sq.entity = ans
        tk = find_companies(ans)
        sq.ticker = tk[0] if tk else None
        return None

    def execute_sub(self, sq: SubQuery, qa: QueryAnalysis, settings: dict, rnd: int) -> dict:
        """Retrieval + extraction for one sub-question (round rnd widens retrieval and rewrites the query)."""
        strategy, k = settings["strategy"], settings["k"]
        if sq.kind == "fact":
            if not settings["decompose"]:
                return self.run_fact_single(sq, qa, strategy, k)
            return self.run_fact(sq, strategy, k, structured=settings["structured"], round_no=rnd)
        if sq.kind == "relation":
            return self.run_relation(sq, strategy, k, round_no=rnd)
        return self.run_semantic(sq, strategy, k, round_no=rnd)

    def verify_sub(self, r: dict, verify: bool) -> dict:
        for c in r["claims"]:
            c["verification"] = self.verifier.check_claim(c, c["evidence"]) if verify else {"supported": True, "method": "verification disabled"}
        r["supported_claims"] = [c for c in r["claims"] if c["verification"]["supported"]]
        return r

    @staticmethod
    def needs_retry(r: dict, rnd: int, settings: dict) -> bool:
        return bool(settings["verify"]) and not r["supported_claims"] and rnd < settings["max_rounds"]

    def settings(self, strategy="adaptive", k=None, decompose=True, verify=True, detect_conflicts=True,
                 structured=True, max_rounds=None) -> dict:
        return {"strategy": strategy, "k": k or self.cfg["retrieval"]["default_k"], "decompose": decompose, "verify": verify,
                "detect_conflicts": detect_conflicts, "structured": structured,
                "max_rounds": max_rounds if max_rounds is not None else self.cfg["verification"]["max_retrieval_rounds"]}

    # ================================================================ main entry (plain Python orchestration)
    def answer(self, query: str, strategy: str = "adaptive", k: int | None = None, decompose: bool = True,
               verify: bool = True, detect_conflicts: bool = True, structured: bool = True,
               max_rounds: int | None = None) -> dict:
        t0 = time.perf_counter()
        st = self.settings(strategy, k, decompose, verify, detect_conflicts, structured, max_rounds)
        qa = analyze(query, self.classifier)
        subs, plan_notes = self.plan(qa, decompose)
        results: dict[str, dict] = {}
        rounds_used = {}
        for sq in subs:
            missing = self.resolve_dependency(sq, results, verify)
            if missing is not None:
                results[sq.id] = missing
                continue
            for rnd in range(1, st["max_rounds"] + 1):
                r = self.verify_sub(self.execute_sub(sq, qa, st, rnd), verify)
                if not self.needs_retry(r, rnd, st):
                    break
                r.setdefault("notes", []).append(f"round {rnd}: no supported claim -> expanded retrieval (k x{rnd + 1}, reformulated query)")
            rounds_used[sq.id] = rnd
            results[sq.id] = r
        return self.finalize(query, qa, plan_notes, results, rounds_used, st, t0)

    def finalize(self, query: str, qa: QueryAnalysis, plan_notes: list, results: dict, rounds_used: dict,
                 st: dict, t0: float) -> dict:
        """Inference, conflict analysis, answer-level verification and composition of the final answer."""
        k, strategy, decompose, verify = st["k"], st["strategy"], st["decompose"], st["verify"]
        detect_conflicts, structured = st["detect_conflicts"], st["structured"]
        subres = list(results.values())
        for s in subres:
            s.setdefault("supported_claims", [c for c in s.get("claims", []) if c.get("verification", {}).get("supported")])
        claims = [c for s in subres for c in s["claims"]]
        inferences = self.infer(subres, qa)
        for inf in inferences:
            inf["verification"] = self.verifier.check_claim(inf, [], derived_inputs_ok=True)
        # bridge-chain inference
        if any(s["subquery"].get("depends_on") for s in subres):
            final = [c for s in subres if s["subquery"].get("depends_on") for c in s["supported_claims"]]
            first = [c for s in subres if not s["subquery"].get("depends_on") for c in s["supported_claims"]]
            if final and first:
                inferences.append({"text": f"Combining both steps: {first[0]['text']} Therefore: {final[0]['text']}",
                                   "kind": "inference", "inputs": [first[0]["text"], final[0]["text"]],
                                   "computation": "chained relation look-up", "verification": {"supported": True, "method": "chain of verified claims"}})
        conflicts = []
        if detect_conflicts:
            for s in subres:
                conflicts.extend(s.get("conflicts", []))
            if "contradiction" in qa.types and self.nli is not None:
                sents = [x for s in subres for x in s.get("_sents", [])]
                conflicts.extend(text_conflicts(sents, self.nli))
        level = self.verifier.answer_level(subres, claims) if verify else {"decision": "answer (unverified)", "coverage": None,
                                                                                "support_rate": None, "unsupported_claims": [],
                                                                                "missing_subquestions": []}
        missing = [n for n in plan_notes if n.startswith("no tracked")] + \
            [f"{s['subquery']['text']}: " + "; ".join(s.get("notes") or ["no supported evidence"]) for s in subres if not s["supported_claims"]]
        assumptions = [n for s in subres for n in (s.get("notes") or []) if n.startswith("no period") or n.startswith("calendar")]
        genuine = [c for c in conflicts if c.get("genuine")]
        reasons = []
        if genuine:
            reasons.append(f"{len(genuine)} genuine contradiction(s) between sources")
        if any(c["type"] == "restatement" for c in conflicts):
            reasons.append("value revised (restated/recast) in a later filing")
        if assumptions:
            reasons.append("period assumed: " + "; ".join(assumptions))
        if any(i.get("cross_fiscal") for i in inferences):
            reasons.append("comparison across different fiscal-year calendars")
        if level["decision"] != "answer":
            reasons.append(f"decision={level['decision']} (coverage {level['coverage']}, support {level['support_rate']})")
        unc = "high" if level["decision"] == "abstain" or genuine else ("medium" if reasons else "low")
        supported = [c for c in claims if c["verification"]["supported"]]
        if level["decision"] == "abstain" or not supported:
            summary = "I cannot answer this reliably from the indexed documents (insufficient supported evidence)."
        else:
            parts = [c["text"] for c in supported[:4]] + [i["text"] for i in inferences[:3] if i["verification"]["supported"]]
            summary = " ".join(parts)
            if level["decision"] == "partial":
                summary = "Partial answer: " + summary
        if "contradiction" in qa.types and supported:
            n_c = sum(s.get("candidates", 0) for s in subres)
            if genuine:
                summary += f" CONFLICT: {len(genuine)} genuine contradiction(s) found between sources (see conflicts)."
            elif conflicts:
                kinds = sorted({c['type'] for c in conflicts})
                summary += f" The sources differ, but the differences are explained by: {', '.join(kinds)} - not genuine contradictions."
            else:
                summary += f" No conflicting values were found among {n_c} candidate figures."
        return {
            "query": query, "answer": summary, "decision": level["decision"],
            "supported_facts": [self._present(c) for c in supported],
            "unsupported_claims": [self._present(c) for c in claims if not c["verification"]["supported"]],
            "inferences": inferences, "conflicts": conflicts, "missing_information": missing,
            "uncertainty": {"level": unc, "reasons": reasons, "coverage": level["coverage"],
                            "support_rate": level["support_rate"]},
            "plan": {"subqueries": [s["subquery"] for s in subres], "notes": plan_notes, "rounds": rounds_used,
                     "analysis": qa.to_dict()},
            "retrieval": {s["subquery"]["id"]: s.get("retrieval") for s in subres},
            "evidence_chunks": sorted({h["chunk_id"] for s in subres for h in s.get("hits", [])[:k]}),
            "cited_chunks": sorted({e.get("chunk_id") for c in supported for e in c["evidence"] if e.get("chunk_id")}),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "settings": {"strategy": strategy, "k": k, "decompose": decompose, "verify": verify,
                         "detect_conflicts": detect_conflicts, "structured": structured},
        }

    def run_fact_single(self, sq: SubQuery, qa: QueryAnalysis, strategy: str, k: int) -> dict:
        """Ablation: no decomposition -> one retrieval for the whole question, answer only from
        facts found in the retrieved passages (no per-slot retrieval / structured lookup)."""
        res = self.engine.search(qa.text, strategy=strategy, k=k, qa=qa)
        hit_ids = [h["chunk_id"] for h in res["hits"]]
        facts = [f for f in self.store.facts(chunk_ids=hit_ids) if f["metric"] in qa.metrics
                 and (not qa.companies or f["ticker"] in qa.companies)]
        if qa.periods:
            facts = [f for f in facts if any(f["fy"] == p.fy and (f["fq"] or 0) == p.fq for p in qa.periods)]
        claims = []
        best = self._choose_primary(facts)
        if best:
            per = Period(best["fy"], best["fq"] or 0)
            claims.append({"text": f"{company_name(best['ticker'])} reported {metric_label(best['metric'])} of "
                                   f"{fmt_money(best['value'], best.get('unit') or 'USD')} for {per.label}.",
                           "kind": "fact", "ticker": best["ticker"], "fy": best["fy"], "fq": best["fq"] or 0,
                           "value": best["value"], "unit": best.get("unit") or "USD", "metric": best["metric"],
                           "evidence": self._fact_evidence(best), "sub_id": sq.id})
        return {"subquery": sq.to_dict(), "retrieval": self._trace(res), "candidates": len(facts),
                "conflicts": analyse_facts(facts), "claims": claims, "notes": [], "hits": res["hits"]}

    @staticmethod
    def _present(c: dict) -> dict:
        return {"claim": c["text"], "kind": c["kind"], "verification": c["verification"],
                "citations": [{"chunk_id": e.get("chunk_id"), "doc_id": e.get("doc_id"),
                               "quote": (e.get("text") or "")[:400], "source_kind": e.get("source_kind"),
                               "form": e.get("form"), "filed": e.get("filed")} for e in c.get("evidence", [])]}
