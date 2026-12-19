"""Evaluation: retrieval strategies, answer quality, baselines, ablations, verifier, contradiction
classifier, runtime and failure analysis. Final numbers use the TEST split only.

Outputs: reports/results/eval_results.json, eval_per_query.csv, eval_summary.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fininvest.config import load_config  # noqa: E402
from fininvest.reasoning.conflicts import classify_pair  # noqa: E402
from fininvest.reasoning.verify import Verifier  # noqa: E402
from fininvest.system import System  # noqa: E402
from fininvest.textutil import COMPANIES, company_name, fmt_money, metric_label, parse_money, parse_percents  # noqa: E402

STRATS = ["bm25", "tfidf", "lsa", "dense", "dense_ivf", "graph", "hybrid_rrf", "adaptive"]


# ------------------------------------------------------------------ helpers
def load_queries(cfg, split):
    p = Path(cfg["paths"]["eval_dir"]) / "queries.jsonl"
    Q = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    Q = [q for q in Q if q["verification"] != "UNVERIFIED"]
    return [q for q in Q if split == "all" or q["split"] == split]


def relevant_chunks(sysm, q, cache={}):
    if not q.get("relevant_files"):
        return set()
    key = (id(sysm.store), q["id"])
    if key in cache:
        return cache[key]
    docs = sysm.store.q("SELECT doc_id, path FROM documents")
    want = {d["doc_id"] for d in docs if Path(d["path"]).name in set(q["relevant_files"])}
    rel = set()
    pats = q.get("evidence_patterns") or []
    for d in want:
        for c in sysm.store.q("SELECT chunk_id, text FROM chunks WHERE doc_id=? AND indexed=1", (d,)):
            t = c["text"]
            if any((p in t) if any(ch.isdigit() for ch in p) else (p.lower() in t.lower()) for p in pats):
                rel.add(c["chunk_id"])
    cache[key] = rel
    return rel


def ranking_metrics(ranked: list[str], rel: set, k=10):
    if not rel:
        return None
    hits = [1 if c in rel else 0 for c in ranked[:k]]
    rr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return {"recall@5": min(1.0, sum(hits[:5]) / min(len(rel), 5)), "recall@10": min(1.0, sum(hits) / min(len(rel), k)),
            "hit@5": float(any(hits[:5])), "mrr@10": rr, "ndcg@10": dcg / idcg if idcg else 0.0}


def answer_text(a):
    parts = [a["answer"]] + [f["claim"] for f in a["supported_facts"]] + [i["text"] for i in a["inferences"]]
    return " ".join(parts)


def judge(q, a) -> tuple[bool, str]:
    """Is the system answer correct w.r.t. the verified reference? Returns (correct, reason)."""
    at, ans = q["answer_type"], q["answer"]
    abst = a["decision"] == "abstain" or not a["supported_facts"]
    txt = answer_text(a)
    if at == "abstain":
        return abst, "abstained" if abst else "answered an unanswerable question"
    if abst:
        return False, "abstained"
    if at == "number":
        per = f"Q{ans['fq']} FY{ans['fy']}" if ans["fq"] else f"FY{ans['fy']}"
        for f in a["supported_facts"]:
            if f["kind"] != "fact" or per not in f["claim"]:
                continue
            vals = [m.value for m in parse_money(f["claim"])]
            if any(abs(v - ans["value"]) <= 0.006 * abs(ans["value"]) for v in vals):
                return True, "value matches"
        return False, "value/period mismatch"
    if at == "number_text":  # text-only figure: any supported claim/answer sentence containing the value
        vals = [m.value for m in parse_money(txt)] + [float(x.replace(",", "")) for x in re.findall(r"\b\d{1,3}(?:,\d{3})+\b", txt)]
        ok = any(abs(v - ans["value"]) <= 0.01 * abs(ans["value"]) for v in vals)
        return ok, "value found" if ok else "value missing"
    if at == "growth":
        g = ans["growth_pct"]
        for i in a["inferences"]:
            for p in parse_percents(i["text"].replace("+", "")):
                if abs(abs(p) - abs(g)) <= 0.5 and (("-" in i["text"].split("%")[0][-8:]) == (g < 0) or abs(g) < 0.5):
                    return True, "growth matches"
        return False, "growth missing/wrong"
    if at == "compare":
        win = company_name(ans["winner"])
        for i in a["inferences"]:
            if "higher" in i["text"]:
                return i["text"].startswith(win), "winner " + ("correct" if i["text"].startswith(win) else "wrong")
        return False, "no comparison produced"
    if at == "entity":
        ok = any(x.split()[-1].lower() in txt.lower() for x in ans["any_of"])
        return ok, "entity found" if ok else "entity missing"
    if at == "keywords":
        ok = any(k.lower().strip() in txt.lower() for k in ans["keywords"])
        return ok, "keyword found" if ok else "no keyword"
    if at == "conflict_label":
        types = {c["type"] for c in a["conflicts"]}
        if ans["expected"] == "restatement":
            ok = "restatement" in types
        else:
            ok = not ({"restatement", "genuine_contradiction"} & types)
        return ok, f"expected {ans['expected']}, found {sorted(types) or 'none'}"
    return False, "unknown answer type"


# ------------------------------------------------------------------ evaluation blocks
def eval_retrieval(sysm, Q, k=10):
    out = {}
    for s in STRATS:
        per, lat = [], []
        for q in Q:
            rel = relevant_chunks(sysm, q)
            if not rel:
                continue
            r = sysm.engine.search(q["query"], strategy=s, k=k)
            lat.append(r["latency_ms"])
            m = ranking_metrics([h["chunk_id"] for h in r["hits"]], rel, k)
            m["category"] = q["category"]
            per.append(m)
        if not per:
            continue
        agg = {m: round(float(np.mean([p[m] for p in per])), 3) for m in ("recall@5", "recall@10", "hit@5", "mrr@10", "ndcg@10")}
        agg["latency_ms_mean"] = round(float(np.mean(lat)), 1)
        agg["n"] = len(per)
        bycat = defaultdict(list)
        for p in per:
            bycat[p["category"]].append(p["mrr@10"])
        agg["mrr_by_category"] = {c: round(float(np.mean(v)), 3) for c, v in bycat.items()}
        out[s] = agg
        print(f"  retrieval {s:11s} R@5={agg['recall@5']} MRR={agg['mrr@10']} nDCG={agg['ndcg@10']} lat={agg['latency_ms_mean']}ms")
    # metadata ablation for adaptive
    per = []
    for q in Q:
        rel = relevant_chunks(sysm, q)
        if rel:
            r = sysm.engine.search(q["query"], strategy="adaptive", k=k, use_metadata=False)
            per.append(ranking_metrics([h["chunk_id"] for h in r["hits"]], rel, k))
    if per:
        out["adaptive_no_metadata"] = {m: round(float(np.mean([p[m] for p in per])), 3) for m in ("recall@5", "recall@10", "hit@5", "mrr@10", "ndcg@10")}
    return out


CONFIGS = {
    "full_system": dict(strategy="adaptive", decompose=True, verify=True, detect_conflicts=True, structured=True),
    "baseline_bm25_single_pass": dict(strategy="bm25", decompose=False, verify=False, detect_conflicts=False, structured=False, max_rounds=1),
    "baseline_dense_single_pass": dict(strategy="dense", decompose=False, verify=False, detect_conflicts=False, structured=False, max_rounds=1),
    "ablation_no_decomposition": dict(strategy="adaptive", decompose=False, verify=True, detect_conflicts=True, structured=False),
    "ablation_no_verification": dict(strategy="adaptive", decompose=True, verify=False, detect_conflicts=True, structured=True, max_rounds=1),
    "ablation_fixed_fusion": dict(strategy="hybrid_rrf", decompose=True, verify=True, detect_conflicts=True, structured=True),
    "ablation_no_structured_lookup": dict(strategy="adaptive", decompose=True, verify=True, detect_conflicts=True, structured=False),
    "ablation_no_conflict_analysis": dict(strategy="adaptive", decompose=True, verify=True, detect_conflicts=False, structured=True),
}


def eval_answers(sysm, Q, configs):
    res, rows = {}, []
    for name, kw in configs.items():
        correct, lat, cats, unsup, cite_ok, cite_n, abst_flags = [], [], defaultdict(list), [], 0, 0, []
        for q in Q:
            t = time.perf_counter()
            try:
                a = sysm.ask(q["query"], **kw)
            except Exception as e:  # a crash counts as a failure, logged
                a = {"decision": "error", "answer": f"ERROR {e}", "supported_facts": [], "inferences": [], "conflicts": [],
                     "unsupported_claims": [], "cited_chunks": [], "evidence_chunks": [], "uncertainty": {}, "plan": {}}
            dt_ms = (time.perf_counter() - t) * 1000
            ok, why = judge(q, a)
            correct.append(ok)
            abst_flags.append(a["decision"] == "abstain" or not a["supported_facts"])
            lat.append(dt_ms)
            cats[q["category"]].append(ok)
            n_claims = len(a["supported_facts"]) + len(a.get("unsupported_claims", []))
            # hallucination proxy: claims that a *strict* independent check (gold value) rejects
            unsup.append(len(a.get("unsupported_claims", [])) / n_claims if n_claims else 0.0)
            rel = relevant_chunks(sysm, q)
            for c in a.get("cited_chunks", []):
                if rel:
                    cite_n += 1
                    cite_ok += c in rel
            if name == "full_system":
                rows.append({"id": q["id"], "split": q["split"], "category": q["category"], "query": q["query"],
                             "gold": q["gold_text"], "correct": ok, "reason": why, "decision": a["decision"],
                             "answer": a["answer"][:400], "uncertainty": a["uncertainty"].get("level"),
                             "conflicts": ";".join(sorted({c["type"] for c in a["conflicts"]})),
                             "n_subqueries": len(a.get("plan", {}).get("subqueries", [])),
                             "retrieved_relevant": bool(rel & set(a.get("evidence_chunks", []))) if rel else None,
                             "latency_ms": round(dt_ms)})
        lat_sorted = sorted(lat)
        answered = [c for c, q in zip(correct, Q) if True]
        res[name] = {"accuracy": round(float(np.mean(correct)), 3), "n": len(correct),
                     "abstain_rate": round(float(np.mean(abst_flags)), 3),
                     "precision_when_answered": round(float(np.mean([c for c, ab in zip(correct, abst_flags) if not ab])), 3) if not all(abst_flags) else None,
                     "by_category": {c: round(float(np.mean(v)), 3) for c, v in sorted(cats.items())},
                     "unsupported_claim_rate": round(float(np.mean(unsup)), 3),
                     "citation_precision": round(cite_ok / cite_n, 3) if cite_n else None,
                     "latency_ms_mean": round(float(np.mean(lat)), 1), "latency_ms_median": round(float(np.median(lat)), 1),
                     "latency_ms_p95": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 1), "settings": kw}
        print(f"  answers {name:30s} acc={res[name]['accuracy']} unsup={res[name]['unsupported_claim_rate']} "
              f"cite_prec={res[name]['citation_precision']} lat={res[name]['latency_ms_mean']}ms")
    return res, rows


def eval_verifier(sysm, Q, cfg):
    """Independent evaluation of the claim verifier on gold and perturbed claims."""
    rng = random.Random(11)
    cases = []
    nums = [q for q in Q if q["answer_type"] == "number"]
    others = list(COMPANIES)
    for q in nums:
        a = q["answer"]
        fs = [f for f in sysm.store.facts(a["ticker"], a["metric"], a["fy"], a["fq"]) if f["source_kind"] == "xbrl"
              and abs(f["value"] - a["value"]) <= 1e-6 * abs(a["value"]) + 1e-9]
        if not fs:
            continue
        f = fs[0]
        ev = [{"chunk_id": f["chunk_id"], "text": f["sentence"], "value": f["value"], "fy": f["fy"], "fq": f["fq"],
               "ticker": f["ticker"]}]
        unit = f["unit"]
        per = f"Q{a['fq']} FY{a['fy']}" if a["fq"] else f"FY{a['fy']}"
        base = dict(kind="fact", ticker=a["ticker"], fy=a["fy"], fq=a["fq"])
        mk = lambda txt, **kw: {**base, "text": txt, **kw}
        cname, ml = company_name(a["ticker"]), metric_label(a["metric"])
        cases.append((mk(f"{cname} reported {ml} of {fmt_money(a['value'], unit)} for {per}."), ev, True, "gold"))
        cases.append((mk(f"{cname} reported {ml} of {fmt_money(a['value'] * 1.07, unit)} for {per}."), ev, False, "wrong_value"))
        wp = f"Q{a['fq']} FY{a['fy'] - 1}" if a["fq"] else f"FY{a['fy'] - 1}"
        cases.append(({**base, "fy": a["fy"] - 1, "text": f"{cname} reported {ml} of {fmt_money(a['value'], unit)} for {wp}."}, ev, False, "wrong_period"))
        ot = rng.choice([t for t in others if t != a["ticker"]])
        cases.append(({**base, "ticker": ot, "text": f"{company_name(ot)} reported {ml} of {fmt_money(a['value'], unit)} for {per}."}, ev, False, "wrong_entity"))
        other_chunk = sysm.store.q("SELECT chunk_id, text, ticker FROM chunks WHERE ticker!=? AND indexed=1 ORDER BY random() LIMIT 1", (a["ticker"],))
        if other_chunk:
            oc = other_chunk[0]
            cases.append((mk(f"{cname} reported {ml} of {fmt_money(a['value'], unit)} for {per}."),
                          [{"chunk_id": oc["chunk_id"], "text": oc["text"], "ticker": oc["ticker"]}], False, "irrelevant_evidence"))
    # textual relation claims
    for r in sysm.store.q("SELECT * FROM relations WHERE rel LIKE 'has_role:ceo' OR rel='acquired' LIMIT 30"):
        ev = [{"chunk_id": r["chunk_id"], "text": r["sentence"]}]
        if r["rel"] == "acquired":
            good = f"{r['subj']} acquired {r['obj']}."
            bad = f"{r['obj']} acquired {r['subj']}."
        else:
            good = f"{r['subj']} is the Chief Executive Officer of {r['obj']}."
            bad = f"{r['subj']} is the Chief Financial Officer of {r['obj']}."
        cases.append(({"text": good, "kind": "statement"}, ev, True, "gold_text"))
        cases.append(({"text": bad, "kind": "statement"}, ev, False, "role_or_direction_swap"))
    variants = {"full_verifier": Verifier(sysm.nli, cfg["verification"]["nli_entail_threshold"]),
                "numeric_rules_only (no NLI)": Verifier(None, use_nli=False),
                "nli_only": None, "lexical_overlap_baseline": "lex"}
    from fininvest.nlu.models import heuristic_nli

    out = {"n_cases": len(cases), "by_type": dict(Counter(c[3] for c in cases))}
    for name, v in variants.items():
        y, p, per_type = [], [], defaultdict(list)
        t0 = time.perf_counter()
        for claim, ev, label, typ in cases:
            if v is None:
                if sysm.nli is None:
                    break
                sc = sysm.nli.predict([((e.get("text") or "")[:1500], claim["text"]) for e in ev])
                pred = max(s["entailment"] for s in sc) >= 0.5
            elif v == "lex":
                pred = max(heuristic_nli(e.get("text") or "", claim["text"])["entailment"] for e in ev) >= 0.8
            else:
                pred = v.check_claim(claim, ev)["supported"]
            y.append(label)
            p.append(pred)
            per_type[typ].append(pred == label)
        if not y:
            continue
        y, p = np.array(y), np.array(p)
        tp, fp, fn = int(np.sum(p & y)), int(np.sum(p & ~y)), int(np.sum(~p & y))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[name] = {"accuracy": round(float(np.mean(p == y)), 3), "precision_supported": round(prec, 3),
                     "recall_supported": round(rec, 3), "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
                     "accuracy_by_case": {k: round(float(np.mean(v_)), 3) for k, v_ in per_type.items()},
                     "ms_per_claim": round((time.perf_counter() - t0) / len(y) * 1000, 1)}
        print(f"  verifier {name:28s} acc={out[name]['accuracy']} P={out[name]['precision_supported']} R={out[name]['recall_supported']}")
    return out


def eval_conflict_classifier(sysm):
    """Controlled test of the contradiction-type classifier on pairs built from real facts."""
    cases = []
    facts = sysm.store.q("SELECT * FROM facts WHERE source_kind='xbrl' AND fq=0 AND metric='revenue' GROUP BY ticker, fy LIMIT 40")
    for f in facts:
        g = dict(f)
        mk = lambda **kw: {**g, **kw}
        cases += [
            (g, mk(value=g["value"] * 1.0004, source_kind="text", sentence="Total revenue was ...", scope="GAAP/unspecified"), "consistent"),
            (g, mk(fy=g["fy"] - 1, period_label=f"FY{g['fy'] - 1}", value=g["value"] * 0.9), "different_period"),
            (g, mk(ticker="AAPL" if g["ticker"] != "AAPL" else "MSFT", value=g["value"] * 1.3), "different_entity"),
            (g, mk(value=g["value"] * 1.05, scope="non-GAAP", source_kind="text", quality="clean", sentence="Non-GAAP revenue was ..."), "different_scope"),
            (g, mk(value=g["value"] * 1.08, scope="outlook", source_kind="text", quality="clean", sentence="We expect revenue to be ..."), "different_scope"),
            (g, mk(value=g["value"] * 0.6, source_kind="text", quality="clean", scope="GAAP/unspecified", sentence="Product revenue was $X billion"), "different_terminology"),
            (g, mk(value=g["value"] * 0.98, filed="2099-01-01"), "restatement"),
            (g, mk(value=g["value"] * 0.03, source_kind="text", quality="loose", scope="GAAP/unspecified", sentence="Revenue from one customer accounted for $X billion"), "unclear_reference"),
            (g, mk(value=g["value"] * 1.15, source_kind="text", quality="clean", scope="GAAP/unspecified", sentence="Total revenue was $X billion"), "genuine_contradiction"),
        ]
    y, p = [], []
    for a, b, lab in cases:
        y.append(lab)
        p.append(classify_pair(a, b)[0])
    labs = sorted(set(y))
    acc = {l: round(float(np.mean([pp == yy for pp, yy in zip(p, y) if yy == l])), 3) for l in labs}
    conf = {l: dict(Counter(pp for pp, yy in zip(p, y) if yy == l)) for l in labs}
    return {"n": len(cases), "accuracy": round(float(np.mean(np.array(p) == np.array(y))), 3), "accuracy_by_type": acc,
            "confusion": conf, "note": "pairs are constructed by controlled perturbation of real XBRL facts"}


def failure_analysis(rows):
    fails = [r for r in rows if not r["correct"] and r["split"] == "test"]
    cats = Counter()
    for r in fails:
        if r["category"] == "unanswerable":
            cats["false answer to unanswerable question"] += 1
        elif r["retrieved_relevant"] is False:
            cats["retrieval miss (no relevant chunk retrieved)"] += 1
        elif r["decision"] == "abstain":
            cats["over-abstention (evidence retrieved but claim rejected/not extracted)"] += 1
        elif r["category"].startswith("multihop"):
            cats["combination step failed (one sub-answer missing or wrong)"] += 1
        elif r["category"] == "contradiction":
            cats["conflict mis-typed"] += 1
        else:
            cats["wrong value/entity selected"] += 1
    return {"n_failures": len(fails), "failure_types": dict(cats), "failures": fails}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--quick", action="store_true", help="only full system + 1 baseline")
    args = ap.parse_args()
    cfg = load_config()
    res_dir = Path(cfg["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sysm = System(cfg)
    Q = load_queries(cfg, args.split)
    print(f"evaluating {len(Q)} {args.split} queries; classifier={sysm.classifier.name}; NLI={'on' if sysm.nli else 'off'}")
    results = {"split": args.split, "n_queries": len(Q), "categories": dict(Counter(q["category"] for q in Q)),
               "query_classifier": sysm.classifier.name}
    print("[1/5] retrieval"); results["retrieval"] = eval_retrieval(sysm, Q)
    cfgs = CONFIGS if not args.quick else {k: CONFIGS[k] for k in ("full_system", "baseline_bm25_single_pass")}
    print("[2/5] answers, baselines, ablations"); results["answers"], rows = eval_answers(sysm, Q, cfgs)
    print("[3/5] verifier"); results["verifier"] = eval_verifier(sysm, Q, cfg)
    print("[4/5] conflict classifier"); results["conflict_classifier"] = eval_conflict_classifier(sysm)
    print("[5/5] failure analysis"); results["failure_analysis"] = failure_analysis(rows)
    results["total_seconds"] = round(time.time() - t0, 1)
    (res_dir / "eval_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    with open(res_dir / "eval_per_query.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_summary(results, res_dir / "eval_summary.md")
    print(f"EVAL OK ({results['total_seconds']}s) -> {res_dir / 'eval_results.json'}")


def write_summary(r, path):
    L = [f"# Evaluation summary ({r['split']} split, {r['n_queries']} queries)", "",
         "## Retrieval (relevant = chunks of the gold source files containing the gold evidence)", "",
         "| strategy | Recall@5 | Recall@10 | Hit@5 | MRR@10 | nDCG@10 | latency ms |", "|---|---|---|---|---|---|---|"]
    for s, m in r["retrieval"].items():
        L.append(f"| {s} | {m.get('recall@5')} | {m.get('recall@10')} | {m.get('hit@5')} | {m.get('mrr@10')} | {m.get('ndcg@10')} | {m.get('latency_ms_mean', '')} |")
    L += ["", "## Answer quality, baselines and ablations", "",
          "| configuration | accuracy | precision when answered | abstain rate | unsupported-claim rate | citation precision | mean latency ms | p95 ms |", "|---|---|---|---|---|---|---|---|"]
    for s, m in r["answers"].items():
        L.append(f"| {s} | {m['accuracy']} | {m.get('precision_when_answered')} | {m.get('abstain_rate')} | {m['unsupported_claim_rate']} | {m['citation_precision']} | {m['latency_ms_mean']} | {m['latency_ms_p95']} |")
    L += ["", "### Accuracy by category (full system)", ""]
    for c, v in r["answers"]["full_system"]["by_category"].items():
        L.append(f"- {c}: {v}")
    L += ["", "## Verifier (independent evaluation)", ""]
    for k, v in r["verifier"].items():
        if isinstance(v, dict) and "accuracy" in v:
            L.append(f"- **{k}**: acc {v['accuracy']}, precision {v['precision_supported']}, recall {v['recall_supported']}, F1 {v['f1']}; by case {v['accuracy_by_case']}")
    cc = r["conflict_classifier"]
    L += ["", f"## Contradiction-type classifier: accuracy {cc['accuracy']} on {cc['n']} controlled pairs", "", f"{cc['accuracy_by_type']}",
          "", f"## Failure analysis: {r['failure_analysis']['n_failures']} failed test queries", "",
          f"{r['failure_analysis']['failure_types']}", ""]
    for f in r["failure_analysis"]["failures"][:25]:
        L.append(f"- {f['id']} [{f['category']}] {f['query']} -> gold: {f['gold']} | {f['reason']} | decision={f['decision']}")
    Path(path).write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
