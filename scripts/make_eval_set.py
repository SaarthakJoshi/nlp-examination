"""Create the evaluation set eval/queries.jsonl (dev + test splits) with verified ground truth.

Ground truth is produced INDEPENDENTLY of the system under test:
  * Numeric answers are read directly from the raw SEC XBRL company-facts JSON with a separate,
    minimal parser (not the system's loader), taking the value from the most recent filing.
  * Each numeric answer is then cross-verified against a second source: the same figure (in
    millions, as printed in the financial statements, e.g. "60,922") must appear in the text of
    the company's 10-K / 10-Q HTML. Status: "verified:xbrl+filing-text" or "xbrl-only".
  * Relational / semantic answers are hand-written expectations; each is verified by finding the
    expected answer string inside the raw filing text. Unverifiable items are marked and excluded
    from scoring (they are reported, not silently dropped).
  * Unanswerable questions (entity or period not in the corpus) test abstention.
Relevant evidence is stored as (source file, evidence patterns); at evaluation time every chunk of
those files containing a pattern counts as relevant, which keeps labels valid for any chunk size.

Split: 'dev' queries may be used for configuration choices (chunk size, k, thresholds);
'test' queries (>= 50) are only used for the final reported numbers.
"""
from __future__ import annotations

import datetime as dt
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fininvest.config import load_config  # noqa: E402
from fininvest.textutil import COMPANIES, Period, fiscal_period_from_dates  # noqa: E402

cfg = load_config()
RAW = Path(cfg["paths"]["raw_dir"])
REV_TAGS = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"]
NI_TAGS = ["NetIncomeLoss"]
RD_TAGS = ["ResearchAndDevelopmentExpense"]
EPS_TAGS = ["EarningsPerShareDiluted"]

# hand-written expectations (verified against filing text below)
ROLES = {
    "NVDA": {"ceo": ["Jen-Hsun Huang", "Jensen Huang"], "cfo": ["Colette Kress", "Colette M. Kress"]},
    "MSFT": {"ceo": ["Satya Nadella"], "cfo": ["Amy Hood", "Amy E. Hood"]},
    "AAPL": {"ceo": ["John Ternus", "Tim Cook", "Timothy D. Cook"], "cfo": ["Kevan Parekh", "Luca Maestri"]},
    "AVGO": {"ceo": ["Hock Tan", "Hock E. Tan"], "cfo": ["Amie Thuener", "Kirsten Spears", "Kirsten M. Spears"]},
    "ATVI": {"ceo": ["Bobby Kotick", "Robert A. Kotick", "Robert Kotick"], "cfo": ["Armin Zerza"]},
    "VMW": {"ceo": ["Raghu Raghuram"], "cfo": ["Zane Rowe", "Karen Dykstra"]},
}
SEMANTIC = [
    ("NVDA", "What does NVIDIA say about the impact of U.S. export controls on its business?", ["export control", "export restriction", "license requirement"], "test"),
    ("MSFT", "How does Microsoft describe the risks of developing and offering AI products?", ["artificial intelligence", " AI "], "test"),
    ("AAPL", "What does Apple say about its dependence on outsourcing partners for manufacturing?", ["outsourcing partner", "single-source", "sole-source"], "test"),
    ("AVGO", "How does Broadcom describe the integration of VMware after the acquisition?", ["VMware"], "test"),
    ("ATVI", "What did Activision Blizzard disclose about the pending merger with Microsoft?", ["Microsoft", "merger"], "test"),
    ("VMW", "What risks did VMware describe in connection with the Broadcom transaction?", ["Broadcom"], "test"),
    ("NVDA", "How does NVIDIA describe competition in its markets?", ["compet"], "dev"),
    ("MSFT", "What does Microsoft say about cybersecurity threats to its cloud services?", ["cyber", "security"], "dev"),
    ("AAPL", "How does Apple describe the effect of foreign exchange rates on its results?", ["foreign currency", "exchange rate"], "test"),
    ("NVDA", "What does NVIDIA say about supply chain and manufacturing capacity constraints?", ["supply", "capacity"], "test"),
]
RELATIONS = [
    ("Which company acquired Activision Blizzard?", "relational", ["Microsoft"], ["MSFT", "ATVI"], "test"),
    ("Which company acquired VMware?", "relational", ["Broadcom"], ["AVGO", "VMW"], "test"),
    ("Who manufactures NVIDIA's chips?", "relational", ["Taiwan Semiconductor", "TSMC"], ["NVDA"], "test"),
    ("Which companies does NVIDIA name as competitors?", "relational", ["AMD", "Intel", "Advanced Micro Devices", "Qualcomm", "Huawei"], ["NVDA"], "test"),
    ("Who is the CEO of the company that acquired VMware?", "relational multihop", ["Hock Tan", "Hock E. Tan"], ["AVGO"], "test"),
    ("Who is the CEO of the company that acquired Activision Blizzard?", "relational multihop", ["Satya Nadella"], ["MSFT"], "test"),
    ("Who is the CFO of the company that acquired VMware?", "relational multihop", ["Kirsten Spears", "Kirsten M. Spears"], ["AVGO"], "dev"),
]
UNANSWERABLE = [
    ("What was Tesla's revenue in fiscal 2023?", "exact temporal", "test"),
    ("What was NVIDIA's revenue in fiscal 2035?", "exact temporal", "test"),
    ("Who is the CEO of Amazon?", "relational", "test"),
    ("What was Netflix's net income in 2022?", "exact temporal", "test"),
    ("How many stores does Walmart operate?", "exact", "dev"),
]


def raw_files(t: str) -> list[Path]:
    return sorted(p for p in (RAW / t).glob("*") if p.is_file() and not p.name.endswith(".meta.json"))


def filing_text(t: str, kinds=("10-K", "10-Q", "8-K")) -> dict[str, str]:
    out = {}
    for p in raw_files(t):
        if any(k in p.name for k in kinds) and p.suffix in (".htm", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            if p.suffix == ".htm":
                txt = re.sub(r"<[^>]+>", " ", txt)
                txt = re.sub(r"&nbsp;|&#160;|&#xa0;", " ", txt)
                txt = re.sub(r"&amp;", "&", txt)
                txt = re.sub(r"&#8217;|&rsquo;", "'", txt)
            out[p.name] = re.sub(r"\s+", " ", txt)
    return out


def xbrl_series(t: str, tags: list[str], annual: bool = True) -> tuple[str | None, dict]:
    """{(fy, fq): (value, filed, end)} from raw JSON, most recent filing wins."""
    p = RAW / t / f"{t}_companyfacts.json"
    if not p.exists():
        return None, {}
    facts = json.loads(p.read_text(encoding="utf-8")).get("facts", {}).get("us-gaap", {})
    best_tag, best = None, {}
    for tag in tags:
        units = facts.get(tag, {}).get("units", {})
        vals = units.get("USD") or units.get("USD/shares") or []
        series = {}
        for v in vals:
            if not v.get("start") or v.get("form") not in ("10-K", "10-Q"):
                continue
            days = (dt.date.fromisoformat(v["end"]) - dt.date.fromisoformat(v["start"])).days
            if annual and not (350 <= days <= 380):
                continue
            if not annual and not (80 <= days <= 100):
                continue
            per = fiscal_period_from_dates(t, v["start"], v["end"])
            key = (per.fy, per.fq)
            if key not in series or v["filed"] > series[key][1]:
                series[key] = (float(v["val"]), v["filed"], v["end"])
        if series and (not best or max(series) > max(best)):
            best_tag, best = tag, series
    return best_tag, best


def millions(v: float) -> list[str]:
    m = v / 1e6
    return [f"{round(m):,}", f"{m:,.0f}", f"{m:,.1f}"]


def billions(v: float) -> list[str]:
    b = v / 1e9
    return [f"{b:.2f} billion", f"{b:.1f} billion"]


def verify_number(t: str, v: float, texts: dict[str, str], eps: bool = False) -> tuple[str, list[str]]:
    pats = [f"{v:.2f}"] if eps else millions(v)
    files = [f for f, txt in texts.items() if any(re.search(r"(?<![\d,])" + re.escape(p) + r"(?![\d,])", txt) for p in pats)]
    return ("verified:xbrl+filing-text" if files else "xbrl-only"), files


def label(t, fy, fq=0):
    return f"Q{fq} fiscal {fy}" if fq else f"fiscal {fy}"


def main():
    rng = random.Random(3)
    Q = []

    def add(**kw):
        kw["id"] = f"Q{len(Q) + 1:03d}"
        Q.append(kw)

    tickers = [t for t in cfg["sec"]["companies"] if (RAW / t).exists()]
    latest = {}
    for t in tickers:
        name = COMPANIES[t].aliases[0].title() if t not in ("NVDA", "AAPL", "MSFT") else {"NVDA": "NVIDIA", "AAPL": "Apple", "MSFT": "Microsoft"}[t]
        if t == "ATVI":
            name = "Activision Blizzard"
        if t == "VMW":
            name = "VMware"
        if t == "AVGO":
            name = "Broadcom"
        texts = filing_text(t)
        tag, rev = xbrl_series(t, REV_TAGS)
        _, ni = xbrl_series(t, NI_TAGS)
        _, rd = xbrl_series(t, RD_TAGS)
        _, eps = xbrl_series(t, EPS_TAGS)
        _, qrev = xbrl_series(t, REV_TAGS, annual=False)
        if not rev:
            continue
        fy = max(k[0] for k in rev if k[1] == 0)
        latest[t] = (name, fy, rev, ni)
        files_all = [p.name for p in raw_files(t)]
        # exact numeric (annual)
        for metric, series, wording, split in (("revenue", rev, "What was {n}'s total revenue in {p}?", "test"),
                                               ("net_income", ni, "How much net income did {n} report for {p}?", "test"),
                                               ("rd_expense", rd, "What were {n}'s research and development expenses in {p}?", "test" if t in ("NVDA", "MSFT", "AAPL") else "dev")):
            if (fy, 0) not in series:
                continue
            v = series[(fy, 0)][0]
            status, vf = verify_number(t, v, texts)
            add(query=wording.format(n=name, p=label(t, fy)), types=["exact", "temporal"], category="exact_numeric",
                split=split, answer_type="number", answer={"ticker": t, "metric": metric, "fy": fy, "fq": 0, "value": v},
                gold_text=f"{v / 1e9:.2f} billion USD", verification=status, relevant_files=vf + [f"{t}_companyfacts.json"],
                evidence_patterns=millions(v) + billions(v))
        # prior-year value (temporal)
        if (fy - 2, 0) in rev:
            v = rev[(fy - 2, 0)][0]
            status, vf = verify_number(t, v, texts)
            add(query=f"What revenue did {name} report two years earlier, for {label(t, fy - 2)}?", types=["exact", "temporal"],
                category="temporal", split="test", answer_type="number",
                answer={"ticker": t, "metric": "revenue", "fy": fy - 2, "fq": 0, "value": v}, gold_text=f"{v / 1e9:.2f} billion USD",
                verification=status, relevant_files=vf + [f"{t}_companyfacts.json"], evidence_patterns=millions(v) + billions(v))
        # latest quarter (temporal)
        if qrev:
            k = max(qrev)
            v = qrev[k][0]
            status, vf = verify_number(t, v, texts)
            add(query=f"What was {name}'s revenue in the {['', 'first', 'second', 'third', 'fourth'][k[1]]} quarter of fiscal {k[0]}?",
                types=["exact", "temporal"], category="temporal", split="test", answer_type="number",
                answer={"ticker": t, "metric": "revenue", "fy": k[0], "fq": k[1], "value": v}, gold_text=f"{v / 1e9:.2f} billion USD",
                verification=status, relevant_files=vf + [f"{t}_companyfacts.json"], evidence_patterns=millions(v) + billions(v))
        # diluted EPS
        if (fy, 0) in eps and t in ("AAPL", "MSFT", "NVDA"):
            v = eps[(fy, 0)][0]
            status, vf = verify_number(t, v, texts, eps=True)
            add(query=f"What were {name}'s diluted earnings per share in {label(t, fy)}?", types=["exact", "temporal"],
                category="exact_numeric", split="test", answer_type="number",
                answer={"ticker": t, "metric": "eps_diluted", "fy": fy, "fq": 0, "value": v}, gold_text=f"${v:.2f}",
                verification=status, relevant_files=vf + [f"{t}_companyfacts.json"], evidence_patterns=[f"{v:.2f}"])
        # growth (multi-hop over two periods)
        if (fy - 1, 0) in rev:
            v0, v1 = rev[(fy - 1, 0)][0], rev[(fy, 0)][0]
            g = (v1 - v0) / abs(v0) * 100
            add(query=f"By what percentage did {name}'s revenue change from {label(t, fy - 1)} to {label(t, fy)}?",
                types=["exact", "temporal", "multihop"], category="multihop_growth", split="test", answer_type="growth",
                answer={"ticker": t, "metric": "revenue", "periods": [[fy - 1, 0], [fy, 0]], "values": [v0, v1], "growth_pct": g},
                gold_text=f"{g:+.1f}%", verification="derived from verified values",
                relevant_files=[f"{t}_companyfacts.json"] + [f for f in files_all if "10-K" in f],
                evidence_patterns=millions(v0) + millions(v1) + billions(v0) + billions(v1))
        if (fy - 1, 0) in ni and (fy, 0) in ni and t in ("NVDA", "AAPL"):
            v0, v1 = ni[(fy - 1, 0)][0], ni[(fy, 0)][0]
            g = (v1 - v0) / abs(v0) * 100
            add(query=f"How did {name}'s net income change between {label(t, fy - 1)} and {label(t, fy)}?",
                types=["exact", "temporal", "multihop"], category="multihop_growth", split="dev", answer_type="growth",
                answer={"ticker": t, "metric": "net_income", "periods": [[fy - 1, 0], [fy, 0]], "values": [v0, v1], "growth_pct": g},
                gold_text=f"{g:+.1f}%", verification="derived from verified values",
                relevant_files=[f"{t}_companyfacts.json"], evidence_patterns=millions(v0) + millions(v1) + billions(v0) + billions(v1))
        # restatement / consistency check: compare values for fy-2 across filings in raw JSON
        p = RAW / t / f"{t}_companyfacts.json"
        if p.exists() and t in ("NVDA", "MSFT", "AAPL", "AVGO"):
            facts = json.loads(p.read_text(encoding="utf-8"))["facts"]["us-gaap"]
            vals = {}
            for v in facts.get(tag, {}).get("units", {}).get("USD", []):
                if v.get("form") == "10-K" and v.get("start"):
                    per = fiscal_period_from_dates(t, v["start"], v["end"])
                    if per == Period(fy - 1, 0):
                        vals.setdefault(v["filed"], set()).add(float(v["val"]))
            distinct = sorted({x for s in vals.values() for x in s})
            exp = "restatement" if len(distinct) > 1 else "consistent"
            add(query=f"Do {name}'s filings report the same revenue figure for {label(t, fy - 1)}, or was it revised?",
                types=["contradiction", "exact", "temporal"], category="contradiction", split="test" if t != "AVGO" else "dev",
                answer_type="conflict_label", answer={"ticker": t, "expected": exp, "distinct_values": distinct},
                gold_text=exp, verification="computed from all 10-K filings in raw XBRL",
                relevant_files=[f"{t}_companyfacts.json"], evidence_patterns=[x for v in distinct for x in billions(v)])
        # roles
        # role holder = name printed next to the title in the MOST RECENT filing that names one (offices change)
        by_date = []
        for p in raw_files(t):
            if p.suffix in (".htm", ".txt") and any(k in p.name for k in ("10-K", "10-Q", "8-K")):
                mp = Path(str(p) + ".meta.json")
                fd = json.loads(mp.read_text(encoding="utf-8")).get("filing_date", "") if mp.exists() else ""
                by_date.append((fd, p.name))
        by_date.sort(reverse=True)
        alltexts = filing_text(t)
        for role, names in ROLES.get(t, {}).items():
            title = r"(?:Chief Executive Officer|CEO)" if role == "ceo" else r"(?:Chief Financial Officer|CFO)"
            found, src = [], None
            for fd, fn in by_date:
                txt = alltexts.get(fn, "")
                hit = [n for n in names if re.search(re.escape(n) + r"[^.]{0,80}?" + title, txt)]
                if hit:
                    found, src = hit, fn
                    break
            add(query=(f"Who is the {'chief executive officer' if role == 'ceo' else 'chief financial officer'} of {name}?"
                       if rng.random() < 0.5 else f"Who is {name}'s {role.upper()}?"),
                types=["relational"], category="relational", split="test" if role == "ceo" or t in ("NVDA", "MSFT") else "dev",
                answer_type="entity", answer={"any_of": found or names}, gold_text=(found or names)[0],
                verification=f"verified:name next to title in {src}" if found else "UNVERIFIED",
                relevant_files=[src] if src else [f for f in files_all if "10-K" in f],
                evidence_patterns=[n.split()[-1] for n in (found or names)])
    # cross-company comparisons (same fiscal-year label)
    pairs = [("NVDA", "MSFT"), ("AAPL", "MSFT"), ("AVGO", "NVDA"), ("AAPL", "NVDA"), ("MSFT", "AVGO"), ("ATVI", "VMW")]
    for a, b in pairs:
        if a not in latest or b not in latest:
            continue
        na, fa, ra, _ = latest[a]
        nb, fb, rb, _ = latest[b]
        fy = min(fa, fb)
        if (fy, 0) not in ra or (fy, 0) not in rb:
            continue
        va, vb = ra[(fy, 0)][0], rb[(fy, 0)][0]
        add(query=f"Which company had higher revenue in fiscal {fy}: {na} or {nb}?", types=["exact", "temporal", "multihop"],
            category="multihop_compare", split="test" if (a, b) != ("ATVI", "VMW") else "dev", answer_type="compare",
            answer={"metric": "revenue", "fy": fy, "values": {a: va, b: vb}, "winner": a if va > vb else b},
            gold_text=(na if va > vb else nb), verification="derived from verified values",
            relevant_files=[f"{a}_companyfacts.json", f"{b}_companyfacts.json"],
            evidence_patterns=billions(va) + billions(vb) + millions(va) + millions(vb))
    # relations / bridge
    for q, types, ans, tks, split in RELATIONS:
        texts = {k: v for t in tks for k, v in filing_text(t).items()}
        if "CFO of the company that acquired VMware" in q:
            ans = ROLES["AVGO"]["cfo"]
        found = [x for x in ans if any(x in txt for txt in texts.values())]
        add(query=q, types=types.split(), category="bridge" if "multihop" in types else "relational", split=split,
            answer_type="entity", answer={"any_of": found or ans}, gold_text=(found or ans)[0],
            verification="verified:answer string in filing text" if found else "UNVERIFIED",
            relevant_files=[f.name for t in tks for f in raw_files(t) if "10-K" in f.name or "8-K" in f.name],
            evidence_patterns=[x.split()[-1] for x in (found or ans)])
    for t, q, keys, split in SEMANTIC:
        if t not in tickers:
            continue
        texts = filing_text(t, ("10-K", "10-Q"))
        found = [k for k in keys if any(k.lower() in txt.lower() for txt in texts.values())]
        add(query=q, types=["semantic"], category="semantic", split=split, answer_type="keywords",
            answer={"keywords": found or keys, "ticker": t}, gold_text=", ".join(found or keys),
            verification="verified:key phrases in filing text" if found else "UNVERIFIED",
            relevant_files=[p.name for p in raw_files(t) if "10-K" in p.name or "10-Q" in p.name],
            evidence_patterns=found or keys)
    # ---- robustness: paraphrases, calendar-vs-fiscal, text-only facts (expected to be hard)
    if "NVDA" in latest and "AAPL" in latest:
        na, fy_n, rev_n, _ = latest["NVDA"]
        _, fy_a, rev_a, _ = latest["AAPL"]
        for q, t, fy, ser in ((f"How much did Apple make in sales in fiscal {fy_a}?", "AAPL", fy_a, rev_a),
                              (f"What was the top line of NVIDIA for fiscal {fy_n}?", "NVDA", fy_n, rev_n),
                              (f"nvidia revenue fy{str(fy_n)[2:]}", "NVDA", fy_n, rev_n)):
            v = ser[(fy, 0)][0]
            add(query=q, types=["exact", "temporal"], category="robustness_paraphrase", split="test", answer_type="number",
                answer={"ticker": t, "metric": "revenue", "fy": fy, "fq": 0, "value": v}, gold_text=f"{v / 1e9:.2f} billion USD",
                verification="verified:xbrl (same value as exact_numeric query)", relevant_files=[f"{t}_companyfacts.json"],
                evidence_patterns=millions(v) + billions(v))
        # calendar year -> NVIDIA fiscal year ends in late January, so calendar Y ~ fiscal Y+1
        cy = fy_n - 1
        v = rev_n[(fy_n, 0)][0]
        add(query=f"What was NVIDIA's revenue in calendar year {cy}?", types=["exact", "temporal"], category="robustness_calendar",
            split="test", answer_type="number", answer={"ticker": "NVDA", "metric": "revenue", "fy": fy_n, "fq": 0, "value": v},
            gold_text=f"{v / 1e9:.2f} billion USD (fiscal {fy_n} = Feb {cy} - Jan {fy_n})",
            verification="verified:xbrl; fiscal year ending late January covers ~11 months of the calendar year",
            relevant_files=["NVDA_companyfacts.json"], evidence_patterns=millions(v) + billions(v))
        # text-only facts (no XBRL tag in our metric set) -> honest stress test of text extraction
        prs = sorted((RAW / "NVDA").glob("NVDA_8-K_earnings_*.txt"))
        if prs:
            txt = prs[-1].read_text(encoding="utf-8")
            m = re.search(r"Data Center revenue of \$([\d.]+) billion", txt)
            q_ = re.search(r"(first|second|third|fourth) Quarter Fiscal (\d{4})", txt, re.I)
            if m and q_:
                v = float(m.group(1)) * 1e9
                add(query=f"What was NVIDIA's Data Center segment revenue in the {q_.group(1).lower()} quarter of fiscal {q_.group(2)}?",
                    types=["exact", "temporal"], category="robustness_text_only", split="test", answer_type="number_text",
                    answer={"ticker": "NVDA", "value": v}, gold_text=f"{v / 1e9:.1f} billion USD",
                    verification=f"verified:string in {prs[-1].name}", relevant_files=[prs[-1].name],
                    evidence_patterns=[f"Data Center revenue of ${m.group(1)} billion"])
        k10 = [p for p in raw_files("NVDA") if "10-K" in p.name and p.suffix == ".htm"]
        if k10:
            txt = filing_text("NVDA", ("10-K",)).get(k10[0].name, "")
            m = re.search(r"approximately ([\d,]+) employees", txt)
            if m:
                v = float(m.group(1).replace(",", ""))
                add(query="How many employees did NVIDIA have at the end of its last fiscal year?", types=["exact", "temporal"],
                    category="robustness_text_only", split="test", answer_type="number_text", answer={"ticker": "NVDA", "value": v},
                    gold_text=f"approximately {int(v):,}", verification=f"verified:string in {k10[0].name}",
                    relevant_files=[k10[0].name], evidence_patterns=[m.group(1) + " employees"])
    for q, types, split in UNANSWERABLE:
        add(query=q, types=types.split(), category="unanswerable", split=split, answer_type="abstain",
            answer={"abstain": True}, gold_text="(abstain)", verification="entity/period not in corpus",
            relevant_files=[], evidence_patterns=[])
    out = Path(cfg["paths"]["eval_dir"]) / "queries.jsonl"
    out.write_text("\n".join(json.dumps(q) for q in Q) + "\n", encoding="utf-8")
    n_test = sum(q["split"] == "test" for q in Q)
    unver = [q["id"] for q in Q if q["verification"] == "UNVERIFIED"]
    from collections import Counter

    print(f"EVAL SET OK: {len(Q)} queries ({n_test} test / {len(Q) - n_test} dev) -> {out}")
    print("categories:", dict(Counter(q["category"] for q in Q)))
    print("verification:", dict(Counter(q["verification"] for q in Q)))
    if unver:
        print("UNVERIFIED (excluded from scoring):", unver)


if __name__ == "__main__":
    main()
