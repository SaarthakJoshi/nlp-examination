"""Assemble reports/TECHNICAL_REPORT.md (+ .docx) from the narrative in reports/report_narrative.md and
the measured results in reports/results/*.json. Every number in the result tables is read from the
result files written by the scripts, never typed by hand.  Placeholders: {{TABLE:<name>}}, {{VAL:<path>}}.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fininvest.config import ROOT, load_config  # noqa: E402

cfg = load_config()
R = Path(cfg["paths"]["results_dir"])


def J(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


build, qc, ev, ex = J("build_report.json"), J("query_classifier.json"), J("eval_results.json"), J("experiments.json")
lg = J("langgraph_check.json")
_v1p = ROOT / "reports" / "results_v1" / "eval_results.json"
ev1 = json.loads(_v1p.read_text(encoding="utf-8")) if _v1p.exists() else {}


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def t_dataset():
    rows = []
    man = Path(cfg["paths"]["raw_dir"]) / "manifest.csv"
    if man.exists():
        with open(man, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append([r["file"], r["form"], r.get("filing_date") or "", r.get("report_date") or "", f"{int(r['bytes']) / 1024:.0f} KB"])
    return md_table(["file", "source type", "filed", "period end", "size"], rows)


def t_store():
    s = build.get("store", {})
    rows = [[k, v] for k, v in s.items() if not isinstance(v, dict)]
    rows += [[f"documents by format: {k}", v] for k, v in s.get("by_format", {}).items()]
    rows += [[f"documents by type: {k}", v] for k, v in s.get("by_type", {}).items()]
    rows += [[f"relations: {k}", v] for k, v in build.get("relation_types", {}).items()]
    rows += [[f"entities: {k}", v] for k, v in build.get("entity_labels", {}).items()]
    return md_table(["quantity", "value"], rows)


def t_doctype():
    d = build.get("doc_classifier", {})
    rows = [["document-level accuracy (leave-one-company-out)", d.get("doc_level_accuracy")],
            ["document-level macro-F1", d.get("doc_level_macro_f1")], ["chunk-level accuracy (mean)", d.get("chunk_level_mean_acc")],
            ["training chunks", d.get("n_training_chunks")]]
    return md_table(["metric", "value"], [[a, round(b, 3) if isinstance(b, float) else b] for a, b in rows])


def t_incremental():
    i = build.get("incremental_test", {})
    return md_table(["held-out document", "new chunks", "incremental add (s)", "full ingest+index (s)", "max |BM25 diff| vs rebuild"],
                    [[i.get("document"), i.get("new_chunks"), i.get("seconds"), i.get("full_index_build_seconds"),
                      i.get("bm25_max_abs_diff_vs_full_rebuild")]])


def t_qc():
    rows = []
    for name, m in qc.get("models", {}).items():
        if "error" in m:
            rows.append([name, "error", "", "", "", "", ""])
            continue
        rows.append([name, f"{m['params'] / 1e6:.1f}M" if m.get("params") else "-", m["template_test"]["micro_f1"],
                     m.get("handwritten_eval", {}).get("micro_f1"), m.get("handwritten_eval", {}).get("macro_f1"),
                     m.get("handwritten_eval", {}).get("exact_match"), m["latency_ms_per_query"]])
    return md_table(["classifier", "params", "template-test micro-F1", "hand-written micro-F1", "hand-written macro-F1",
                     "hand-written exact match", "ms/query"], rows)


def t_qc_labels():
    rows = []
    for name, m in qc.get("models", {}).items():
        if "handwritten_eval" in m:
            rows.append([name] + [m["handwritten_eval"]["per_label_f1"].get(l) for l in qc["labels"]])
    return md_table(["classifier"] + qc.get("labels", []), rows)


def t_retrieval():
    rows = []
    for s, m in ev.get("retrieval", {}).items():
        rows.append([s, m.get("recall@5"), m.get("recall@10"), m.get("hit@5"), m.get("mrr@10"), m.get("ndcg@10"), m.get("latency_ms_mean", "")])
    return md_table(["strategy", "Recall@5", "Recall@10", "Hit@5", "MRR@10", "nDCG@10", "latency ms"], rows)


def t_retrieval_cat():
    cats = sorted({c for m in ev.get("retrieval", {}).values() for c in m.get("mrr_by_category", {})})
    rows = [[s] + [m.get("mrr_by_category", {}).get(c) for c in cats] for s, m in ev.get("retrieval", {}).items() if "mrr_by_category" in m]
    return md_table(["strategy (MRR@10)"] + cats, rows)


def t_answers():
    rows = []
    for s, m in ev.get("answers", {}).items():
        rows.append([s, m["accuracy"], m.get("precision_when_answered"), m.get("abstain_rate"), m["unsupported_claim_rate"], m["citation_precision"], m["latency_ms_mean"], m["latency_ms_median"], m["latency_ms_p95"]])
    return md_table(["configuration", "accuracy", "precision when answered", "abstain rate", "unsupported-claim rate", "citation precision", "mean ms", "median ms", "p95 ms"], rows)


def t_answers_cat():
    a = ev.get("answers", {})
    cats = sorted({c for m in a.values() for c in m["by_category"]})
    rows = [[s] + [m["by_category"].get(c) for c in cats] for s, m in a.items()]
    return md_table(["configuration"] + cats, rows)


def t_verifier():
    v = ev.get("verifier", {})
    rows = []
    for k, m in v.items():
        if isinstance(m, dict) and "accuracy" in m:
            rows.append([k, m["accuracy"], m["precision_supported"], m["recall_supported"], m["f1"], m["ms_per_claim"]])
    return md_table(["verifier variant", "accuracy", "precision (supported)", "recall (supported)", "F1", "ms/claim"], rows)


def t_verifier_cases():
    v = ev.get("verifier", {})
    names = [k for k, m in v.items() if isinstance(m, dict) and "accuracy_by_case" in m]
    cases = sorted({c for k in names for c in v[k]["accuracy_by_case"]})
    rows = [[c, v.get("by_type", {}).get(c)] + [v[k]["accuracy_by_case"].get(c) for k in names] for c in cases]
    return md_table(["case", "n"] + names, rows)


def t_conflict():
    c = ev.get("conflict_classifier", {})
    return md_table(["type", "accuracy", "predicted labels"], [[k, v, c.get("confusion", {}).get(k)] for k, v in c.get("accuracy_by_type", {}).items()])


def t_failures():
    f = ev.get("failure_analysis", {})
    rows = [[k, v] for k, v in f.get("failure_types", {}).items()]
    return md_table(["failure type", "count"], rows)


def t_failure_list():
    f = ev.get("failure_analysis", {})
    rows = [[x["id"], x["category"], x["query"], x["gold"], x["reason"], x["decision"]] for x in f.get("failures", [])[:30]]
    return md_table(["id", "category", "query", "gold", "judgement", "decision"], rows)


def t_e1():
    rows = []
    for cs, r in ex.get("E1_chunk_size", {}).items():
        d, t = r["dev_retrieval"], r["test_retrieval"]
        rows.append([cs, r["chunks"], r["build_seconds"], d.get("adaptive", {}).get("mrr@10"), d.get("bm25", {}).get("mrr@10"),
                     d.get("dense", {}).get("mrr@10"), r["dev_answer_accuracy"], r.get("dev_answer_latency_ms"), t.get("adaptive", {}).get("mrr@10")])
    return md_table(["chunk words", "chunks", "build s", "dev MRR adaptive", "dev MRR BM25", "dev MRR dense", "dev answer acc", "dev ms/query", "test MRR adaptive"], rows)


def t_e2():
    return md_table(["k", "dev accuracy", "dev ms", "test accuracy", "test ms"],
                    [[k, r["dev_accuracy"], r["dev_latency_ms"], r["test_accuracy"], r["test_latency_ms"]] for k, r in ex.get("E2_retrieval_depth", {}).items()])


def t_e3():
    rows = []
    for m, r in ex.get("E3_embedding_models", {}).items():
        if "error" in r:
            rows.append([m, "error: " + r["error"], "", "", "", "", ""])
            continue
        rows.append([m, r["params_M"], r["dim"], r["corpus_encode_s"], r["dev"] and r["dev"]["mrr@10"], r["test"] and r["test"]["mrr@10"],
                     r["test"] and r["test"]["latency_ms"]])
    return md_table(["embedding model", "params M", "dim", "corpus encode s", "dev MRR", "test MRR", "query ms"], rows)


def t_e4():
    e = ex.get("E4_exact_vs_ivf", {})
    rows = [[c, r["recall@10_vs_exact"], r["ms_per_query"], r["fraction_scanned"]] for c, r in e.get("configs", {}).items()]
    rows.insert(0, ["exact (brute force)", 1.0, e.get("exact_ms_per_query"), 1.0])
    return md_table(["index", "recall@10 vs exact", "ms/query", "fraction scanned"], rows)


def t_e4_scaling():
    e = ex.get("E4_exact_vs_ivf", {}).get("scaling_synthetic", {})
    return md_table(["vectors", "exact ms", "IVF ms (nprobe=8)", "IVF build s", "IVF recall@10"],
                    [[n, r["exact_ms"], r["ivf_ms(nprobe=8)"], r["ivf_build_s"], r["recall@10"]] for n, r in e.items()])


def t_e5():
    g = ex.get("E5_E6_generation", {})
    rows = []
    t = g.get("template", {})
    if t:
        rows.append(["template NLG (default)", "-", "-", t.get("generation_ms"), "-", t.get("supported_fraction")])
    for m, r in g.get("llm", {}).items():
        if "error" in r:
            rows.append([m, "error", "", "", "", ""])
            continue
        for n, x in r["by_context_passages"].items():
            rows.append([f"{m} ({r['params_M']}M)", n, x["mean_prompt_tokens"], round(x["mean_latency_s"] * 1000), x["mean_generated_tokens"], x["verified_supported_fraction"]])
    return md_table(["generator", "context passages", "prompt tokens", "generation ms", "generated tokens", "verified-supported fraction"], rows)


def t_e7():
    rows = []
    for m, r in ex.get("E7_nli_models", {}).items():
        if "error" in r:
            rows.append([m, "error", "", ""])
            continue
        fv, no = r.get("full_verifier", {}), r.get("nli_only", {})
        rows.append([m, fv.get("accuracy"), no.get("accuracy"), fv.get("ms_per_claim")])
    return md_table(["NLI model", "verifier accuracy", "NLI-only accuracy", "ms/claim"], rows)


def t_v1compare():
    rows = []
    for name in ("full_system", "ablation_no_verification", "baseline_dense_single_pass"):
        a, b = ev1.get("answers", {}).get(name, {}), ev.get("answers", {}).get(name, {})
        rows.append([name, a.get("accuracy"), b.get("accuracy"), a.get("precision_when_answered"), b.get("precision_when_answered"),
                     a.get("abstain_rate"), b.get("abstain_rate")])
    v1, v2 = ev1.get("verifier", {}).get("full_verifier", {}), ev.get("verifier", {}).get("full_verifier", {})
    rows.append(["verifier (claim-level accuracy)", v1.get("accuracy"), v2.get("accuracy"), v1.get("precision_supported"),
                 v2.get("precision_supported"), "", ""])
    return md_table(["configuration", "accuracy v1", "accuracy final", "precision answered v1", "precision answered final",
                     "abstain v1", "abstain final"], rows)


def t_langgraph():
    if not lg:
        return "(LangGraph check not run)"
    return md_table(["queries", "identical answers", "plain loop ms/query", "LangGraph ms/query", "mean graph steps", "max steps"],
                    [[lg["queries"], lg["identical_answers"], lg["python_ms_per_query"], lg["langgraph_ms_per_query"],
                      lg["mean_graph_steps"], lg["max_graph_steps"]]]) + "\n\nExample trace: " + " → ".join(lg.get("example_trace", []))


TABLES = {k[2:]: v for k, v in globals().items() if k.startswith("t_")}


def val(path: str):
    obj = {"build": build, "qc": qc, "ev": ev, "ex": ex, "ev1": ev1, "lg": lg}
    cur = obj
    for p in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(p, cur.get(int(p)) if p.isdigit() else None)
        else:
            return "n/a"
    return "n/a" if cur is None else (round(cur, 3) if isinstance(cur, float) else cur)


def render(text: str) -> str:
    text = re.sub(r"\{\{TABLE:(\w+)\}\}", lambda m: TABLES[m.group(1)]() if m.group(1) in TABLES else f"(missing table {m.group(1)})", text)
    return re.sub(r"\{\{VAL:([\w.@]+)\}\}", lambda m: str(val(m.group(1))), text)


def to_docx(md: str, out: Path):
    import docx
    from docx.shared import Pt

    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    lines = md.split("\n")
    i = 0
    in_code = False
    code = []
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            if in_code:
                p = d.add_paragraph("\n".join(code))
                for r in p.runs:
                    r.font.name = "Consolas"
                    r.font.size = Pt(8.5)
                code, in_code = [], False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code.append(ln)
            i += 1
            continue
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|(-+\|)+", lines[i + 1].replace(" ", "")):
            head = [c.strip() for c in ln.strip("|").split("|")]
            rows = []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            t = d.add_table(rows=1 + len(rows), cols=len(head))
            t.style = "Light Grid Accent 1"
            for j, h in enumerate(head):
                t.cell(0, j).text = h
            for r_i, r in enumerate(rows, 1):
                for j in range(len(head)):
                    t.cell(r_i, j).text = r[j] if j < len(r) else ""
            for row in t.rows:
                for c in row.cells:
                    for p in c.paragraphs:
                        for r in p.runs:
                            r.font.size = Pt(8)
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            d.add_heading(m.group(2), level=min(len(m.group(1)), 3))
        elif ln.startswith(("- ", "* ")):
            _add_rich(d.add_paragraph(style="List Bullet"), ln[2:])
        elif re.match(r"^\d+\.\s", ln):
            _add_rich(d.add_paragraph(style="List Number"), re.sub(r"^\d+\.\s", "", ln))
        elif ln.strip():
            _add_rich(d.add_paragraph(), ln)
        i += 1
    d.save(out)


def _add_rich(p, text):
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if part.startswith("**") and part.endswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1])
            r.font.name = "Consolas"
        else:
            p.add_run(part)


def main():
    src = ROOT / "reports" / "report_narrative.md"
    md = render(src.read_text(encoding="utf-8"))
    out = ROOT / "reports" / "TECHNICAL_REPORT.md"
    out.write_text(md, encoding="utf-8")
    try:
        to_docx(md, ROOT / "reports" / "TECHNICAL_REPORT.docx")
        print("REPORT OK ->", out, "and .docx")
    except Exception as e:
        print("REPORT OK (markdown only; docx failed:", e, ")")


if __name__ == "__main__":
    main()
