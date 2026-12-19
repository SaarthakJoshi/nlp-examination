"""FinInvestigator web application (Flask).

Pages: Ask (investigate a question, inspect evidence, compare retrieval strategies),
Upload (incremental ingestion of new documents), Documents, Results (evaluation + experiments).
Run:  .venv\\Scripts\\python.exe app.py   ->  http://127.0.0.1:5000
"""
from __future__ import annotations

import html
import json
import threading
import time
from pathlib import Path

try:
    import markdown
except ImportError:  # optional: results page falls back to preformatted text
    markdown = None
from flask import Flask, jsonify, redirect, render_template_string, request, url_for
from werkzeug.utils import secure_filename

from fininvest.config import ROOT, load_config
from fininvest.ingest.loaders import SUPPORTED
from fininvest.retrieval.engine import STRATEGIES
from fininvest.system import System

cfg = load_config()
print("Loading models and indexes ...")
t0 = time.time()
SYS = System(cfg)
LOCK = threading.Lock()
print(f"Ready in {time.time() - t0:.1f}s - open http://127.0.0.1:5000")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024

BASE = """<!doctype html><html><head><meta charset="utf-8"><title>FinInvestigator</title>
<style>
body{font-family:Segoe UI,system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
header{background:#14213d;color:#fff;padding:10px 24px;display:flex;gap:24px;align-items:center}
header a{color:#e5e5e5;text-decoration:none;font-weight:600} header b{font-size:18px;margin-right:16px}
main{max-width:1200px;margin:18px auto;padding:0 18px}
.card{background:#fff;border:1px solid #e1e4ea;border-radius:8px;padding:14px 18px;margin-bottom:14px}
h2{font-size:17px;margin:4px 0 10px} h3{font-size:15px;margin:10px 0 6px}
input[type=text]{width:70%;padding:8px;font-size:15px} select,input[type=number]{padding:6px}
button{background:#fca311;border:0;padding:8px 16px;border-radius:5px;font-weight:600;cursor:pointer}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;font-weight:600}
.ok{background:#d7f5dd;color:#11602a}.warn{background:#fff2cc;color:#7a5b00}.bad{background:#fde0e0;color:#8a1c1c}.info{background:#e3ecff;color:#1d3d8f}
.quote{font-size:13px;color:#444;background:#f3f4f7;padding:6px 8px;border-left:3px solid #9aa5b8;margin:4px 0;white-space:pre-wrap}
table{border-collapse:collapse;width:100%;font-size:13px} td,th{border-bottom:1px solid #e6e8ee;padding:5px;text-align:left;vertical-align:top}
.small{font-size:12px;color:#667} details{margin:4px 0} .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.mono{font-family:Consolas,monospace;font-size:12px}
</style></head><body><header><b>FinInvestigator</b>
<a href="/">Ask</a><a href="/upload">Upload</a><a href="/documents">Documents</a><a href="/graph">Graph</a><a href="/results">Results</a>
<span class="small" style="margin-left:auto;color:#ccc">{{stats}}</span></header><main>{{body|safe}}</main></body></html>"""


def page(body: str) -> str:
    s = SYS.store.stats()
    stats = f"{s['documents']} docs · {s['chunks']} chunks · {s['facts']} facts · {s['relations']} relations · query classifier: {SYS.classifier.name} · NLI: {'on' if SYS.nli else 'off'}"
    return render_template_string(BASE, body=body, stats=stats)


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def ver_badge(v):
    if v.get("supported"):
        return f'<span class="badge ok">verified</span> <span class="small">{esc(v.get("method"))}</span>'
    return f'<span class="badge bad">not supported</span> <span class="small">{esc(v.get("method"))}</span>'


def cite_html(c):
    d = SYS.store.doc(c.get("doc_id")) if c.get("doc_id") else None
    title = esc(d["title"]) if d else esc(c.get("doc_id"))
    url = d.get("source_url") if d else None
    link = f' <a class="small" href="{esc(url)}" target="_blank">source</a>' if url else ""
    ch = f' <a class="small" href="/chunk/{esc(c.get("chunk_id"))}">chunk {esc(c.get("chunk_id"))}</a>' if c.get("chunk_id") else ""
    extra = " · ".join(x for x in [c.get("form") or "", f"filed {c['filed']}" if c.get("filed") else "", c.get("source_kind") or ""] if x)
    return f'<div class="small">📄 {title}{link}{ch} <span class="small">{esc(extra)}</span></div><div class="quote">{esc(c.get("quote"))}</div>'


@app.route("/", methods=["GET"])
def ask():
    q = request.args.get("q", "").strip()
    strategy = request.args.get("strategy", "adaptive")
    k = int(request.args.get("k", cfg["retrieval"]["default_k"]))
    flags = {f: request.args.get(f, "1" if not q else "0") == "1" for f in ("decompose", "verify", "conflicts", "llm")}
    orch = request.args.get("orch", "langgraph" if SYS.graph else "python")
    if not q:
        flags["llm"] = False
    opts = "".join(f'<option {"selected" if s == strategy else ""}>{s}</option>' for s in STRATEGIES)
    chk = lambda f, lab: f'<label><input type="checkbox" name="{f}" value="1" {"checked" if flags[f] else ""}> {lab}</label>'
    examples = ["What was NVIDIA's total revenue in its most recent fiscal year?",
                "Which company had higher revenue in fiscal 2023: Apple or Microsoft?",
                "Who is the CEO of the company that acquired VMware?",
                "What does NVIDIA say about the impact of U.S. export controls on its business?",
                "Do Apple's filings report the same revenue figure for fiscal 2023, or was it revised?",
                "What was Tesla's revenue in fiscal 2023?"]
    ex = " · ".join(f'<a class="small" href="/?q={esc(e)}&decompose=1&verify=1&conflicts=1">{esc(e)}</a>' for e in examples)
    body = f"""<div class="card"><form method="get"><input type="text" name="q" value="{esc(q)}" placeholder="Ask an investigation question...">
    <select name="strategy">{opts}</select> k <input type="number" name="k" value="{k}" min="1" max="30" style="width:55px">
    orchestrator <select name="orch">{''.join(f'<option {"selected" if o == orch else ""}>{o}</option>' for o in (["langgraph"] if SYS.graph else []) + ["python"])}</select>
    <button>Investigate</button><div class="small" style="margin-top:6px">{chk('decompose', 'multi-step decomposition')} {chk('verify', 'verification')}
    {chk('conflicts', 'contradiction analysis')} {chk('llm', 'LLM summary (' + (cfg['models']['llm'] or 'not configured') + ')')}</div></form>
    <div style="margin-top:8px" class="small">Examples: {ex}</div></div>"""
    if q:
        with LOCK:
            a = SYS.ask(q, orchestrator=orch, strategy=strategy, k=k, decompose=flags["decompose"], verify=flags["verify"],
                        detect_conflicts=flags["conflicts"])
        body += render_answer(a)
        if flags["llm"] and cfg["models"]["llm"]:
            body += render_llm(q, a)
        body += f'<div class="card"><a href="/compare?q={esc(q)}&k={k}">▶ Compare all retrieval strategies for this question</a></div>'
    return page(body)


def render_answer(a):
    dec = a["decision"]
    cls = {"answer": "ok", "partial": "warn", "abstain": "bad"}.get(dec, "info")
    u = a["uncertainty"]
    ucls = {"low": "ok", "medium": "warn", "high": "bad"}.get(u["level"], "info")
    h = f"""<div class="card"><h2>Answer <span class="badge {cls}">{esc(dec)}</span> <span class="badge {ucls}">uncertainty: {esc(u['level'])}</span>
    <span class="small">{a['latency_ms']} ms</span></h2><div style="font-size:15px">{esc(a['answer'])}</div>
    {('<div class="small">Why: ' + esc('; '.join(u['reasons'])) + '</div>') if u['reasons'] else ''}</div>"""
    h += '<div class="card"><h2>✅ Supported facts (with sources)</h2>'
    if not a["supported_facts"]:
        h += '<div class="small">none</div>'
    for f in a["supported_facts"]:
        h += f'<div style="margin:8px 0"><b>{esc(f["claim"])}</b> {ver_badge(f["verification"])}'
        for c in f["citations"][:3]:
            h += cite_html(c)
        h += "</div>"
    h += "</div>"
    if a["inferences"]:
        h += '<div class="card"><h2>🧮 Inferences (derived from the facts above, not stated in any single source)</h2>'
        for i in a["inferences"]:
            h += f'<div><b>{esc(i["text"])}</b><div class="small">computation: {esc(i.get("computation"))}</div></div>'
        h += "</div>"
    h += '<div class="card"><h2>⚠️ Conflicting / differing evidence</h2>'
    if not a["conflicts"]:
        h += '<div class="small">No differing values among the candidate evidence.</div>'
    for c in a["conflicts"][:12]:
        cl = "bad" if c.get("genuine") else ("warn" if c["type"] == "restatement" else "info")
        h += f'<div style="margin:8px 0"><span class="badge {cl}">{esc(c["type"])}</span> {esc(c["explanation"])}'
        for f in c["facts"]:
            h += f'<div class="quote">{esc(f.get("display", ""))} {esc(f.get("period", ""))} [{esc(f.get("scope", ""))}; {esc(f.get("source_kind", ""))} {esc(f.get("form") or "")} filed {esc(f.get("filed") or "?")}] — {esc(f.get("sentence", ""))[:260]}</div>'
        h += "</div>"
    h += "</div>"
    h += '<div class="card"><h2>❓ Missing information</h2>' + ("".join(f"<div>• {esc(m)}</div>" for m in a["missing_information"]) or '<div class="small">none</div>') + "</div>"
    if a["unsupported_claims"]:
        h += '<div class="card"><h2>🚫 Claims rejected by the verifier</h2>'
        for f in a["unsupported_claims"]:
            h += f'<div>{esc(f["claim"])} {ver_badge(f["verification"])}</div>'
        h += "</div>"
    p = a["plan"]
    o = a.get("orchestration") or {}
    h += f'<div class="card"><h2>🔎 Investigation plan & retrieval trace</h2><div class="small"><b>orchestration:</b> {esc(o.get("framework"))} — {esc(" → ".join(o.get("trace") or []))} <a href="/graph">(graph)</a></div><div class="small">query analysis: {esc(json.dumps(p["analysis"]))}</div>'
    if p["notes"]:
        h += f'<div class="small">notes: {esc("; ".join(p["notes"]))}</div>'
    for s in p["subqueries"]:
        tr = a["retrieval"].get(s["id"]) or {}
        h += f'<details><summary><b>{esc(s["id"])}</b> [{esc(s["kind"])}] {esc(s["text"])} — rounds: {a["plan"]["rounds"].get(s["id"], "-")}, weights: {esc(tr.get("weights"))}</summary><table><tr><th>chunk</th><th>document</th><th>fused score</th><th>rank per retriever</th></tr>'
        for t in tr.get("top", []):
            h += f'<tr><td class="mono"><a href="/chunk/{esc(t["chunk_id"])}">{esc(t["chunk_id"])}</a></td><td>{esc(t["title"])}</td><td>{t["score"]}</td><td class="mono">{esc(t["ranks"])}</td></tr>'
        h += "</table></details>"
    h += "</div>"
    return h


def render_llm(q, a):
    from fininvest.generation import get_llm, verify_generated

    g = get_llm(cfg["models"]["llm"])
    if g is None:
        return '<div class="card">LLM could not be loaded.</div>'
    hits = SYS.engine.search(q, k=4)["hits"]
    out = g.generate(q, [h["text"] for h in hits])
    ver = verify_generated(out["text"], [{"text": h["text"], "chunk_id": h["chunk_id"], "ticker": h["ticker"]} for h in hits],
                           SYS.investigator.verifier)
    rows = "".join(f'<div>{"✅" if s["supported"] else "🚫"} {esc(s["sentence"])}</div>' for s in ver["sentences"])
    return f"""<div class="card"><h2>🤖 LLM summary ({esc(g.name)}, {out['latency_s']} s, {out['prompt_tokens']} prompt tokens) — sentence-level verification</h2>
    {rows}<div class="small">supported fraction: {ver['supported_fraction']}</div></div>"""


@app.route("/compare")
def compare():
    q = request.args.get("q", "")
    k = int(request.args.get("k", 5))
    cols = []
    with LOCK:
        for s in STRATEGIES:
            r = SYS.search(q, s, k)
            cols.append((s, r))
    body = f'<div class="card"><h2>Retrieval strategy comparison</h2><div>{esc(q)}</div><div class="small">adaptive weights: {esc(cols[0][1]["weights"])} · query types: {esc(cols[0][1]["analysis"]["type_probs"])}</div></div><div class="card"><table><tr>'
    body += "".join(f"<th>{esc(s)}<div class='small'>{r['latency_ms']} ms</div></th>" for s, r in cols) + "</tr>"
    for i in range(k):
        body += "<tr>"
        for s, r in cols:
            if i < len(r["hits"]):
                h = r["hits"][i]
                body += f'<td><a class="mono" href="/chunk/{esc(h["chunk_id"])}">{esc(h["chunk_id"][-28:])}</a><div class="small">{esc((h["title"] or "")[:60])}</div><div class="small">{esc(h["text"][:160])}…</div></td>'
            else:
                body += "<td></td>"
        body += "</tr>"
    body += "</table></div>"
    return page(body)


@app.route("/upload", methods=["GET", "POST"])
def upload():
    body = f"""<div class="card"><h2>Add a document (incremental — no index rebuild)</h2>
    <form method="post" enctype="multipart/form-data"><input type="file" name="file" accept="{','.join(SUPPORTED)}">
    ticker (optional) <input type="text" name="ticker" style="width:80px"> form (optional) <input type="text" name="form" style="width:80px" placeholder="10-K">
    <button>Upload & index</button></form><div class="small">Supported: {', '.join(SUPPORTED)}. Demo files: data/demo_uploads/</div></div>"""
    if request.method == "POST" and request.files.get("file"):
        f = request.files["file"]
        name = secure_filename(f.filename) or "upload.txt"
        dest = Path(cfg["paths"]["upload_dir"]) / f"{int(time.time())}_{name}"
        f.save(dest)
        meta = {k: v for k, v in (("ticker", request.form.get("ticker", "").upper().strip()), ("form", request.form.get("form", "").strip())) if v}
        t = time.time()
        with LOCK:
            try:
                rep = SYS.add_document(dest, meta)
            except Exception as e:
                rep = {"status": f"error: {e}"}
        rep["seconds"] = round(time.time() - t, 2)
        body += f'<div class="card"><h2>Ingestion report</h2><pre class="mono">{esc(json.dumps(rep, indent=2, default=str))}</pre></div>'
    return page(body)


@app.route("/documents")
def documents():
    rows = SYS.store.documents()
    body = '<div class="card"><h2>Documents</h2><table><tr><th>title</th><th>format</th><th>ticker</th><th>type (metadata / predicted, conf)</th><th>period</th><th>chunks</th><th>duplicates</th><th>added</th></tr>'
    for d in rows:
        per = f"FY{d['period_fy']}" + (f" Q{d['period_fq']}" if d["period_fq"] else "") if d["period_fy"] else ""
        dup = (f"exact dup of {d['exact_dup_of']}" if d["exact_dup_of"] else "") + (f" near-dup of {d['near_dup_of']} (J≈{d['near_dup_sim']:.2f})" if d["near_dup_of"] else "")
        body += f'<tr><td><a href="/doc/{esc(d["doc_id"])}">{esc(d["title"])}</a></td><td>{esc(d["fmt"])}</td><td>{esc(d["ticker"])}</td><td>{esc(d["doc_type"])} / {esc(d["doc_type_pred"])} ({(d["doc_type_conf"] or 0):.2f})</td><td>{per}</td><td>{d["n_chunks"]}</td><td class="small">{esc(dup)}</td><td class="small">{esc(d["added_at"])}</td></tr>'
    return page(body + "</table></div>")


@app.route("/doc/<doc_id>")
def doc(doc_id):
    d = SYS.store.doc(doc_id)
    if not d:
        return redirect(url_for("documents"))
    rels = SYS.store.q("SELECT subj, rel, obj, sentence FROM relations WHERE doc_id=? LIMIT 60", (doc_id,))
    facts = SYS.store.q("SELECT metric, value, unit, period_label, scope, source_kind FROM facts WHERE doc_id=? LIMIT 80", (doc_id,))
    ents = SYS.store.q("SELECT label, norm, count(*) n FROM entities WHERE doc_id=? GROUP BY label, norm ORDER BY n DESC LIMIT 60", (doc_id,))
    body = f'<div class="card"><h2>{esc(d["title"])}</h2><pre class="mono">{esc(json.dumps({k: d[k] for k in d if k not in ("meta_json",)}, indent=1, default=str))}</pre></div>'
    body += '<div class="card"><h3>Relations</h3>' + "".join(f'<div>{esc(r["subj"])} —<b>{esc(r["rel"])}</b>→ {esc(r["obj"])}<div class="quote">{esc(r["sentence"][:300])}</div></div>' for r in rels) + "</div>"
    body += '<div class="card"><h3>Numeric facts</h3><table>' + "".join(f'<tr><td>{esc(f["metric"])}</td><td>{f["value"]:,.2f} {esc(f["unit"])}</td><td>{esc(f["period_label"])}</td><td>{esc(f["scope"])}</td><td>{esc(f["source_kind"])}</td></tr>' for f in facts) + "</table></div>"
    body += '<div class="card"><h3>Entities</h3>' + ", ".join(f'{esc(e["norm"])} <span class="small">[{esc(e["label"])}×{e["n"]}]</span>' for e in ents) + "</div>"
    return page(body)


@app.route("/chunk/<path:chunk_id>")
def chunk(chunk_id):
    c = SYS.store.chunk(chunk_id)
    if not c:
        return page("<div class='card'>not found</div>")
    d = SYS.store.doc(c["doc_id"]) or {}
    return page(f'<div class="card"><h2>{esc(chunk_id)}</h2><div class="small"><a href="/doc/{esc(c["doc_id"])}">{esc(d.get("title"))}</a> · section: {esc(c["section"])} · periods: {esc(c["periods_json"])}</div><div class="quote">{esc(c["text"])}</div></div>')


@app.route("/results")
def results():
    rd = Path(cfg["paths"]["results_dir"])
    body = ""
    for name in ("eval_summary.md", "experiments_summary.md"):
        p = rd / name
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            body += f'<div class="card">{markdown.markdown(txt, extensions=["tables"]) if markdown else "<pre>" + esc(txt) + "</pre>"}</div>'
    for name in ("query_classifier.json", "build_report.json"):
        p = rd / name
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if name == "build_report.json":
                data = {k: data[k] for k in data if k not in ("documents",)}
            body += f'<div class="card"><h2>{name}</h2><pre class="mono">{esc(json.dumps(data, indent=1)[:6000])}</pre></div>'
    return page(body or "<div class='card'>No results yet - run tasks 5 and 6.</div>")


@app.route("/graph")
def graph_page():
    if not SYS.graph:
        return page("<div class='card'>LangGraph is not installed - run task 1 again.</div>")
    mm = SYS.graph.mermaid()
    return page(f"""<div class="card"><h2>LangGraph state graph of the investigation pipeline</h2>
    <pre class="mermaid">{esc(mm)}</pre><details><summary class="small">Mermaid source</summary><pre class="mono">{esc(mm)}</pre></details>
    <script type="module">import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs"; mermaid.initialize({{startOnLoad:true}});</script></div>""")


@app.route("/api/ask")
def api_ask():
    with LOCK:
        return jsonify(SYS.ask(request.args.get("q", ""), strategy=request.args.get("strategy", "adaptive")))


@app.route("/api/search")
def api_search():
    with LOCK:
        return jsonify(SYS.search(request.args.get("q", ""), request.args.get("strategy", "adaptive"), int(request.args.get("k", 8))))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
