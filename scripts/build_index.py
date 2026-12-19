"""Ingest the corpus in data/raw and build all indexes.

Steps
 1. Train + evaluate the document-type classifier (leave-one-company-out) on chunks of the
    text documents, labels from EDGAR form types (weak supervision).
 2. Ingest every document through the pipeline (dedup, classification, chunking, NER, relation
    and numeric-fact extraction, metadata) into SQLite.
 3. Build BM25/TF-IDF, LSA, dense (+IVF) and graph indexes.
 4. Incremental-update check: a held-out document is added afterwards with System.add_document
    and BM25 scores are compared with a full rebuild (must be identical).
 5. Create demo upload files (PDF, DOCX, CSV, near-duplicate TXT) in data/demo_uploads/.
Writes reports/results/build_report.json
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fininvest.config import ROOT, load_config  # noqa: E402
from fininvest.ingest.loaders import SUPPORTED, load  # noqa: E402
from fininvest.ingest.pipeline import FORM_TO_TYPE, DocTypeClassifier, chunk_text  # noqa: E402


def source_files(raw: Path) -> list[Path]:
    files = [p for p in raw.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
             and not p.name.endswith(".meta.json") and p.name != "manifest.csv"]
    return sorted(files)


def train_doc_classifier(files, cfg, out):
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    rows = []
    for p in files:
        d = load(p)
        lab = FORM_TO_TYPE.get(d.meta.get("form"))
        if not lab or d.fmt == "json":
            continue
        for _, c in chunk_text(d.text, cfg["chunking"]["chunk_words"], cfg["chunking"]["overlap_words"])[:300]:
            rows.append((d.meta.get("ticker"), c, lab))
    tickers = sorted({r[0] for r in rows})
    y_true, y_pred = [], []
    for t in tickers:  # leave-one-company-out: never test on a company seen in training
        tr = [r for r in rows if r[0] != t]
        te = [r for r in rows if r[0] == t]
        if len({r[2] for r in tr}) < 2 or not te:
            continue
        clf = DocTypeClassifier().fit([r[1] for r in tr], [r[2] for r in tr])
        # document-level prediction = mean of chunk probabilities, per (company, label) document group
        for lab in sorted({r[2] for r in te}):
            chunks = [r[1] for r in te if r[2] == lab]
            pred, _, _ = clf.predict_doc(chunks)
            y_true.append(lab)
            y_pred.append(pred)
        P = clf.pipe.predict([r[1] for r in te])
        out.setdefault("chunk_level", []).append({"held_out": t, "chunk_acc": float(np.mean(P == np.array([r[2] for r in te])))})
    out["doc_level_accuracy"] = accuracy_score(y_true, y_pred) if y_true else None
    out["doc_level_macro_f1"] = f1_score(y_true, y_pred, average="macro") if y_true else None
    out["chunk_level_mean_acc"] = float(np.mean([c["chunk_acc"] for c in out.get("chunk_level", [])])) if out.get("chunk_level") else None
    out["report"] = classification_report(y_true, y_pred, output_dict=True, zero_division=0) if y_true else {}
    out["n_training_chunks"] = len(rows)
    final = DocTypeClassifier().fit([r[1] for r in rows], [r[2] for r in rows])
    final.save(Path(cfg["paths"]["index_dir"]) / "doctype_clf.pkl")
    print(f"[doctype] LOCO doc-level acc={out['doc_level_accuracy']} macroF1={out['doc_level_macro_f1']} "
          f"chunk-acc={out['chunk_level_mean_acc']}")


def make_demo_files(files, cfg):
    """Upload fixtures for the live demo (clearly synthetic derivatives of real filings)."""
    demo = ROOT / "data" / "demo_uploads"
    demo.mkdir(parents=True, exist_ok=True)
    pr = [p for p in files if "_8-K_earnings_" in p.name]
    if not pr:
        return []
    src = pr[0]
    text = src.read_text(encoding="utf-8")
    made = []
    # 1) near-duplicate: same release, small edits (re-formatted header, one sentence removed)
    sents = text.split("\n")
    nd = "REPOSTED COPY\n" + "\n".join(s for i, s in enumerate(sents) if i != 3)
    (demo / f"near_duplicate_{src.stem}.txt").write_text(nd, encoding="utf-8")
    made.append(f"near_duplicate_{src.stem}.txt")
    # 2) DOCX version of another release
    other = pr[-1]
    try:
        import docx

        d = docx.Document()
        for para in other.read_text(encoding="utf-8").split("\n\n")[:80]:
            if para.strip():
                d.add_paragraph(para.strip())
        d.save(demo / f"{other.stem}.docx")
        made.append(f"{other.stem}.docx")
    except Exception as e:
        print("docx demo skipped:", e)
    # 3) PDF version (rendered with matplotlib; text layer is extractable)
    try:
        import textwrap

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        lines = []
        for para in pr[len(pr) // 2].read_text(encoding="utf-8").split("\n"):
            lines += textwrap.wrap(para, 95) or [""]
        with PdfPages(demo / f"{pr[len(pr) // 2].stem}.pdf") as pdf:
            for i in range(0, min(len(lines), 600), 60):
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.text(0.06, 0.96, "\n".join(lines[i:i + 60]).replace("$", r"\$"), va="top", family="monospace",
                         fontsize=7.5, usetex=False)
                pdf.savefig(fig)
                plt.close(fig)
        made.append(f"{pr[len(pr) // 2].stem}.pdf")
    except Exception as e:
        print("pdf demo skipped:", e)
    # 4) CSV of analyst-style key metrics (taken from XBRL; one value deliberately altered and labelled)
    import csv
    import sqlite3

    con = sqlite3.connect(Path(cfg["paths"]["index_dir"]) / "kb.sqlite")
    rows = con.execute("SELECT ticker, metric, value, unit, period_label, fy, fq FROM facts WHERE source_kind='xbrl' "
                       "AND fq=0 AND metric IN ('revenue','net_income') GROUP BY ticker, metric, fy ORDER BY ticker, fy DESC").fetchall()
    with open(demo / "analyst_key_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ticker", "metric", "value", "unit", "period", "fy", "fq", "source", "scope"])
        for i, r in enumerate(rows[:24]):
            val = r[2] * (1.07 if i == 0 else 1.0)  # row 0 altered by +7% -> demo of a genuine contradiction
            w.writerow([r[0], r[1], round(val), r[3], r[4], r[5], r[6], "analyst sheet (demo, row 1 altered)", "GAAP consolidated"])
    made.append("analyst_key_metrics.csv")
    return made


def ingest_all(cfg, held_out=None, verbose=False):
    """Ingest every source file (except held_out) with the given config and build all indexes."""
    from fininvest.system import System

    files = source_files(Path(cfg["paths"]["raw_dir"]))
    sysm = System(cfg)
    reports = []
    for p in files:
        if p == held_out:
            continue
        r = sysm.ingestor.add_file(p)
        r.pop("new_chunks", None)
        reports.append(r)
        if verbose:
            print(f"[ingest] {p.name}: {r.get('status')} chunks={r.get('n_chunks')} facts={r.get('n_facts')} "
                  f"rels={r.get('n_relations')} type={r.get('doc_type')} pred={r.get('doc_type_pred')}({r.get('doc_type_conf')}) "
                  f"near_dups={r.get('near_duplicates')}")
    sysm.ingestor.save_state()
    sysm.engine.build(show_progress=verbose)
    sysm.ingest_reports = reports
    return sysm


def main():
    cfg = load_config()
    raw = Path(cfg["paths"]["raw_dir"])
    idx = Path(cfg["paths"]["index_dir"])
    res_dir = Path(cfg["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    for p in idx.glob("*"):
        if p.is_file():
            p.unlink()
    files = source_files(raw)
    if not files:
        print("No source files in data/raw - run task 2 (Download SEC dataset) first.")
        sys.exit(1)
    report = {"n_files": len(files), "formats": dict(Counter(p.suffix.lower() for p in files))}
    t = time.time()
    report["doc_classifier"] = {}
    train_doc_classifier(files, cfg, report["doc_classifier"])
    report["doc_classifier"]["seconds"] = round(time.time() - t, 1)

    # hold out one press release for the incremental-update test
    held = next((p for p in reversed(files) if "_8-K_earnings_" in p.name), None)
    t = time.time()
    sysm = ingest_all(cfg, held_out=held, verbose=True)
    ingest_reports = sysm.ingest_reports
    report["ingest_and_index_seconds"] = round(time.time() - t, 1)
    report["index_seconds"] = report["ingest_and_index_seconds"]

    # ---- incremental update test
    if held:
        t = time.time()
        rep = sysm.add_document(held)
        inc_s = time.time() - t
        q = "revenue for the quarter compared with a year ago"
        inc_scores = sysm.engine.inv.bm25_scores(q)
        from fininvest.retrieval.lexical import InvertedIndex

        full = InvertedIndex(cfg["retrieval"]["bm25_k1"], cfg["retrieval"]["bm25_b"])
        full.add_many([(c["chunk_id"], c["text"]) for c in sysm.store.all_indexed_chunks()])
        same_order = full.ids == sysm.engine.inv.ids
        max_diff = float(np.max(np.abs(full.bm25_scores(q) - inc_scores))) if same_order else None
        report["incremental_test"] = {"document": held.name, "seconds": round(inc_s, 2), "new_chunks": rep["new_chunks"],
                                      "bm25_max_abs_diff_vs_full_rebuild": max_diff, "same_id_order": same_order,
                                      "full_index_build_seconds": report["index_seconds"]}
        print(f"[incremental] added {held.name} in {inc_s:.1f}s; BM25 diff vs rebuild = {max_diff}")
    report["store"] = sysm.store.stats()
    report["near_duplicate_docs"] = [{"doc": r["doc_id"], "near": r.get("near_duplicates")} for r in ingest_reports if r.get("near_duplicates")]
    report["exact_duplicate_docs"] = [r["doc_id"] for r in ingest_reports if r.get("exact_duplicate_of")]
    report["documents"] = [{k: r.get(k) for k in ("doc_id", "title", "format", "doc_type", "doc_type_pred", "doc_type_conf",
                                                  "period", "n_chunks", "duplicate_chunks_skipped", "n_facts", "n_relations",
                                                  "n_entities")} for r in ingest_reports]
    report["relation_types"] = dict(Counter(r["rel"].split(":")[0] for r in sysm.store.q("SELECT rel FROM relations")))
    report["entity_labels"] = dict(Counter(r["label"] for r in sysm.store.q("SELECT label FROM entities")))
    report["demo_uploads"] = make_demo_files(files, cfg)
    (res_dir / "build_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report["store"], indent=2))
    print("BUILD OK ->", res_dir / "build_report.json")


if __name__ == "__main__":
    main()
