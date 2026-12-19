"""Document processing pipeline: load -> dedup -> classify -> chunk -> extract -> store.

Incremental by design: `add_file` processes one document and returns the new chunk rows; the
retrieval engine then appends them to each index without rebuilding (see retrieval/engine.py).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pickle
import re
from pathlib import Path

import numpy as np

from ..store import Store, to_json
from ..textutil import (COMPANIES, Period, find_companies, find_metrics, fiscal_period_from_dates, parse_dates,
                        parse_periods, split_sentences)
from .dedup import MinHashLSH, sha256
from .extract import extract_entities, extract_numeric_facts, extract_relations
from .loaders import RawDocument, load

FORM_TO_TYPE = {"10-K": "annual_report", "10-K/A": "annual_report", "10-Q": "quarterly_report",
                "10-Q/A": "quarterly_report", "8-K": "earnings_release", "EX-99.1": "earnings_release",
                "news": "news_article"}
_SECTION_RE = re.compile(r"^\s*(item\s+\d+[a-z]?\.?.{0,80}|part\s+[iv]+\b.{0,60})$", re.I)


# ------------------------------------------------------------------ chunking
def chunk_text(text: str, chunk_words: int = 180, overlap_words: int = 30) -> list[tuple[str, str]]:
    """Sentence-aware sliding window. Table rows (pipe-separated lines) are kept whole.
    Returns (section_heading, chunk_text) pairs."""
    units: list[tuple[str, str]] = []  # (section, unit)
    section = ""
    for para in re.split(r"\n\s*\n|\n(?=[^\n]*\|)", text):
        para = para.strip()
        if not para:
            continue
        first = para.split("\n", 1)[0]
        if _SECTION_RE.match(first) and len(first) < 120:
            section = re.sub(r"\s+", " ", first.strip())
        if "|" in para:
            units.extend((section, ln.strip()) for ln in para.split("\n") if ln.strip())
        else:
            units.extend((section, s) for s in split_sentences(para))
    chunks, cur, cur_words, cur_sec = [], [], 0, ""
    for sec, u in units:
        w = len(u.split())
        if w > chunk_words * 2:  # very long unit: hard split
            words = u.split()
            for i in range(0, len(words), chunk_words):
                chunks.append((sec, " ".join(words[i:i + chunk_words])))
            continue
        if cur_words + w > chunk_words and cur:
            chunks.append((cur_sec, "\n".join(cur)))
            # overlap: carry trailing units up to overlap_words
            carry, cw = [], 0
            for prev in reversed(cur):
                pw = len(prev.split())
                if cw + pw > overlap_words:
                    break
                carry.insert(0, prev)
                cw += pw
            cur, cur_words = carry, cw
        if not cur:
            cur_sec = sec
        cur.append(u)
        cur_words += w
    if cur:
        chunks.append((cur_sec, "\n".join(cur)))
    return [(s, c) for s, c in chunks if len(c.split()) >= 8]


def chunk_lines(lines: list[str], chunk_words: int) -> list[tuple[list[int], str]]:
    """For structured sources: group whole statement lines; returns (line indices, text)."""
    out, cur, idxs, n = [], [], [], 0
    for i, ln in enumerate(lines):
        w = len(ln.split())
        if n + w > chunk_words and cur:
            out.append((idxs, "\n".join(cur)))
            cur, idxs, n = [], [], 0
        cur.append(ln)
        idxs.append(i)
        n += w
    if cur:
        out.append((idxs, "\n".join(cur)))
    return out


# ------------------------------------------------------------------ doc classifier
class DocTypeClassifier:
    """TF-IDF (word 1-2 grams, sublinear tf) + multinomial logistic regression over chunks;
    a document's label is the mean of its chunk probabilities. Weakly supervised: training
    labels come from EDGAR form types (10-K/10-Q/8-K), so no manual labelling is needed.
    Structured inputs (JSON/CSV) are typed by rule."""

    def __init__(self):
        self.pipe = None

    def fit(self, texts: list[str], labels: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        self.pipe = make_pipeline(
            TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=60000,
                            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b"),
            LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"),
        )
        self.pipe.fit(texts, labels)
        return self

    def predict_doc(self, chunk_texts: list[str]) -> tuple[str, float, dict]:
        if self.pipe is None or not chunk_texts:
            return "unknown", 0.0, {}
        sample = chunk_texts[:40]
        P = self.pipe.predict_proba(sample).mean(axis=0)
        classes = list(self.pipe.classes_)
        i = int(np.argmax(P))
        return classes[i], float(P[i]), {c: round(float(p), 3) for c, p in zip(classes, P)}

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self.pipe, fh)

    @classmethod
    def load(cls, path):
        obj = cls()
        if Path(path).exists():
            with open(path, "rb") as fh:
                obj.pipe = pickle.load(fh)
        return obj


# ------------------------------------------------------------------ ingestor
class Ingestor:
    def __init__(self, store: Store, cfg: dict):
        self.store, self.cfg = store, cfg
        self.index_dir = Path(cfg["paths"]["index_dir"])
        d = cfg["dedup"]
        self.lsh_path = self.index_dir / "minhash_lsh.pkl"
        if self.lsh_path.exists():
            with open(self.lsh_path, "rb") as fh:
                self.lsh = pickle.load(fh)
        else:
            self.lsh = MinHashLSH(d["num_perm"], d["bands"], d["shingle_size"])
        self.doc_clf = DocTypeClassifier.load(self.index_dir / "doctype_clf.pkl")
        self.chunk_hashes = {r["h"]: r["chunk_id"] for r in self.store.q(
            "SELECT substr(dup_of,1,0)||chunk_id AS chunk_id, '' AS h FROM chunks WHERE 0")}  # filled lazily
        self._load_chunk_hashes()

    def _load_chunk_hashes(self):
        self.chunk_hashes = {}
        for r in self.store.q("SELECT chunk_id, text FROM chunks WHERE indexed=1"):
            self.chunk_hashes[sha256(r["text"])] = r["chunk_id"]

    def save_state(self):
        with open(self.lsh_path, "wb") as fh:
            pickle.dump(self.lsh, fh)

    @staticmethod
    def _doc_id(path: str, text: str) -> str:
        return Path(path).stem[:40].replace(" ", "_") + "-" + hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()[:8]

    def _doc_period(self, raw: RawDocument, doc_type: str) -> Period | None:
        m, t = raw.meta, raw.meta.get("ticker")
        rd = m.get("report_date") or m.get("period_end")
        try:
            if doc_type == "annual_report" and rd:
                return fiscal_period_from_dates(t, (dt.date.fromisoformat(rd) - dt.timedelta(days=364)).isoformat(), rd)
            if doc_type == "quarterly_report" and rd:
                return fiscal_period_from_dates(t, (dt.date.fromisoformat(rd) - dt.timedelta(days=91)).isoformat(), rd)
            if doc_type == "earnings_release":
                # the release covers the quarter that ENDED on the latest date mentioned in its opening
                # ("...for the quarter ended October 25, 2026") shortly before the filing date
                head = raw.text[:4000]
                fd = m.get("filing_date")
                explicit = [p for p in parse_periods(head[:1500]) if p.fy and p.fq]
                if explicit:  # "Third Quarter Fiscal 2027", "first quarter of fiscal year 2024"
                    return explicit[0]
                ended = [m_.end() for m_ in re.finditer(r"\b(?:ended|ending)\s+(?:on\s+)?", head, re.I)]
                window = (dt.date.fromisoformat(fd) - dt.timedelta(days=120)).isoformat() if fd else "0000"
                dates = sorted(d for pos in ended for d in parse_dates(head[pos:pos + 25]) if not fd or window <= d < fd)
                if dates:  # "...for the quarter ended September 30, 2026"
                    end = dates[-1]
                    return fiscal_period_from_dates(t, (dt.date.fromisoformat(end) - dt.timedelta(days=91)).isoformat(), end)
                if fd:  # typical reporting lag of ~5 weeks
                    end = dt.date.fromisoformat(fd) - dt.timedelta(days=35)
                    return fiscal_period_from_dates(t, (end - dt.timedelta(days=91)).isoformat(), end.isoformat())
                pers = [p for p in parse_periods(head) if p.fy]
                if pers:
                    return pers[0]
        except ValueError:
            pass
        pers = [p for p in parse_periods(raw.text[:2000]) if p.fy]
        return pers[0] if pers else None

    def add_file(self, path: str | Path, meta: dict | None = None) -> dict:
        raw = load(path, meta)
        return self.add_raw(raw)

    def add_raw(self, raw: RawDocument) -> dict:
        cfg = self.cfg
        text = raw.text
        doc_id = raw.meta.get("doc_id") or self._doc_id(raw.path, text)
        report = {"doc_id": doc_id, "title": raw.title, "format": raw.fmt, "new_chunks": []}
        if self.store.doc(doc_id):
            report["status"] = "already indexed"
            return report
        h = sha256(text)
        exact = self.store.q("SELECT doc_id FROM documents WHERE sha256=?", (h,))
        sig = self.lsh.signature(text)
        near = self.lsh.query(sig, cfg["dedup"]["near_dup_threshold"]) if not exact else []
        ticker = raw.meta.get("ticker")
        # ---------------- chunk
        cw, ow = cfg["chunking"]["chunk_words"], cfg["chunking"]["overlap_words"]
        if raw.facts and raw.fmt in ("json",):
            lines = text.split("\n")
            grouped = chunk_lines(lines, cw)
            chunks = [("XBRL facts", t) for _, t in grouped]
            line_to_chunk = {li: ci for ci, (idxs, _) in enumerate(grouped) for li in idxs}
        else:
            chunks = chunk_text(text, cw, ow)
            line_to_chunk = None
        # ---------------- classify
        form = raw.meta.get("form")
        if raw.fmt == "json" and raw.facts:
            pred, conf, probs = "structured_financial_data", 1.0, {}
        elif raw.fmt == "csv":
            pred, conf, probs = "tabular_data", 1.0, {}
        else:
            pred, conf, probs = self.doc_clf.predict_doc([c for _, c in chunks])
            if conf < 0.45:
                pred = "other"
        doc_type = FORM_TO_TYPE.get(form, None) or raw.meta.get("doc_type") or pred
        period = self._doc_period(raw, doc_type)
        report.update({"doc_type": doc_type, "doc_type_pred": pred, "doc_type_conf": round(conf, 3),
                       "doc_type_probs": probs, "ticker": ticker,
                       "period": period.label if period else None,
                       "exact_duplicate_of": exact[0]["doc_id"] if exact else None,
                       "near_duplicates": [{"doc_id": k, "est_jaccard": round(s, 3)} for k, s in near[:5]]})
        # ---------------- store document
        self.store.add_document({
            "doc_id": doc_id, "path": raw.path, "fmt": raw.fmt, "title": raw.title, "ticker": ticker,
            "company": COMPANIES[ticker].name if ticker in COMPANIES else raw.meta.get("company"),
            "doc_type": doc_type, "doc_type_pred": pred, "doc_type_conf": conf, "form": form,
            "filing_date": raw.meta.get("filing_date"), "period_fy": period.fy if period else None,
            "period_fq": period.fq if period else None, "source_url": raw.meta.get("source_url"), "sha256": h,
            "exact_dup_of": exact[0]["doc_id"] if exact else None, "near_dup_of": near[0][0] if near else None,
            "near_dup_sim": near[0][1] if near else None, "n_chunks": len(chunks), "n_words": len(text.split()),
            "added_at": dt.datetime.now().isoformat(timespec="seconds"), "meta_json": to_json(raw.meta)})
        if exact:
            report["status"] = "exact duplicate - not indexed"
            self.store.commit()
            return report
        self.lsh.add(doc_id, sig)
        # ---------------- chunks + extraction
        chunk_rows, fact_rows, rel_rows, ent_rows = [], [], [], []
        dup_chunks = 0
        for i, (sec, ctext) in enumerate(chunks):
            cid = f"{doc_id}::{i:04d}"
            ch = sha256(ctext)
            dup_of = self.chunk_hashes.get(ch)
            pers = parse_periods(ctext, default_fy=period.fy if period else None)
            if period and period not in pers:
                pers.append(period)
            row = {"chunk_id": cid, "doc_id": doc_id, "idx": i, "text": ctext, "section": sec,
                   "ticker": ticker or (find_companies(ctext)[:1] or [None])[0],
                   "periods_json": json.dumps([[p.fy, p.fq] for p in pers if p.fy][:12]),
                   "metrics_json": json.dumps(find_metrics(ctext)), "dup_of": dup_of,
                   "indexed": 0 if dup_of else 1}
            chunk_rows.append(row)
            if dup_of:
                dup_chunks += 1
                continue
            self.chunk_hashes[ch] = cid
            if raw.fmt != "json":
                for e in extract_entities(ctext):
                    ent_rows.append({"doc_id": doc_id, "chunk_id": cid, "label": e.label, "text": e.text, "norm": e.norm})
                for r in extract_relations(ctext, ticker):
                    rel_rows.append({"doc_id": doc_id, "chunk_id": cid, "subj": r.subj, "rel": r.rel, "obj": r.obj,
                                     "date": r.date, "sentence": r.sentence})
                for f in extract_numeric_facts(ctext, ticker, period):
                    f.update({"doc_id": doc_id, "chunk_id": cid, "source_kind": "text",
                              "form": form or doc_type, "filed": raw.meta.get("filing_date")})
                    fact_rows.append(f)
        if raw.facts:
            lines = text.split("\n")
            for li, f in enumerate(raw.facts):
                ci = line_to_chunk.get(li) if line_to_chunk else None
                cid = f"{doc_id}::{ci:04d}" if ci is not None else None
                fact_rows.append({**f, "doc_id": doc_id, "chunk_id": cid,
                                  "sentence": lines[li] if li < len(lines) else None,
                                  "source_kind": "xbrl" if raw.fmt == "json" else raw.fmt})
        self.store.add_chunks(chunk_rows)
        self.store.add_facts(fact_rows)
        self.store.add_relations(rel_rows)
        self.store.add_entities(ent_rows)
        self.store.commit()
        report.update({"status": "indexed", "n_chunks": len(chunk_rows), "duplicate_chunks_skipped": dup_chunks,
                       "n_facts": len(fact_rows), "n_relations": len(rel_rows), "n_entities": len(ent_rows),
                       "relations_sample": [f"{r['subj']} —{r['rel']}→ {r['obj']}" for r in rel_rows[:8]],
                       "new_chunks": [r for r in chunk_rows if r["indexed"]]})
        return report
