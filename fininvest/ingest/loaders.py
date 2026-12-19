"""Format-specific loaders. Every loader returns a `RawDocument` with plain text plus
optional structured facts (JSON/CSV sources) so that downstream stages are format-agnostic.

Supported: .htm/.html (SEC EDGAR filings incl. inline XBRL), .txt/.md, .json (SEC XBRL
company-facts API or generic JSON), .csv, .pdf, .docx
"""
from __future__ import annotations

import csv
import io
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from ..textutil import (COMPANIES, XBRL_TO_METRIC, fiscal_period_from_dates, find_companies, fmt_money,
                        metric_label, normalize_ws)


@dataclass
class RawDocument:
    path: str
    fmt: str
    title: str
    text: str
    meta: dict = field(default_factory=dict)
    facts: list[dict] = field(default_factory=list)  # structured facts (from JSON / CSV)


SUPPORTED = {".htm": "html", ".html": "html", ".txt": "txt", ".md": "txt", ".json": "json", ".csv": "csv",
             ".pdf": "pdf", ".docx": "docx"}


def load(path: str | Path, meta: dict | None = None) -> RawDocument:
    path = Path(path)
    fmt = SUPPORTED.get(path.suffix.lower())
    if fmt is None:
        raise ValueError(f"Unsupported format: {path.suffix}")
    meta = dict(meta or {})
    side = path.with_suffix(path.suffix + ".meta.json")  # optional provenance sidecar written by fetch script
    if side.exists():
        meta = {**json.loads(side.read_text(encoding="utf-8")), **meta}
    loader = {"html": load_html, "txt": load_txt, "json": load_json, "csv": load_csv, "pdf": load_pdf,
              "docx": load_docx}[fmt]
    doc = loader(path, meta)
    doc.meta.setdefault("format", fmt)
    if not doc.meta.get("ticker"):
        comps = find_companies(doc.text[:5000])
        if comps:
            doc.meta["ticker"] = comps[0]
    return doc


# ---------------------------------------------------------------- HTML
def load_html(path: Path, meta: dict) -> RawDocument:
    from bs4 import BeautifulSoup

    try:
        from bs4 import XMLParsedAsHTMLWarning

        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    except ImportError:
        pass
    raw = path.read_bytes()
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    # inline-XBRL header blocks are hidden machine-readable data, not prose
    for tag in soup.find_all(["ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()
    # tables -> pipe separated rows (keeps numbers next to their row labels)
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [normalize_ws(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c and c not in ("$", ")", "%")]
            if cells:
                rows.append(" | ".join(cells))
        table.replace_with(soup.new_string("\n" + "\n".join(rows) + "\n"))
    for br in soup.find_all(["br"]):
        br.replace_with("\n")
    for blk in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "tr"]):
        blk.insert_after("\n")
    text = soup.get_text("")
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    title = meta.get("title") or (soup.title.get_text(strip=True) if soup.title else path.stem)
    return RawDocument(str(path), "html", title, text, meta)


# ---------------------------------------------------------------- TXT
def load_txt(path: Path, meta: dict) -> RawDocument:
    text = path.read_text(encoding="utf-8", errors="replace")
    title = meta.get("title") or text.strip().split("\n", 1)[0][:120]
    return RawDocument(str(path), "txt", title, text.strip(), meta)


# ---------------------------------------------------------------- JSON
def load_json(path: Path, meta: dict) -> RawDocument:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "facts" in data and "entityName" in data:
        return _load_xbrl_companyfacts(path, data, meta)
    # generic JSON: flatten to "key path: value" lines
    lines = []

    def walk(o, pre=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{pre}.{k}" if pre else str(k))
        elif isinstance(o, list):
            for i, v in enumerate(o[:500]):
                walk(v, f"{pre}[{i}]")
        else:
            lines.append(f"{pre}: {o}")

    walk(data)
    return RawDocument(str(path), "json", meta.get("title") or path.stem, "\n".join(lines), meta)


def _load_xbrl_companyfacts(path: Path, data: dict, meta: dict) -> RawDocument:
    """SEC companyfacts JSON -> one natural-language statement per (metric, period, filing) +
    structured facts. Only annual/quarterly duration facts and instants from 10-K/10-Q are kept."""
    cik = str(data.get("cik", "")).zfill(10)
    ticker = meta.get("ticker") or next((t for t, c in COMPANIES.items() if c.cik == cik), None)
    name = data.get("entityName", ticker)
    facts, lines = [], []
    gaap = data.get("facts", {}).get("us-gaap", {})
    for tag, body in gaap.items():
        metric = XBRL_TO_METRIC.get(tag)
        if not metric:
            continue
        for unit, vals in body.get("units", {}).items():
            for v in vals:
                if v.get("form") not in ("10-K", "10-Q", "10-K/A", "10-Q/A"):
                    continue
                end, start = v.get("end"), v.get("start")
                if not end or end < "2019-01-01":
                    continue
                per = fiscal_period_from_dates(ticker, start, end)
                if per.fq == -1:
                    continue
                f = {
                    "ticker": ticker, "metric": metric, "value": float(v["val"]), "unit": unit,
                    "period_label": per.label, "fy": per.fy, "fq": per.fq, "start": start, "end": end,
                    "form": v.get("form"), "filed": v.get("filed"), "accn": v.get("accn"), "xbrl_tag": tag,
                    "scope": "GAAP consolidated", "quality": "clean",
                }
                facts.append(f)
    # one statement per fact, sorted for readability; duplicates across filings are kept on purpose
    facts.sort(key=lambda f: (f["metric"], f["end"], f["fq"], f["filed"]))
    for f in facts:
        span = f"for the period {f['start']} to {f['end']}" if f["start"] else f"as of {f['end']}"
        lines.append(
            f"{name} reported {metric_label(f['metric'])} ({f['xbrl_tag']}) of {fmt_money(f['value'], f['unit'])} "
            f"for {f['period_label']} ({span}), in its {f['form']} filed {f['filed']} (accession {f['accn']})."
        )
    meta = {**meta, "ticker": ticker, "doc_type": meta.get("doc_type", "structured_financial_data"),
            "company": name}
    return RawDocument(str(path), "json", meta.get("title") or f"{name} XBRL company facts", "\n".join(lines), meta,
                       facts)


# ---------------------------------------------------------------- CSV
def load_csv(path: Path, meta: dict) -> RawDocument:
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text)))
    lines, facts = [], []
    cols = [c.lower() for c in (rows[0].keys() if rows else [])]
    for r in rows:
        lines.append("; ".join(f"{k}: {v}" for k, v in r.items() if v not in (None, "")))
        low = {k.lower(): v for k, v in r.items()}
        if {"metric", "value"} <= set(cols):
            try:
                facts.append({"ticker": low.get("ticker") or meta.get("ticker"), "metric": low["metric"],
                              "value": float(str(low["value"]).replace(",", "")), "unit": low.get("unit", "USD"),
                              "period_label": low.get("period", ""), "fy": int(low["fy"]) if low.get("fy") else None,
                              "fq": int(low.get("fq") or 0), "start": low.get("start"), "end": low.get("end"),
                              "form": low.get("source", "csv"), "filed": low.get("filed"), "accn": None,
                              "xbrl_tag": None, "scope": low.get("scope", "unspecified")})
            except (ValueError, KeyError):
                pass
    return RawDocument(str(path), "csv", meta.get("title") or path.stem, "\n".join(lines), meta, facts)


# ---------------------------------------------------------------- PDF
def load_pdf(path: Path, meta: dict) -> RawDocument:
    pages = []
    try:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            for p in pdf.pages:
                pages.append(p.extract_text() or "")
    except Exception:
        from pypdf import PdfReader

        pages = [pg.extract_text() or "" for pg in PdfReader(str(path)).pages]
    text = "\n\n".join(pages)
    # repair hyphenated line breaks, then re-join visual line breaks inside sentences
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"(?<![.!?:|])[ \t]*\n(?!\n)(?=[a-z0-9($])", " ", text)
    title = meta.get("title") or (text.strip().split("\n", 1)[0][:120] if text.strip() else path.stem)
    return RawDocument(str(path), "pdf", title, text.strip(), meta)


# ---------------------------------------------------------------- DOCX
def load_docx(path: Path, meta: dict) -> RawDocument:
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells if c.text.strip()))
    title = meta.get("title") or (parts[0][:120] if parts else path.stem)
    return RawDocument(str(path), "docx", title, "\n".join(parts), meta)
