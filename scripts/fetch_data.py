"""Download the evaluation corpus from SEC EDGAR (U.S. public-domain government data).

For each tracked company:
  * latest 10-K annual report            (HTML primary document)
  * latest 10-Q quarterly report         (HTML primary document)
  * 2 latest earnings press releases     (8-K Item 2.02, exhibit 99.1; stored as plain TXT)
  * XBRL "company facts"                 (JSON API: every tagged financial value ever filed)

Provenance (URL, accession number, dates, SHA-256, retrieval time) is written next to every
file (<file>.meta.json) and to data/raw/manifest.csv. SEC fair-access rules: declared
User-Agent (config.yaml -> sec.user_agent) and <= 10 requests/second (we use ~4/s).

Usage:  python scripts/fetch_data.py [--tickers MSFT NVDA ...]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fininvest.config import load_config  # noqa: E402
from fininvest.textutil import COMPANIES  # noqa: E402

cfg = load_config()
RAW = Path(cfg["paths"]["raw_dir"])
S = requests.Session()
S.headers.update({"User-Agent": cfg["sec"]["user_agent"], "Accept-Encoding": "gzip, deflate"})


def get(url: str, retries: int = 3) -> requests.Response:
    for i in range(retries):
        time.sleep(0.25)
        try:
            r = S.get(url, timeout=60)
            if r.status_code == 200:
                return r
            print(f"   HTTP {r.status_code} for {url}")
        except requests.RequestException as e:
            print(f"   error {e} for {url}")
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed: {url}")


def save(path: Path, content: bytes, meta: dict, manifest: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    meta = {**meta, "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content),
            "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    Path(str(path) + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    manifest.append({"file": str(path.relative_to(RAW)), **{k: meta.get(k) for k in
                     ("ticker", "form", "filing_date", "report_date", "accession", "source_url", "sha256", "bytes",
                      "retrieved_at")}})
    print(f"   saved {path.relative_to(RAW)} ({len(content) / 1024:.0f} KB)")


def html_to_text(html: bytes) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [re.sub(r"\s+", " ", td.get_text(" ")).strip() for td in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c and c not in ("$", ")", "%")]
            if cells:
                rows.append(" | ".join(cells))
        table.replace_with(soup.new_string("\n" + "\n".join(rows) + "\n"))
    for blk in soup.find_all(["p", "div", "br", "li", "h1", "h2", "h3"]):
        blk.insert_after("\n")
    text = soup.get_text("")
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def recent_filings(sub: dict) -> list[dict]:
    r = sub["filings"]["recent"]
    keys = list(r.keys())
    return [{k: r[k][i] for k in keys} for i in range(len(r["form"]))]


def fetch_company(ticker: str, manifest: list):
    c = COMPANIES[ticker]
    cik_int = int(c.cik)
    print(f"== {ticker} ({c.name})")
    sub = get(f"https://data.sec.gov/submissions/CIK{c.cik}.json").json()
    filings = recent_filings(sub)
    base = RAW / ticker
    # ---- 10-K and 10-Q primary documents
    for form, n in (("10-K", 1), ("10-Q", 1)):
        picks = [f for f in filings if f["form"] == form][:n]
        for f in picks:
            acc = f["accessionNumber"].replace("-", "")
            url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc}/{f['primaryDocument']}"
            fname = base / f"{ticker}_{form}_{f['reportDate']}.htm"
            if fname.exists():
                print(f"   exists {fname.name}")
                continue
            meta = {"ticker": ticker, "company": c.name, "form": form, "filing_date": f["filingDate"],
                    "report_date": f["reportDate"], "accession": f["accessionNumber"], "source_url": url,
                    "title": f"{c.name} {form} for period ending {f['reportDate']}"}
            save(fname, get(url).content, meta, manifest)
    # ---- earnings press releases: 8-K with Item 2.02, exhibit 99.1
    eight_ks = [f for f in filings if f["form"] == "8-K" and "2.02" in str(f.get("items", ""))][:2]
    for f in eight_ks:
        acc = f["accessionNumber"].replace("-", "")
        fname = base / f"{ticker}_8-K_earnings_{f['filingDate']}.txt"
        if fname.exists():
            print(f"   exists {fname.name}")
            continue
        idx = get(f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc}/index.json").json()
        items = idx.get("directory", {}).get("item", [])
        ex = [i["name"] for i in items if re.search(r"ex[-_]?99[-_.]?1|ex991|exhibit991|ex99\.htm|pressrelease", i["name"], re.I)
              and i["name"].lower().endswith((".htm", ".html", ".txt"))]
        if not ex:
            ex = [i["name"] for i in items if re.search(r"99|pr\.htm|press|release", i["name"], re.I) and i["name"].lower().endswith((".htm", ".html"))]
        if not ex:  # fallback: largest HTML document that is not the 8-K cover document itself
            cands = [i for i in items if i["name"].lower().endswith((".htm", ".html")) and i["name"] != f.get("primaryDocument")
                     and not i["name"].endswith("-index.htm") and not i["name"].lower().startswith("r")]
            cands.sort(key=lambda i: -int(i.get("size") or 0))
            ex = [c["name"] for c in cands[:1]]
        if not ex:
            print(f"   no exhibit 99.1 found in {acc}")
            continue
        url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc}/{ex[0]}"
        content = get(url).content
        text = html_to_text(content) if ex[0].lower().endswith(("htm", "html")) else content.decode("utf-8", "replace")
        meta = {"ticker": ticker, "company": c.name, "form": "8-K", "doc_type": "earnings_release",
                "filing_date": f["filingDate"], "report_date": f["reportDate"], "accession": f["accessionNumber"],
                "source_url": url, "title": f"{c.name} earnings press release (8-K Ex.99.1) filed {f['filingDate']}",
                "note": "Exhibit 99.1 HTML converted to plain text at acquisition time (tables kept as pipe-separated rows)."}
        save(fname, text.encode("utf-8"), meta, manifest)
    # ---- XBRL company facts (structured JSON)
    fname = base / f"{ticker}_companyfacts.json"
    if not fname.exists():
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c.cik}.json"
        meta = {"ticker": ticker, "company": c.name, "form": "XBRL-companyfacts", "doc_type": "structured_financial_data",
                "source_url": url, "title": f"{c.name} XBRL company facts (SEC API)"}
        save(fname, get(url).content, meta, manifest)
    else:
        print(f"   exists {fname.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", default=cfg["sec"]["companies"])
    args = ap.parse_args()
    manifest: list[dict] = []
    t0 = time.time()
    for t in args.tickers:
        try:
            fetch_company(t, manifest)
        except Exception as e:  # keep going: one failing company must not stop the corpus build
            print(f"!! {t} failed: {e}")
    mpath = RAW / "manifest.csv"
    old = []
    if mpath.exists():
        with open(mpath, newline="", encoding="utf-8") as fh:
            old = list(csv.DictReader(fh))
    rows = {r["file"]: r for r in old + manifest}
    if rows:
        with open(mpath, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(next(iter(rows.values())).keys()))
            w.writeheader()
            w.writerows(rows.values())
    n = sum(1 for p in RAW.rglob("*") if p.is_file() and not p.name.endswith(".meta.json") and p.name != "manifest.csv")
    print(f"DONE: {n} source files in {RAW} ({time.time() - t0:.0f}s). Manifest: {mpath}")


if __name__ == "__main__":
    main()
