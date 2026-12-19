"""SQLite metadata store: documents, chunks, structured facts, relations, entities."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY, path TEXT, fmt TEXT, title TEXT, ticker TEXT, company TEXT,
  doc_type TEXT, doc_type_pred TEXT, doc_type_conf REAL, form TEXT, filing_date TEXT,
  period_fy INTEGER, period_fq INTEGER, source_url TEXT, sha256 TEXT, exact_dup_of TEXT,
  near_dup_of TEXT, near_dup_sim REAL, n_chunks INTEGER, n_words INTEGER, added_at TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY, doc_id TEXT, idx INTEGER, text TEXT, section TEXT, ticker TEXT,
  periods_json TEXT, metrics_json TEXT, dup_of TEXT, indexed INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS facts (
  fact_id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, chunk_id TEXT, ticker TEXT, metric TEXT,
  value REAL, unit TEXT, period_label TEXT, fy INTEGER, fq INTEGER, start TEXT, end TEXT, form TEXT,
  filed TEXT, accn TEXT, xbrl_tag TEXT, scope TEXT, sentence TEXT, source_kind TEXT, quality TEXT);
CREATE TABLE IF NOT EXISTS relations (
  rel_id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, chunk_id TEXT, subj TEXT, rel TEXT, obj TEXT,
  date TEXT, sentence TEXT);
CREATE TABLE IF NOT EXISTS entities (doc_id TEXT, chunk_id TEXT, label TEXT, text TEXT, norm TEXT);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS ix_facts_q ON facts(ticker, metric, fy, fq);
CREATE INDEX IF NOT EXISTS ix_rel ON relations(subj, rel, obj);
CREATE INDEX IF NOT EXISTS ix_ent ON entities(norm);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.con = sqlite3.connect(self.path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)

    # ------------------------------------------------------------ writes
    def add_document(self, row: dict):
        cols = ",".join(row)
        self.con.execute(f"INSERT OR REPLACE INTO documents ({cols}) VALUES ({','.join('?' * len(row))})",
                         list(row.values()))

    def add_chunks(self, rows: list[dict]):
        if rows:
            cols = list(rows[0])
            self.con.executemany(f"INSERT OR REPLACE INTO chunks ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                                 [[r[c] for c in cols] for r in rows])

    def add_facts(self, rows: list[dict]):
        cols = ["doc_id", "chunk_id", "ticker", "metric", "value", "unit", "period_label", "fy", "fq", "start", "end",
                "form", "filed", "accn", "xbrl_tag", "scope", "sentence", "source_kind", "quality"]
        self.con.executemany(f"INSERT INTO facts ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                             [[r.get(c) for c in cols] for r in rows])

    def add_relations(self, rows: list[dict]):
        cols = ["doc_id", "chunk_id", "subj", "rel", "obj", "date", "sentence"]
        self.con.executemany(f"INSERT INTO relations ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                             [[r.get(c) for c in cols] for r in rows])

    def add_entities(self, rows: list[dict]):
        self.con.executemany("INSERT INTO entities VALUES (?,?,?,?,?)",
                             [[r["doc_id"], r["chunk_id"], r["label"], r["text"], r["norm"]] for r in rows])

    def commit(self):
        self.con.commit()

    # ------------------------------------------------------------ reads
    def q(self, sql: str, args=()) -> list[dict]:
        return [dict(r) for r in self.con.execute(sql, args).fetchall()]

    def doc(self, doc_id: str) -> dict | None:
        r = self.q("SELECT * FROM documents WHERE doc_id=?", (doc_id,))
        return r[0] if r else None

    def chunk(self, chunk_id: str) -> dict | None:
        r = self.q("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,))
        return r[0] if r else None

    def chunks_by_ids(self, ids: list[str]) -> dict[str, dict]:
        out = {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for r in self.q(f"SELECT * FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})", part):
                out[r["chunk_id"]] = r
        return out

    def all_indexed_chunks(self) -> list[dict]:
        return self.q("SELECT chunk_id, doc_id, text, ticker, periods_json FROM chunks WHERE indexed=1 ORDER BY rowid")

    def documents(self) -> list[dict]:
        return self.q("SELECT doc_id,title,fmt,ticker,doc_type,doc_type_pred,doc_type_conf,form,filing_date,period_fy,"
                      "period_fq,exact_dup_of,near_dup_of,near_dup_sim,n_chunks,n_words,source_url,added_at FROM documents "
                      "ORDER BY added_at")

    def facts(self, ticker=None, metric=None, fy=None, fq=None, chunk_ids=None) -> list[dict]:
        sql, args = "SELECT * FROM facts WHERE 1=1", []
        for col, val in (("ticker", ticker), ("metric", metric), ("fy", fy), ("fq", fq)):
            if val is not None:
                sql += f" AND {col}=?"
                args.append(val)
        if chunk_ids is not None:
            if not chunk_ids:
                return []
            sql += f" AND chunk_id IN ({','.join('?' * len(chunk_ids))})"
            args += list(chunk_ids)
        return self.q(sql, args)

    def relations(self, subj=None, rel=None, obj=None) -> list[dict]:
        sql, args = "SELECT * FROM relations WHERE 1=1", []
        if subj:
            sql += " AND lower(subj) LIKE ?"
            args.append(f"%{subj.lower()}%")
        if rel:
            sql += " AND rel LIKE ?"
            args.append(f"{rel}%")
        if obj:
            sql += " AND lower(obj) LIKE ?"
            args.append(f"%{obj.lower()}%")
        return self.q(sql, args)

    def stats(self) -> dict:
        one = lambda s: self.con.execute(s).fetchone()[0]
        return {
            "documents": one("SELECT count(*) FROM documents"),
            "chunks": one("SELECT count(*) FROM chunks WHERE indexed=1"),
            "duplicate_chunks_skipped": one("SELECT count(*) FROM chunks WHERE indexed=0"),
            "facts": one("SELECT count(*) FROM facts"),
            "relations": one("SELECT count(*) FROM relations"),
            "entities": one("SELECT count(*) FROM entities"),
            "by_format": dict(self.con.execute("SELECT fmt, count(*) FROM documents GROUP BY fmt").fetchall()),
            "by_type": dict(self.con.execute("SELECT doc_type, count(*) FROM documents GROUP BY doc_type").fetchall()),
        }


def to_json(o) -> str:
    return json.dumps(o, default=str)
