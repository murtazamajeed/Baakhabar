"""SQLite history of every analysis (file and live)."""

import csv
import json
import sqlite3
import threading
import time
from pathlib import Path

from .config import HISTORY_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    source      TEXT NOT NULL,          -- file | live (older versions: batch)
    path        TEXT,
    category    TEXT,
    confidence  REAL,
    top_json    TEXT,                   -- [[category, probability], ...]
    duration    REAL,
    filters     TEXT,
    note        TEXT
);
CREATE INDEX IF NOT EXISTS idx_analyses_ts ON analyses(ts);
"""
COLUMNS = ["id", "ts", "source", "path", "category", "confidence",
           "top_json", "duration", "filters", "note"]


class History:
    def __init__(self, db_path=HISTORY_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.executescript(SCHEMA)

    def _connect(self):
        return sqlite3.connect(str(self.db_path), timeout=10)

    def add(self, source, category, confidence, top=None, path=None,
            duration=None, filters=None, note=None, ts=None):
        row = (ts or time.strftime("%Y-%m-%d %H:%M:%S"), source,
               str(path) if path else None, category,
               None if confidence is None else float(confidence),
               json.dumps([[c, round(float(p), 5)] for c, p in (top or [])]),
               duration, json.dumps(filters or {}), note)
        with self._lock, self._connect() as con:
            cur = con.execute(
                "INSERT INTO analyses (ts, source, path, category, "
                "confidence, top_json, duration, filters, note) "
                "VALUES (?,?,?,?,?,?,?,?,?)", row)
            return cur.lastrowid

    def list(self, search="", source=None, limit=500, since=None):
        sql = "SELECT * FROM analyses WHERE 1=1"
        args = []
        if source:
            sql += " AND source = ?"
            args.append(source)
        if since:
            sql += " AND ts >= ?"
            args.append(since)
        if search:
            sql += " AND (category LIKE ? OR path LIKE ? OR note LIKE ?)"
            like = f"%{search}%"
            args += [like, like, like]
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._lock, self._connect() as con:
            rows = con.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = dict(zip(COLUMNS, r))
            try:
                d["top"] = [tuple(x) for x in json.loads(d["top_json"] or "[]")]
            except ValueError:
                d["top"] = []
            out.append(d)
        return out

    def get(self, row_id):
        with self._lock, self._connect() as con:
            r = con.execute("SELECT * FROM analyses WHERE id = ?",
                            (row_id,)).fetchone()
        if not r:
            return None
        d = dict(zip(COLUMNS, r))
        d["top"] = [tuple(x) for x in json.loads(d["top_json"] or "[]")]
        return d

    def delete(self, ids):
        ids = [int(i) for i in ids]
        if not ids:
            return 0
        with self._lock, self._connect() as con:
            cur = con.execute(
                f"DELETE FROM analyses WHERE id IN "
                f"({','.join('?' * len(ids))})", ids)
            return cur.rowcount

    def clear(self):
        with self._lock, self._connect() as con:
            con.execute("DELETE FROM analyses")

    def count(self, source=None, since=None, category=None):
        sql, args = "SELECT COUNT(*) FROM analyses WHERE 1=1", []
        if category:
            sql += " AND category = ?"
            args.append(category)
        if source:
            sql += " AND source = ?"
            args.append(source)
        if since:
            sql += " AND ts >= ?"
            args.append(since)
        with self._lock, self._connect() as con:
            return con.execute(sql, args).fetchone()[0]

    def top_categories(self, limit=5, since=None):
        sql = ("SELECT category, COUNT(*) n FROM analyses "
               "WHERE category IS NOT NULL")
        args = []
        if since:
            sql += " AND ts >= ?"
            args.append(since)
        sql += " GROUP BY category ORDER BY n DESC LIMIT ?"
        args.append(limit)
        with self._lock, self._connect() as con:
            return con.execute(sql, args).fetchall()

    def export_csv(self, path, rows=None):
        rows = self.list(limit=100000) if rows is None else rows
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "time", "source", "file", "category",
                        "confidence", "top3", "duration_s", "note"])
            for r in rows:
                top3 = "; ".join(f"{c} {p:.1%}" for c, p in r["top"][:3])
                w.writerow([r["id"], r["ts"], r["source"], r["path"] or "",
                            r["category"] or "",
                            "" if r["confidence"] is None
                            else f"{r['confidence']:.4f}",
                            top3, "" if r["duration"] is None
                            else f"{r['duration']:.2f}", r["note"] or ""])
        return len(rows)
