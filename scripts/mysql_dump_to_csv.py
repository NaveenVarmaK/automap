"""
scripts/mysql_dump_to_csv.py
============================
Convert a MySQL dump (CREATE TABLE + INSERT INTO ... VALUES (...),(...);) into one CSV per table, with a
header row taken from the CREATE TABLE column order. NULL becomes an empty cell. No database needed.

    python scripts/mysql_dump_to_csv.py <dump.sql> <out_dir> [--tables AGENCY ROUTES ...]
"""

from __future__ import annotations

import argparse
import csv
import os
import re

_CREATE = re.compile(r"CREATE TABLE `([^`]+)` \((.*?)\n\)", re.S)
_COLUMN = re.compile(r"^\s*`([^`]+)`\s", re.M)
_INSERT = re.compile(r"INSERT INTO `([^`]+)`(?:\s*\(([^)]*)\))?\s+VALUES\s+", re.I)
_ESCAPES = {"0": "\0", "b": "\b", "n": "\n", "r": "\r", "t": "\t", "Z": "\x1a", "\\": "\\", "'": "'", '"': '"'}


def _parse_values(text: str, i: int):
    """Yield row tuples from `(...),(...);` starting at text[i]; returns (rows, end_index)."""
    rows, row, n = [], None, len(text)
    while i < n:
        c = text[i]
        if c == "(":
            row, i = [], i + 1
            while True:
                while text[i] in " \n\t":
                    i += 1
                if text[i] == "'":
                    i += 1
                    buf = []
                    while True:
                        ch = text[i]
                        if ch == "\\":
                            buf.append(_ESCAPES.get(text[i + 1], text[i + 1]))
                            i += 2
                        elif ch == "'" and text[i + 1] == "'":
                            buf.append("'")
                            i += 2
                        elif ch == "'":
                            i += 1
                            break
                        else:
                            buf.append(ch)
                            i += 1
                    row.append("".join(buf))
                else:
                    j = i
                    while text[j] not in ",)":
                        j += 1
                    tok = text[i:j].strip()
                    row.append(None if tok.upper() == "NULL" else tok)
                    i = j
                while text[i] in " \n\t":
                    i += 1
                if text[i] == ",":
                    i += 1
                    continue
                if text[i] == ")":
                    i += 1
                    rows.append(row)
                    break
        elif c == ",":
            i += 1
        elif c == ";":
            return rows, i + 1
        else:
            i += 1
    return rows, i


def convert(dump: str, out_dir: str, tables: list[str] | None = None) -> dict[str, int]:
    with open(dump, encoding="utf-8", errors="replace") as f:
        text = f.read()
    columns = {name: _COLUMN.findall(body) for name, body in _CREATE.findall(text)}
    data: dict[str, list] = {}
    for m in _INSERT.finditer(text):
        table = m.group(1)
        if tables and table not in tables:
            continue
        cols = [c.strip().strip("`") for c in m.group(2).split(",")] if m.group(2) else columns.get(table)
        rows, _ = _parse_values(text, m.end())
        data.setdefault(table, [cols, []])[1].extend(rows)
    os.makedirs(out_dir, exist_ok=True)
    counts = {}
    for table, (cols, rows) in data.items():
        if not cols:
            raise ValueError(f"no column list for table {table}")
        bad = [r for r in rows if len(r) != len(cols)]
        if bad:
            raise ValueError(f"{table}: {len(bad)} row(s) with {len(bad[0])} values for {len(cols)} columns")
        with open(os.path.join(out_dir, f"{table}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows([["" if v is None else v for v in r] for r in rows])
        counts[table] = len(rows)
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dump")
    ap.add_argument("out_dir")
    ap.add_argument("--tables", nargs="*")
    a = ap.parse_args()
    for t, n in sorted(convert(a.dump, a.out_dir, a.tables).items()):
        print(f"  {t:15s} {n:8d} rows")
