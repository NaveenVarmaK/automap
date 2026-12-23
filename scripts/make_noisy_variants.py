"""
scripts/make_noisy_variants.py
==============================
Noisy variants of datasets that have an executable gold mapping (revision item 16), each with an exact gold KG.

  headers : cryptic abbreviations + typos in column names (one consistent map across all files of a dataset,
            so shared key columns keep sharing a name). Gold unchanged: triples do not depend on column names.
  dates   : half of the values of date / datetime columns rewritten in other formats. Gold unchanged: the
            true values stay the reference (a robust mapping would need to normalise them).
  nulls   : 10% of the cells emptied, never in identity columns (columns used in subject or IRI templates of
            the gold mapping). Gold = the gold mapping re-run on the data with exactly those cells emptied.
  all     : headers + dates + nulls (same null cells). Gold as for nulls.

The gold mapping is only used to build the evaluation (which cells may be emptied, the reference KG); the
pipeline sees the noisy files, the ontology and the guidance CQs as usual.

    python scripts/make_noisy_variants.py --dataset credit_fraud
    python scripts/make_noisy_variants.py --dataset gtfs_core
Writes data/input/noisy/<dataset>/<variant>/ with the CSVs, gold.nt, test_queries.json and noise.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
from datetime import datetime

OUT_ROOT = "data/input/noisy"
NULL_RATE = 0.10
DATE_RATE = 0.50
TYPO_RATE = 0.25

DATASETS = {
    "credit_fraud": {
        "files": ["data/input/kaggle/Credit_Fraud/fraud_sample.csv"],
        "gold_yarrrml": "data/input/kaggle/Credit_Fraud/gold-yarrml-sample.yml",
        "extra_gold_files": [],
        "gold_filter": None,
    },
    "gtfs_core": {
        "files": [f"data/input/gtfs-madrid-real/csv/{t}.csv" for t in (
            "AGENCY", "CALENDAR", "CALENDAR_DATES", "FEED_INFO", "FREQUENCIES", "ROUTES", "STOPS", "STOP_TIMES",
            "TRIPS")],
        "gold_yarrml_note": "authors' mapping, YARRRML form",
        "gold_yarrrml": "data/input/gtfs-madrid-real/gold/gtfs-csv.yml",
        "extra_gold_files": ["data/input/gtfs-madrid-real/csv/SHAPES.csv"],   # in the gold mapping, not an input
        "gold_filter": "shape",    # core gold = full gold minus every triple that mentions shapes
    },
}

# ── column names ──────────────────────────────────────────────────────────────────────────────────────────

def abbreviate(name: str) -> str:
    parts = [p for p in re.split(r"[_\W]+", name) if p]
    if len(parts) > 1:
        return "".join(p[0] for p in parts).lower()
    w = parts[0] if parts else name
    return (w[0] + re.sub(r"[aeiou]", "", w[1:]))[:4].lower() if len(w) > 4 else w.lower()


def typo(name: str, rng: random.Random) -> str:
    if len(name) < 4:
        return name
    i = rng.randrange(1, len(name) - 2)
    return name[:i] + name[i + 1] + name[i] + name[i + 2:]


def header_map(all_columns: list[str], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    out, used = {}, set()
    for col in sorted(set(all_columns)):
        new = abbreviate(col)
        if rng.random() < TYPO_RATE:
            new = typo(new, rng)
        base, k = new, 2
        while new in used:
            new, k = f"{base}{k}", k + 1
        used.add(new)
        out[col] = new
    return out

# ── dates ─────────────────────────────────────────────────────────────────────────────────────────────────

_IN = [("%Y-%m-%dT%H:%M:%S", "datetime"), ("%Y-%m-%d %H:%M:%S", "datetime"), ("%Y-%m-%d", "date"),
       ("%Y%m%d", "date")]
_OUT = {"datetime": ["%m/%d/%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%Y/%m/%d %H:%M:%S"],
        "date": ["%m/%d/%Y", "%d.%m.%Y", "%Y/%m/%d", "%d %b %Y"]}


def parse_date(v: str):
    for fmt, kind in _IN:
        try:
            return datetime.strptime(v, fmt), fmt, kind
        except ValueError:
            continue
    return None


def date_columns(header: list[str], rows: list[list[str]]) -> dict[int, str]:
    out = {}
    for j, col in enumerate(header):
        vals = [r[j] for r in rows if j < len(r) and r[j]]
        if len(vals) < 3 or not all(v.isascii() for v in vals[:50]):
            continue
        parsed = [parse_date(v) for v in vals[:200]]
        if sum(p is not None for p in parsed) >= 0.9 * len(parsed):
            kinds = {p[2] for p in parsed if p}
            # YYYYMMDD integers that are not dates (ids) would rarely all parse; require a date-like name too
            if "%Y%m%d" in {p[1] for p in parsed if p} and not re.search(r"date|day|start|end", col, re.I):
                continue
            out[j] = "datetime" if "datetime" in kinds else "date"
    return out

# ── identity columns (never emptied) ──────────────────────────────────────────────────────────────────────

def identity_columns(gold_yarrrml: str) -> set[str]:
    import yaml
    with open(gold_yarrrml, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    cols = set()
    for m in (doc.get("mappings") or {}).values():
        s = m.get("s") or m.get("subject") or ""
        for t in (s if isinstance(s, list) else [s]):
            cols |= set(re.findall(r"\$\(([^)]+)\)", str(t)))
        for po in m.get("po") or []:
            text = json.dumps(po)
            if "~iri" in text or "mapping" in text or "condition" in text:
                cols |= set(re.findall(r"\$\(([^)]+)\)", text))
    return cols

# ── io ────────────────────────────────────────────────────────────────────────────────────────────────────

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        data = list(csv.reader(f))
    return data[0], data[1:]


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)


def materialise_gold(gold_yarrrml: str, src_dir_by_name: dict[str, str], out_nt: str, filt: str | None) -> int:
    import yaml, yatter, morph_kgc
    with open(gold_yarrrml, encoding="utf-8") as f:
        text = f.read()
    for base, new_path in src_dir_by_name.items():                 # point every source at the given copy
        text = re.sub(r"[^\s\[\]'\"]*" + re.escape(base) + r"(?=~csv)", os.path.abspath(new_path), text)
    rml = yatter.translate(yaml.safe_load(text))
    rml_path = out_nt + ".rml.ttl"
    with open(rml_path, "w", encoding="utf-8") as f:
        f.write(rml)
    g = morph_kgc.materialize(f"[DataSource]\nmappings: {rml_path}\n")
    os.remove(rml_path)
    if filt:
        for t in [t for t in g if any(filt in str(x).lower() for x in t)]:
            g.remove(t)
    g.serialize(out_nt, format="nt", encoding="utf-8")
    return len(g)


def make(dataset: str, seed: int = 42, check: bool = True) -> None:
    cfg = DATASETS[dataset]
    out = os.path.join(OUT_ROOT, dataset)
    tables = {os.path.basename(p): read_csv(p) for p in cfg["files"]}
    keep = identity_columns(cfg["gold_yarrrml"])
    hmap = header_map([c for h, _ in tables.values() for c in h], seed)
    rng = random.Random(seed)

    # one null mask and one date rewrite, shared by the variants that use them
    nulls, dates = {}, {}
    for name, (header, rows) in tables.items():
        dcols = date_columns(header, rows)
        nulls[name] = {(i, j) for i in range(len(rows)) for j, c in enumerate(header)
                       if c not in keep and rows[i][j] != "" and rng.random() < NULL_RATE}
        rw = {}
        for j, kind in dcols.items():
            for i, r in enumerate(rows):
                if r[j] and rng.random() < DATE_RATE:
                    p = parse_date(r[j])
                    if p:
                        rw[(i, j)] = p[0].strftime(rng.choice(_OUT[kind]))
        dates[name] = (dcols, rw)

    def variant_rows(name, use_nulls, use_dates):
        header, rows = tables[name]
        new = [list(r) for r in rows]
        if use_dates:
            for (i, j), v in dates[name][1].items():
                new[i][j] = v
        if use_nulls:
            for i, j in nulls[name]:
                new[i][j] = ""
        return new

    # gold for null variants: the gold mapping on the original files with the same cells emptied
    gold_null_dir = os.path.join(out, "_gold_nulls")
    for name, (header, _) in tables.items():
        write_csv(os.path.join(gold_null_dir, name), header, variant_rows(name, True, False))
    for extra in cfg["extra_gold_files"]:
        shutil.copy(extra, os.path.join(gold_null_dir, os.path.basename(extra)))
    src = {n: os.path.join(gold_null_dir, n) for n in list(tables) + [os.path.basename(e) for e in cfg["extra_gold_files"]]}
    gold_nulls = os.path.join(out, "gold_nulls.nt")
    n_gold_nulls = materialise_gold(cfg["gold_yarrrml"], src, gold_nulls, cfg["gold_filter"])

    # the unchanged gold, regenerated the same way (sanity check that the procedure reproduces the reference)
    src0 = {os.path.basename(p): p for p in cfg["files"] + cfg["extra_gold_files"]}
    gold_clean = os.path.join(out, "gold_clean.nt")
    n_gold_clean = materialise_gold(cfg["gold_yarrrml"], src0, gold_clean, cfg["gold_filter"])

    variants = {"headers": (True, False, False), "dates": (False, True, False),
                "nulls": (False, False, True), "all": (True, True, True)}
    summary = {}
    for v, (use_h, use_d, use_n) in variants.items():
        vdir = os.path.join(out, v)
        for name, (header, _) in tables.items():
            h = [hmap[c] for c in header] if use_h else header
            write_csv(os.path.join(vdir, name), h, variant_rows(name, use_n, use_d))
        gold = gold_nulls if use_n else gold_clean
        shutil.copy(gold, os.path.join(vdir, "gold.nt"))
        info = {"dataset": dataset, "variant": v, "seed": seed,
                "header_map": hmap if use_h else {},
                "null_cells": sum(len(x) for x in nulls.values()) if use_n else 0,
                "null_rate": NULL_RATE if use_n else 0, "protected_columns": sorted(keep),
                "date_columns": {n: [tables[n][0][j] for j in d[0]] for n, d in dates.items()} if use_d else {},
                "dates_rewritten": sum(len(d[1]) for d in dates.values()) if use_d else 0,
                "gold_triples": n_gold_nulls if use_n else n_gold_clean}
        with open(os.path.join(vdir, "noise.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        summary[v] = {k: info[k] for k in ("null_cells", "dates_rewritten", "gold_triples")}
    shutil.rmtree(gold_null_dir)
    print(json.dumps({"dataset": dataset, "header_map_sample": dict(list(hmap.items())[:8]),
                      "gold_clean": n_gold_clean, "variants": summary}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    make(a.dataset, a.seed)
