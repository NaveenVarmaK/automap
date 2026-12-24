"""
evaluation/analyze_revision.py
==============================
Statistics for the revision (item 18), from the experiment logs and run folders in data/experiments/.

Per dataset x configuration (x CQ set):
  * runs, success rate (a KG was produced)
  * mean, std and bootstrap 95% CI of the primary metrics (canonical triple F1, held-out query F1) and the
    secondary ones (F1 by kind, hallucination rate, CQ coverage, BLINKG, Hofer's metrics), with FAILED RUNS
    COUNTED AS 0 (primary view) and over successful runs only (as in Hofer et al.)
  * cost: tokens, latency, generation attempts, retries
  * per-layer self-correction: errors caught / fixed / still failing at the end, per run
  * CQ pass rate by question type (blinded sets: *_types.json; Credit Fraud original set: cq_tiers.json)
Comparisons: every configuration against `full` on the same dataset and CQ set, two-sided exact permutation
test of the difference in means (Monte Carlo above 20 runs), Holm-corrected per metric over all comparisons.

    python -m evaluation.analyze_revision                       # all runs
    python -m evaluation.analyze_revision --since 20261223_000000 --commit <git sha>
Writes data/experiments/analysis_<timestamp>/{summary.csv, comparisons.csv, self_correction.csv,
cq_types.csv, report.md, tables.tex}. Warns when the included runs come from different code versions.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import glob
import itertools
import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime

import numpy as np

EXP = "data/experiments"
PRIMARY = ["L2_canon_f1", "L5_qa_f1"]
SECONDARY = ["L2_canon_type_f1", "L2_canon_literal_f1", "L2_canon_link_f1", "L2_vocab_hallucination_rate",
             "L4_cq_coverage", "blinkg_f1_mean", "hofer_triples_f1", "hofer_subjects_fuzzy_f1",
             "hofer_predicates_f1", "hofer_objects_f1", "hofer_objects_literals_f1",
             "hofer_predicate_datatype_range_f1", "hofer_classes_f1"]
F1_LIKE = set(PRIMARY) | {m for m in SECONDARY if m.endswith("_f1") or m.endswith("_coverage")
                          or m == "blinkg_f1_mean"}
COST = ["tokens", "L1_total_latency_sec", "generation_attempts", "L1_retry_count", "llm_calls"]
LAYERS = ["syntax", "logic", "materialization", "shacl", "cq"]
LOWER_IS_BETTER = {"L2_vocab_hallucination_rate", "tokens", "L1_total_latency_sec", "generation_attempts",
                   "L1_retry_count", "llm_calls"}
RNG = np.random.default_rng(42)


# ── loading ───────────────────────────────────────────────────────────────────────────────────────────────

def num(v):
    if v in (None, "", "None", "nan"):
        return None
    if isinstance(v, bool):
        return float(v)
    s = str(v)
    if s in ("True", "False"):
        return 1.0 if s == "True" else 0.0
    try:
        return float(s)
    except ValueError:
        return None


def run_time(run_id: str) -> str:
    m = re.search(r"__(\d{8}_\d{6})$", run_id or "")
    return m.group(1) if m else ""


def _rate_limited_calls(run_dir: str) -> int:
    """LLM calls of a run that failed on a provider limit (HTTP 429 / quota). An agent may fall back after such
    a failure and the run still finish, but then it measured the provider limit, not the method."""
    path = os.path.join(run_dir, "telemetry", "llm_calls.jsonl")
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                call = json.loads(line)
            except ValueError:
                continue
            err = str(call.get("error") or "")
            if call.get("status") == "error" and ("429" in err or "RateLimit" in err or "quota" in err.lower()
                                                  or "402" in err or "insufficient" in err.lower()):
                n += 1
    return n


def load_runs() -> list[dict]:
    rows = {}
    for path in sorted(glob.glob(os.path.join(EXP, "experiment_log_*.csv"))):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("run_id"):
                    rows[r["run_id"]] = r            # later logs win
    out = []
    for rid, r in rows.items():
        man = {}
        mp = os.path.join(EXP, rid, "run_manifest.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                man = json.load(f)
        exp = man.get("experiment", {}) or {}
        r["_commit"] = (man.get("git") or {}).get("commit", "") or ""
        r["_code_dirty"] = (man.get("git") or {}).get("code_dirty")
        r["_rate_limited"] = _rate_limited_calls(os.path.join(EXP, rid))
        git = man.get("git") or {}
        # code-only fingerprint when available (older manifests: whole-repo diff, which also changes with .env)
        r["_diff"] = git.get("code_diff_sha256") if "code_diff_sha256" in git else git.get("diff_sha256", "")
        r["cq_set"] = r.get("cq_set") or exp.get("cq_set") or ""
        r["_cq_file"] = exp.get("cq_file") or ""
        r["_time"] = run_time(rid)
        r["_crashed_after_kg"] = num(r.get("crashed_after_kg")) == 1.0
        # a run that crashed after producing a KG (provider timeout in a later repair) still produced a KG;
        # it is counted as such and reported separately (column crashed_after_kg in summary.csv)
        r["_success"] = num(r.get("L1_pipeline_success")) == 1.0 and (not r.get("error") or r["_crashed_after_kg"])
        tok = (num(r.get("prompt_tokens")) or 0) + (num(r.get("completion_tokens")) or 0)
        r["tokens"] = str(tok) if (r.get("prompt_tokens") or r.get("completion_tokens")) else ""
        out.append(r)
    return out


# ── statistics ────────────────────────────────────────────────────────────────────────────────────────────

def values(runs, metric, failures_as_zero):
    out = []
    for r in runs:
        v = num(r.get(metric))
        if v is None and failures_as_zero and metric in F1_LIKE and not r["_success"]:
            v = 0.0
        if v is not None and not math.isnan(v):
            out.append(v)
    return out


def describe(xs):
    if not xs:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    a = np.asarray(xs, float)
    boots = RNG.choice(a, size=(10000, len(a)), replace=True).mean(axis=1) if len(a) > 1 else a
    return {"n": len(a), "mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5))}


def perm_test(x, y, n_mc: int = 20000) -> float | None:
    """Two-sided permutation test of the difference in means (exact when small)."""
    if len(x) < 2 or len(y) < 2:
        return None
    x, y = np.asarray(x, float), np.asarray(y, float)
    pooled, nx = np.concatenate([x, y]), len(x)
    obs = abs(x.mean() - y.mean())
    if len(pooled) <= 20:
        diffs = []
        for idx in itertools.combinations(range(len(pooled)), nx):
            m = np.zeros(len(pooled), bool)
            m[list(idx)] = True
            diffs.append(abs(pooled[m].mean() - pooled[~m].mean()))
        diffs = np.asarray(diffs)
    else:
        diffs = np.empty(n_mc)
        for k in range(n_mc):
            p = RNG.permutation(pooled)
            diffs[k] = abs(p[:nx].mean() - p[nx:].mean())
    return float((np.sum(diffs >= obs - 1e-12) + 1) / (len(diffs) + 1))


def holm(pvals: list[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(pvals) if p is not None]
    order = sorted(idx, key=lambda i: pvals[i])
    adj, running, m = [None] * len(pvals), 0.0, len(idx)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


# ── CQ types ──────────────────────────────────────────────────────────────────────────────────────────────

def cq_types_for(run: dict) -> dict[str, str]:
    f = run.get("_cq_file") or ""
    if not f:
        return {}
    tj = f.replace(".txt", "_types.json")
    if os.path.exists(tj):
        with open(tj, encoding="utf-8") as fh:
            return json.load(fh).get("types", {})
    tiers = os.path.join(os.path.dirname(f), "cq_tiers.json")      # Credit Fraud original set
    if os.path.exists(tiers):
        with open(tiers, encoding="utf-8") as fh:
            t = json.load(fh)
        with open(f, encoding="utf-8") as fh:
            qs = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
        out = {}
        for tier, spec in t["tiers"].items():
            for n in spec["cqs"]:
                if 0 < n <= len(qs):
                    out[qs[n - 1]] = tier
        return out
    return {}


def final_cq_results(run_id: str) -> list[dict]:
    files = glob.glob(os.path.join(EXP, run_id, "sparql_validation*.json"))
    if not files:
        return []
    with open(max(files, key=os.path.getmtime), encoding="utf-8") as f:
        return json.load(f)


def norm_q(q: str) -> str:
    return re.sub(r"\W+", " ", (q or "").lower()).strip()


# ── report ────────────────────────────────────────────────────────────────────────────────────────────────

def fmt(d, digits=3):
    if not d or d.get("mean") is None:
        return "–"
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--since", help="only runs started at or after YYYYMMDD_HHMMSS")
    ap.add_argument("--commit", help="only runs from this git commit (prefix)")
    ap.add_argument("--dataset", help="shell pattern(s), comma separated")
    ap.add_argument("--config", help="shell pattern(s), comma separated")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    runs = load_runs()
    if a.since:
        runs = [r for r in runs if r["_time"] >= a.since]
    if a.commit:
        # one code version: this commit AND no uncommitted code changes (code_dirty recorded as false)
        runs = [r for r in runs if r["_commit"].startswith(a.commit) and r.get("_code_dirty") is False]
    limited = [r["run_id"] for r in runs if r.get("_rate_limited")]
    if limited:
        print(f"[excluded] {len(limited)} run(s) had LLM calls fail on a provider limit (429/quota) and are left out; "
              f"delete their folders and resume the batch to rerun them:")
        for rid in limited:
            print(f"    data/experiments/{rid}")
        runs = [r for r in runs if not r.get("_rate_limited")]
    if a.dataset:
        runs = [r for r in runs if any(fnmatch.fnmatchcase(r.get("dataset", ""), p) for p in a.dataset.split(","))]
    if a.config:
        runs = [r for r in runs if any(fnmatch.fnmatchcase(r.get("config", ""), p) for p in a.config.split(","))]
    if not runs:
        print("No runs match.")
        return
    versions = {(r["_commit"][:10], r["_diff"]) for r in runs}
    out = a.out or os.path.join(EXP, f"analysis_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(out, exist_ok=True)

    groups = defaultdict(list)
    for r in runs:
        groups[(r.get("dataset", ""), r.get("cq_set", ""), r.get("config", ""))].append(r)
    metrics = PRIMARY + SECONDARY + COST

    # summary
    summary = []
    for (ds, cqs, cfg), rs in sorted(groups.items()):
        row = {"dataset": ds, "cq_set": cqs, "config": cfg, "runs": len(rs),
               "success_rate": round(sum(r["_success"] for r in rs) / len(rs), 4),
               "crashed_after_kg": sum(r["_crashed_after_kg"] for r in rs)}
        for m in metrics:
            d = describe(values(rs, m, failures_as_zero=True))
            if d["n"] == 0:
                continue
            row.update({f"{m}_mean": d["mean"], f"{m}_std": d["std"], f"{m}_ci_low": d["ci_low"],
                        f"{m}_ci_high": d["ci_high"]})
            if m in F1_LIKE:
                s = describe(values([r for r in rs if r["_success"]], m, failures_as_zero=False))
                row[f"{m}_mean_successful"] = s["mean"]
        summary.append(row)

    # comparisons against full
    comps = []
    for (ds, cqs, cfg), rs in sorted(groups.items()):
        ref = groups.get((ds, cqs, "full"))
        if cfg == "full" or not ref:
            continue
        for m in metrics:
            x, y = values(ref, m, True), values(rs, m, True)
            if len(x) < 2 or len(y) < 2:
                continue
            comps.append({"dataset": ds, "cq_set": cqs, "config": cfg, "metric": m, "n_full": len(x), "n_cfg": len(y),
                          "mean_full": float(np.mean(x)), "mean_cfg": float(np.mean(y)),
                          "diff": float(np.mean(y) - np.mean(x)), "p": perm_test(x, y)})
    for m in metrics:
        idx = [i for i, c in enumerate(comps) if c["metric"] == m]
        for i, p in zip(idx, holm([comps[i]["p"] for i in idx])):
            comps[i]["p_holm"] = p

    # self-correction
    selfcorr = []
    for (ds, cqs, cfg), rs in sorted(groups.items()):
        for layer in LAYERS:
            c = [num(r.get(f"{layer}_errors_caught")) for r in rs]
            if not any(v is not None for v in c):
                continue
            f_ = [num(r.get(f"{layer}_errors_fixed")) or 0 for r in rs]
            e = [num(r.get(f"{layer}_ended_failing")) or 0 for r in rs]
            selfcorr.append({"dataset": ds, "cq_set": cqs, "config": cfg, "layer": layer,
                             "caught_per_run": float(np.mean([v or 0 for v in c])),
                             "fixed_per_run": float(np.mean(f_)), "runs_ending_failing": int(sum(1 for v in e if v))})

    # CQ pass rate by type
    by_type = defaultdict(lambda: [0, 0])
    for r in runs:
        types = {norm_q(q): t for q, t in cq_types_for(r).items()}
        if not types:
            continue
        for res in final_cq_results(r["run_id"]):
            t = types.get(norm_q(res.get("cq", "")))
            if t:
                k = (r.get("dataset", ""), r.get("cq_set", ""), r.get("config", ""), t)
                by_type[k][0] += bool(res.get("passed"))
                by_type[k][1] += 1
    cq_rows = [{"dataset": k[0], "cq_set": k[1], "config": k[2], "type": k[3], "passed": v[0], "total": v[1],
                "pass_rate": round(v[0] / v[1], 4)} for k, v in sorted(by_type.items())]

    def write(name, rows):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write("summary.csv", summary)
    write("comparisons.csv", comps)
    write("self_correction.csv", selfcorr)
    write("cq_types.csv", cq_rows)

    # markdown report + LaTeX main table
    sig = {(c["dataset"], c["cq_set"], c["config"], c["metric"]): c.get("p_holm") for c in comps}
    lines = [f"# Revision analysis ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"{len(runs)} runs; failed runs count as F1 = 0 (\"over successful runs\" columns in summary.csv).",
             "Significance: two-sided permutation test vs `full`, Holm-corrected per metric; * p<0.05, ** p<0.01.", ""]
    if len(versions) > 1:
        lines += [f"**Warning: runs from {len(versions)} code versions** (commit, uncommitted-diff hash): "
                  + ", ".join(f"{c or '?'}/{d or 'clean'}" for c, d in sorted(versions, key=lambda v: (v[0] or "", v[1] or ""))), ""]
    lines += ["| dataset | CQs | config | runs | success | canonical F1 | query F1 | tokens | latency (s) |",
              "|---|---|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lllrrrrrr}", r"\toprule",
           r"Dataset & CQs & Configuration & Runs & Success & Canonical F1 & Query F1 & Tokens & Latency (s) \\",
           r"\midrule"]
    for (ds, cqs, cfg), rs in sorted(groups.items()):
        succ = sum(r["_success"] for r in rs) / len(rs)
        cells, texcells = [], []
        for m in PRIMARY:
            d = describe(values(rs, m, True))
            p = sig.get((ds, cqs, cfg, m))
            star = "" if p is None else ("**" if p < 0.01 else "*" if p < 0.05 else "")
            cells.append(fmt(d) + star)
            texcells.append((fmt(d).replace("±", r"$\pm$") + star) if d["n"] else "--")
        tok = describe(values(rs, "tokens", False))
        lat = describe(values(rs, "L1_total_latency_sec", False))
        tk = f"{tok['mean']:,.0f}" if tok["mean"] is not None else "–"
        lt = f"{lat['mean']:,.0f}" if lat["mean"] is not None else "–"
        lines.append(f"| {ds} | {cqs or '–'} | {cfg} | {len(rs)} | {succ:.0%} | {cells[0]} | {cells[1]} | {tk} | {lt} |")
        esc = lambda s: s.replace("_", r"\_")
        tex.append(f"{esc(ds)} & {esc(cqs or '--')} & {esc(cfg)} & {len(rs)} & {succ:.0%}".replace("%", r"\%")
                   + f" & {texcells[0]} & {texcells[1]} & {tk} & {lt} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    if cq_rows:
        lines += ["", "## CQ pass rate by question type", "", "| dataset | CQs | config | type | passed |",
                  "|---|---|---|---|---|"]
        lines += [f"| {c['dataset']} | {c['cq_set']} | {c['config']} | {c['type']} | {c['passed']}/{c['total']} |"
                  for c in cq_rows]
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    print("\n".join(lines[:60]))
    print(f"\n-> {out}/ (summary.csv, comparisons.csv, self_correction.csv, cq_types.csv, report.md, tables.tex)")


if __name__ == "__main__":
    main()
