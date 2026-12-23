"""
evaluation/best_of_n.py
=======================
Budget-matched baselines (revision plan item 9).

A baseline configuration (e.g. single_agent_single_pass) is run repeatedly until it has used the same token
budget as the full Automap pipeline. One candidate is then selected **with the pipeline's own validators only**
(never the gold KG), and the selected KG is scored against the gold. This answers the reviewer concern that extra
computation could be mistaken for an architectural advantage: the baseline gets the same tokens, just spent
on independent attempts instead of agents and repair loops.

    python -m evaluation.best_of_n --dataset imdb_diamonds_json --llm qwen2.5-14b \\
        --base-config single_agent_single_pass \\
        --budget-from-runs "data/experiments/imdb_diamonds_json__qwen2.5-14b__full__*" \\
        [--budget-tokens 120000] [--max-n 20] [--levels 1 2 3]

Budget: --budget-tokens, or the mean prompt+completion tokens of the given full-pipeline runs (their
run_summary.json). Sampling stops as soon as the cumulative tokens reach the budget; the last candidate may
overshoot, and the actual total is reported.

Selection key (gold-free), highest first:
    1. a KG was produced
    2. the final logic check passed (the run did not end failing the logic layer)
    3. CQ pass rate (Level 4)
    4. fewer unresolved validator errors (telemetry)
    5. lower hallucinated-term rate (ontology check; no gold needed)
    6. earlier candidate
The oracle best (the highest canonical F1 among the candidates, which needs the gold) is reported separately
as an upper bound. It is never the baseline's score.

Output: data/experiments/best_of_n__<dataset>__<llm>__<base>__<ts>.json, plus one CSV row per group.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from datetime import datetime
from statistics import mean

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import run_experiment as rx

KEY_METRICS = ["L2_canon_f1", "L5_qa_f1", "L2_canon_link_f1", "L3_placement_coverage",
               "L2_vocab_hallucination_rate", "L2_norm_triple_f1", "L4_cq_coverage", "L1_total_triples"]


def _load(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def run_tokens(run_dir: str) -> int | None:
    s = _load(os.path.join(run_dir, "run_summary.json")) or {}
    llm = s.get("llm") or {}
    if "prompt_tokens" not in llm:
        return None
    return int(llm.get("prompt_tokens", 0)) + int(llm.get("completion_tokens", 0))


def budget_from_runs(patterns: list[str]) -> tuple[int, list[str]]:
    """Mean tokens of the matching run folders made with the CURRENT commit and unmodified code."""
    from config.telemetry import _git
    head = _git("rev-parse", "HEAD")

    def same_code(d):
        man = _load(os.path.join(d, "run_manifest.json")) or {}
        git = man.get("git") or {}
        return git.get("commit") == head and not git.get("code_dirty", True)

    dirs = sorted({d for p in patterns for d in glob.glob(p) if os.path.isdir(d) and same_code(d)})
    toks = [(d, run_tokens(d)) for d in dirs]
    toks = [(d, t) for d, t in toks if t]
    if not toks:
        raise SystemExit(f"No run_summary.json with token counts found for {patterns}")
    return int(round(mean(t for _, t in toks))), [d for d, _ in toks]


def validator_key(run_dir: str, metrics: dict, index: int) -> tuple:
    """Gold-free selection key (higher is better)."""
    s = _load(os.path.join(run_dir, "run_summary.json")) or {}
    val = s.get("validation") or {}
    kg_ok = bool(metrics.get("L1_rml_materializable") or s.get("kg_ok"))
    logic_ok = not (val.get("logic") or {}).get("ended_failing", False)
    cq = metrics.get("L4_cq_coverage")
    if cq is None and val.get("cq"):
        cq = 0.0 if val["cq"].get("ended_failing") else 1.0
    unresolved = sum(v.get("errors_unresolved", 0) for v in val.values())
    halluc = metrics.get("L2_vocab_hallucination_rate")
    return (int(kg_ok), int(logic_ok), cq if cq is not None else 0.0, -unresolved,
            -(halluc if halluc is not None else 1.0), -index)


def run_group(dataset: str, llm: str, base_config: str, budget: int, max_n: int, levels: list[int],
              budget_source: list[str] | None = None) -> dict:
    ds_cfg, llm_env = rx.DATASETS[dataset], rx.LLM_CONFIGS[llm]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    group = f"best_of_n__{dataset}__{llm}__{base_config}__{ts}"
    candidates, used = [], 0
    while used < budget and len(candidates) < max_n:
        i = len(candidates)
        tag = f"{dataset}__{llm}__{base_config}__bon{i}__{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        print(f"\n[best-of-N] candidate {i + 1} | tokens used {used:,} / budget {budget:,}")
        try:
            m = rx.run_single(dataset, ds_cfg, llm, llm_env, levels, tag, base_config,
                              extra_meta={"best_of_n": {"group": group, "index": i, "budget_tokens": budget}},
                              run_num=i)   # distinct seed per candidate, otherwise the candidates are identical
        except Exception as exc:
            if rx.is_quota_error(exc):
                print("\n[STOPPED] Provider credit exhausted during best-of-N.")
                raise SystemExit(3)
            print(f"  [best-of-N] candidate crashed: {exc}")
            m = {"error": str(exc)}
        rd = f"data/experiments/{tag}"
        t = run_tokens(rd) or 0
        used += t
        candidates.append({"index": i, "run_tag": tag, "run_dir": rd, "tokens": t,
                           "validator_key": list(validator_key(rd, m, i)),
                           **{k: m.get(k) for k in KEY_METRICS}})
        if t == 0:
            print("  [best-of-N] candidate reported no tokens; stopping to avoid an endless loop")
            break

    best = max(candidates, key=lambda c: tuple(c["validator_key"])) if candidates else None
    scored = [c for c in candidates if c.get("L2_canon_f1") is not None]
    oracle = max(scored, key=lambda c: c["L2_canon_f1"]) if scored else None
    summary = {
        "group": group, "dataset": dataset, "llm": llm, "base_config": base_config,
        "budget_tokens": budget, "budget_source_runs": budget_source or [],
        "tokens_used": used, "n_candidates": len(candidates),
        "selection": "gold-free validator key: kg_ok > logic_ok > cq_pass_rate > -unresolved_errors > "
                     "-hallucination_rate > earliest",
        "selected": best,
        "oracle_upper_bound": oracle,
        "candidate_mean": {k: round(mean(c[k] for c in scored if c.get(k) is not None), 4)
                           for k in KEY_METRICS if any(c.get(k) is not None for c in scored)},
        "candidates": candidates,
    }
    out = os.path.join("data/experiments", f"{group}.json")
    os.makedirs("data/experiments", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    _append_csv(summary)
    print(f"\n[best-of-N] {len(candidates)} candidate(s), {used:,} tokens (budget {budget:,}) -> {out}")
    if best:
        print(f"  selected #{best['index']}: " + ", ".join(f"{k}={best.get(k)}" for k in KEY_METRICS[:4]))
    if oracle:
        print(f"  oracle   #{oracle['index']}: L2_canon_f1={oracle['L2_canon_f1']} (upper bound, needs gold)")
    return summary


def _append_csv(summary: dict) -> None:
    path = os.path.join("data/experiments", "best_of_n_log.csv")
    sel = summary.get("selected") or {}
    row = {"group": summary["group"], "dataset": summary["dataset"], "llm": summary["llm"],
           "base_config": summary["base_config"], "budget_tokens": summary["budget_tokens"],
           "tokens_used": summary["tokens_used"], "n_candidates": summary["n_candidates"],
           "selected_index": sel.get("index"),
           **{f"selected_{k}": sel.get(k) for k in KEY_METRICS},
           "oracle_L2_canon_f1": (summary.get("oracle_upper_bound") or {}).get("L2_canon_f1")}
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Budget-matched best-of-N baseline.")
    ap.add_argument("--dataset", required=True, choices=list(rx.DATASETS))
    ap.add_argument("--llm", required=True, choices=list(rx.LLM_CONFIGS))
    ap.add_argument("--base-config", default="single_agent_single_pass", choices=list(rx.EXPERIMENT_CONFIGS))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--budget-tokens", type=int)
    g.add_argument("--budget-from-runs", nargs="+", metavar="GLOB",
                   help="full-pipeline run folders whose mean tokens set the budget")
    ap.add_argument("--max-n", type=int, default=20)
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--repeat", type=int, default=1, help="independent best-of-N groups (for variance)")
    a = ap.parse_args(argv)

    if a.budget_tokens:
        budget, src = a.budget_tokens, []
    else:
        budget, src = budget_from_runs(a.budget_from_runs)
        print(f"Budget = mean tokens of {len(src)} run(s): {budget:,}")
    for _ in range(a.repeat):
        run_group(a.dataset, a.llm, a.base_config, budget, a.max_n, sorted(a.levels), src)


if __name__ == "__main__":
    main()
