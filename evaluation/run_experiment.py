"""
evaluation/run_experiment.py
============================
Batch experiment runner for the Agentic RML Pipeline.

Runs every combination of (dataset × LLM × repetition), evaluates at
the requested level(s), and logs everything to a single CSV file that
you can load in pandas / Excel for your research paper.

Usage examples
--------------
    # Run with all 3 evaluation levels
    python -m evaluation.run_experiment --levels 1 2 3

    # Quick smoke-test: pipeline metrics only
    python -m evaluation.run_experiment --levels 1

    # Gold comparison + column coverage, 5 repetitions
    python -m evaluation.run_experiment --levels 2 3 --repeat 5

    # Only a specific dataset/LLM combo
    python -m evaluation.run_experiment --levels 1 2 3 --dataset bikeshare_weather --llm gemma3-12b
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import uuid
from datetime import datetime
from itertools import product
from pathlib import Path

from dotenv import load_dotenv

# Ensure project root is on sys.path so imports work when invoked with -m
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from evaluation.metrics import evaluate, print_metrics
from config.settings import get_llm_metadata


# ──────────────────────────────────────────────────────────────
# Configuration registry
# ──────────────────────────────────────────────────────────────

DATASETS: dict[str, dict] = {
    "bikeshare_weather": {
        "csv_path": "data/input/weather_cleaned.csv",
        "ontology_path": "data/input/ontology.ttl",
        "gold_kg_path": "data/gold/bikeshare_gold.nt",
        "base_uri": "http://example.com/",
    },
    # Hofer et al. IMDB "Diamonds" — original JSON and the flattened CSV, same gold KG / CQs / test set
    "imdb_diamonds_json": {
        "csv_path": "data/input/hofer-imdb/diamond/movie_data.json",
        "ontology_path": "data/input/hofer-imdb/ontology.ttl",
        "gold_kg_path": "data/input/hofer-imdb/diamond/diamonds-reference.nt",
        "base_uri": "http://example.com/",
        "cqs": "data/input/hofer-imdb/diamond/cqs.txt",
        "test_queries": "data/input/hofer-imdb/diamond/test_queries.json",
    },
    "imdb_diamonds_csv": {
        "csv_path": "data/input/hofer-imdb/diamond/movie_data.csv",
        "ontology_path": "data/input/hofer-imdb/ontology.ttl",
        "gold_kg_path": "data/input/hofer-imdb/diamond/diamonds-reference.nt",
        "base_uri": "http://example.com/",
        "cqs": "data/input/hofer-imdb/diamond/cqs.txt",
        "test_queries": "data/input/hofer-imdb/diamond/test_queries.json",
    },
    # Real Madrid metro GTFS (GTFS-Madrid-Bench seed data), multi-table; see data/input/gtfs-madrid-real/README.md
    "gtfs_madrid_real_core": {
        "csv_path": ",".join(f"data/input/gtfs-madrid-real/csv/{t}.csv" for t in (
            "AGENCY", "CALENDAR", "CALENDAR_DATES", "FEED_INFO", "FREQUENCIES", "ROUTES", "STOPS", "STOP_TIMES",
            "TRIPS")),
        "ontology_path": "data/input/gtfs-madrid-real/ontology/gtfs-ontology-merged.ttl",
        "gold_kg_path": "data/input/gtfs-madrid-real/gold/gold_kg_core.nt",
        "base_uri": "http://transport.linkeddata.es/madrid/metro/",
        "test_queries": "data/input/gtfs-madrid-real/test_queries_core.json",
    },
    "gtfs_madrid_real_full": {
        "csv_path": "data/input/gtfs-madrid-real/csv",
        "ontology_path": "data/input/gtfs-madrid-real/ontology/gtfs-ontology-merged.ttl",
        "gold_kg_path": "data/input/gtfs-madrid-real/gold/gold_kg.nt",
        "base_uri": "http://transport.linkeddata.es/madrid/metro/",
    },
    # ── Add more datasets here ──────────────────────────────
    # keys: csv_path (CSV/JSON/XML), ontology_path, gold_kg_path, base_uri,
    #       cqs (fixed guidance CQs), test_queries (held-out, from evaluation.test_queries generate)
    # "sensor_readings": {
    #     "csv_path": "data/input/sensors.csv",
    #     "ontology_path": "data/input/sensor_ontology.ttl",
    #     "gold_kg_path": "data/gold/sensor_gold.nt",
    #     "base_uri": "http://example.com/sensor/",
    # },
}

# BLINKG benchmark cases (evaluation/blinkg.py), present when data/input/blinkg-main exists:
# blinkg_s1_1A .. blinkg_s1_1H (CSV; *_json / *_xml variants for single-file cases), blinkg_s2_d1 .. d6,
# blinkg_s2_complete, blinkg_s3_1, blinkg_s3_2. Run only when selected, e.g. --dataset "blinkg_s1_*".
try:
    from evaluation.blinkg import dataset_registry as _blinkg_registry
    DATASETS.update(_blinkg_registry())
except Exception as _exc:  # the benchmark is optional
    print(f"[WARN] BLINKG cases not registered: {_exc}")

LLM_CONFIGS: dict[str, dict] = {
    "gemma3-12b": {
        "LM_STUDIO_MODEL": "google/gemma-3-12b",
        "LLM_MODEL_DEFAULT": "google/gemma-3-12b",
    },
    # ── Add more LLMs here ──────────────────────────────────
    # "mistral-nemo": {
    #     "LM_STUDIO_MODEL": "mistralai/mistral-nemo-instruct-2407",
    #     "LLM_MODEL_DEFAULT": "mistralai/mistral-nemo-instruct-2407",
    # },
    # "qwen2.5-14b": {
    #     "LM_STUDIO_MODEL": "qwen/qwen-2.5-14b-instruct",
    #     "LLM_MODEL_DEFAULT": "qwen/qwen-2.5-14b-instruct",
    # },
}


# ──────────────────────────────────────────────────────────────
# Single experiment run
# ──────────────────────────────────────────────────────────────

def run_single(
    dataset_name: str,
    dataset_cfg: dict,
    llm_name: str,
    llm_env: dict,
    levels: list[int],
    run_tag: str,
    config_name: str = "full",
    extra_meta: dict | None = None,
) -> dict:
    """Execute one full pipeline run, evaluate, and return metrics dict.

    extra_meta is merged into the manifest's "experiment" block (e.g. best-of-N group membership).
    """
    state_overrides = apply_experiment_config(config_name)

    # Apply LLM env overrides
    for key, val in llm_env.items():
        os.environ[key] = val

    # Force fresh import so env changes take effect
    # (settings.py reads env at import-time via DEFAULT_MODEL)
    import importlib
    import config.settings as _cs
    importlib.reload(_cs)

    from graph.workflow import build_rml_graph

    app = build_rml_graph()

    run_dir = f"data/experiments/{run_tag}"
    os.makedirs(run_dir, exist_ok=True)

    from config import telemetry
    telemetry.start_run(run_dir)

    initial_state = {
        "csv_path": dataset_cfg["csv_path"],
        "ontology_path": dataset_cfg["ontology_path"],
        "base_uri": dataset_cfg.get("base_uri", "http://example.org/"),
        "schema_info": {},
        "ontology_info": {},
        "mapping_plan": {},
        "prefixes_output": "",
        "entity_yarrrml": "",
        "yarrrml_output": "",
        "rdf_output": "",
        "feedback": "",
        "retry_count": 0,
        "cq_sparql_retry_count": 0,
        "generated_cqs": [],
        "user_sparql_queries": [],
        "sparql_validation_results": [],
        "messages": [],
        "run_dir": run_dir,
        "predicate_conflict_cols": [],
        "shacl_enabled": False,
        "shacl_retry_count": 0,
    }
    initial_state.update(state_overrides)
    if dataset_cfg.get("cqs"):  # fixed CQ list per dataset -> every configuration sees the same CQs
        initial_state["competency_questions"] = _load_cqs(dataset_cfg["cqs"])

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    telemetry.write_manifest(run_dir, initial_state,
                             extra={"experiment": {"dataset": dataset_name, "llm": llm_name,
                                                   "config": config_name, "run_tag": run_tag,
                                                   "llm_env": llm_env, **(extra_meta or {})}})

    # ---------- Execute pipeline ----------
    t0 = time.time()
    try:
        for event in app.stream(initial_state, config):
            for node_name, output in event.items():
                print(f"  [{node_name}]", end=" ")
                if "messages" in output:
                    print(output["messages"][-1][:80])
                else:
                    print()
    except BaseException as exc:
        telemetry.finalize_run(run_dir, status="crashed", error=f"{type(exc).__name__}: {exc}"[:500],
                               elapsed_seconds=round(time.time() - t0, 3),
                               dataset=dataset_name, llm=llm_name, config=config_name)
        raise
    elapsed = time.time() - t0

    result = app.get_state(config).values

    # Save YARRRML for inspection
    yarrrml = result.get("yarrrml_output", "")
    if yarrrml:
        with open(os.path.join(run_dir, "final_mapping.yaml"), "w") as f:
            f.write(yarrrml)

    # BLINKG cases: the materialised RML as a BLINKG mapping table, scored with the official metric
    blinkg_metrics = {}
    if dataset_cfg.get("blinkg_case"):
        from evaluation import blinkg
        try:
            blinkg_metrics = blinkg.score_run(run_dir, dataset_cfg["blinkg_case"])
            blinkg.print_summary(blinkg_metrics)
        except Exception as exc:
            print(f"  [WARN] BLINKG scoring failed: {exc}")
            blinkg_metrics = {"blinkg_case": dataset_cfg["blinkg_case"], "blinkg_error": str(exc)[:300]}

    # ---------- Evaluate ----------
    gold_path = dataset_cfg.get("gold_kg_path")
    metrics = evaluate(
        levels=levels,
        pipeline_result=result,
        gold_kg_path=gold_path,
        elapsed_time=elapsed,
        test_queries_path=dataset_cfg.get("test_queries"),
    )

    metrics.update(blinkg_metrics)

    # Attach experiment metadata
    metrics["run_id"] = run_tag
    metrics["timestamp"] = datetime.now().isoformat()
    metrics["dataset"] = dataset_name
    metrics["llm"] = llm_name
    metrics["config"] = config_name
    metrics["levels_evaluated"] = ",".join(str(l) for l in sorted(levels))

    # Stamp per-agent model & temperature configuration
    metrics.update(get_llm_metadata())

    # Save per-run JSON
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print_metrics(metrics, levels)

    rdf = result.get("rdf_output", "")
    kg_ok = bool(rdf and os.path.exists(rdf))
    summary = telemetry.finalize_run(run_dir, status="completed" if kg_ok else "no_kg", kg_ok=kg_ok,
                                     elapsed_seconds=round(elapsed, 3), dataset=dataset_name, llm=llm_name,
                                     config=config_name,
                                     final_retry_count=result.get("retry_count", 0), eval_metrics=metrics)
    if summary:  # flat telemetry columns for the experiment CSV
        metrics["llm_calls"] = summary["llm"]["calls"]
        metrics["llm_errors"] = summary["llm"]["errors"]
        metrics["prompt_tokens"] = summary["llm"]["prompt_tokens"]
        metrics["completion_tokens"] = summary["llm"]["completion_tokens"]
        metrics["generation_attempts"] = summary["generation_attempts"]
        for layer, st in summary["validation"].items():
            metrics[f"{layer}_errors_caught"] = st["errors_caught"]
            metrics[f"{layer}_errors_fixed"] = st["errors_fixed"]
            metrics[f"{layer}_ended_failing"] = st["ended_failing"]

    return metrics


# ──────────────────────────────────────────────────────────────
# Experiment configurations (ablations + baselines)
# ──────────────────────────────────────────────────────────────
# Each entry = env switches (config/settings.py) applied for that run on top of the
# environment the runner started with.  "__state__" sets initial-state fields.

EXPERIMENT_CONFIGS: dict[str, dict] = {
    "full":                     {},
    # baselines (revision plan item 5)
    "single_agent":             {"PIPELINE_MODE": "single_agent"},
    "single_agent_single_pass": {"PIPELINE_MODE": "single_agent", "SINGLE_PASS": "1"},
    # component ablations (revision plan item 4) — remove one component at a time
    "no_schema_alignment":      {"NO_SCHEMA_ALIGNMENT": "1"},
    "no_cq_guidance":           {"NO_CQ_GUIDANCE": "1"},
    "no_cq_feedback":           {"NO_CQ_FEEDBACK": "1"},
    "no_logic_refiner":         {"NO_LOGIC_REFINER": "1"},
    "no_deep_retry":            {"NO_DEEP_RETRY": "1"},
    "no_subagents":             {"NO_SUBAGENTS": "1"},
    "no_vocab_check":           {"NO_VOCAB_CHECK": "1"},
    # ontology context (tools/ontology_context.py): old plain truncation vs. compact vocabulary everywhere
    "ontology_context_raw":     {"ONTOLOGY_CONTEXT": "raw"},
    "ontology_context_compact": {"ONTOLOGY_CONTEXT": "compact"},
    "single_pass":              {"SINGLE_PASS": "1"},
    # experimental: deterministic entity planner reads the ontology file (off in "full")
    "deterministic_planner":    {"DETERMINISTIC_PLANNER": "1"},
    "with_shacl":               {"__state__": {"shacl_enabled": True}},
    "cq_validator_sparql":      {"CQ_VALIDATOR": "sparql"},
}

_BASE_ENV = dict(os.environ)  # environment at start-up (.env loaded); restored before every run

# > 1.0 means the validator never stops to ask; a CQ failure always triggers a retry (see apply_experiment_config)
EXPERIMENT_CQ_CONTINUE_THRESHOLD = "1.01"


def apply_experiment_config(name: str) -> dict:
    """Reset the environment to start-up values, then apply config `name`. Returns state overrides."""
    cfg = EXPERIMENT_CONFIGS[name]
    switch_keys = {k for c in EXPERIMENT_CONFIGS.values() for k in c if k != "__state__"}
    for key in switch_keys:
        if key in _BASE_ENV:
            os.environ[key] = _BASE_ENV[key]
        else:
            os.environ.pop(key, None)
    for key, val in cfg.items():
        if key != "__state__":
            os.environ[key] = str(val)
    # Non-interactive CQ loop: by default the CQ validator asks on the terminal whether to keep
    # retrying once >=70% of CQs pass, and auto-accepts after 5 s. In a batch that would make the
    # retry behaviour depend on who is at the keyboard, so every configuration always retries CQ
    # failures (up to RETRY_CQ_MAX) unless the configuration disables CQ feedback itself.
    if "CQ_CONTINUE_THRESHOLD" not in cfg:
        os.environ["CQ_CONTINUE_THRESHOLD"] = EXPERIMENT_CQ_CONTINUE_THRESHOLD
    return dict(cfg.get("__state__", {}))


# ──────────────────────────────────────────────────────────────
# Batch runner
# ──────────────────────────────────────────────────────────────

def run_all(
    levels: list[int],
    repeat: int = 1,
    filter_dataset: str | None = None,
    filter_llm: str | None = None,
    configs: list[str] | None = None,
) -> list[dict]:
    """Run the (dataset × LLM × configuration × repeat) experiment matrix."""
    configs = configs or ["full"]

    import fnmatch
    if filter_dataset is None:  # default matrix: the original datasets (benchmark cases run only when selected)
        datasets = {k: v for k, v in DATASETS.items() if not k.startswith("blinkg_")}
    else:  # one name, a comma list, or shell patterns such as "blinkg_s1_*"
        pats = [p.strip() for p in filter_dataset.split(",") if p.strip()]
        datasets = {k: v for k, v in DATASETS.items() if any(fnmatch.fnmatchcase(k, p) for p in pats)}
    llms = {k: v for k, v in LLM_CONFIGS.items()
            if filter_llm is None or k == filter_llm}

    if not datasets:
        print(f"[ERROR] Unknown dataset '{filter_dataset}'. Available: {list(DATASETS.keys())}")
        return []
    if not llms:
        print(f"[ERROR] Unknown LLM '{filter_llm}'. Available: {list(LLM_CONFIGS.keys())}")
        return []

    total_runs = len(datasets) * len(llms) * len(configs) * repeat
    all_metrics: list[dict] = []

    log_dir = "data/experiments"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir,
        f"experiment_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )

    current = 0
    for (ds_name, ds_cfg), (llm_name, llm_env), config_name in product(
        datasets.items(), llms.items(), configs
    ):
        for run_num in range(repeat):
            current += 1
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_tag = f"{ds_name}__{llm_name}__{config_name}__run{run_num}__{ts}"

            print(f"\n{'─' * 60}")
            print(f" EXPERIMENT {current}/{total_runs}")
            print(f" Dataset: {ds_name}  |  LLM: {llm_name}  |  Config: {config_name}  |  Run #{run_num + 1}")
            print(f"{'─' * 60}")

            try:
                m = run_single(ds_name, ds_cfg, llm_name, llm_env, levels, run_tag, config_name)
                all_metrics.append(m)
            except Exception as exc:
                err = {
                    "run_id": run_tag,
                    "dataset": ds_name,
                    "llm": llm_name,
                    "config": config_name,
                    "L1_pipeline_success": False,
                    "error": str(exc),
                }
                all_metrics.append(err)
                print(f"  [ERROR] Crashed: {exc}")

            # Append-safe CSV write after every run
            _write_csv(log_path, all_metrics)

    print(f"\n[DONE] All experiments complete.  Log -> {log_path}")
    return all_metrics


def _load_cqs(path: str) -> list[str]:
    """One CQ per line; blank lines, '#' comments and '1. ' numbering ignored."""
    import re as _re
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(_re.sub(r"^\d+[.)]\s*", "", line))
    return out


def _write_csv(path: str, rows: list[dict]) -> None:
    """Write list-of-dicts to CSV (overwrites each time, crash-safe)."""
    if not rows:
        return
    keys = sorted(set().union(*(m.keys() for m in rows)))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            # Convert non-serializable values to strings
            safe = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                    for k, v in row.items()}
            w.writerow(safe)


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run evaluation experiments for the Agentic RML Pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m evaluation.run_experiment --levels 1
  python -m evaluation.run_experiment --levels 1 2 3 --repeat 3
  python -m evaluation.run_experiment --levels 2 3 --dataset bikeshare_weather --llm gemma3-12b
  python -m evaluation.run_experiment --levels 1 3 --repeat 5
  python -m evaluation.run_experiment --levels 1 2 3 --repeat 5 --configs full single_agent single_agent_single_pass
        """,
    )
    parser.add_argument(
        "--levels", nargs="+", type=int, required=True,
        choices=[1, 2, 3],
        help="Evaluation levels to run (any combination of 1, 2, 3).",
    )
    parser.add_argument(
        "--repeat", type=int, default=1,
        help="Number of repetitions per (dataset, LLM) pair (default: 1).",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Run only these datasets: a name, a comma list, or a pattern such as 'blinkg_s1_*'. "
             f"Available: {list(DATASETS.keys())}",
    )
    parser.add_argument(
        "--llm", type=str, default=None,
        help=f"Run only this LLM config. Available: {list(LLM_CONFIGS.keys())}",
    )
    parser.add_argument(
        "--configs", nargs="+", default=["full"], choices=list(EXPERIMENT_CONFIGS),
        metavar="CONFIG",
        help=f"Pipeline configurations to run (default: full). Available: {list(EXPERIMENT_CONFIGS)}",
    )

    args = parser.parse_args()

    print(f"\nEvaluation levels: {sorted(args.levels)}")
    print(f"Repetitions:       {args.repeat}")
    if args.dataset:
        print(f"Dataset filter:    {args.dataset}")
    if args.llm:
        print(f"LLM filter:        {args.llm}")
    print(f"Configurations:    {args.configs}")
    print()

    run_all(
        levels=sorted(args.levels),
        repeat=args.repeat,
        filter_dataset=args.dataset,
        filter_llm=args.llm,
        configs=args.configs,
    )


if __name__ == "__main__":
    main()

