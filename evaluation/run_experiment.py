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
import glob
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
        "cqs_blinded": "data/input/blinded_cqs/cqs_blinded_imdb.txt",
        "test_queries": "data/input/hofer-imdb/diamond/test_queries.json",
    },
    # Hofer et al.'s ORIGINAL input (their repo, data/kg-pipeline): a single film object with involvedPeople.
    # movie_data.json above is a restructured copy; the gold KG is identical. Use this for the matched
    # comparison with their method (config hofer_prompting) and report both metric sets.
    "imdb_hofer_original": {
        "csv_path": "data/kg-pipeline/experiments/llm4rml/diamonds-json/diamonds.json",
        "ontology_path": "data/kg-pipeline/experiments/llm4rml/ontology.ttl",
        "gold_kg_path": "data/kg-pipeline/experiments/llm4rml/diamonds-json/diamonds-reference.nt",
        "base_uri": "http://mykg.org/resource/",   # the namespace their prompt prescribes
        "cqs": "data/input/hofer-imdb/diamond/cqs.txt",
        "cqs_blinded": "data/input/blinded_cqs/cqs_blinded_imdb.txt",
        "test_queries": "data/input/hofer-imdb/diamond/test_queries.json",
        "hofer_metrics": True,
    },
    "imdb_diamonds_csv": {
        "csv_path": "data/input/hofer-imdb/diamond/movie_data.csv",
        "ontology_path": "data/input/hofer-imdb/ontology.ttl",
        "gold_kg_path": "data/input/hofer-imdb/diamond/diamonds-reference.nt",
        "base_uri": "http://example.com/",
        "cqs": "data/input/hofer-imdb/diamond/cqs.txt",
        "cqs_blinded": "data/input/blinded_cqs/cqs_blinded_imdb.txt",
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
        "cqs_blinded": "data/input/blinded_cqs/cqs_blinded_gtfs_madrid.txt",
    },
    "gtfs_madrid_real_full": {
        "csv_path": "data/input/gtfs-madrid-real/csv",
        "ontology_path": "data/input/gtfs-madrid-real/ontology/gtfs-ontology-merged.ttl",
        "gold_kg_path": "data/input/gtfs-madrid-real/gold/gold_kg.nt",
        "base_uri": "http://transport.linkeddata.es/madrid/metro/",
        "cqs_blinded": "data/input/blinded_cqs/cqs_blinded_gtfs_madrid.txt",
    },
    # Credit Fraud (Sparkov-simulated Kaggle data): card-clustered stratified sample of the full test file,
    # 974 rows / 20% fraud (scripts/prepare_credit_fraud.py, seed 42); gold = the reference mapping on it
    "credit_fraud_sample": {
        "csv_path": "data/input/kaggle/Credit_Fraud/fraud_sample.csv",
        "ontology_path": "data/input/kaggle/Credit_Fraud/cf-ontology.ttl",
        "gold_kg_path": "data/input/kaggle/Credit_Fraud/gold_kg_sample.nt",
        "base_uri": "http://example.org/fraud#",
        "test_queries": "data/input/kaggle/Credit_Fraud/test_queries_sample.json",
        "cqs": "data/input/kaggle/Credit_Fraud/cqs.txt",   # the 11 guidance CQs (same for every configuration)
        "cqs_blinded": "data/input/blinded_cqs/cqs_blinded_credit_fraud.txt",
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

# Noisy variants (scripts/make_noisy_variants.py, item 16): noisy_<dataset>_<headers|dates|nulls|all>, each with
# its exact gold KG and test queries; same ontology, base URI and guidance CQs as the clean dataset.
_NOISY = {
    "credit_fraud": {"ontology_path": "data/input/kaggle/Credit_Fraud/cf-ontology.ttl",
                     "base_uri": "http://example.org/fraud#",
                     "cqs": "data/input/kaggle/Credit_Fraud/cqs.txt",
                     "cqs_blinded": "data/input/blinded_cqs/cqs_blinded_credit_fraud.txt"},
    "gtfs_core": {"ontology_path": "data/input/gtfs-madrid-real/ontology/gtfs-ontology-merged.ttl",
                  "base_uri": "http://transport.linkeddata.es/madrid/metro/",
                  "cqs_blinded": "data/input/blinded_cqs/cqs_blinded_gtfs_madrid.txt"},
}
for _ds, _base in _NOISY.items():
    for _v in ("headers", "dates", "nulls", "all"):
        _d = f"data/input/noisy/{_ds}/{_v}"
        if os.path.isdir(_d):
            _files = sorted(f for f in os.listdir(_d) if f.endswith(".csv"))
            DATASETS[f"noisy_{_ds}_{_v}"] = {
                "csv_path": ",".join(f"{_d}/{f}" for f in _files) if len(_files) > 1 else f"{_d}/{_files[0]}",
                "gold_kg_path": f"{_d}/gold.nt", "test_queries": f"{_d}/test_queries.json", **_base}

# Scalability grid (scripts/make_scalability_grid.py, item 15): scal_w<10|25|50|100>_<small|schema|dbpedia>.
# Same synthetic product data per width; the ontology is the catalog module alone or merged into schema.org /
# DBpedia. No guidance CQs (auto). Suggested subset: the width sweep on "small" + the ontology sweep at w25.
_SCAL_ONTO = {"small": "catalog_module.ttl", "schema": "catalog_plus_schema.ttl",
              "dbpedia": "catalog_plus_dbpedia.ttl"}
for _w in (10, 25, 50, 100):
    for _lvl, _onto in _SCAL_ONTO.items():
        _d = f"data/input/scalability/w{_w}"
        if os.path.exists(f"{_d}/gold.nt") and os.path.exists(f"data/input/scalability/ontologies/{_onto}"):
            DATASETS[f"scal_w{_w}_{_lvl}"] = {
                "csv_path": f"{_d}/products.csv",
                "ontology_path": f"data/input/scalability/ontologies/{_onto}",
                "gold_kg_path": f"{_d}/gold.nt", "test_queries": f"{_d}/test_queries.json",
                "base_uri": "http://example.org/catalog/"}

# BLINKG benchmark cases (evaluation/blinkg.py), present when data/input/blinkg-main exists:
# blinkg_s1_1A .. blinkg_s1_1H (CSV; *_json / *_xml variants for single-file cases), blinkg_s2_d1 .. d6,
# blinkg_s2_complete, blinkg_s3_1, blinkg_s3_2. Run only when selected, e.g. --dataset "blinkg_s1_*".
try:
    from evaluation.blinkg import dataset_registry as _blinkg_registry
    DATASETS.update(_blinkg_registry())
except Exception as _exc:  # the benchmark is optional
    print(f"[WARN] BLINKG cases not registered: {_exc}")

LLM_CONFIGS: dict[str, dict] = {
    # default: exactly the model(s) configured in .env (provider, per-role models); the run is labelled
    # with the resolved default model, e.g. "qwen3.5-27b"
    "env": {},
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
    run_num: int = 0,
    cq_set: str = "blinded",
) -> dict:
    """Execute one full pipeline run, evaluate, and return metrics dict.

    extra_meta is merged into the manifest's "experiment" block (e.g. best-of-N group membership).
    """
    state_overrides = apply_experiment_config(config_name)

    # Apply LLM env overrides
    for key, val in llm_env.items():
        os.environ[key] = val

    # Repeats must be independent samples: with a fixed seed (and a low temperature) the provider returns
    # the same reply every time, so repeat k uses seed = base + k (still reproducible; recorded in the
    # manifest). Without LLM_SEED nothing changes.
    base_seed = _BASE_ENV.get("LLM_SEED", "").strip()
    if base_seed.lstrip("-").isdigit():
        os.environ["LLM_SEED"] = str(int(base_seed) + run_num)

    # Force fresh import so env changes take effect
    # (settings.py reads env at import-time via DEFAULT_MODEL)
    import importlib
    import config.settings as _cs
    importlib.reload(_cs)
    if llm_name == "env":  # label with the model actually used
        llm_name = str(_cs.get_llm_metadata().get("llm_default_model") or "env")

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
        "base_uri_explicit": bool(dataset_cfg.get("base_uri")),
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
    # Guidance CQs (same set for every configuration of a run batch), chosen with --cq-set:
    #   blinded  - written by an LLM of another family, blind to the gold (data/input/blinded_cqs/)
    #   original - the dataset's original list (as in the submitted paper)
    #   auto     - none given: the pipeline generates its own
    # "blinded" falls back to "original", then to "auto", when a dataset has no such list.
    cq_set_used, cq_file = resolve_cq_set(dataset_cfg, cq_set)
    if cq_file:
        initial_state["competency_questions"] = _load_cqs(cq_file)
    extra_meta = {**(extra_meta or {}), "cq_set": cq_set_used, "cq_file": cq_file}

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    telemetry.write_manifest(run_dir, initial_state,
                             extra={"experiment": {"dataset": dataset_name, "llm": llm_name,
                                                   "config": config_name, "run_tag": run_tag,
                                                   "llm_env": llm_env, **(extra_meta or {})}})

    # ---------- Execute pipeline ----------
    t0 = time.time()
    hofer_run = config_name == "hofer_prompting"
    try:
        if hofer_run:  # external baseline: the authors' method, not Automap's graph
            from evaluation.hofer_baseline import run_hofer
            hofer_result = run_hofer(dataset_cfg["csv_path"], dataset_cfg["ontology_path"], run_dir)
            print(f"  [hofer_prompting] {json.dumps(hofer_result['hofer'], default=str)[:300]}")
        else:
            for event in app.stream(initial_state, config):
                for node_name, output in event.items():
                    print(f"  [{node_name}]", end=" ")
                    if "messages" in output:
                        print(output["messages"][-1][:80])
                    else:
                        print()
    except KeyboardInterrupt:
        telemetry.finalize_run(run_dir, status="interrupted", elapsed_seconds=round(time.time() - t0, 3),
                               dataset=dataset_name, llm_label=llm_name, config=config_name)
        raise
    except BaseException as exc:
        crash = f"{type(exc).__name__}: {exc}"[:500]
        kg = os.path.join(run_dir, "knowledge_graph.nt")
        if hofer_run or not os.path.exists(kg):
            telemetry.finalize_run(run_dir, status="crashed", error=crash,
                                   elapsed_seconds=round(time.time() - t0, 3),
                                   dataset=dataset_name, llm_label=llm_name, config=config_name)
            raise
        # A KG was already produced before the crash (e.g. a provider timeout during a later repair
        # attempt): evaluate that KG instead of losing the run, and mark the run as crashed_after_kg.
        print(f"  [WARN] Crashed after a KG was produced ({crash[:120]}); evaluating the last KG")
        crashed_after_kg = crash
    else:
        crashed_after_kg = None
    elapsed = time.time() - t0

    if crashed_after_kg:
        try:
            state_values = app.get_state(config).values
        except Exception:
            state_values = {}
        result = {**initial_state, **(state_values or {}), "rdf_output": os.path.join(run_dir, "knowledge_graph.nt")}
    else:
        result = hofer_result if hofer_run else app.get_state(config).values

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
    if crashed_after_kg:
        metrics["crashed_after_kg"] = True
        metrics["error"] = crashed_after_kg

    # Datasets from Hofer et al.: every configuration (Automap and the baseline) is also scored with the
    # authors' RML_Evaluation, so results line up with their paper
    if dataset_cfg.get("hofer_metrics"):
        from evaluation.hofer_baseline import flatten_hofer, hofer_metrics
        rdf = result.get("rdf_output", "")
        if rdf and os.path.exists(rdf):
            try:
                metrics.update(flatten_hofer(hofer_metrics(rdf, dataset_cfg["gold_kg_path"])))
            except Exception as exc:
                print(f"  [WARN] Hofer metric failed: {exc}")
    if hofer_run:
        metrics.update({f"hofer_run_{k}": v for k, v in result.get("hofer", {}).items() if k != "attempts"})

    # Attach experiment metadata
    metrics["run_id"] = run_tag
    metrics["timestamp"] = datetime.now().isoformat()
    metrics["dataset"] = dataset_name
    metrics["llm"] = llm_name
    metrics["config"] = config_name
    metrics["cq_set"] = cq_set_used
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
                                     elapsed_seconds=round(elapsed, 3), dataset=dataset_name, llm_label=llm_name,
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
    # external baseline (evaluation/hofer_baseline.py): Hofer et al.'s prompt, one RML generation + up to
    # 2 Turtle repairs, executed with RMLMapper-Java; same model and temperature as Automap's generators
    "hofer_prompting":          {},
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

CQ_SETS = ("blinded", "original", "auto")

# Named dataset groups for --dataset suite:<name> (shell patterns, see DATASETS)
SUITES: dict[str, list[str]] = {
    "main":        ["imdb_hofer_original", "credit_fraud_sample", "gtfs_madrid_real_core"],
    "blinkg":      ["blinkg_s1_1?", "blinkg_s2_d?", "blinkg_s3_?"],
    "noisy":       ["noisy_*"],
    "scalability": ["scal_w*_small", "scal_w25_schema", "scal_w25_dbpedia"],   # width sweep + ontology sweep
    "scalability_full": ["scal_*"],
    # one run of each kind of input, to catch problems cheaply before the final batch
    "pilot":       ["imdb_hofer_original", "credit_fraud_sample", "gtfs_madrid_real_core", "blinkg_s1_1F",
                    "blinkg_s2_d1", "noisy_credit_fraud_all", "scal_w10_small"],
}


def resolve_cq_set(dataset_cfg: dict, cq_set: str) -> tuple[str, str | None]:
    """(set actually used, CQ file or None for auto)."""
    order = {"blinded": ["cqs_blinded", "cqs"], "original": ["cqs"], "auto": []}[cq_set]
    for key in order:
        if dataset_cfg.get(key):
            return ("blinded" if key == "cqs_blinded" else "original"), dataset_cfg[key]
    return "auto", None


def run_all(
    levels: list[int],
    repeat: int = 1,
    filter_dataset: str | None = None,
    filter_llm: str | None = None,
    configs: list[str] | None = None,
    cq_set: str = "blinded",
    resume: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    """Run the (dataset × LLM × configuration × repeat) experiment matrix."""
    configs = configs or ["full"]

    import fnmatch
    if filter_dataset is None:  # default matrix: the original datasets (benchmark cases run only when selected)
        datasets = {k: v for k, v in DATASETS.items() if not k.startswith("blinkg_")}
    else:  # one name, a comma list, shell patterns such as "blinkg_s1_*", or suite:<name>
        pats = []
        for p in (x.strip() for x in filter_dataset.split(",") if x.strip()):
            if p.startswith("suite:"):
                if p[6:] not in SUITES:
                    print(f"[ERROR] Unknown suite '{p[6:]}'. Available: {list(SUITES)}")
                    return []
                pats += SUITES[p[6:]]
            else:
                pats.append(p)
        datasets = {k: v for k, v in DATASETS.items() if any(fnmatch.fnmatchcase(k, p) for p in pats)}
    llms = {k: v for k, v in LLM_CONFIGS.items()
            if filter_llm in (None, "all") or k == filter_llm}

    if not datasets:
        print(f"[ERROR] Unknown dataset '{filter_dataset}'. Available: {list(DATASETS.keys())}")
        return []
    if not llms:
        print(f"[ERROR] Unknown LLM '{filter_llm}'. Available: {list(LLM_CONFIGS.keys())}")
        return []

    # Plan: repeats are the OUTER loop, so if a batch stops early (budget, interruption) every
    # dataset x configuration has the same number of finished runs.
    plan = [(run_num, ds_name, ds_cfg, llm_name, llm_env, config_name)
            for run_num in range(repeat)
            for (ds_name, ds_cfg), (llm_name, llm_env), config_name in product(datasets.items(), llms.items(), configs)]
    done = completed_runs() if resume else set()
    # key on the CQ set actually used (a dataset without blinded CQs falls back to original/auto)
    todo = [p for p in plan if (p[1], p[5], resolve_cq_set(p[2], cq_set)[0], p[0]) not in done]
    if resume:
        print(f"[resume] {len(plan) - len(todo)} of {len(plan)} planned run(s) already finished on this commit; "
              f"{len(todo)} to run")
    if dry_run:
        for run_num, ds_name, _, llm_name, _, config_name in todo:
            print(f"  would run: {ds_name:28s} {config_name:26s} "
                  f"cq_set={resolve_cq_set(datasets[ds_name], cq_set)[0]:8s} repeat {run_num + 1}")
        return []
    total_runs = len(todo)
    all_metrics: list[dict] = []

    log_dir = "data/experiments"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir,
        f"experiment_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )

    current = 0
    for run_num, ds_name, ds_cfg, llm_name, llm_env, config_name in todo:
        if True:
            current += 1
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_tag = f"{ds_name}__{llm_name}__{config_name}__run{run_num}__{ts}"

            print(f"\n{'─' * 60}")
            print(f" EXPERIMENT {current}/{total_runs}")
            print(f" Dataset: {ds_name}  |  LLM: {llm_name}  |  Config: {config_name}  |  Run #{run_num + 1}")
            print(f"{'─' * 60}")

            try:
                m = run_single(ds_name, ds_cfg, llm_name, llm_env, levels, run_tag, config_name,
                               extra_meta={"repeat": run_num}, run_num=run_num, cq_set=cq_set)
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
                if is_quota_error(exc):
                    _write_csv(log_path, all_metrics)
                    print("\n[STOPPED] The LLM provider reports insufficient credit/quota or a request limit. Top up "
                          "or wait for the limit to reset, then rerun the same command: finished runs are skipped.")
                    raise QuotaExhausted(str(exc)) from exc

            # Append-safe CSV write after every run
            _write_csv(log_path, all_metrics)

    print(f"\n[DONE] All experiments complete.  Log -> {log_path}")
    return all_metrics


class QuotaExhausted(RuntimeError):
    """The provider refused further calls for lack of credit; the batch stops (exit code 3)."""


def is_quota_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    # a rate limit that survived the client's and the node's retries (minutes of waiting) is a daily/hourly
    # limit of a free tier: stop the batch too, so it can be resumed later instead of failing every run
    if "ratelimiterror" in text or "error code: 429" in text:
        return True
    if "error code: 402" in text or "insufficient credits" in text or "insufficient balance" in text:
        return True     # OpenRouter / ModelScope: out of credit
    return "insufficient_user_quota" in text or "insufficient_quota" in text or \
        ("quota" in text and ("403" in text or "429" in text or "permissiondenied" in text))


def completed_runs() -> set[tuple]:
    """(dataset, config, cq_set, repeat) of runs finished on the CURRENT commit with unmodified code.

    Finished = evaluated (metrics.json written): a run that ended without a KG is a valid result and is not
    repeated; a crashed run (provider error, quota, interruption) is. Runs from another commit or with
    uncommitted code changes never count, so a resumed batch stays on one code version."""
    from config.telemetry import _git
    head = _git("rev-parse", "HEAD")
    out = set()
    for mp in glob.glob(os.path.join("data", "experiments", "*", "run_manifest.json")):
        run_dir = os.path.dirname(mp)
        if not os.path.exists(os.path.join(run_dir, "metrics.json")):
            continue
        try:
            with open(mp, encoding="utf-8") as f:
                man = json.load(f)
            with open(os.path.join(run_dir, "metrics.json"), encoding="utf-8") as f:
                met = json.load(f)
        except (OSError, ValueError):
            continue
        git = man.get("git") or {}
        if git.get("commit") != head or git.get("code_dirty", True):
            continue
        if met.get("error") and not met.get("crashed_after_kg"):
            continue
        exp = man.get("experiment") or {}
        out.add((exp.get("dataset"), exp.get("config"), exp.get("cq_set") or "", exp.get("repeat")))
    return out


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
        help="Run only these datasets: a name, a comma list, a pattern such as 'blinkg_s1_*', or "
             "suite:<main|blinkg|noisy|scalability|scalability_full|pilot>. "
             f"Available: {list(DATASETS.keys())}",
    )
    parser.add_argument(
        "--llm", type=str, default="env",
        help="LLM preset (default: env = the models in .env). 'all' runs every preset. "
             f"Available: {list(LLM_CONFIGS.keys())}",
    )
    parser.add_argument("--resume", action="store_true",
                        help="Skip runs already finished on this commit (same dataset, config, CQ set, repeat).")
    parser.add_argument("--dry-run", action="store_true", help="List the runs that would be executed, then exit.")
    parser.add_argument(
        "--cq-set", default="blinded", choices=list(CQ_SETS),
        help="Guidance CQs: blinded (LLM of another family, blind to the gold; default), original (the "
             "dataset's original list) or auto (none given, the pipeline generates its own).",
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
    print(f"Guidance CQs:      {args.cq_set}")
    print()

    try:
        run_all(levels=sorted(args.levels), repeat=args.repeat, filter_dataset=args.dataset,
                filter_llm=args.llm, configs=args.configs, cq_set=args.cq_set,
                resume=args.resume, dry_run=args.dry_run)
    except QuotaExhausted:
        sys.exit(3)


if __name__ == "__main__":
    main()

