"""
evaluation/rescore.py
=====================
Re-evaluate existing run folders with the current metrics (canonical / strict triple F1, false-match
analysis, correct-placement coverage, held-out query answers) without re-running the pipeline.

Writes <run_dir>/eval_metrics_rescored.json. The original eval_metrics.json is never touched.

    python -m evaluation.rescore --runs data/output/run_A data/output/run_B \\
        --gold data/input/hofer-imdb/diamond/diamonds-reference.nt \\
        --test-queries data/input/hofer-imdb/diamond/test_queries.json \\
        [--source data/input/hofer-imdb/diamond/movie_data.csv]

--source is the input file the runs were built from. If omitted, it's read from each run's run_manifest.json
(runs from before the manifest existed need --source).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import evaluate

RESCORED = "eval_metrics_rescored.json"


def _load(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _profile(src: str, fmt: str) -> dict | None:
    """Rebuild the input profile when the run folder has none (multi-file / nested input only)."""
    if fmt == "csv":
        return None
    import tempfile
    from tools.source_profiler import profile_input
    try:
        return profile_input(src, tempfile.mkdtemp(prefix="rescore_profile_")).to_dict()
    except Exception:
        return None


def rescore_run(run_dir: str, gold: str, test_queries: str | None, source: str | None,
                levels: list[int], ontology: str | None = None) -> dict | None:
    kg = os.path.join(run_dir, "knowledge_graph.nt")
    if not os.path.isfile(kg):
        print(f"  [skip] {run_dir}: no knowledge_graph.nt")
        return None
    manifest = _load(os.path.join(run_dir, "run_manifest.json")) or {}
    src = source or (manifest.get("inputs") or {}).get("data_path")
    from tools.source_profiler import detect_format
    try:
        fmt = detect_format(src) if src else None
    except ValueError:
        fmt = None
    if not fmt:
        print(f"  [skip] {run_dir}: input file unknown — pass --source")
        return None
    sv = _load(os.path.join(run_dir, "sparql_validation.json"))
    result = {
        "yarrrml_output": open(os.path.join(run_dir, "final_mapping.yaml"), encoding="utf-8").read()
        if os.path.isfile(os.path.join(run_dir, "final_mapping.yaml")) else "",
        "rdf_output": os.path.abspath(kg), "csv_path": src, "run_dir": run_dir,
        "ontology_path": ontology or (manifest.get("inputs") or {}).get("ontology_path"),
        "base_uri": (manifest.get("inputs") or {}).get("base_uri"),
        "input_format": fmt,
        "input_profile": _load(os.path.join(run_dir, "sources", "input_profile.json")) or _profile(src, fmt),
        "retry_count": (_load(os.path.join(run_dir, "run_summary.json")) or {}).get("final_retry_count", 0),
        "sparql_validation_results": sv.get("results", sv) if isinstance(sv, dict) else (sv or []),
    }
    m = evaluate(levels, result, gold, test_queries_path=test_queries)
    m["rescored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    m["rescore_inputs"] = {"gold": gold, "test_queries": test_queries, "source": src}
    with open(os.path.join(run_dir, RESCORED), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, default=str)
    return m


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Re-evaluate run folders with the current metrics.")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--test-queries")
    ap.add_argument("--source")
    ap.add_argument("--ontology", help="ontology file (for the vocabulary metric); default: from run_manifest.json")
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    a = ap.parse_args(argv)
    cols = ["L2_canon_f1", "L2_canon_link_f1", "L5_qa_f1", "L3_placement_coverage",
            "L2_vocab_hallucination_rate", "L2_norm_triple_f1", "L2_fm_false_matches"]
    print(f"{'run':28s}" + "".join(f"{c.replace('L2_', '').replace('L5_', '').replace('L3_', ''):>18s}" for c in cols))
    for rd in a.runs:
        m = rescore_run(rd.rstrip("/"), a.gold, a.test_queries, a.source, a.levels, a.ontology)
        if m:
            print(f"{os.path.basename(rd.rstrip('/')):28s}" + "".join(f"{str(m.get(c, '–')):>18s}" for c in cols))


if __name__ == "__main__":
    main()
