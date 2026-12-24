"""
config/telemetry.py
===================
Run telemetry for reproducible experiments (revision plan items 1-3).

Every run directory gets:

    run_manifest.json               what produced the run: git commit, packages, models, seeds,
                                    temperatures, retry caps, env flags, input hashes, prompt fingerprints
    telemetry/llm_calls.jsonl       one line per LLM call: node, role, model, tokens, latency, status
    telemetry/node_events.jsonl     one line per graph-node execution: node, attempt, start, duration
    telemetry/validation_events.jsonl
                                    one line per validator verdict: layer, attempt, pass/fail, the
                                    individual errors (category + stable signature)
    telemetry/kg_first_attempt.nt   the first KG that materialised (attempt-1 vs final quality)
    run_summary.json                totals + per-layer self-correction statistics (summarize_run)

Wiring
------
* config/settings.get_llm() attaches LLMTelemetryCallback to every ChatOpenAI client.
* graph/workflow.py wraps every node with instrument_node(), which also emits validation events.
* main.py / evaluation/run_experiment.py call start_run(), write_manifest() and finalize_run().
  Under LangGraph Studio the node wrapper starts the run from state["run_dir"] on its own.

Set TELEMETRY=0 to disable everything. Logging failures never break the pipeline.
"""

from __future__ import annotations

import contextvars
import functools
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from statistics import mean
from typing import Any

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError:  # keeps the pure summarising code importable without LangChain (dashboard, tests)
    BaseCallbackHandler = object  # type: ignore[assignment,misc]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TELEMETRY_SUBDIR = "telemetry"
LLM_LOG = "llm_calls.jsonl"
NODE_LOG = "node_events.jsonl"
VALIDATION_LOG = "validation_events.jsonl"
FIRST_KG = "kg_first_attempt.nt"
MANIFEST = "run_manifest.json"
SUMMARY = "run_summary.json"

# graph node -> validation layer
LAYER_OF_NODE = {
    "validate_yarrrml": "syntax",
    "refine_logic": "logic",
    "generate_kg": "materialization",
    "shacl_validate": "shacl",
    "sparql_validate_cqs": "cq",
}
LAYER_ORDER = ["syntax", "logic", "materialization", "shacl", "cq"]

_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.I)
_ENV_PREFIXES = ("RETRY_", "CQ_", "LLM_", "STRUCTURED_OUTPUT", "BASE_URI", "INPUT_", "TELEMETRY",
                 "NO_", "SINGLE_", "PIPELINE_MODE", "DEBUG_PIPELINE", "COMET_MODEL", "LM_STUDIO_URL", "OPENROUTER_",
                 "ONTOLOGY_", "VOCAB_")
_PACKAGES = ("langchain", "langchain-core", "langchain-openai", "langgraph", "morph-kgc", "yatter",
             "rdflib", "pyoxigraph", "pyshacl", "pandas", "openai")

_lock = threading.RLock()
_node_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("telemetry_node", default=None)
_run: dict[str, Any] = {"dir": None, "seq": 0, "node": None, "first_kg_saved": False, "gpu": None}


# --------------------------------------------------------------------------- #
# Run lifecycle
# --------------------------------------------------------------------------- #

def enabled() -> bool:
    return os.getenv("TELEMETRY", "1").strip().lower() not in ("0", "false", "no", "off")


def run_dir() -> str | None:
    return _run["dir"]


def telemetry_dir(rdir: str) -> str:
    return os.path.join(rdir, TELEMETRY_SUBDIR)


def start_run(rdir: str) -> None:
    """Point all telemetry at `rdir` (idempotent for the same directory)."""
    if not enabled() or not rdir:
        return
    rdir = os.path.abspath(rdir)
    with _lock:
        if _run["dir"] == rdir:
            return
        if _run["gpu"]:
            _run["gpu"].stop()
        os.makedirs(telemetry_dir(rdir), exist_ok=True)
        _run.update({"dir": rdir, "seq": 0, "node": None,
                     "first_kg_saved": os.path.exists(os.path.join(telemetry_dir(rdir), FIRST_KG)),
                     "gpu": _GpuSampler.maybe_start()})


def _ensure_run(state: dict) -> None:
    rdir = state.get("run_dir") if isinstance(state, dict) else None
    if rdir and os.path.abspath(rdir) != _run["dir"]:
        start_run(rdir)
        if not os.path.exists(os.path.join(rdir, MANIFEST)):
            _safe(write_manifest, rdir, state)


def _next_seq() -> int:
    with _lock:
        _run["seq"] += 1
        return _run["seq"]


def _write(name: str, record: dict) -> None:
    rdir = _run["dir"]
    if not rdir or not enabled():
        return
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _lock:
        with open(os.path.join(telemetry_dir(rdir), name), "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # telemetry must never break a run
        print(f"    [telemetry] {getattr(fn, '__name__', fn)} failed: {exc}")
        return None


def current_node() -> str | None:
    return _node_var.get() or _run["node"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------- #
# 1. LLM calls
# --------------------------------------------------------------------------- #

def _content_chars(content) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(c.get("text", "")) if isinstance(c, dict) else len(str(c)) for c in content)
    return len(str(content or ""))


def _usage(response) -> tuple[int | None, int | None, int | None, str | None]:
    """(prompt_tokens, completion_tokens, reasoning_tokens, finish_reason) from an LLMResult."""
    p = c = r = None
    finish = None
    out = getattr(response, "llm_output", None) or {}
    tu = out.get("token_usage") or out.get("usage") or {}
    if tu:
        p, c = tu.get("prompt_tokens"), tu.get("completion_tokens")
        r = (tu.get("completion_tokens_details") or {}).get("reasoning_tokens")
    gens = getattr(response, "generations", None) or []
    if gens and gens[0]:
        g = gens[0][0]
        finish = (getattr(g, "generation_info", None) or {}).get("finish_reason")
        msg = getattr(g, "message", None)
        um = getattr(msg, "usage_metadata", None) if msg is not None else None
        if um and p is None:
            p, c = um.get("input_tokens"), um.get("output_tokens")
            r = (um.get("output_token_details") or {}).get("reasoning")
        if msg is not None and finish is None:
            finish = (getattr(msg, "response_metadata", None) or {}).get("finish_reason")
    return p, c, r, finish


def _response_chars(response) -> int:
    total = 0
    for batch in getattr(response, "generations", None) or []:
        for g in batch:
            msg = getattr(g, "message", None)
            total += _content_chars(msg.content) if msg is not None else len(getattr(g, "text", "") or "")
            tc = getattr(msg, "tool_calls", None) if msg is not None else None
            if tc:
                total += len(json.dumps(tc, default=str))
    return total


class LLMTelemetryCallback(BaseCallbackHandler):  # type: ignore[misc,valid-type]
    """Attached to each ChatOpenAI client by get_llm(); writes llm_calls.jsonl."""

    raise_error = False

    def __init__(self, role: str | None, model: str, temperature: float | None = None):
        super().__init__()
        self.role, self.model, self.temperature = role, model, temperature
        self._starts: dict[Any, tuple] = {}

    def _start(self, run_id, chars: int) -> None:
        self._starts[run_id] = (time.perf_counter(), _now(), current_node(), chars)

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        if enabled():
            self._start(run_id, sum(_content_chars(m.content) for batch in messages for m in batch))

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        if enabled():
            self._start(run_id, sum(len(p) for p in prompts))

    def _record(self, run_id, status: str, response=None, error: BaseException | None = None) -> None:
        t0, started, node, in_chars = self._starts.pop(run_id, (None, None, current_node(), 0))
        p = c = r = finish = None
        out_chars = 0
        if response is not None:
            p, c, r, finish = _usage(response)
            out_chars = _response_chars(response)
        estimated = p is None or c is None
        if p is None:
            p = round(in_chars / 4)
        if c is None:
            c = round(out_chars / 4)
        _write(LLM_LOG, {
            "seq": _next_seq(), "started_at": started, "ended_at": _now(),
            "node": node, "role": self.role, "model": self.model, "temperature": self.temperature,
            "status": status, "error": (f"{type(error).__name__}: {error}"[:500] if error else None),
            "prompt_tokens": p, "completion_tokens": c, "reasoning_tokens": r,
            "tokens_estimated": estimated, "finish_reason": finish,
            "prompt_chars": in_chars, "completion_chars": out_chars,
            "latency_s": round(time.perf_counter() - t0, 3) if t0 else None,
        })

    def on_llm_end(self, response, *, run_id, **kwargs):
        if enabled():
            _safe(self._record, run_id, "ok", response=response)

    def on_llm_error(self, error, *, run_id, **kwargs):
        if enabled():
            _safe(self._record, run_id, "error", error=error)


def llm_callbacks(role: str | None, model: str, temperature: float | None) -> list:
    if not enabled() or BaseCallbackHandler is object:
        return []
    return [LLMTelemetryCallback(role, model, temperature)]


# --------------------------------------------------------------------------- #
# Node wrapper + 2. validation events
# --------------------------------------------------------------------------- #

def _attempts(node: str, state: dict) -> dict:
    gen = int(state.get("retry_count", 0) or 0)
    return {
        # generation attempt the node works on (the coordinator increments retry_count on exit)
        "attempt": gen + 1 if node == "generate_yarrrml" else gen,
        "cq_round": int(state.get("cq_sparql_retry_count", 0) or 0),
        "shacl_round": int(state.get("shacl_retry_count", 0) or 0),
    }


def instrument_node(name: str, fn):
    """Wrap a LangGraph node: node timing, LLM-call attribution and validation events."""

    @functools.wraps(fn)
    def wrapper(state):
        if not enabled():
            return fn(state)
        _safe(_ensure_run, state)
        info = _attempts(name, state if isinstance(state, dict) else {})
        token = _node_var.set(name)
        _run["node"] = name
        started, t0 = _now(), time.perf_counter()
        out, error = None, None
        try:
            out = fn(state)
            return out
        except BaseException as exc:
            error = exc
            raise
        finally:
            _node_var.reset(token)
            _run["node"] = None
            seq = _next_seq()
            _write(NODE_LOG, {"seq": seq, "node": name, **info, "started_at": started, "ended_at": _now(),
                              "duration_s": round(time.perf_counter() - t0, 3),
                              "status": "error" if error else "ok",
                              "error": f"{type(error).__name__}: {error}"[:500] if error else None})
            if error is None and name in LAYER_OF_NODE:
                _safe(_record_validation, name, state, out or {}, info, seq)

    return wrapper


_NUM = re.compile(r"\d+")
_WS = re.compile(r"\s+")


def _signature(category: str, text: str, n: int = 140) -> str:
    """Stable id for 'the same error' across attempts (numbers and spacing ignored)."""
    return f"{category}:{_WS.sub(' ', _NUM.sub('#', text.lower())).strip()[:n]}"


def _err(category: str, text: str, key: str | None = None) -> dict:
    return {"category": category, "signature": f"{category}:{key}" if key is not None else _signature(category, text),
            "text": text.strip()[:400]}


def _bracket_list(text: str) -> list[str]:
    m = re.search(r"\[([^\]]*)\]", text)
    return [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()] if m else []


def _syntax_errors(fb: str) -> list[dict]:
    text = fb.split("SYNTAX_ERROR:", 1)[-1].strip()
    low = text.lower()
    if re.search(r"duplicate key|duplicatekey|found duplicate", low):
        cat = "yaml_duplicate_key"
    elif re.search(r"scanner|parser|while parsing|while scanning|mapping values are not allowed|"
                   r"could not find expected|found character|expected <block end>", low):
        cat = "yaml_syntax"
    elif "translation failed" in low or "rml" in low:
        cat = "rml_translation"
    else:
        cat = "syntax_other"
    first = text.splitlines()[0] if text else "unknown"
    return [_err(cat, first)]


_LOGIC_RULES = [
    ("VOCAB_ERROR [WRONG KIND]", "vocab_wrong_kind"),
    ("VOCAB_ERROR [WRONG ROLE", "vocab_wrong_role"),
    ("VOCAB_ERROR", "vocab_unknown_term"),
    ("COLUMN COVERAGE", "column_coverage"),
    ("PREFIX COMPLETENESS", "prefix_missing"),
    ("DISCONNECTED", "disconnected_mapping"),
    ("ISLAND", "disconnected_mapping"),
    ("FOREIGN FIELD REFERENCE", "foreign_field_reference"),
    ("IS REUSED FOR COLUMNS", "duplicate_predicate"),
    ("DUPLICATE", "duplicate_predicate"),
    ("CLASS WARNING", "class_not_in_ontology"),
    ("DATATYPE", "datatype"),
    ("TEMPLATE", "iri_template"),
]


def _logic_errors(fb: str) -> list[dict]:
    body = fb.split("LOGIC_ERROR:", 1)[-1]
    if "STRUCTURAL PROBLEMS" in body:
        items = []
        for line in body.splitlines():
            m = re.match(r"^\s{1,4}\d+\.\s+(.*)", line)
            if not m:
                if items and not line.strip():
                    break  # numbered block ended; the rest are instructions
                continue
            text = m.group(1)
            up = text.upper()
            cat = next((c for k, c in _LOGIC_RULES if k in up), "structural_other")
            if cat in ("column_coverage", "prefix_missing"):
                names = _bracket_list(text) or [text]
                items += [_err(cat, f"{cat.replace('_', ' ')}: {n}", key=n) for n in names]
            else:
                items.append(_err(cat, text))
        if items:
            return items
    # LLM semantic review: wording changes between attempts, so all issues share one signature.
    lines = [l.strip(" -*\t") for l in body.splitlines() if l.strip()]
    issues = [l for l in lines if re.match(r"^(\d+[.)]|issue|problem|error)", l, re.I)] or lines[:1] or ["llm review"]
    return [{"category": "llm_review", "signature": "llm_review:review", "text": " | ".join(issues[:8])[:400]}]


def _shacl_errors(out: dict, fb: str) -> list[dict]:
    viols = out.get("_prev_shacl_violations") or []
    if not viols:
        return [_err("shacl_other", fb[:300] or "SHACL violation")]
    items = []
    for v in viols:
        v = str(v)
        m = re.search(r"(\w+?)(?:ConstraintComponent)", v) or re.search(r"sh:(\w+)", v)
        cat = f"shacl_{m.group(1).lower()}" if m else "shacl_other"
        core = re.sub(r"\(\s*[#\d]+\s*(?:nodes?|times?|violations?)[^)]*\)", "", v)  # drop counts
        core = re.sub(r"e\.g\..*$", "", core, flags=re.I)                              # drop examples
        items.append(_err(cat, v, key=_signature(cat, core).split(":", 1)[1]))
    return items


def _cq_errors(results: list[dict]) -> list[dict]:
    items = []
    for r in results:
        if r.get("passed") is not False:
            continue
        diag = str(r.get("diagnosis") or "").lower()
        if "missing" in diag or "no kg relation" in diag or "not represented" in diag:
            cat = "cq_concept_missing"
        elif "path" in diag or "broke" in diag:
            cat = "cq_path_broken"
        else:
            cat = "cq_not_covered"
        cq = str(r.get("cq", ""))
        items.append({"category": cat, "signature": "cq:" + _WS.sub(" ", cq.lower()).strip()[:200],
                      "text": f"{cq} — {r.get('diagnosis', '')}"[:400], "source": r.get("source")})
    return items


def _count_lines(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def _retry_cap(layer: str) -> int | None:
    from config import settings  # lazy: settings imports this module
    return {"syntax": settings.RETRY_SYNTAX_MAX, "logic": settings.RETRY_LOGIC_MAX,
            "shacl": settings.RETRY_SHACL_MAX, "cq": settings.RETRY_CQ_MAX}.get(layer)


def failure_signature(node: str, out: dict) -> tuple[str | None, bool | None, frozenset]:
    """(layer, passed, signatures of the BLOCKING errors) of a validator node's output; passed=None when the
    node did not validate anything (SHACL skipped, no CQs). Used to detect a loop that is stuck: the same
    failure twice in a row. Works whether or not telemetry is enabled."""
    layer = LAYER_OF_NODE.get(node)
    if layer is None or layer == "materialization":
        return layer, None, frozenset()
    fb = str((out or {}).get("feedback", "") or "")
    if layer == "syntax":
        passed = fb.startswith("PASSED")
        errors = [] if passed else _syntax_errors(fb)
    elif layer == "logic":
        passed = "APPROVED" in fb and "LOGIC_ERROR" not in fb
        errors = [] if passed else _logic_errors(fb)
    elif layer == "shacl":
        if "SHACL_SKIP" in fb or not fb:
            return layer, None, frozenset()
        passed = "SHACL_PASSED" in fb
        errors = [] if passed else _shacl_errors(out, fb)
    else:
        results = (out or {}).get("sparql_validation_results") or []
        if not results:
            return layer, None, frozenset()
        errors = _cq_errors(results)
        passed = not errors
    return layer, passed, frozenset(e["signature"] for e in errors)


def _record_validation(node: str, state: dict, out: dict, info: dict, seq: int) -> None:
    layer = LAYER_OF_NODE[node]
    fb = str(out.get("feedback", "") or "")
    extra: dict[str, Any] = {}
    msgs = " ".join(str(m) for m in (out.get("messages") or []))

    if layer == "syntax":
        passed = fb.startswith("PASSED")
        errors = [] if passed else _syntax_errors(fb)
        extra["auto_repaired"] = "auto-repair" in msgs
    elif layer == "logic":
        passed = "APPROVED" in fb and "LOGIC_ERROR" not in fb
        errors = [] if passed else _logic_errors(fb)
        extra["auto_fixed_yarrrml"] = bool(out.get("yarrrml_output"))
        # VOCAB_ERRORs past their retry budget are reported but no longer block: they are still errors
        # (kept open in the statistics), flagged as advisory.
        for adv in out.get("vocab_advisories") or []:
            for e in _logic_errors("LOGIC_ERROR: STRUCTURAL PROBLEMS DETECTED\n  1. " + adv):
                errors.append({**e, "advisory": True})
        extra["advisories"] = len(out.get("vocab_advisories") or [])
    elif layer == "materialization":
        rdf = out.get("rdf_output")
        passed = bool(rdf and os.path.exists(rdf))
        errors = [] if passed else [_err("kg_generation_error", msgs or "no KG produced")]
        if passed:
            extra["triples"] = _count_lines(rdf)
            if not _run["first_kg_saved"] and _run["dir"]:
                shutil.copyfile(rdf, os.path.join(telemetry_dir(_run["dir"]), FIRST_KG))
                _run["first_kg_saved"] = True
                extra["saved_as_first_kg"] = True
    elif layer == "shacl":
        if "SHACL_SKIP" in fb:
            return
        passed = "SHACL_PASSED" in fb
        errors = [] if passed else _shacl_errors(out, fb)
        extra["deterministic_fix"] = fb.strip() == "SHACL_ERROR" and bool(out.get("yarrrml_output"))
    else:  # cq
        results = out.get("sparql_validation_results") or []
        if not results:
            return  # no CQs / SPARQL checks configured
        errors = _cq_errors(results)
        passed = not errors
        extra.update(validator=os.getenv("CQ_VALIDATOR", "path"),
                     n_checks=len(results), n_passed=sum(r.get("passed") is True for r in results),
                     n_failed=len(errors), n_skipped=sum(r.get("passed") is None for r in results),
                     accepted_with_failures=bool(errors) and "CQ_SPARQL_PASSED" in fb)

    _write(VALIDATION_LOG, {"seq": seq, "ts": _now(), "layer": layer, "node": node, **info,
                            "passed": passed, "n_errors": len(errors), "errors": errors,
                            "retry_cap": _retry_cap(layer), **extra})


# --------------------------------------------------------------------------- #
# 3. Manifest
# --------------------------------------------------------------------------- #

def _input_files(path: str | None) -> list[str]:
    try:
        from tools.source_profiler import input_files
        return [f for f in input_files(path) if os.path.isfile(f)] if path else []
    except Exception:
        return [path] if path and os.path.isfile(path) else []


def _sha256(path: str | None) -> str | None:
    """File hash; for a multi-file input (folder / glob / list) a hash over all files' names and contents."""
    files = _input_files(path)
    if len(files) > 1 or (files and files[0] != path):
        h = hashlib.sha256()
        for f in files:
            h.update(os.path.basename(f).encode())
            h.update((_sha256(f) or "").encode())
        return h.hexdigest()
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


def _packages() -> dict:
    from importlib import metadata
    out = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = None
    return out


def _prompt_fingerprints() -> dict:
    """Prompts live in code, so hash the files that hold them; `combined` changes when any prompt does."""
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "agents", "*.py"))
                   + glob.glob(os.path.join(PROJECT_ROOT, "config", "*.py"))
                   + [os.path.join(PROJECT_ROOT, "graph", "nodes.py"),
                      os.path.join(PROJECT_ROOT, "tools", "source_profiler.py")])
    files = [f for f in files if os.path.isfile(f) and not f.endswith("__init__.py")]
    per_file = {os.path.relpath(f, PROJECT_ROOT): _sha256(f)[:16] for f in files}
    combined = hashlib.sha256("".join(f"{k}={v}" for k, v in per_file.items()).encode()).hexdigest()[:16]
    return {"combined": combined, "files": per_file}


def _env_flags() -> dict:
    return {k: v for k, v in sorted(os.environ.items())
            if k.startswith(_ENV_PREFIXES) and not _SECRET.search(k)}


def _thinking_budget() -> int | None:
    try:
        from config.settings import thinking_budget
        return thinking_budget()
    except Exception:
        return None


def _provider_url() -> str | None:
    try:
        from config.settings import provider_base_url
        return provider_base_url()
    except Exception:
        return os.getenv("LM_STUDIO_URL")


def _lm_studio_models(models: set[str]) -> dict:
    """Model details (arch, quantisation, context) from LM Studio's REST API, if reachable."""
    if os.getenv("LLM_PROVIDER", "lm_studio") != "lm_studio":
        return {}
    import urllib.request
    base = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1").split("/v1")[0].rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/v0/models", timeout=2) as r:
            data = json.loads(r.read().decode()).get("data", [])
    except Exception:
        return {}
    return {d.get("id"): {k: d.get(k) for k in ("arch", "quantization", "compatibility_type", "publisher",
                                                  "max_context_length", "loaded_context_length", "state")}
            for d in data if d.get("id") in models}


CODE_PATHS = ("agents", "config", "graph", "evaluation", "tools", "scripts", "main.py", "data/checkpoints.py",
              # viewers and post-hoc analysis never influence a run: editable while a batch is running
              ":(exclude)tools/run_dashboard.py", ":(exclude)tools/dashboard.py",
              ":(exclude)evaluation/analyze_revision.py")


def code_changes() -> str:
    """Uncommitted diff of the code that produces and scores the runs (file-mode changes ignored)."""
    return _git("-c", "core.fileMode=false", "diff", "HEAD", "--", *CODE_PATHS) or ""


def write_manifest(rdir: str, state: dict | None = None, argv: list[str] | None = None,
                   cli: dict | None = None, extra: dict | None = None) -> str | None:
    if not enabled() or not rdir:
        return None
    state = state or {}
    from config.settings import experiment_config, get_llm_metadata
    llm = get_llm_metadata()
    models = {v for k, v in llm.items() if k.endswith("_model") and isinstance(v, str)}
    data_path, onto_path = state.get("csv_path"), state.get("ontology_path")
    cqs = state.get("competency_questions") or []
    status = _git("status", "--porcelain", "--untracked-files=no")
    diff = _git("diff", "HEAD")
    code_diff = code_changes()
    manifest = {
        "run_id": os.path.basename(os.path.abspath(rdir)),
        "created_at": _now(),
        "argv": argv if argv is not None else sys.argv,
        "cli": cli or {},
        "git": {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(status),
                "diff_sha256": hashlib.sha256(diff.encode()).hexdigest()[:16] if diff else None,
                # uncommitted changes to the pipeline / evaluation code only (no data, .env or file modes):
                # runs with code_dirty=false all used exactly the committed code
                "code_dirty": bool(code_diff),
                "code_diff_sha256": hashlib.sha256(code_diff.encode()).hexdigest()[:16] if code_diff else None},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "hostname": platform.node(), "packages": _packages()},
        "llm": {**llm, "seed": os.getenv("LLM_SEED"), "provider": os.getenv("LLM_PROVIDER", "lm_studio"),
                "thinking_budget": _thinking_budget(),
                "provider_url": _provider_url(),
                "model_details": _lm_studio_models(models)},
        "retry_caps": {k: _retry_cap(k) for k in ("syntax", "logic", "shacl", "cq")},
        "experiment_config": experiment_config(),
        "flags": {"shacl_enabled": bool(state.get("shacl_enabled")),
                  "cq_validator": os.getenv("CQ_VALIDATOR", "path"),
                  "cq_source": "user" if cqs else "auto", "env": _env_flags()},
        "inputs": {"data_path": data_path, "data_sha256": _sha256(data_path),
                   "data_bytes": sum(os.path.getsize(f) for f in _input_files(data_path)) or None,
                   "data_files": [os.path.basename(f) for f in _input_files(data_path)][:50],
                   "ontology_path": onto_path, "ontology_sha256": _sha256(onto_path),
                   "base_uri": state.get("base_uri"),
                   "competency_questions": cqs,
                   "user_sparql_queries": len(state.get("user_sparql_queries") or [])},
        "prompts": _prompt_fingerprints(),
        **(extra or {}),
    }
    path = os.path.join(rdir, MANIFEST)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
    return path


# --------------------------------------------------------------------------- #
# GPU memory (best effort, NVIDIA only)
# --------------------------------------------------------------------------- #

class _GpuSampler:
    def __init__(self):
        self.peak_mib: int | None = None
        self.baseline_mib: int | None = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True, name="telemetry-gpu")

    @classmethod
    def maybe_start(cls):
        if not shutil.which("nvidia-smi") or os.getenv("TELEMETRY_GPU", "1") == "0":
            return None
        s = cls()
        s._t.start()
        return s

    def _sample(self) -> int | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            return sum(int(x) for x in out.split() if x.strip().isdigit())
        except Exception:
            return None

    def _loop(self):
        while not self._stop.is_set():
            v = self._sample()
            if v is not None:
                self.baseline_mib = v if self.baseline_mib is None else self.baseline_mib
                self.peak_mib = max(self.peak_mib or 0, v)
            self._stop.wait(2.0)

    def stop(self):
        self._stop.set()


# --------------------------------------------------------------------------- #
# Summary (also used by the dashboard on any run folder)
# --------------------------------------------------------------------------- #

def read_jsonl(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def load_run_logs(rdir: str) -> dict[str, list[dict]]:
    t = telemetry_dir(rdir)
    return {"llm": read_jsonl(os.path.join(t, LLM_LOG)),
            "nodes": read_jsonl(os.path.join(t, NODE_LOG)),
            "validation": read_jsonl(os.path.join(t, VALIDATION_LOG))}


def _p95(xs: list[float]) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def _group(rows: list[dict], key: str) -> dict:
    out: dict[str, dict] = {}
    for r in rows:
        g = out.setdefault(str(r.get(key)), {"calls": 0, "errors": 0, "prompt_tokens": 0,
                                             "completion_tokens": 0, "latency_s": 0.0})
        g["calls"] += 1
        g["errors"] += r.get("status") == "error"
        g["prompt_tokens"] += r.get("prompt_tokens") or 0
        g["completion_tokens"] += r.get("completion_tokens") or 0
        g["latency_s"] = round(g["latency_s"] + (r.get("latency_s") or 0), 3)
    return out


def layer_statistics(events: list[dict]) -> dict:
    """Per-layer self-correction statistics.

    An error (identified by its signature) is *caught* when a layer first reports it, *fixed* when the
    next verdict of the same layer no longer contains it, and *unresolved* if it is still open when the
    run ends. Retries-to-fix counts generation attempts between the two verdicts. A fixed error that
    comes back later counts as a regression (and is caught again).
    """
    stats = {}
    for layer in LAYER_ORDER:
        evs = sorted((e for e in events if e.get("layer") == layer), key=lambda e: e.get("seq", 0))
        if not evs:
            continue
        open_: dict[str, dict] = {}
        fixed: list[dict] = []
        ever_fixed: set[str] = set()
        caught = regressions = 0
        by_cat: dict[str, dict] = {}
        for ev in evs:
            att = ev.get("attempt", 0)
            current = {e["signature"]: e for e in ev.get("errors", []) if not ev.get("passed") or e.get("advisory")}
            for sig in [s for s in open_ if s not in current]:
                e = open_.pop(sig)
                fixed.append({**e, "fixed_at_attempt": att, "retries_to_fix": att - e["first_attempt"]})
                ever_fixed.add(sig)
                by_cat[e["category"]]["fixed"] += 1
            for sig, e in current.items():
                if sig not in open_:
                    caught += 1
                    regressions += sig in ever_fixed
                    open_[sig] = {"signature": sig, "category": e["category"], "text": e.get("text", ""),
                                  "first_attempt": att}
                    by_cat.setdefault(e["category"], {"caught": 0, "fixed": 0})["caught"] += 1
        fails = [e for e in evs if not e.get("passed")]
        first_pass = next((e.get("attempt") for e in evs if e.get("passed")), None)
        retries = [f["retries_to_fix"] for f in fixed]
        stats[layer] = {
            "verdicts": len(evs), "failed_verdicts": len(fails), "passed_verdicts": len(evs) - len(fails),
            "errors_caught": caught, "errors_fixed": len(fixed), "errors_unresolved": len(open_),
            "regressions": regressions,
            "fix_rate": round(len(fixed) / caught, 3) if caught else None,
            "mean_retries_to_fix": round(mean(retries), 2) if retries else None,
            "first_pass_attempt": first_pass,
            "ended_failing": not evs[-1].get("passed"),
            "hit_retry_cap": bool(fails) and evs[-1].get("retry_cap") is not None
                             and not evs[-1].get("passed") and evs[-1].get("attempt", 0) >= evs[-1]["retry_cap"],
            "by_category": by_cat,
            "unresolved": list(open_.values()),
        }
    return stats


def summarize_run(rdir: str, extra: dict | None = None) -> dict:
    logs = load_run_logs(rdir)
    llm, nodes, val = logs["llm"], logs["nodes"], logs["validation"]
    lat = [r["latency_s"] for r in llm if r.get("latency_s") is not None]
    node_time: dict[str, dict] = {}
    for n in nodes:
        g = node_time.setdefault(n["node"], {"executions": 0, "seconds": 0.0, "errors": 0})
        g["executions"] += 1
        g["seconds"] = round(g["seconds"] + (n.get("duration_s") or 0), 3)
        g["errors"] += n.get("status") == "error"
    wall = None
    if nodes:
        try:
            t0 = min(datetime.fromisoformat(n["started_at"]) for n in nodes)
            t1 = max(datetime.fromisoformat(n["ended_at"]) for n in nodes)
            wall = round((t1 - t0).total_seconds(), 3)
        except Exception:
            pass
    mat = [e for e in val if e.get("layer") == "materialization" and e.get("passed")]
    summary = {
        "run_id": os.path.basename(os.path.abspath(rdir)),
        "summarized_at": _now(),
        "wall_seconds": wall,
        "generation_attempts": node_time.get("generate_yarrrml", {}).get("executions", 0),
        "llm": {
            "calls": len(llm), "errors": sum(r.get("status") == "error" for r in llm),
            "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in llm),
            "completion_tokens": sum(r.get("completion_tokens") or 0 for r in llm),
            "reasoning_tokens": sum(r.get("reasoning_tokens") or 0 for r in llm),
            "estimated_token_calls": sum(bool(r.get("tokens_estimated")) for r in llm),
            "truncated_calls": sum(r.get("finish_reason") == "length" for r in llm),
            "latency_total_s": round(sum(lat), 3), "latency_mean_s": round(mean(lat), 3) if lat else None,
            "latency_p95_s": _p95(lat),
            "by_node": _group(llm, "node"), "by_role": _group(llm, "role"), "by_model": _group(llm, "model"),
        },
        "nodes": node_time,
        "validation": layer_statistics(val),
        "kg": {"materializations": len(mat),
               "first_kg_attempt": mat[0].get("attempt") if mat else None,
               "first_kg_triples": mat[0].get("triples") if mat else None,
               "final_kg_triples": mat[-1].get("triples") if mat else None},
    }
    gpu = _run.get("gpu") if _run.get("dir") == os.path.abspath(rdir) else None
    if gpu:
        summary["gpu"] = {"peak_mib": gpu.peak_mib, "baseline_mib": gpu.baseline_mib}
    if extra:
        summary.update(extra)
    return summary


def finalize_run(rdir: str | None = None, **extra) -> dict | None:
    """Write run_summary.json. Pass outcome fields (kg_ok, elapsed, status, eval metrics) as kwargs."""
    rdir = rdir or _run["dir"]
    if not enabled() or not rdir:
        return None
    summary = _safe(summarize_run, rdir, extra)
    if summary is None:
        return None
    with open(os.path.join(rdir, SUMMARY), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    if _run.get("gpu") and _run.get("dir") == os.path.abspath(rdir):
        _run["gpu"].stop()
    return summary
