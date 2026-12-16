"""
Automap run dashboard (Streamlit).

    streamlit run tools/run_dashboard.py

Reads the telemetry every run writes (config/telemetry.py): run_manifest.json, run_summary.json and
telemetry/*.jsonl. Runs that are still going (or crashed before the summary) are summarised live from
the JSONL logs.

Tabs
----
Run              KPIs, node timeline (shows every retry loop), time and tokens per node, eval metrics, manifest
LLM calls        every call with node, role, model, tokens, latency, finish reason; filters and warnings
Self-correction  per-layer caught / fixed / unresolved errors, verdict timeline, error categories, events
Compare runs     any set of runs side by side, grouped by model / dataset / config with mean ± std
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import telemetry as T  # noqa: E402

st.set_page_config(page_title="Automap runs", page_icon="🧭", layout="wide")

DEFAULT_ROOTS = "data/output, data/experiments"

# --------------------------------------------------------------------------- #
# Colors (same system as the GraphStrider UI)
# --------------------------------------------------------------------------- #

CATEGORICAL = {"light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"],
               "dark": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]}
PASS, FAIL, WARN, NEUTRAL = "#0ca30c", "#d03b3b", "#fab219", "#8b8b8b"
INK = {"light": "#31333f", "dark": "#fafafa"}
SURFACE = {"light": "#ffffff", "dark": "#0e1117"}

NODE_ORDER = ["analyze_schema", "scout_ontology", "map_semantics", "align_schema", "generate_cqs",
              "generate_yarrrml", "validate_yarrrml", "refine_logic", "generate_kg", "shacl_validate",
              "sparql_validate_cqs"]
NODE_LABEL = {"analyze_schema": "Schema analysis", "scout_ontology": "Ontology scout",
              "map_semantics": "Semantic mapper", "align_schema": "Schema alignment", "generate_cqs": "CQ generator",
              "generate_yarrrml": "YARRRML generator", "validate_yarrrml": "Syntax validator",
              "refine_logic": "Logic refiner", "generate_kg": "KG generator", "shacl_validate": "SHACL validator",
              "sparql_validate_cqs": "CQ validator"}
PHASE = {"analyze_schema": "planning", "scout_ontology": "planning", "map_semantics": "planning",
         "align_schema": "planning", "generate_cqs": "planning", "generate_yarrrml": "generation",
         "validate_yarrrml": "validation", "refine_logic": "validation", "shacl_validate": "validation",
         "sparql_validate_cqs": "validation", "generate_kg": "materialization"}
PHASE_ORDER = ["planning", "generation", "validation", "materialization"]
LAYER_LABEL = {"syntax": "L1 syntax", "logic": "L2 logic", "materialization": "KG materialization",
               "shacl": "L3 SHACL", "cq": "L4 CQ"}


def theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def pal() -> list[str]:
    return CATEGORICAL[theme()]


def node_label(n) -> str:
    return NODE_LABEL.get(str(n), str(n))


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def _mtime_key(run_dir) -> float:
    run_dir = Path(run_dir)
    paths = [run_dir / T.SUMMARY, run_dir / T.MANIFEST, run_dir / "eval_metrics_rescored.json",
             run_dir / "eval_metrics.json"] + list((run_dir / T.TELEMETRY_SUBDIR).glob("*.jsonl"))
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def discover_runs(roots: list[str]) -> list[Path]:
    found = set()
    for root in roots:
        base = (PROJECT_ROOT / root) if not os.path.isabs(root) else Path(root)
        if not base.is_dir():
            continue
        for p in base.iterdir():
            if p.is_dir() and ((p / T.MANIFEST).exists() or (p / T.TELEMETRY_SUBDIR).is_dir()):
                found.add(p)
    return sorted(found, key=_mtime_key, reverse=True)


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def load_run(run_dir: str, _mtime: float) -> dict:
    """Everything the dashboard needs for one run (cached until any of its files change)."""
    rd = Path(run_dir)
    logs = T.load_run_logs(run_dir)
    summary = _load_json(rd / T.SUMMARY)
    live = not summary
    if live and (logs["nodes"] or logs["llm"]):
        summary = T.summarize_run(run_dir)
    # evaluation.rescore output (current metrics) takes precedence over the metrics stored at run time
    evalm = (_load_json(rd / "eval_metrics_rescored.json") or summary.get("eval_metrics")
             or _load_json(rd / "eval_metrics.json") or _load_json(rd / "metrics.json"))
    return {"dir": run_dir, "manifest": _load_json(rd / T.MANIFEST), "summary": summary, "live": live,
            "eval": evalm or {}, **logs}


def get_run(p) -> dict:
    p = Path(p)
    return load_run(str(p), _mtime_key(p))


def run_model(r: dict) -> str:
    llm = r["manifest"].get("llm") or {}
    roles = {v for k, v in llm.items() if k.endswith("_model") and k != "llm_default_model" and isinstance(v, str)}
    if len(roles) > 1:
        return "mixed: " + " / ".join(sorted(roles))
    return llm.get("llm_default_model") or next(iter(roles), "?")


def run_dataset(r: dict) -> str:
    exp = r["manifest"].get("experiment") or {}
    if exp.get("dataset"):
        return exp["dataset"]
    path = (r["manifest"].get("inputs") or {}).get("data_path") or ""
    return Path(path).stem or "?"


def run_config(r: dict) -> str:
    """Experiment configuration label: 'full', 'single_agent', 'full -no_cq_guidance', ..."""
    exp = r["manifest"].get("experiment") or {}
    if exp.get("config"):
        return exp["config"]
    ec = r["manifest"].get("experiment_config") or {}
    if not ec:
        return "full"
    on = [k for k, v in ec.items() if v is True]
    return ec.get("pipeline_mode", "full") + "".join(f" -{k}" for k in on)


def run_status(r: dict) -> str:
    s = r["summary"]
    if r["live"]:
        return "running / no summary"
    return s.get("status") or ("completed" if s.get("kg_ok") else "no_kg")


def run_label(p) -> str:
    p = Path(p)
    r = get_run(p)
    s = r["summary"]
    f1 = r["eval"].get("L2_canon_f1", r["eval"].get("L2_norm_triple_f1"))
    bits = [p.name, run_dataset(r), run_model(r), run_config(r), run_status(r)]
    if s.get("wall_seconds"):
        bits.append(f"{s['wall_seconds']:.0f}s")
    if isinstance(f1, (int, float)):
        bits.append(f"F1 {f1:.3f}")
    return " · ".join(bits)


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #

def hbar(df: pd.DataFrame, x: str, y: str, title: str, fmt: str, x_title: str, sort=None,
         color: str | None = None, height: int | None = None) -> alt.Chart:
    height = height or max(140, 26 * len(df))
    base = alt.Chart(df, title=title, height=height).encode(
        y=alt.Y(f"{y}:N", sort=sort or "-x", title=None),
        x=alt.X(f"{x}:Q", title=x_title, scale=alt.Scale(nice=True)),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=fmt)])
    bars = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.7}, color=color or pal()[0])
    text = base.mark_text(align="left", dx=4, color=INK[theme()], fontSize=11).encode(
        text=alt.Text(f"{x}:Q", format=fmt))
    return bars + text


def node_timeline(nodes: list[dict]) -> alt.Chart | None:
    if not nodes:
        return None
    df = pd.DataFrame(nodes)
    df["start"] = pd.to_datetime(df["started_at"])
    df["end"] = pd.to_datetime(df["ended_at"])
    t0 = df["start"].min()
    df["from_s"] = (df["start"] - t0).dt.total_seconds()
    df["to_s"] = (df["end"] - t0).dt.total_seconds()
    df["to_s"] = df[["to_s", "from_s"]].max(axis=1) + 0.02  # keep instant nodes visible
    df["label"] = df["node"].map(node_label)
    df["phase"] = df["node"].map(lambda n: PHASE.get(n, "other"))
    order = [node_label(n) for n in NODE_ORDER if n in set(df["node"])] + \
            [node_label(n) for n in df["node"].unique() if n not in NODE_ORDER]
    phases = [p for p in PHASE_ORDER if p in set(df["phase"])]
    color = alt.Color("phase:N", scale=alt.Scale(domain=phases, range=[pal()[PHASE_ORDER.index(p)] for p in phases]),
                      legend=alt.Legend(orient="top", title=None))
    bars = alt.Chart(df, title="Node timeline (each bar is one execution; repeated rows are retry loops)",
                     height=max(180, 28 * len(order))).mark_bar(cornerRadius=2, height={"band": 0.7}).encode(
        x=alt.X("from_s:Q", title="seconds since start"), x2="to_s:Q",
        y=alt.Y("label:N", sort=order, title=None),
        color=color,
        tooltip=[alt.Tooltip("label:N", title="node"), alt.Tooltip("attempt:Q"),
                 alt.Tooltip("duration_s:Q", title="seconds", format=".2f"), alt.Tooltip("status:N")])
    errs = df[df["status"] == "error"]
    if errs.empty:
        return bars
    marks = alt.Chart(errs).mark_point(shape="cross", color=FAIL, size=80, filled=True).encode(
        x="to_s:Q", y=alt.Y("label:N", sort=order), tooltip=["label:N", "error:N"])
    return bars + marks


def tokens_by_node(by_node: dict) -> alt.Chart | None:
    rows = []
    for node, g in by_node.items():
        rows.append({"node": node_label(node), "kind": "prompt", "tokens": g["prompt_tokens"]})
        rows.append({"node": node_label(node), "kind": "completion", "tokens": g["completion_tokens"]})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    order = df.groupby("node")["tokens"].sum().sort_values(ascending=False).index.tolist()
    return (alt.Chart(df, title="Tokens per node", height=max(140, 26 * len(order)))
            .mark_bar(height={"band": 0.7}, stroke=SURFACE[theme()], strokeWidth=1)
            .encode(y=alt.Y("node:N", sort=order, title=None), x=alt.X("sum(tokens):Q", title="tokens"),
                    color=alt.Color("kind:N", scale=alt.Scale(domain=["prompt", "completion"],
                                                              range=[pal()[0], pal()[1]]),
                                    legend=alt.Legend(orient="top", title=None)),
                    order=alt.Order("kind:N", sort="descending"),
                    tooltip=["node:N", "kind:N", alt.Tooltip("sum(tokens):Q", format=",")]))


def verdict_timeline(events: list[dict]) -> alt.Chart | None:
    if not events:
        return None
    df = pd.DataFrame(events)
    df["layer_label"] = df["layer"].map(lambda l: LAYER_LABEL.get(l, l))
    df["verdict"] = df["passed"].map({True: "pass", False: "fail"})
    df["first_error"] = df["errors"].map(lambda es: (es[0]["text"][:120] if es else ""))
    order = [LAYER_LABEL[l] for l in T.LAYER_ORDER if l in set(df["layer"])]
    return (alt.Chart(df, title="Validator verdicts per generation attempt", height=max(140, 40 * len(order)))
            .mark_circle(size=220, opacity=0.9)
            .encode(x=alt.X("attempt:O", title="generation attempt"),
                    y=alt.Y("layer_label:N", sort=order, title=None),
                    color=alt.Color("verdict:N", scale=alt.Scale(domain=["pass", "fail"], range=[PASS, FAIL]),
                                    legend=alt.Legend(orient="top", title=None)),
                    size=alt.Size("n_errors:Q", scale=alt.Scale(range=[120, 600]), legend=None),
                    tooltip=["layer_label:N", "attempt:O", "verdict:N", "n_errors:Q", "first_error:N"]))


def category_chart(val: dict) -> alt.Chart | None:
    rows = []
    for layer, stt in val.items():
        for cat, c in stt.get("by_category", {}).items():
            label = f"{LAYER_LABEL.get(layer, layer)} · {cat.replace('_', ' ')}"
            rows.append({"category": label, "status": "fixed", "errors": c["fixed"]})
            rows.append({"category": label, "status": "not fixed", "errors": c["caught"] - c["fixed"]})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    order = df.groupby("category")["errors"].sum().sort_values(ascending=False).index.tolist()
    return (alt.Chart(df, title="Errors caught, by category (green = fixed within budget)",
                      height=max(140, 26 * len(order)))
            .mark_bar(height={"band": 0.7}, stroke=SURFACE[theme()], strokeWidth=1)
            .encode(y=alt.Y("category:N", sort=order, title=None), x=alt.X("sum(errors):Q", title="errors"),
                    color=alt.Color("status:N", scale=alt.Scale(domain=["fixed", "not fixed"], range=[PASS, FAIL]),
                                    legend=alt.Legend(orient="top", title=None)),
                    order=alt.Order("status:N"),
                    tooltip=["category:N", "status:N", alt.Tooltip("sum(errors):Q")]))


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #

def fmt_int(v) -> str:
    return f"{v:,}" if isinstance(v, (int, float)) else "–"


def tab_run(r: dict) -> None:
    s, m, ev = r["summary"], r["manifest"], r["eval"]
    llm = s.get("llm", {})
    if r["live"]:
        st.info("No run_summary.json yet: the run is still going or it crashed. Numbers are computed live "
                "from the telemetry logs. Press **Refresh** in the sidebar to update.")
    if s.get("status") == "crashed":
        st.error(f"Run crashed: {s.get('error')}")

    k = st.columns(7)
    kg_ok = s.get("kg_ok")
    k[0].metric("KG produced", "–" if kg_ok is None else ("yes" if kg_ok else "no"))
    k[1].metric("Wall time", f"{s['wall_seconds']:.0f} s" if s.get("wall_seconds") else "–")
    k[2].metric("Generation attempts", s.get("generation_attempts", "–"))
    k[3].metric("LLM calls", fmt_int(llm.get("calls")), help="Includes calls that failed and were retried.")
    k[4].metric("Tokens in / out", f"{fmt_int(llm.get('prompt_tokens'))} / {fmt_int(llm.get('completion_tokens'))}")
    k[5].metric("LLM errors", fmt_int(llm.get("errors")))
    gpu = s.get("gpu") or {}
    k[6].metric("Peak GPU memory", f"{gpu['peak_mib'] / 1024:.1f} GiB" if gpu.get("peak_mib") else "–",
                help="Whole-GPU usage sampled with nvidia-smi every 2 s (includes the loaded model).")
    warn = []
    if llm.get("estimated_token_calls"):
        warn.append(f"{llm['estimated_token_calls']} call(s) did not report token usage; their counts are "
                    "estimated as characters / 4.")
    if llm.get("truncated_calls"):
        warn.append(f"{llm['truncated_calls']} call(s) stopped at the output-token limit (finish_reason = length).")
    for w in warn:
        st.warning(w)

    chart = node_timeline(r["nodes"])
    if chart is not None:
        st.altair_chart(chart, width="stretch")

    c1, c2 = st.columns(2)
    nodes = s.get("nodes", {})
    if nodes:
        df = pd.DataFrame([{"node": node_label(n), "seconds": g["seconds"], "runs": g["executions"]}
                           for n, g in nodes.items()])
        c1.altair_chart(hbar(df, "seconds", "node", "Total time per node", ".1f", "seconds"),
                        width="stretch")
    tchart = tokens_by_node(llm.get("by_node", {}))
    if tchart is not None:
        c2.altair_chart(tchart, width="stretch")

    if ev:
        st.markdown("##### Evaluation")
        st.caption("Primary metrics: canonical triple F1 and held-out query-answer F1 (docs/EVALUATION_METRICS.md). "
                   "CQ coverage is the pipeline's own feedback signal, not an evaluation metric.")
        rows = [[("L2_canon_f1", "Canonical triple F1 ★"), ("L5_qa_f1", "Query-answer F1 ★"),
                 ("L2_canon_link_f1", "Link F1"), ("L3_placement_coverage", "Correct placement"),
                 ("L2_strict_f1", "Strict triple F1"), ("L2_norm_triple_f1", "Normalised F1 (legacy)")],
                [("L5_qa_exact", "Exact answers"), ("L2_vocab_hallucination_rate", "Invented-term rate"),
                 ("L2_canon_literal_f1", "Literal F1"), ("L2_fm_false_matches", "Legacy false matches"),
                 ("L2_gen_invalid_lexical", "Invalid literals"), ("L4_cq_coverage", "CQ coverage (internal)")]]
        for keys in rows:
            for col, (key, label) in zip(st.columns(6), keys):
                v = ev.get(key)
                col.metric(label, (f"{v:.3f}" if isinstance(v, float) else fmt_int(v)) if v is not None else "–")
        by_t = ev.get("L5_qa_f1_by_template") or {}
        if by_t:
            d = pd.DataFrame([{"template": t.replace("_", " "), "F1": f} for t, f in by_t.items()])
            st.altair_chart(hbar(d, "F1", "template", "Query-answer F1 by template", ".2f", "F1"), width="stretch")
        qa_path = Path(r["dir"]) / "qa_results.json"
        if qa_path.exists():
            with st.expander("Held-out query results"):
                qa = pd.DataFrame(_load_json(qa_path) or [])
                if not qa.empty:
                    st.dataframe(qa[[c for c in ("id", "nl", "precision", "recall", "f1", "n_expected",
                                                 "n_returned", "unexpected", "missing") if c in qa.columns]],
                                 hide_index=True, width="stretch")
        with st.expander("All evaluation metrics"):
            st.dataframe(pd.DataFrame([{"metric": k, "value": str(v)} for k, v in ev.items()
                                       if not isinstance(v, (dict, list))]), hide_index=True,
                         width="stretch")

    kg = s.get("kg") or {}
    if kg.get("first_kg_attempt") is not None:
        st.caption(f"First KG at attempt {kg['first_kg_attempt']} ({fmt_int(kg.get('first_kg_triples'))} triples, "
                   f"saved as telemetry/{T.FIRST_KG}) · final KG {fmt_int(kg.get('final_kg_triples'))} triples · "
                   f"{kg.get('materializations')} materialisation(s)")

    if m:
        with st.expander("Run manifest (what produced this run)"):
            g = m.get("git") or {}
            st.markdown(f"**Git** `{(g.get('commit') or '?')[:10]}` on `{g.get('branch')}`"
                        + (" · **uncommitted changes**" if g.get("dirty") else "")
                        + f" · **prompts** `{(m.get('prompts') or {}).get('combined')}`"
                        + f" · **seed** `{(m.get('llm') or {}).get('seed')}`")
            inp = m.get("inputs") or {}
            st.markdown(f"**Data** `{inp.get('data_path')}` (sha256 `{(inp.get('data_sha256') or '')[:12]}`) · "
                        f"**Ontology** `{inp.get('ontology_path')}` (sha256 `{(inp.get('ontology_sha256') or '')[:12]}`)")
            st.json(m, expanded=False)
    st.caption(f"`{r['dir']}`")


def tab_llm(r: dict) -> None:
    calls = r["llm"]
    if not calls:
        st.info("No LLM calls were logged for this run.")
        return
    df = pd.DataFrame(calls)
    df["node"] = df["node"].fillna("(outside a node)")
    f = st.columns(3)
    nodes = sorted(df["node"].unique(), key=lambda n: NODE_ORDER.index(n) if n in NODE_ORDER else 99)
    pick_nodes = f[0].multiselect("Node", nodes, default=nodes, format_func=node_label)
    roles = sorted(df["role"].fillna("?").unique())
    pick_roles = f[1].multiselect("Role", roles, default=roles)
    pick_status = f[2].multiselect("Status", sorted(df["status"].unique()), default=sorted(df["status"].unique()))
    view = df[df["node"].isin(pick_nodes) & df["role"].fillna("?").isin(pick_roles) & df["status"].isin(pick_status)]

    k = st.columns(5)
    k[0].metric("Calls", len(view))
    k[1].metric("Prompt tokens", fmt_int(int(view["prompt_tokens"].fillna(0).sum())))
    k[2].metric("Completion tokens", fmt_int(int(view["completion_tokens"].fillna(0).sum())))
    lat = view["latency_s"].dropna()
    k[3].metric("Mean latency", f"{lat.mean():.1f} s" if len(lat) else "–")
    k[4].metric("p95 latency", f"{lat.quantile(0.95):.1f} s" if len(lat) else "–")

    if len(view):
        v = view.copy()
        v["node_label"] = v["node"].map(node_label)
        node_dom = [node_label(n) for n in nodes]
        chart = (alt.Chart(v, title="Latency per call, in call order", height=240)
                 .mark_bar(width={"band": 0.8})
                 .encode(x=alt.X("seq:O", title="call (log order)", axis=alt.Axis(labels=False, ticks=False)),
                         y=alt.Y("latency_s:Q", title="seconds"),
                         color=alt.Color("node_label:N", title=None, sort=node_dom,
                                         scale=alt.Scale(domain=node_dom,
                                                         range=[pal()[i % 8] for i in range(len(node_dom))]),
                                         legend=alt.Legend(orient="top")),
                         tooltip=["seq:O", "node_label:N", "role:N", "model:N", "status:N",
                                  alt.Tooltip("latency_s:Q", format=".2f"), alt.Tooltip("prompt_tokens:Q", format=","),
                                  alt.Tooltip("completion_tokens:Q", format=","), "finish_reason:N"]))
        st.altair_chart(chart, width="stretch")

    cols = ["seq", "node", "role", "model", "status", "prompt_tokens", "completion_tokens", "reasoning_tokens",
            "tokens_estimated", "latency_s", "finish_reason", "temperature", "started_at", "error"]
    st.dataframe(view[[c for c in cols if c in view.columns]], hide_index=True, width="stretch",
                 column_config={"node": st.column_config.TextColumn(width="small"),
                                "latency_s": st.column_config.NumberColumn("latency (s)", format="%.2f")})
    by_role = pd.DataFrame(r["summary"].get("llm", {}).get("by_role", {})).T
    if not by_role.empty:
        with st.expander("Totals by role and model"):
            st.dataframe(by_role.rename_axis("role"), width="stretch")
            st.dataframe(pd.DataFrame(r["summary"]["llm"].get("by_model", {})).T.rename_axis("model"),
                         width="stretch")


def tab_selfcorrection(r: dict) -> None:
    val = r["summary"].get("validation") or {}
    events = r["validation"]
    if not events:
        st.info("No validation events were logged for this run.")
        return
    rows = []
    for layer in T.LAYER_ORDER:
        stt = val.get(layer)
        if not stt:
            continue
        rows.append({"layer": LAYER_LABEL[layer], "verdicts": stt["verdicts"], "failed": stt["failed_verdicts"],
                     "errors caught": stt["errors_caught"], "fixed": stt["errors_fixed"],
                     "unresolved": stt["errors_unresolved"], "fix rate": stt["fix_rate"],
                     "mean retries to fix": stt["mean_retries_to_fix"], "regressions": stt["regressions"],
                     "first pass at attempt": stt["first_pass_attempt"],
                     "ended failing": "yes" if stt["ended_failing"] else "no",
                     "hit retry cap": "yes" if stt.get("hit_retry_cap") else "no"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"fix rate": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                             format="percent")})
    st.caption("An error is *caught* when a layer first reports it, *fixed* when that layer's next verdict no longer "
               "contains it, and *unresolved* if it is still open at the end. Retries are counted in generation "
               "attempts. Errors are matched across attempts by category + normalised text (column and CQ errors "
               "by column / question). LLM-review feedback counts as a single issue per verdict.")

    c1, c2 = st.columns(2)
    ch = verdict_timeline(events)
    if ch is not None:
        c1.altair_chart(ch, width="stretch")
    ch = category_chart(val)
    if ch is not None:
        c2.altair_chart(ch, width="stretch")

    unresolved = [{"layer": LAYER_LABEL.get(l, l), "category": u["category"], "since attempt": u["first_attempt"],
                   "error": u["text"]} for l, stt in val.items() for u in stt.get("unresolved", [])]
    if unresolved:
        st.markdown("##### Still failing at the end of the run")
        st.dataframe(pd.DataFrame(unresolved), hide_index=True, width="stretch")

    st.markdown("##### Verdicts")
    df = pd.DataFrame([{"seq": e["seq"], "attempt": e.get("attempt"), "layer": LAYER_LABEL.get(e["layer"], e["layer"]),
                        "verdict": "✅ pass" if e["passed"] else "❌ fail", "errors": e["n_errors"],
                        "first error": (e["errors"][0]["text"][:140] if e["errors"] else "")} for e in events])
    layers = sorted(df["layer"].unique())
    chosen = st.multiselect("Layer", layers, default=layers, key="sc_layers")
    view = df[df["layer"].isin(chosen)]
    event = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row", key=f"sc_tbl_{r['dir']}")
    sel = event.selection.rows if event and event.selection else []
    if sel:
        seq = view.iloc[sel[0]]["seq"]
        e = next(x for x in events if x["seq"] == seq)
        st.markdown(f"###### {LAYER_LABEL.get(e['layer'], e['layer'])} · attempt {e.get('attempt')}")
        if e["errors"]:
            st.dataframe(pd.DataFrame(e["errors"]), hide_index=True, width="stretch")
        st.json({k: v for k, v in e.items() if k != "errors"}, expanded=False)
    else:
        st.caption("Select a row to see every error in that verdict.")


def _flat(r: dict) -> dict:
    s, ev, m = r["summary"], r["eval"], r["manifest"]
    llm = s.get("llm", {})
    val = s.get("validation", {})
    row = {"run": Path(r["dir"]).name, "dataset": run_dataset(r), "model": run_model(r),
           "config": run_config(r),
           "cq_validator": (m.get("flags") or {}).get("cq_validator"),
           "cq_source": (m.get("flags") or {}).get("cq_source"),
           "shacl": (m.get("flags") or {}).get("shacl_enabled"),
           "prompts": (m.get("prompts") or {}).get("combined"),
           "status": run_status(r), "kg_ok": s.get("kg_ok"),
           "wall_s": s.get("wall_seconds"), "attempts": s.get("generation_attempts"),
           "llm_calls": llm.get("calls"), "llm_errors": llm.get("errors"),
           "tokens": (llm.get("prompt_tokens") or 0) + (llm.get("completion_tokens") or 0),
           "errors_caught": sum(v.get("errors_caught", 0) for v in val.values()),
           "errors_fixed": sum(v.get("errors_fixed", 0) for v in val.values()),
           "errors_unresolved": sum(v.get("errors_unresolved", 0) for v in val.values())}
    for key in ("L2_canon_f1", "L5_qa_f1", "L2_canon_link_f1", "L3_placement_coverage", "L2_vocab_hallucination_rate",
                "L2_strict_f1",
                "L2_norm_triple_f1", "L2_predicate_f1", "L2_class_f1", "L4_cq_coverage"):
        row[key] = ev.get(key)
    return row


def tab_compare(runs: list[Path]) -> None:
    picked = st.multiselect("Runs", runs, default=runs[:min(8, len(runs))], format_func=run_label)
    if not picked:
        st.info("Pick at least one run.")
        return
    df = pd.DataFrame([_flat(get_run(p)) for p in picked])
    metric_cols = ["wall_s", "attempts", "llm_calls", "tokens", "errors_caught", "errors_fixed",
                   "errors_unresolved", "L2_canon_f1", "L5_qa_f1", "L2_canon_link_f1", "L3_placement_coverage",
                   "L2_vocab_hallucination_rate",
                   "L2_strict_f1", "L2_norm_triple_f1", "L2_predicate_f1", "L2_class_f1", "L4_cq_coverage"]
    group = st.selectbox("Group repeated runs by", ["(none)", "config", "config + dataset", "model",
                                                    "dataset", "model + dataset", "cq_validator", "cq_source",
                                                    "shacl", "prompts"])
    if group != "(none)":
        keys = {"model + dataset": ["model", "dataset"],
                "config + dataset": ["config", "dataset"]}.get(group, [group])
        num = df[keys + metric_cols].copy()
        for c in metric_cols:
            num[c] = pd.to_numeric(num[c], errors="coerce")
        agg = num.groupby(keys, dropna=False).agg(["mean", "std", "count"])
        out = pd.DataFrame(index=agg.index)
        out["runs"] = df.groupby(keys, dropna=False).size()
        out["KG produced"] = df.assign(k=df["kg_ok"].map(lambda v: v is True)).groupby(keys, dropna=False)["k"].mean()
        for c in metric_cols:
            if agg[(c, "count")].sum() == 0:
                continue
            out[c] = [f"{mu:.3f} ± {sd:.3f}" if pd.notna(sd) else (f"{mu:.3f}" if pd.notna(mu) else "–")
                      for mu, sd in zip(agg[(c, "mean")], agg[(c, "std")])]
        st.dataframe(out.reset_index(), hide_index=True, width="stretch",
                     column_config={"KG produced": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                     format="percent")})
        st.caption("mean ± sample standard deviation over the selected runs in each group.")
        label_col = " / ".join(keys)
        plot = num.groupby(keys, dropna=False)[metric_cols].mean().reset_index()
        plot[label_col] = plot[keys].astype(str).agg(" / ".join, axis=1)
    else:
        label_col = "run"
        plot = df

    charts = [("L2_canon_f1", "Canonical triple F1 (primary)", ".3f"), ("L5_qa_f1", "Query-answer F1 (primary)", ".3f"),
              ("wall_s", "Wall time (s)", ".0f"), ("tokens", "Tokens (in + out)", ",.0f"),
              ("attempts", "Generation attempts", ".1f"), ("L2_norm_triple_f1", "Normalised triple F1 (legacy)", ".3f")]
    cols = st.columns(2)  # different scales -> one chart per measure, never a dual axis
    i = 0
    for key, title, fmt in charts:
        d = plot[[label_col, key]].copy()
        d[key] = pd.to_numeric(d[key], errors="coerce")
        d = d.dropna()
        if d.empty:
            continue
        cols[i % 2].altair_chart(hbar(d, key, label_col, title, fmt, title), width="stretch")
        i += 1

    with st.expander("Per-run table", expanded=group == "(none)"):
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download CSV", df.to_csv(index=False).encode(), file_name="automap_runs.csv")


# --------------------------------------------------------------------------- #

def main() -> None:
    st.sidebar.title("🧭 Automap runs")
    st.sidebar.caption("Telemetry: LLM calls · node timings · self-correction · manifest")
    roots = st.sidebar.text_input("Run folders (comma-separated)", DEFAULT_ROOTS)
    if st.sidebar.button("Refresh", width="stretch"):
        st.cache_data.clear()
    # plain-string options (run folder paths) keep widget state serialisable
    runs = [str(r) for r in discover_runs([r.strip() for r in roots.split(",") if r.strip()])]
    if not runs:
        st.info("No runs with telemetry found. Run the pipeline (`python main.py ...`); every new run writes "
                "`run_manifest.json`, `run_summary.json` and `telemetry/`.")
        return
    st.sidebar.caption(f"{len(runs)} run(s) with telemetry")

    run_tab, llm_tab, sc_tab, cmp_tab = st.tabs(["📋 Run", "🤖 LLM calls", "🔁 Self-correction", "📊 Compare runs"])
    chosen = st.sidebar.selectbox("Run", runs, format_func=run_label)
    r = get_run(chosen)
    with run_tab:
        tab_run(r)
    with llm_tab:
        tab_llm(r)
    with sc_tab:
        tab_selfcorrection(r)
    with cmp_tab:
        tab_compare(runs)


main()
