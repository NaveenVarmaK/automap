"""
evaluation/metrics.py
=====================
Three levels of evaluation metrics for the Agentic RML Pipeline.

Level 1 – Pipeline Success Metrics   (automated, zero-cost)
Level 2 – Gold-Standard KG Comparison (triple-level Precision / Recall / F1)
          PRIMARY: canonical triple F1 (L2_canon_*), via one-to-one entity alignment (evaluation/kg_compare.py);
          also strict F1, the legacy normalised F1 and a false-match analysis of the latter
Level 3 – Column Coverage & Structural Completeness (+ correct-placement coverage when a gold KG is given)
Level 4 – CQ validation coverage (internal feedback signal; not an evaluation metric)
Level 5 – Query-answer P/R/F1 on held-out test queries generated from the gold KG (evaluation/test_queries.py);
          runs whenever a test-queries file is given

All definitions: docs/EVALUATION_METRICS.md

Usage:
    from evaluation.metrics import evaluate

    # Run specific levels
    results = evaluate(
        levels=[1, 2, 3],           # any subset of {1, 2, 3}
        pipeline_result=result,     # dict returned by the pipeline
        gold_kg_path="data/gold/bikeshare_gold.nt",  # needed for level 2
    )
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Any

import pandas as pd
from rdflib import Graph, RDF, URIRef


# ────────────────────────────────────────────────────────────────────
# URI / normalisation helpers
# ────────────────────────────────────────────────────────────────────

def _uri_tail(uri_str: str) -> str:
    """Extract the trailing local name from a URI.

    Used for predicate and class names (not row IDs — see
    :func:`_extract_row_id` for that).

    Examples
    --------
    >>> _uri_tail("http://example.com/rental/42")
    '42'
    >>> _uri_tail("http://example.org/bikeshare#hasInstant")
    'hasInstant'
    >>> _uri_tail("http://example.com/temporal_context/42")
    '42'
    """
    s = str(uri_str)
    if '#' in s:
        s = s.rsplit('#', 1)[-1]
    return s.rsplit('/', 1)[-1] if '/' in s else s


def _extract_row_id(uri_str: str) -> str:
    """Extract the row-level identifier from an entity URI.

    Handles both ``/path/ID`` and ``/ClassName_ID`` patterns that LLMs
    commonly produce.  Falls back to the full trailing segment when no
    numeric suffix is found (e.g. class URIs in rdf:type objects).

    Examples
    --------
    >>> _extract_row_id("http://example.com/rental/42")
    '42'
    >>> _extract_row_id("http://example.com/BikeRentalRecord_42")
    '42'
    >>> _extract_row_id("http://example.com/TemporalContext_42")
    '42'
    >>> _extract_row_id("http://example.org/bikeshare#BikeRentalRecord")
    'BikeRentalRecord'
    """
    s = str(uri_str)
    if '#' in s:
        s = s.rsplit('#', 1)[-1]
    tail = s.rsplit('/', 1)[-1] if '/' in s else s
    # If the tail contains '_' and ends with a numeric-looking ID,
    # extract just the ID portion.  This tolerates LLM-generated
    # patterns like "BikeRentalRecord_42" or "temporal_context_42".
    if '_' in tail:
        last_seg = tail.rsplit('_', 1)[-1]
        # Accept digits, possibly with hyphens/dots (e.g. UUIDs, timestamps)
        if last_seg and (last_seg[0].isdigit() or last_seg == last_seg.lower()):
            # Only use the short segment when it looks like an ID,
            # not when it's a class-name component (starts with uppercase
            # and contains no digits).
            if last_seg[0].isdigit():
                return last_seg
    return tail


def _normalize_triple(s, p, o):
    """Create a normalised triple for URI-tolerant comparison.

    Normalisation rules
    -------------------
    - **Subject**:  reduced to the row-level identifier via
      :func:`_extract_row_id`.  This tolerates different URI path
      conventions (``/rental/42`` vs ``/BikeRentalRecord_42`` both
      become ``'42'``).
    - **Predicate**: kept as the full URI (predicate naming matters).
    - **Object URI**: tagged ``'iri'`` and reduced to its row-level
      identifier (for object-property links) or local name (for class
      URIs).
    - **Object Literal**: tagged ``'lit'`` with lexical value only
      (datatype stripped so that ``"1"^^xsd:integer`` and
      ``"1"^^xsd:float`` both become ``'1'``).

    The type tag ensures a URI reference and a literal with the same
    trailing value are never conflated (e.g.
    ``<.../location-type/1>`` vs ``"1"^^xsd:string``).

    This allows fair comparison of KGs that map the same CSV rows with
    the same predicates but use different URI path templates.
    """
    row_id = _extract_row_id(str(s))
    pred = str(p)
    if isinstance(o, URIRef):
        obj = ("iri", _extract_row_id(str(o)))
    else:
        # Literal – keep just the lexical value (str() strips datatype)
        obj = ("lit", str(o))
    return (row_id, pred, obj)


def _extract_yarrrml_columns(yarrrml_str: str) -> set[str]:
    r"""Extract all ``$(column_name)`` references from a YARRRML string.

    This is a ground-truth method: it tells us exactly which CSV columns
    were referenced in the mapping, regardless of how predicates are named.

    >>> sorted(_extract_yarrrml_columns('s: "ex:r/$(instant)"\\npo: ["p","$(temp)"]'))
    ['instant', 'temp']
    """
    if not yarrrml_str:
        return set()
    return set(re.findall(r'\$\(([^)]+)\)', yarrrml_str))


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Return (precision, recall, f1) from TP / FP / FN counts."""
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


# ────────────────────────────────────────────────────────────────────
# Public entry-point
# ────────────────────────────────────────────────────────────────────

def evaluate(
    levels: list[int],
    pipeline_result: dict[str, Any],
    gold_kg_path: str | None = None,
    elapsed_time: float | None = None,
    test_queries_path: str | None = None,
) -> dict[str, Any]:
    """Run the requested evaluation levels and return a merged metrics dict.

    Parameters
    ----------
    levels : list[int]
        Which evaluation levels to run.  Any combination of [1, 2, 3].
    pipeline_result : dict
        The state dict returned by the LangGraph pipeline. Expected keys:
        ``yarrrml_output``, ``rdf_output``, ``retry_count``, ``csv_path``,
        ``feedback``, ``messages``.
    gold_kg_path : str | None
        Path to the gold-standard N-Triples KG file.
        Required when level 2 is selected.
    elapsed_time : float | None
        Wall-clock seconds for the pipeline run (level 1).
        If None the field is omitted.

    Returns
    -------
    dict  –  flat dictionary of all computed metrics.
    """
    metrics: dict[str, Any] = {}
    ctx = _comparison_context(pipeline_result, gold_kg_path) \
        if (2 in levels or 3 in levels or test_queries_path) else None

    if 1 in levels:
        metrics.update(level1_pipeline_metrics(pipeline_result, elapsed_time))
    if 2 in levels:
        metrics.update(level2_gold_comparison(pipeline_result, gold_kg_path))
        metrics.update(level2_canonical_comparison(ctx))
        metrics.update(level2_vocabulary(pipeline_result, ctx))
        metrics.update(level2_ontology_context(pipeline_result, ctx))
    if 3 in levels:
        metrics.update(level3_column_coverage(pipeline_result))
        metrics.update(level3_placement_coverage(pipeline_result, ctx))

    # Always compute CQ coverage when sparql_validation_results are present
    metrics.update(level4_cq_coverage(pipeline_result))

    if test_queries_path:
        metrics.update(level5_query_answers(pipeline_result, gold_kg_path, test_queries_path, ctx))

    return metrics


# ────────────────────────────────────────────────────────────────────
# Shared context for the alignment-based metrics (levels 2, 3, 5)
# ────────────────────────────────────────────────────────────────────

def _comparison_context(result: dict[str, Any], gold_kg_path: str | None) -> dict | None:
    """Parse both graphs and align entities once; None when the comparison is impossible."""
    rdf_path = result.get("rdf_output", "")
    if not gold_kg_path or not os.path.isfile(gold_kg_path) or not rdf_path or not os.path.isfile(rdf_path):
        return None
    from evaluation import kg_compare as kc
    try:
        gen, gold = kc.load_graph(rdf_path), kc.load_graph(gold_kg_path)
    except Exception:
        return None
    source = result.get("csv_path")
    profile = result.get("input_profile") if result.get("input_format", "csv") != "csv" else None
    try:
        records = kc.record_index(source, profile)
    except Exception:
        records = None
    return {"gen": gen, "gold": gold, "source": source,
            "alignment": kc.align_entities(gen, gold, kc.source_values(source), records)}


def level2_canonical_comparison(ctx: dict | None) -> dict[str, Any]:
    """PRIMARY metric (canonical triple F1) + strict F1 + false-match analysis of the normalised metric."""
    if not ctx:
        return {"L2_canon_skipped": True}
    from evaluation import kg_compare as kc
    al = ctx["alignment"]
    out: dict[str, Any] = {"L2_canon_skipped": False}
    out.update(kc.strict_comparison(ctx["gen"], ctx["gold"], al.gen_base, al.gold_base))
    canon, cg, cd = kc.canonical_comparison(ctx["gen"], ctx["gold"], al)
    out.update(canon)
    out.update(kc.false_match_analysis(ctx["gen"], ctx["gold"], cg, cd, _normalize_triple))
    return out


def level2_vocabulary(result: dict[str, Any], ctx: dict | None) -> dict[str, Any]:
    """Hallucinated-term rate: classes / predicates of the generated KG checked against the ontology
    (tools/vocab_check.py). Needs no gold KG."""
    rdf_path, onto = result.get("rdf_output", ""), result.get("ontology_path")
    if not rdf_path or not os.path.isfile(rdf_path) or not onto or not os.path.isfile(onto):
        return {"L2_vocab_skipped": True}
    from tools.vocab_check import kg_vocabulary_stats
    if ctx:
        gen, local = ctx["gen"], {ctx["alignment"].gen_base}
    else:
        from evaluation.kg_compare import load_graph
        gen, local = load_graph(rdf_path), set()
    return kg_vocabulary_stats(gen, onto, local | {result.get("base_uri") or ""})


def level2_ontology_context(result: dict[str, Any], ctx: dict | None) -> dict[str, Any]:
    """Was the vocabulary the gold mapping needs visible to the model? (tools/ontology_context.py)

    L2_ontoctx_used     : the compact / retrieved ontology context replaced truncated text in this run
    L2_ontoctx_recall   : share of the gold KG's classes + predicates that the ontology knows and that were shown
                          (union over all prompts of the run); 1.0 means nothing the gold needs was hidden
    """
    import json as _json
    run_dir = result.get("run_dir")
    path = os.path.join(run_dir, "ontology_context.jsonl") if run_dir else None
    if not path or not os.path.isfile(path):
        return {"L2_ontoctx_used": False}
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                recs.append(_json.loads(line))
            except ValueError:
                pass
    out: dict[str, Any] = {"L2_ontoctx_used": bool(recs),
                           "L2_ontoctx_how": sorted({r.get("how") for r in recs}),
                           "L2_ontoctx_purposes": sorted({r.get("purpose") for r in recs}),
                           "L2_ontoctx_raw_coverage_min": min((r.get("raw_coverage", 1) for r in recs), default=None)}
    if ctx and recs and result.get("ontology_path"):
        from tools.vocab_check import load_vocabulary
        v = load_vocabulary(result["ontology_path"])
        if v is not None:
            known = v.declared() | {str(o) for g_ in [v.graph] if g_ is not None for o in g_.objects()
                                    if isinstance(o, URIRef)}
            gold_terms = {str(p) for _, p, _ in ctx["gold"] if p != RDF.type} | \
                         {str(o) for _, p, o in ctx["gold"] if p == RDF.type}
            need = {t for t in gold_terms if t in known}
            shown = set().union(*(set(r.get("shown", [])) for r in recs))
            out["L2_ontoctx_gold_terms"] = len(need)
            out["L2_ontoctx_recall"] = round(len(need & shown) / len(need), 4) if need else None
            out["L2_ontoctx_missing"] = sorted(t.rsplit("#", 1)[-1].rsplit("/", 1)[-1] for t in need - shown)[:15]
    return out


def level3_placement_coverage(result: dict[str, Any], ctx: dict | None) -> dict[str, Any]:
    """Columns placed on the gold KG's (class, predicate); needs the gold KG."""
    if not ctx:
        return {"L3_placement_skipped": True, "L3_placement_skip_reason": "no gold KG"}
    from evaluation import kg_compare as kc
    profile = result.get("input_profile") if result.get("input_format", "csv") != "csv" else None
    records = kc.source_records(ctx["source"], profile)
    return kc.placement_coverage(ctx["gen"], ctx["gold"], ctx["alignment"], records)


def level5_query_answers(result: dict[str, Any], gold_kg_path: str | None, test_queries_path: str,
                         ctx: dict | None) -> dict[str, Any]:
    """Held-out query-answer P/R/F1. Per-query details go to <run_dir>/qa_results.json."""
    if not ctx or not os.path.isfile(test_queries_path):
        reason = "test queries file not found" if not os.path.isfile(test_queries_path) else "no gold / generated KG"
        return {"L5_qa_skipped": True, "L5_qa_skip_reason": reason}
    import json as _json
    from evaluation import test_queries as tq
    with open(test_queries_path, encoding="utf-8") as f:
        doc = _json.load(f)
    metrics, per = tq.score(doc, result["rdf_output"], gold_kg_path, ctx["source"], alignment=ctx["alignment"])
    metrics["L5_qa_test_set"] = test_queries_path
    run_dir = result.get("run_dir")
    if run_dir and os.path.isdir(run_dir):
        with open(os.path.join(run_dir, "qa_results.json"), "w", encoding="utf-8") as f:
            _json.dump(per, f, indent=2, ensure_ascii=False)
    return metrics


# ────────────────────────────────────────────────────────────────────
# Level 1 – Pipeline Success Metrics
# ────────────────────────────────────────────────────────────────────

def level1_pipeline_metrics(
    result: dict[str, Any],
    elapsed_time: float | None = None,
) -> dict[str, Any]:
    """Compute cheap, always-available pipeline health metrics.

    Metrics produced
    ----------------
    - yarrrml_produced        : bool
    - yarrrml_syntactic_valid : bool   (parseable YAML)
    - yarrrml_translatable    : bool   (yatter succeeded at least once)
    - rml_materializable      : bool   (KG file exists and has content)
    - pipeline_success        : bool
    - retry_count             : int
    - total_triples           : int    (0 when KG was not generated)
    - total_latency_sec       : float  (if provided)
    """
    yarrrml = result.get("yarrrml_output", "")
    rdf_path = result.get("rdf_output", "")

    # -- YARRRML produced? --
    yarrrml_produced = bool(yarrrml and yarrrml.strip())

    # -- Syntactically valid YAML? --
    yarrrml_syntactic_valid = False
    if yarrrml_produced:
        try:
            from ruamel.yaml import YAML
            yaml = YAML(typ="safe", pure=True)
            yaml.load(yarrrml)
            yarrrml_syntactic_valid = True
        except Exception:
            pass

    # -- Translatable to RML? --
    yarrrml_translatable = False
    if yarrrml_syntactic_valid:
        try:
            import yatter
            from ruamel.yaml import YAML
            yaml = YAML(typ="safe", pure=True)
            data = yaml.load(yarrrml)
            rml = yatter.translate(data)
            yarrrml_translatable = rml is not None and len(rml) > 0
        except Exception:
            pass

    # -- KG materialised? --
    rml_materializable = False
    total_triples = 0
    if rdf_path and os.path.isfile(rdf_path) and os.path.getsize(rdf_path) > 0:
        rml_materializable = True
        try:
            g = Graph()
            g.parse(rdf_path, format="ntriples")
            total_triples = len(g)
        except Exception:
            total_triples = -1  # file exists but unparseable

    pipeline_success = rml_materializable and total_triples > 0

    metrics = {
        "L1_yarrrml_produced": yarrrml_produced,
        "L1_yarrrml_syntactic_valid": yarrrml_syntactic_valid,
        "L1_yarrrml_translatable": yarrrml_translatable,
        "L1_rml_materializable": rml_materializable,
        "L1_pipeline_success": pipeline_success,
        "L1_retry_count": result.get("retry_count", 0),
        "L1_total_triples": total_triples,
    }
    if elapsed_time is not None:
        metrics["L1_total_latency_sec"] = round(elapsed_time, 2)

    return metrics


# ────────────────────────────────────────────────────────────────────
# Level 2 – Gold-Standard KG Comparison
# ────────────────────────────────────────────────────────────────────

def level2_gold_comparison(
    result: dict[str, Any],
    gold_kg_path: str | None,
) -> dict[str, Any]:
    """Compare the generated KG against a gold-standard reference KG.

    Metrics produced
    ----------------
    **Normalised triple-level** (subject URIs reduced to row IDs,
    object URIs to local names, literal datatypes stripped):
        L2_norm_triple_precision, L2_norm_triple_recall, L2_norm_triple_f1

    **Predicate-level** (schema coverage):
        L2_predicate_precision, L2_predicate_recall, L2_predicate_f1

    **Class-level** (rdf:type object coverage):
        L2_class_precision, L2_class_recall, L2_class_f1
    """
    rdf_path = result.get("rdf_output", "")

    # Guard: cannot run without both paths
    if not gold_kg_path or not os.path.isfile(gold_kg_path or ""):
        return {"L2_skipped": True, "L2_skip_reason": "gold_kg_path missing or not found"}
    if not rdf_path or not os.path.isfile(rdf_path or ""):
        return {"L2_skipped": True, "L2_skip_reason": "generated KG missing"}

    g_gen = Graph()
    g_gold = Graph()
    try:
        g_gen.parse(rdf_path, format="ntriples")
        g_gold.parse(gold_kg_path, format="ntriples")
    except Exception as exc:
        return {"L2_skipped": True, "L2_skip_reason": f"parse error: {exc}"}

    # ── 1. Normalised triple comparison (tolerant) ─────────────
    #   Reduces subject URIs to their trailing row-ID segment and
    #   object URIs to local names so that KGs using different
    #   path templates (e.g. /rental/42 vs /bikerentalrecord/42)
    #   can still be compared meaningfully.
    #   Object type (iri vs lit) is preserved to avoid conflating
    #   URI references with literal values.
    gen_norm = {_normalize_triple(s, p, o) for s, p, o in g_gen}
    gold_norm = {_normalize_triple(s, p, o) for s, p, o in g_gold}

    tp_n = len(gen_norm & gold_norm)
    fp_n = len(gen_norm - gold_norm)
    fn_n = len(gold_norm - gen_norm)
    prec_n, rec_n, f1_n = _prf(tp_n, fp_n, fn_n)

    # ── 1b. Object-type mismatch diagnostic ────────────────────
    #   Identifies predicates where the generated and gold KGs agree
    #   on subject-id + predicate + object-value BUT disagree on the
    #   object type (IRI vs Literal).  This is a common issue when the
    #   YARRRML maps a column as a string literal instead of an IRI
    #   reference (e.g. locationType, wheelchairAccessible).
    gen_pred_obj_types: dict[str, set[str]] = defaultdict(set)
    gold_pred_obj_types: dict[str, set[str]] = defaultdict(set)
    for _, p_uri, (otype, _) in gen_norm:
        gen_pred_obj_types[p_uri].add(otype)
    for _, p_uri, (otype, _) in gold_norm:
        gold_pred_obj_types[p_uri].add(otype)

    type_mismatch_preds: list[str] = []
    for pred_uri in gen_pred_obj_types.keys() & gold_pred_obj_types.keys():
        gen_types = gen_pred_obj_types[pred_uri]
        gold_types = gold_pred_obj_types[pred_uri]
        if gen_types != gold_types:
            tail = _uri_tail(str(pred_uri))
            g_str = "/".join(sorted(gen_types))
            go_str = "/".join(sorted(gold_types))
            type_mismatch_preds.append(
                f"{tail}(gen={g_str}, gold={go_str})"
            )

    # ── 2. Predicate-level (schema coverage) ──────────────────
    gen_preds = {p for _, p, _ in g_gen}
    gold_preds = {p for _, p, _ in g_gold}
    pred_tp = len(gen_preds & gold_preds)
    pred_fp = len(gen_preds - gold_preds)
    pred_fn = len(gold_preds - gen_preds)
    pred_p, pred_r, pred_f1 = _prf(pred_tp, pred_fp, pred_fn)

    # ── 3. Class-level (objects of rdf:type) ──────────────────
    gen_classes = {o for _, p, o in g_gen if p == RDF.type}
    gold_classes = {o for _, p, o in g_gold if p == RDF.type}
    cls_tp = len(gen_classes & gold_classes)
    cls_fp = len(gen_classes - gold_classes)
    cls_fn = len(gold_classes - gen_classes)
    cls_p, cls_r, cls_f1 = _prf(cls_tp, cls_fp, cls_fn)

    # ── Diagnostic: mismatched predicates ─────────────────────
    missing_preds = sorted(_uri_tail(str(p)) for p in (gold_preds - gen_preds))
    extra_preds = sorted(_uri_tail(str(p)) for p in (gen_preds - gold_preds))

    return {
        "L2_skipped": False,
        # Normalised triple-level
        "L2_norm_triple_precision": round(prec_n, 4),
        "L2_norm_triple_recall": round(rec_n, 4),
        "L2_norm_triple_f1": round(f1_n, 4),
        "L2_norm_true_positives": tp_n,
        "L2_norm_false_positives": fp_n,
        "L2_norm_false_negatives": fn_n,
        "L2_total_generated": len(g_gen),
        "L2_total_gold": len(g_gold),
        # Predicate-level
        "L2_predicate_precision": round(pred_p, 4),
        "L2_predicate_recall": round(pred_r, 4),
        "L2_predicate_f1": round(pred_f1, 4),
        "L2_unique_predicates_gen": len(gen_preds),
        "L2_unique_predicates_gold": len(gold_preds),
        "L2_predicates_missing": missing_preds,
        "L2_predicates_extra": extra_preds,
        # Class-level
        "L2_class_precision": round(cls_p, 4),
        "L2_class_recall": round(cls_r, 4),
        "L2_class_f1": round(cls_f1, 4),
        "L2_classes_gen": len(gen_classes),
        "L2_classes_gold": len(gold_classes),
        # Object-type mismatch diagnostic
        "L2_object_type_mismatches": len(type_mismatch_preds),
        "L2_object_type_mismatch_details": sorted(type_mismatch_preds),
    }


# ────────────────────────────────────────────────────────────────────
# Level 3 – Column Coverage & Structural Completeness
# ────────────────────────────────────────────────────────────────────

def level3_column_coverage(
    result: dict[str, Any],
) -> dict[str, Any]:
    """Check how many CSV columns are represented in the generated output.

    Two complementary methods are used:

    1. **YARRRML template match** (primary, ground truth) -- parses all
       ``$(column_name)`` references directly from the YARRRML output.
       This is 100% accurate regardless of predicate naming.
    2. **Literal-value match** -- for the first rows of the CSV, checks
       if a column's value appears as an RDF literal object.

    Metrics produced
    ----------------
    L3_column_coverage_by_yarrrml    : float   (0.0 - 1.0)  [PRIMARY]
    L3_column_coverage_by_value      : float   (0.0 - 1.0)
    L3_columns_total                 : int
    """
    rdf_path = result.get("rdf_output", "")
    csv_path = result.get("csv_path", "")
    yarrrml = result.get("yarrrml_output", "")

    if not csv_path or not os.path.exists(csv_path.split(",")[0].strip()):
        return {"L3_skipped": True, "L3_skip_reason": "csv_path missing"}

    nested_profile = result.get("input_profile") if result.get("input_format", "csv") != "csv" else None
    if nested_profile:
        # JSON / XML: "columns" are the mappable fields of all logical sources;
        # the value check uses each field's first example value.
        first_values = {}
        for src in nested_profile.get("sources", []):
            for f in src.get("fields", []):
                ex = (src.get("stats", {}).get(f, {}) or {}).get("examples") or []
                first_values.setdefault(f, ex[0] if ex else "")
        csv_columns = list(first_values)
        df = None
    else:
        try:
            df = pd.read_csv(csv_path, nrows=5)
        except Exception as exc:
            return {"L3_skipped": True, "L3_skip_reason": f"csv read error: {exc}"}
        csv_columns = list(df.columns)
    total = len(csv_columns)

    # ── Method 1: YARRRML template references (ground truth) ──
    yarrrml_refs = _extract_yarrrml_columns(yarrrml)
    mapped_yarrrml = {col for col in csv_columns if col in yarrrml_refs}

    # ── Method 2 requires the KG ─────────────────────────────
    g = None
    if rdf_path and os.path.isfile(rdf_path):
        try:
            g = Graph()
            g.parse(rdf_path, format="ntriples")
        except Exception:
            g = None

    # ── Method 2: Literal-value match (first row) ────────────
    mapped_val = set()
    if g is not None:
        first_row = df.iloc[0].astype(str).to_dict() if df is not None else first_values
        all_objects_str = {str(o) for _, _, o in g}
        for col, val in first_row.items():
            if val and val != "nan" and val in all_objects_str:
                mapped_val.add(col)

    missing_yarrrml = sorted(set(csv_columns) - mapped_yarrrml)
    missing_val = sorted(set(csv_columns) - mapped_val)

    return {
        "L3_skipped": False,
        "L3_columns_total": total,
        # YARRRML-based (primary, ground truth)
        "L3_columns_mapped_yarrrml": len(mapped_yarrrml),
        "L3_column_coverage_by_yarrrml": round(len(mapped_yarrrml) / total, 4) if total else 0.0,
        "L3_columns_missing_yarrrml": missing_yarrrml,
        # Value-based
        "L3_columns_mapped_value": len(mapped_val),
        "L3_column_coverage_by_value": round(len(mapped_val) / total, 4) if total else 0.0,
        "L3_columns_missing_value": missing_val,
    }


# ────────────────────────────────────────────────────────────────────
# ────────────────────────────────────────────────────────────────────
# Level 4 – CQ / SPARQL Validation Coverage
# ────────────────────────────────────────────────────────────────────

def level4_cq_coverage(result: dict[str, Any]) -> dict[str, Any]:
    """Compute CQ validation coverage from sparql_validation_results.

    Treats null results (SPARQL generation errors) as failures so the
    reported coverage is conservative and honest.

    Metrics produced
    ----------------
    L4_cq_total       : int   — total CQs attempted
    L4_cq_passed      : int   — ASK returned true
    L4_cq_failed      : int   — ASK returned false
    L4_cq_error       : int   — SPARQL could not be generated / executed
    L4_cq_coverage    : float — passed / total (0.0 if no CQs)
    L4_cq_skipped     : bool
    """
    sparql_results = result.get("sparql_validation_results", [])
    if not sparql_results:
        return {"L4_cq_skipped": True}

    n_passed = sum(1 for r in sparql_results if r.get("passed") is True)
    n_failed = sum(1 for r in sparql_results if r.get("passed") is False)
    n_error  = sum(1 for r in sparql_results if r.get("passed") is None)
    n_total  = len(sparql_results)

    # null counts as failure for coverage calculation (conservative)
    effective_pass = n_passed
    effective_total = n_total

    return {
        "L4_cq_skipped": False,
        "L4_cq_total": n_total,
        "L4_cq_passed": n_passed,
        "L4_cq_failed": n_failed,
        "L4_cq_error": n_error,
        "L4_cq_coverage": round(effective_pass / effective_total, 4) if effective_total else 0.0,
    }


# Pretty-print helper (for terminal / main.py)
# ────────────────────────────────────────────────────────────────────

def print_metrics(metrics: dict[str, Any], levels: list[int]) -> None:
    """Human-readable summary printed to stdout."""
    print("\n" + "=" * 60)
    print(" EVALUATION RESULTS")
    print("=" * 60)

    if 1 in levels:
        print("\n── Level 1: Pipeline Success Metrics ──")
        _print_kv("YARRRML produced", metrics.get("L1_yarrrml_produced"))
        _print_kv("YARRRML syntactic valid", metrics.get("L1_yarrrml_syntactic_valid"))
        _print_kv("YARRRML translatable (yatter)", metrics.get("L1_yarrrml_translatable"))
        _print_kv("RML materializable (KG)", metrics.get("L1_rml_materializable"))
        _print_kv("Pipeline success", metrics.get("L1_pipeline_success"))
        _print_kv("Retry count", metrics.get("L1_retry_count"))
        _print_kv("Total triples", metrics.get("L1_total_triples"))
        if "L1_total_latency_sec" in metrics:
            _print_kv("Total latency (sec)", metrics["L1_total_latency_sec"])

    if 2 in levels:
        print("\n── Level 2: Gold-Standard KG Comparison ──")
        if metrics.get("L2_skipped"):
            print(f"  [WARN] Skipped -- {metrics.get('L2_skip_reason', 'unknown')}")
        else:
            if not metrics.get("L2_canon_skipped", True):
                print("\n  ▸ Canonical Triple Match  [PRIMARY] (entities aligned one-to-one by source key values)")
                _print_kv("Precision", metrics.get("L2_canon_precision"))
                _print_kv("Recall", metrics.get("L2_canon_recall"))
                _print_kv("F1", metrics.get("L2_canon_f1"))
                _print_kv("F1 by kind (type / literal / link)",
                          f"{metrics.get('L2_canon_type_f1')} / {metrics.get('L2_canon_literal_f1')} / "
                          f"{metrics.get('L2_canon_link_f1')}")
                _print_kv("Entities aligned (gen / gold)",
                          f"{metrics.get('L2_align_aligned')} of {metrics.get('L2_align_gen_entities')} / "
                          f"{metrics.get('L2_align_gold_entities')}")
                if metrics.get("L2_align_warning"):
                    print(f"  [WARN] Entity alignment: {metrics['L2_align_warning']}")
                _print_kv("Strict triple F1 (exact terms, base aligned)", metrics.get("L2_strict_f1"))
                if metrics.get("L2_gen_invalid_lexical"):
                    _print_kv("Invalid literal lexical forms", f"{metrics['L2_gen_invalid_lexical']}  e.g. "
                              + "; ".join(metrics.get("L2_gen_invalid_lexical_examples", [])[:2]))
                if metrics.get("L2_vocab_skipped") is False:
                    _print_kv("Ontology terms (declared / invented / misused / local / external)",
                              f"{metrics.get('L2_vocab_declared')} / {metrics.get('L2_vocab_hallucinated')} / "
                              f"{metrics.get('L2_vocab_wrong_role') + metrics.get('L2_vocab_kind_mismatch')} / "
                              f"{metrics.get('L2_vocab_local')} / {metrics.get('L2_vocab_external')}"
                              f"  (hallucination rate {metrics.get('L2_vocab_hallucination_rate')})")
                _print_kv("Normalised-metric false matches",
                          f"{metrics.get('L2_fm_false_matches')} of {metrics.get('L2_fm_norm_tp_triples')} "
                          f"(merged gen triples: {metrics.get('L2_fm_merged_gen_triples')})")
            print("\n  ▸ Normalised Triple Match (legacy; subject URIs -> row IDs,"
                  " object URIs -> local names)")
            _print_kv("Precision", metrics.get("L2_norm_triple_precision"))
            _print_kv("Recall", metrics.get("L2_norm_triple_recall"))
            _print_kv("F1", metrics.get("L2_norm_triple_f1"))
            _print_kv("True positives", metrics.get("L2_norm_true_positives"))
            _print_kv("False positives", metrics.get("L2_norm_false_positives"))
            _print_kv("False negatives", metrics.get("L2_norm_false_negatives"))

            print("\n  ▸ Schema-Level")
            _print_kv("Predicate precision", metrics.get("L2_predicate_precision"))
            _print_kv("Predicate recall", metrics.get("L2_predicate_recall"))
            _print_kv("Predicate F1", metrics.get("L2_predicate_f1"))
            missing_p = metrics.get("L2_predicates_missing", [])
            if missing_p:
                _print_kv("Predicates missing", ", ".join(missing_p))
            extra_p = metrics.get("L2_predicates_extra", [])
            if extra_p:
                _print_kv("Predicates extra (hallucinated)", ", ".join(extra_p))
            _print_kv("Class precision", metrics.get("L2_class_precision"))
            _print_kv("Class recall", metrics.get("L2_class_recall"))
            _print_kv("Class F1", metrics.get("L2_class_f1"))

            # Object-type mismatch diagnostic
            type_mm = metrics.get("L2_object_type_mismatches", 0)
            if type_mm > 0:
                print(f"\n  ▸ Object-Type Mismatches (IRI vs Literal)")
                _print_kv("Predicates with type mismatch", type_mm)
                details = metrics.get("L2_object_type_mismatch_details", [])
                for d in details:
                    print(f"      [WARN] {d}")

    if 3 in levels:
        print("\n── Level 3: Column Coverage ──")
        if metrics.get("L3_skipped"):
            print(f"  [WARN] Skipped -- {metrics.get('L3_skip_reason', 'unknown')}")
        else:
            _print_kv("Columns total", metrics.get("L3_columns_total"))

            print("\n  ▸ YARRRML Template References (ground truth)")
            _print_kv("Mapped", metrics.get("L3_columns_mapped_yarrrml"))
            _print_kv("Coverage", metrics.get("L3_column_coverage_by_yarrrml"))
            missing_y = metrics.get("L3_columns_missing_yarrrml", [])
            if missing_y:
                _print_kv("Missing", ", ".join(missing_y))


            print("\n  ▸ Literal Value Match (first CSV row)")
            _print_kv("Mapped", metrics.get("L3_columns_mapped_value"))
            _print_kv("Coverage", metrics.get("L3_column_coverage_by_value"))
            missing_v = metrics.get("L3_columns_missing_value", [])
            if missing_v:
                _print_kv("Missing", ", ".join(missing_v))

            if not metrics.get("L3_placement_skipped", True):
                print("\n  ▸ Correct-Placement Coverage (right class + predicate, vs gold KG)")
                _print_kv("Coverage", f"{metrics.get('L3_placement_coverage')}  "
                          f"({len(metrics.get('L3_placement_correct', []))} of {metrics.get('L3_placement_applicable')} "
                          f"determinable columns)")
                for key, label in (("L3_placement_misplaced", "Misplaced"), ("L3_placement_missing", "Missing")):
                    if metrics.get(key):
                        _print_kv(label, ", ".join(metrics[key]))

    # ── LLM Configuration (if stamped into metrics) ─────────
    if metrics.get("llm_provider"):
        print("\n── LLM Configuration ──")
        _print_kv("Provider", metrics.get("llm_provider"))
        _print_kv("Default model", metrics.get("llm_default_model"))
        for role in ["schema_agent", "mapper_agent", "yarrrml_architect", "refiner"]:
            model = metrics.get(f"{role}_model")
            temp = metrics.get(f"{role}_temperature")
            if model:
                print(f"  [MODEL] {role}: {model}  (temp={temp})")

    # CQ coverage (always shown if data present)
    if not metrics.get("L4_cq_skipped"):
        print("\n── Level 4: CQ / SPARQL Validation Coverage ──")
        _print_kv("Total CQs", metrics.get("L4_cq_total"))
        _print_kv("Passed", metrics.get("L4_cq_passed"))
        _print_kv("Failed", metrics.get("L4_cq_failed"))
        if metrics.get("L4_cq_error", 0):
            _print_kv("Errors (SPARQL gen failed)", metrics.get("L4_cq_error"))
        _print_kv("Coverage", metrics.get("L4_cq_coverage"))

    if metrics.get("L5_qa_skipped") is False:
        print("\n── Level 5: Held-out Query Answers (generated from the gold KG) ──")
        _print_kv("Queries", metrics.get("L5_qa_n"))
        _print_kv("Precision / Recall / F1", f"{metrics.get('L5_qa_precision')} / {metrics.get('L5_qa_recall')} / "
                  f"{metrics.get('L5_qa_f1')}")
        _print_kv("Exact answer sets", metrics.get("L5_qa_exact"))
        if metrics.get("L5_qa_literal_f1") is not None:
            _print_kv("F1 with literal anchors (strict)", metrics.get("L5_qa_literal_f1"))
        for t, f1 in (metrics.get("L5_qa_f1_by_template") or {}).items():
            print(f"      {t:18s} F1 {f1}")
    elif metrics.get("L5_qa_skip_reason"):
        print(f"\n── Level 5 skipped: {metrics['L5_qa_skip_reason']}")

    print()


def _print_kv(key: str, value: Any) -> None:
    if value is True:
        print(f"  [PASS] {key}: Yes")
    elif value is False:
        print(f"  [FAIL] {key}: No")
    else:
        print(f"  {key}: {value}")

