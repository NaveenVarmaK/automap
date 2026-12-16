"""
evaluation/test_queries.py
==========================
Held-out test queries generated from the gold KG (revision plan item 7). The full definitions are in
docs/EVALUATION_METRICS.md.

The queries are built only from the gold KG and are never given to the pipeline, so they avoid the circularity
of evaluating with the same CQs that guided generation. Each query is a SPARQL SELECT that uses only ontology
terms (classes, predicates) and literal anchors, so it runs unchanged on any generated KG. Entity answers are
compared through the one-to-one entity alignment of evaluation/kg_compare.py.

    # 1. once per dataset: generate and freeze the test set
    python -m evaluation.test_queries generate --gold data/.../gold.nt --out data/.../test_queries.json

    # 2. score a generated KG (main.py / run_experiment.py do this automatically when given the file)
    python -m evaluation.test_queries score --queries data/.../test_queries.json --kg run_dir/knowledge_graph.nt \\
        --gold data/.../gold.nt --source data/.../input.csv [--graphstrider]

Templates: class_instances, class_attribute, entity_attribute, entity_link, two_hop, two_hop_inverse,
filter_numeric, count_class, count_link.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone

import pyoxigraph as ox
from rdflib import Graph, Literal, RDF, URIRef

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.kg_compare import (Alignment, align_entities, canon_value, load_graph, source_values,
                                   value_iri_key)

XSD_DECIMAL = "http://www.w3.org/2001/XMLSchema#decimal"
TEMPLATES = ["class_instances", "class_attribute", "entity_attribute", "entity_link", "two_hop",
             "two_hop_inverse", "filter_numeric", "count_class", "count_link"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def local_name(iri: str) -> str:
    s = str(iri)
    return re.split(r"[/#]", s.rstrip("/#"))[-1] or s


def humanize(iri: str) -> str:
    name = local_name(iri)
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ").strip().lower()


def plural(word: str) -> str:
    return word if word.endswith("s") else (word[:-1] + "ies" if word.endswith("y") and word[-2:-1] not in "aeiou"
                                             else word + "s")


def sparql_str(s: str) -> str:
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def _is_number(s: str) -> bool:
    try:
        float(str(s))
        return True
    except ValueError:
        return False


def load_store(path_or_graph) -> ox.Store:
    store = ox.Store()
    if isinstance(path_or_graph, Graph):
        store.load(path_or_graph.serialize(format="nt", encoding="utf-8"), format=ox.RdfFormat.N_TRIPLES)
    else:
        with open(path_or_graph, "rb") as f:
            fmt = ox.RdfFormat.TURTLE if str(path_or_graph).endswith(".ttl") else ox.RdfFormat.N_TRIPLES
            store.load(f, format=fmt)
    return store


def run_select(store: ox.Store, sparql: str, variables: list[str]) -> list[tuple]:
    rows = []
    for sol in store.query(sparql):
        rows.append(tuple(sol[v] for v in variables))
    return rows


def norm_term(term, entities: set[str], mapping: dict[str, str] | None) -> str:
    """Comparable answer term. mapping=None: gold side (entity IRIs are already canonical)."""
    if term is None:
        return "none:"
    if isinstance(term, ox.NamedNode):
        iri = term.value
        if iri in entities:
            if mapping is None:
                return "ent:" + iri
            return ("ent:" + mapping[iri]) if iri in mapping else ("unaligned:" + iri)
        return "iri:" + iri
    if isinstance(term, ox.Literal):
        return "lit:" + canon_value(term.value)
    return "bnode:"


# --------------------------------------------------------------------------- #
# Gold schema introspection
# --------------------------------------------------------------------------- #

class GoldSchema:
    def __init__(self, g: Graph):
        self.types: dict[str, set] = defaultdict(set)
        self.instances: dict[str, set] = defaultdict(set)
        self.lit: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))   # s -> p -> values
        self.links: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))       # s -> op -> objects
        for s, p, o in g:
            s, p = str(s), str(p)
            if p == str(RDF.type):
                self.types[s].add(str(o))
                self.instances[str(o)].add(s)
            elif isinstance(o, Literal):
                self.lit[s][p].append(str(o))
            elif isinstance(o, URIRef):
                self.links[s][p].add(str(o))
        self.subjects = set(self.lit) | set(self.links) | set(self.types)
        self.anchor = self._anchors()

    def classes_of(self, s: str) -> set:
        return self.types.get(s) or {None}

    def _anchors(self) -> dict[str, tuple[str, str]]:
        """entity -> (predicate, lexical value) that identifies it uniquely in the gold KG.
        Prefers non-numeric predicates with the highest share of distinct values."""
        pair_count: dict[tuple, int] = defaultdict(int)
        pred_vals: dict[str, list] = defaultdict(list)
        for s, preds in self.lit.items():
            for p, vals in preds.items():
                for v in vals:
                    pair_count[(p, canon_value(v))] += 1
                    pred_vals[p].append(v)
        rank = {p: (not all(_is_number(v) for v in vals), len(set(vals)) / len(vals), p)
                for p, vals in pred_vals.items()}
        out = {}
        for s, preds in self.lit.items():
            best = None
            for p, vals in preds.items():
                for v in vals:
                    if pair_count[(p, canon_value(v))] == 1 and (best is None or rank[p] > rank[best[0]]):
                        best = (p, v)
            if best:
                out[s] = best
        return out


def _anchor_info(var: str, entity: str, anchor: tuple[str, str], tag: str = "a") -> dict:
    """Which gold entity an anchored query is about, and the literal pattern that finds it (replaceable)."""
    return {"var": var, "entity": entity, "pattern": _anchor_pattern(var, anchor, tag)}


def _anchor_pattern(var: str, anchor: tuple[str, str], tag: str = "a") -> str:
    p, v = anchor
    return f"?{var} <{p}> ?{tag} . FILTER(str(?{tag}) = {sparql_str(v)})"


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #

def _candidates(sc: GoldSchema) -> dict[str, list[dict]]:
    c: dict[str, list[dict]] = defaultdict(list)
    for cls in sorted(sc.instances):
        n = humanize(cls)
        c["class_instances"].append({
            "nl": f"Which {plural(n)} are in the knowledge graph?",
            "sparql": f"SELECT DISTINCT ?x WHERE {{ ?x a <{cls}> }}", "vars": ["x"]})
        c["count_class"].append({
            "nl": f"How many {plural(n)} are there?",
            "sparql": f"SELECT (COUNT(DISTINCT ?x) AS ?n) WHERE {{ ?x a <{cls}> }}", "vars": ["n"]})

    cls_lit: dict[tuple, list] = defaultdict(list)
    for s, preds in sc.lit.items():
        for p in preds:
            for cls in sc.classes_of(s):
                cls_lit[(cls, p)].append(s)
    for (cls, p), subs in sorted(cls_lit.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        cpat = f"?x a <{cls}> ; " if cls else "?x "
        cname = plural(humanize(cls)) if cls else "entities"
        c["class_attribute"].append({
            "nl": f"What is the {humanize(p)} of each of the {cname}?",
            "sparql": f"SELECT DISTINCT ?x ?v WHERE {{ {cpat}<{p}> ?v }}", "vars": ["x", "v"]})
        for s in sorted(subs):
            anc = sc.anchor.get(s)
            if anc and anc[0] != p:
                c["entity_attribute"].append({
                    "nl": f"What is the {humanize(p)} of {anc[1]}?",
                    "sparql": f"SELECT DISTINCT ?v WHERE {{ {_anchor_pattern('x', anc)} ?x <{p}> ?v }}",
                    "vars": ["v"], "anchor": _anchor_info("x", s, anc)})
        vals = [v for s in subs for v in sc.lit[s][p]]
        nums = [float(v) for v in vals if _is_number(v)]
        if cls and len(nums) == len(vals) and len(set(nums)) >= 3:
            m = statistics.median(sorted(set(nums)))
            m_txt = canon_value(m)
            c["filter_numeric"].append({
                "nl": f"Which {cname} have a {humanize(p)} greater than {m_txt}?",
                "sparql": (f"SELECT DISTINCT ?x WHERE {{ ?x a <{cls}> ; <{p}> ?v . "
                           f"FILTER(<{XSD_DECIMAL}>(str(?v)) > {m_txt}) }}"), "vars": ["x"]})

    for s, ops in sorted(sc.links.items()):
        anc = sc.anchor.get(s)
        for op, objs in sorted(ops.items()):
            if anc:
                c["entity_link"].append({
                    "nl": f"What is the {humanize(op)} of {anc[1]}?",
                    "sparql": f"SELECT DISTINCT ?y WHERE {{ {_anchor_pattern('x', anc)} ?x <{op}> ?y }}",
                    "vars": ["y"], "anchor": _anchor_info("x", s, anc)})
                c["count_link"].append({
                    "nl": f"How many {plural(humanize(op))} does {anc[1]} have?",
                    "sparql": f"SELECT (COUNT(DISTINCT ?y) AS ?n) WHERE {{ {_anchor_pattern('x', anc)} ?x <{op}> ?y }}",
                    "vars": ["n"], "anchor": _anchor_info("x", s, anc)})
                # two hops: anchored subject -> op -> object's literal attribute
                obj_preds = sorted({p2 for o in objs for p2 in sc.lit.get(o, {})})
                for p2 in obj_preds:
                    c["two_hop"].append({
                        "nl": f"What is the {humanize(p2)} of the {humanize(op)} of {anc[1]}?",
                        "sparql": (f"SELECT DISTINCT ?v WHERE {{ {_anchor_pattern('x', anc)} "
                                   f"?x <{op}> ?y . ?y <{p2}> ?v }}"), "vars": ["v"],
                        "anchor": _anchor_info("x", s, anc)})
            # inverse two hops: anchored object <- op <- subject's literal attribute
            for o in sorted(objs):
                oanc = sc.anchor.get(o)
                if not oanc:
                    continue
                cname = humanize(next(iter(sorted(c_ for c_ in sc.classes_of(s) if c_)), "entity"))
                for p in sorted(sc.lit.get(s, {})):
                    c["two_hop_inverse"].append({
                        "nl": f"What is the {humanize(p)} of the {cname} whose {humanize(op)} is {oanc[1]}?",
                        "sparql": (f"SELECT DISTINCT ?v WHERE {{ {_anchor_pattern('y', oanc, 'b')} "
                                   f"?x <{op}> ?y . ?x <{p}> ?v }}"), "vars": ["v"],
                        "anchor": _anchor_info("y", o, oanc, "b")})
    return c


def generate(gold_path: str, max_per_template: int = 6, seed: int = 0) -> dict:
    gold = load_graph(gold_path)
    sc = GoldSchema(gold)
    store = load_store(gold)
    gold_ents = set(sc.subjects) | {o for ops in sc.links.values() for objs in ops.values() for o in objs}
    rng = random.Random(seed)
    queries = []
    for tpl in TEMPLATES:
        cands = list({q["sparql"]: q for q in _candidates(sc).get(tpl, [])}.values())  # dedupe
        cap = max_per_template * 2 if tpl in ("class_instances", "count_class") else max_per_template
        picked = cands if len(cands) <= cap else rng.sample(cands, cap)
        for q in picked:
            rows = run_select(store, q["sparql"], q["vars"])
            expected = sorted({tuple(norm_term(t, gold_ents, None) for t in r) for r in rows})
            if not expected or expected == [("lit:0",)]:
                continue  # every kept query has a non-trivial gold answer
            queries.append({"id": f"{tpl}_{len([x for x in queries if x['template'] == tpl]) + 1:02d}",
                            "template": tpl, **q, "expected": [list(r) for r in expected]})
    with open(gold_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {"generated_from": gold_path, "gold_sha256": sha, "seed": seed, "max_per_template": max_per_template,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_queries": len(queries), "by_template": {t: sum(q["template"] == t for q in queries) for t in TEMPLATES},
            "queries": queries}


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def _prf(got: set, exp: set) -> tuple[float, float, float]:
    tp = len(got & exp)
    p = tp / len(got) if got else 0.0
    r = tp / len(exp) if exp else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _aggregate(prefix: str, per: list[dict]) -> dict:
    if not per:
        return {f"{prefix}_skipped": True}
    mean = lambda k: round(sum(q[k] for q in per) / len(per), 4)
    out = {f"{prefix}_skipped": False, f"{prefix}_n": len(per),
           f"{prefix}_precision": mean("precision"), f"{prefix}_recall": mean("recall"), f"{prefix}_f1": mean("f1"),
           f"{prefix}_exact": mean("exact")}
    by_t = defaultdict(list)
    for q in per:
        by_t[q["template"]].append(q["f1"])
    out[f"{prefix}_f1_by_template"] = {t: round(sum(v) / len(v), 4) for t, v in sorted(by_t.items())}
    return out


def score(doc: dict, gen_kg_path: str, gold_kg_path: str, source_path: str | None = None,
          alignment: Alignment | None = None) -> tuple[dict, list[dict]]:
    """Query-answer P/R/F1 (macro over queries). Returns (metrics, per-query details)."""
    gen, gold = load_graph(gen_kg_path), load_graph(gold_kg_path)
    al = alignment or align_entities(gen, gold, source_values(source_path))
    store = load_store(gen_kg_path)
    gold_to_gen = {d: g for g, d in al.gen_to_gold.items()}
    gen_described = {str(x) for x in gen.subjects()}
    gold_described = {str(x) for x in gold.subjects()}

    def value_form(iri: str) -> str | None:
        vk = value_iri_key(iri, al.values)
        return f"value:{'|'.join(vk[1])}" if vk else None  # scoped by the query's predicate, like Level 2

    def gen_term(t) -> str:
        # value IRIs (code lists, never described) compare by class segment + value, as in Level 2
        if isinstance(t, ox.NamedNode) and t.value not in al.gen_to_gold and t.value not in gen_described:
            v = value_form(t.value)
            if v:
                return v
        return norm_term(t, al.gen_entities, al.gen_to_gold)

    def expected_term(x: str) -> str:
        kind, _, iri = x.partition(":")
        if kind in ("iri", "ent") and iri not in gold_described:
            return value_form(iri) or x
        return x

    def answers(sparql: str | None, variables: list[str]) -> tuple[set, str | None]:
        if sparql is None:
            return set(), None
        try:
            rows = run_select(store, sparql, variables)
            return {tuple(gen_term(t) for t in r) for r in rows}, None
        except Exception as exc:
            return set(), f"{type(exc).__name__}: {exc}"

    per, per_literal = [], []
    for q in doc["queries"]:
        exp = {tuple(expected_term(x) for x in r) for r in q["expected"]}
        # strict: the literal anchor as generated from the gold (needs the anchor predicate in the KG)
        got_lit, err = answers(q["sparql"], q["vars"])
        # primary: the anchor entity located through the entity alignment, so the question tests the facts
        # asked about, not whether the KG also maps the identifying literal
        a = q.get("anchor")
        if a:
            gen_iri = gold_to_gen.get(a["entity"])
            sparql = q["sparql"].replace(a["pattern"], f"VALUES ?{a['var']} {{ <{gen_iri}> }}") if gen_iri else None
            got, err2 = answers(sparql, q["vars"])
            err = err or err2
        else:
            got, gen_iri = got_lit, None
        p, r, f = _prf(got, exp)
        pl, rl, fl = _prf(got_lit, exp)
        base = {"id": q["id"], "template": q["template"], "nl": q["nl"]}
        per.append({**base, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                    "exact": float(got == exp), "f1_literal_anchor": round(fl, 4),
                    "anchor_aligned": (gen_iri is not None) if a else None,
                    "n_expected": len(exp), "n_returned": len(got), "error": err,
                    "unexpected": sorted(got - exp)[:5], "missing": sorted(exp - got)[:5]})
        per_literal.append({**base, "precision": round(pl, 4), "recall": round(rl, 4), "f1": round(fl, 4),
                            "exact": float(got_lit == exp)})
    metrics = _aggregate("L5_qa", per)
    lit = _aggregate("L5_qa_literal", per_literal)
    metrics.update({k: v for k, v in lit.items() if k in ("L5_qa_literal_f1", "L5_qa_literal_exact")})
    anchored = [q for q in per if q["anchor_aligned"] is not None]
    metrics["L5_qa_anchor_aligned_rate"] = (round(sum(q["anchor_aligned"] for q in anchored) / len(anchored), 4)
                                            if anchored else None)
    return metrics, per


# --------------------------------------------------------------------------- #
# Secondary: GraphStrider answers on gold vs generated KG (LLM-based, optional)
# --------------------------------------------------------------------------- #

def _graphstrider_answer_sets(kg_path: str, questions: list[str], ontology_path: str | None, llm=None) -> list[set]:
    from agents.cq_path_validator import validate_cqs_with_paths
    store = load_store(kg_path)
    results = validate_cqs_with_paths(store, questions, llm=llm, ontology_path=ontology_path)
    out = []
    for res in results:
        terms = set()
        for part in [p for p in (res.get("sparql") or "").split("\n\n") if p.strip()]:
            q = re.sub(r"\s*LIMIT\s+\d+\s*$", "", part.strip())
            try:
                terms |= {sol["answer"] for sol in store.query(q) if sol["answer"] is not None}
            except Exception:
                pass
        out.append(terms)
    return out


def score_graphstrider(doc: dict, gen_kg_path: str, gold_kg_path: str, source_path: str | None = None,
                       ontology_path: str | None = None, alignment: Alignment | None = None,
                       llm=None) -> tuple[dict, list[dict]]:
    """Same natural-language questions answered by GraphStrider on the gold KG and on the generated KG; the
    gold-KG answers act as the reference. Costs 2 x n LLM planning calls, so it is never run by default."""
    gen, gold = load_graph(gen_kg_path), load_graph(gold_kg_path)
    al = alignment or align_entities(gen, gold, source_values(source_path))
    qs = [q for q in doc["queries"] if q["template"] not in ("count_class", "count_link", "class_attribute")]
    nl = [q["nl"] for q in qs]
    gold_sets = _graphstrider_answer_sets(gold_kg_path, nl, ontology_path, llm)
    gen_sets = _graphstrider_answer_sets(gen_kg_path, nl, ontology_path, llm)
    per = []
    for q, gs, ns in zip(qs, gold_sets, gen_sets):
        exp = {norm_term(t, al.gold_entities, None) for t in gs}
        got = {norm_term(t, al.gen_entities, al.gen_to_gold) for t in ns}
        if not exp:
            continue  # GraphStrider could not answer on the gold KG: not usable as a reference
        p, r, f = _prf(got, exp)
        per.append({"id": q["id"], "template": q["template"], "nl": q["nl"], "precision": round(p, 4),
                    "recall": round(r, 4), "f1": round(f, 4), "exact": float(got == exp)})
    m = _aggregate("L5_gs", per)
    m["L5_gs_questions_answerable_on_gold"] = len(per)
    m["L5_gs_questions_asked"] = len(qs)
    return m, per


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Held-out SELECT test queries from a gold KG.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate + freeze a test set from a gold KG")
    g.add_argument("--gold", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--max-per-template", type=int, default=6)
    g.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score", help="score a generated KG against a frozen test set")
    s.add_argument("--queries", required=True)
    s.add_argument("--kg", required=True)
    s.add_argument("--gold", required=True)
    s.add_argument("--source", help="input data file the KG was built from (used for entity alignment)")
    s.add_argument("--graphstrider", action="store_true", help="also run the LLM-based secondary metric")
    s.add_argument("--ontology")
    s.add_argument("--details", help="write per-query results to this JSON file")
    a = ap.parse_args(argv)

    if a.cmd == "generate":
        doc = generate(a.gold, a.max_per_template, a.seed)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
        print(f"{doc['n_queries']} queries -> {a.out}")
        for t, n in doc["by_template"].items():
            print(f"  {t:18s} {n}")
        return

    with open(a.queries, encoding="utf-8") as f:
        doc = json.load(f)
    metrics, per = score(doc, a.kg, a.gold, a.source)
    if a.graphstrider:
        gm, gper = score_graphstrider(doc, a.kg, a.gold, a.source, a.ontology)
        metrics.update(gm)
        per = {"queries": per, "graphstrider": gper}
    print(json.dumps(metrics, indent=2))
    if a.details:
        with open(a.details, "w", encoding="utf-8") as f:
            json.dump(per, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
