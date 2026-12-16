"""
agents/cq_path_validator.py
===========================
Plan-and-retrieve Competency Question validation (adapted from GraphStrider, RoG-style).

Why
---
The legacy validator (agents/cq_to_sparql_agent.py) asks the LLM to write a complete ASK query.
It regularly invents predicates/classes, or writes literal values whose datatype differs from the KG
(`dbo:startYear 1999` vs `"1999"^^xsd:gYear`), so CQs the KG *does* cover are reported as FAIL and the
YARRRML is regenerated for nothing.

How a CQ is validated
---------------------
1. KG introspection (0 LLM calls, once per validation round): classes, relations (with the classes they
   connect, literal datatypes and real examples) are read from the materialised KG with SPARQL aggregates.
2. Planning (1 LLM call per CQ): the LLM never writes SPARQL. It returns a JSON *relation-path blueprint*
   using only the relation/class names it was shown:
       {"parts": [{"plans": [{"constraints": [{"class": "dbo:Film", "path": ["dbo:runtime"]}]}]}],
        "missing": []}
   - a constraint starts from a CLASS (all its instances) or from a named ENTITY / value in the question;
   - `rel` walks subject -> object, `~rel` walks object -> subject;
   - constraints in one plan are intersected on the answer; alternative plans are tried in order;
   - a CQ asking for several things ("the job AND the date of birth") is split into parts, all must pass;
   - concepts no KG relation represents go into "missing" (definite FAIL, reported to the refiner).
3. Entity linking (0 LLM calls): entity mentions are matched against the actual KG terms (literals of any
   datatype, rdfs:label-like labels, IRI local names): exact, then fuzzy. Every candidate is tried, so
   "1999" works whether the KG stores it as xsd:gYear, xsd:int or a plain string.
4. Path execution (deterministic): each plan becomes ONE SPARQL query built from the real IRIs.
5. Replanning (optional, 1 LLM call): if a part returns nothing, the LLM gets precise feedback (where the
   path broke, which relations the start node really has) and proposes new plans.
6. Diagnosis: failures carry a deterministic explanation that is fed to the YARRRML refiner.

Nothing here is specific to a dataset.

Env vars: CQ_PLAN_MAX_PLANS (3), CQ_PLAN_MAX_HOPS (4), CQ_REPLAN_ROUNDS (1), CQ_RELAX_UNLINKED (1),
          CQ_PLAN_WORKERS (4), CQ_LINK_TOP_K (5)
"""

from __future__ import annotations

import difflib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import unquote

import pyoxigraph as ox
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
LABEL_PREDICATES = (
    "http://www.w3.org/2000/01/rdf-schema#label",
    "http://www.w3.org/2004/02/skos/core#prefLabel",
    "http://www.w3.org/2004/02/skos/core#altLabel",
    "http://schema.org/name",
    "https://schema.org/name",
    "http://xmlns.com/foaf/0.1/name",
    "http://purl.org/dc/terms/title",
    "http://purl.org/dc/elements/1.1/title",
)
WELL_KNOWN_PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "schema": "http://schema.org/",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "dbo": "http://dbpedia.org/ontology/",
    "dcterms": "http://purl.org/dc/terms/",
}
MAX_LITERAL_LABEL_CHARS = 64
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class PathValidatorConfig:
    max_plans: int = 3
    max_hops: int = 4
    replan_rounds: int = 1
    relax_unlinked: bool = True
    workers: int = 4
    link_top_k: int = 5

    @classmethod
    def from_env(cls) -> "PathValidatorConfig":
        def _int(name: str, default: int) -> int:
            raw = os.getenv(name, "").strip()
            return int(raw) if raw.isdigit() else default
        return cls(
            max_plans=_int("CQ_PLAN_MAX_PLANS", 3),
            max_hops=_int("CQ_PLAN_MAX_HOPS", 4),
            replan_rounds=_int("CQ_REPLAN_ROUNDS", 1),
            relax_unlinked=os.getenv("CQ_RELAX_UNLINKED", "1").strip().lower() not in ("0", "false", "no"),
            workers=max(1, _int("CQ_PLAN_WORKERS", 4)),
            link_top_k=max(1, _int("CQ_LINK_TOP_K", 5)),
        )


# --------------------------------------------------------------------------- #
# Naming helpers
# --------------------------------------------------------------------------- #

def iri_local_name(iri: str) -> str:
    tail = re.split(r"[#/:]", iri.rstrip("/#"))[-1]
    return unquote(tail) or iri


def humanize(name: str) -> str:
    name = name.split(":", 1)[-1]
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    return re.sub(r"\s+", " ", name.replace("_", " ")).strip().lower()


def normalize_label(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("_", " ")).strip().lower()


def _term_text(term) -> str:
    """Human-readable surface form of a term (literal value or IRI local name)."""
    if isinstance(term, ox.Literal):
        return term.value
    if isinstance(term, ox.NamedNode):
        return iri_local_name(term.value)
    return str(term)


class Namer:
    """Gives every IRI a short, unique, LLM-friendly name (CURIE when a prefix matches)."""

    def __init__(self, prefix_map: dict[str, str]):
        merged = dict(WELL_KNOWN_PREFIXES)
        merged.update({k: v for k, v in (prefix_map or {}).items() if v})
        # longest namespace first so "http://example.org/lkg#" beats "http://example.org/"
        self.prefixes = sorted(merged.items(), key=lambda kv: -len(kv[1]))
        self.used: dict[str, str] = {}

    def name(self, iri: str) -> str:
        for pfx, ns in self.prefixes:
            if iri.startswith(ns):
                local = iri[len(ns):]
                if local and re.fullmatch(r"[A-Za-z_][\w\-.]*", local):
                    cand = f"{pfx}:{local}"
                    break
        else:
            cand = re.sub(r"[^\w\-.]", "_", iri_local_name(iri)) or "rel"
        base, i = cand, 1
        while cand in self.used and self.used[cand] != iri:
            i += 1
            cand = f"{base}_{i}"
        self.used[cand] = iri
        return cand


# --------------------------------------------------------------------------- #
# KG introspection
# --------------------------------------------------------------------------- #

@dataclass
class Relation:
    name: str
    iri: str
    count: int = 0
    literal_objects: int = 0
    datatypes: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)   # class names of subjects
    ranges: list[str] = field(default_factory=list)    # class names of IRI objects
    samples: list[tuple] = field(default_factory=list)  # (subject term, object term)

    @property
    def object_kind(self) -> str:
        if self.literal_objects == 0:
            return " | ".join(self.ranges) if self.ranges else "entity"
        if self.literal_objects == self.count:
            dts = ", ".join(self.datatypes) or "string"
            return f"literal ({dts})"
        return "entity or literal"


@dataclass
class KGSchema:
    relations: dict[str, Relation]       # by short name
    by_iri: dict[str, Relation]
    classes: dict[str, tuple[str, int]]  # short name -> (iri, instance count)
    class_by_iri: dict[str, str]
    absent_ontology_terms: list[str]
    label_index: dict[str, list[str]]    # normalized surface form -> term keys (SPARQL serialization)
    labels: dict[str, str]               # term key -> display label

    def label(self, term) -> str:
        key = str(term)
        return self.labels.get(key) or _term_text(term)


def _rows(store: ox.Store, q: str) -> list:
    try:
        return list(store.query(q))
    except Exception:
        return []


def _ontology_terms(ontology_path: str | None) -> list[str]:
    """IRIs of classes/properties declared in the ontology file (empty on any problem)."""
    if not ontology_path or not os.path.exists(ontology_path):
        return []
    fmt = {".nt": ox.RdfFormat.N_TRIPLES, ".rdf": ox.RdfFormat.RDF_XML, ".owl": ox.RdfFormat.RDF_XML,
           ".xml": ox.RdfFormat.RDF_XML, ".n3": ox.RdfFormat.N3}.get(os.path.splitext(ontology_path)[1].lower(),
                                                                  ox.RdfFormat.TURTLE)
    try:
        st = ox.Store()
        with open(ontology_path, "rb") as fh:
            st.load(fh, format=fmt)
    except Exception:
        return []
    q = """SELECT DISTINCT ?t WHERE { ?t a ?k FILTER(isIRI(?t)) VALUES ?k {
        <http://www.w3.org/2002/07/owl#Class> <http://www.w3.org/2000/01/rdf-schema#Class>
        <http://www.w3.org/2002/07/owl#ObjectProperty> <http://www.w3.org/2002/07/owl#DatatypeProperty>
        <http://www.w3.org/1999/02/22-rdf-syntax-ns#Property> } }"""
    return [r[0].value for r in _rows(st, q)]


def introspect_kg(store: ox.Store, prefix_map: dict[str, str] | None = None,
                  ontology_path: str | None = None, samples_per_relation: int = 3) -> KGSchema:
    namer = Namer(prefix_map or {})

    classes: dict[str, tuple[str, int]] = {}
    class_by_iri: dict[str, str] = {}
    for r in _rows(store, f"SELECT ?c (COUNT(DISTINCT ?s) AS ?n) WHERE {{ ?s <{RDF_TYPE}> ?c FILTER(isIRI(?c)) }} GROUP BY ?c"):
        nm = namer.name(r[0].value)
        classes[nm] = (r[0].value, int(r[1].value))
        class_by_iri[r[0].value] = nm

    rels: dict[str, Relation] = {}
    for r in _rows(store, "SELECT ?p (COUNT(*) AS ?n) (SUM(IF(isLiteral(?o), 1, 0)) AS ?l) "
                          "WHERE { ?s ?p ?o } GROUP BY ?p"):
        iri = r[0].value
        if iri == RDF_TYPE:
            continue
        rels[iri] = Relation(name=namer.name(iri), iri=iri, count=int(r[1].value), literal_objects=int(r[2].value))

    for r in _rows(store, "SELECT DISTINCT ?p ?dt WHERE { ?s ?p ?o FILTER(isLiteral(?o)) BIND(DATATYPE(?o) AS ?dt) }"):
        if r[0].value in rels and r[1] is not None:
            rels[r[0].value].datatypes.append(namer.name(r[1].value))
    for r in _rows(store, f"SELECT DISTINCT ?p ?c WHERE {{ ?s ?p ?o . ?s <{RDF_TYPE}> ?c }}"):
        if r[0].value in rels and r[1].value in class_by_iri:
            rels[r[0].value].domains.append(class_by_iri[r[1].value])
    for r in _rows(store, f"SELECT DISTINCT ?p ?c WHERE {{ ?s ?p ?o . ?o <{RDF_TYPE}> ?c }}"):
        if r[0].value in rels and r[1].value in class_by_iri:
            rels[r[0].value].ranges.append(class_by_iri[r[1].value])
    for rel in rels.values():
        rel.samples = [(r[0], r[1]) for r in _rows(
            store, f"SELECT ?s ?o WHERE {{ ?s <{rel.iri}> ?o }} LIMIT {samples_per_relation}")]

    # Labels / linkable surface forms
    labels: dict[str, str] = {}
    label_index: dict[str, list[str]] = {}

    def _add(surface: str, key: str) -> None:
        norm = normalize_label(surface)
        if norm and key not in label_index.setdefault(norm, []):
            label_index[norm].append(key)

    values = " ".join(f"<{p}>" for p in LABEL_PREDICATES)
    for r in _rows(store, f"SELECT ?s ?l WHERE {{ VALUES ?lp {{ {values} }} ?s ?lp ?l FILTER(isLiteral(?l)) }}"):
        labels.setdefault(str(r[0]), r[1].value)
        _add(r[1].value, str(r[0]))
    for r in _rows(store, f"SELECT DISTINCT ?o WHERE {{ ?s ?p ?o FILTER(isLiteral(?o) && "
                          f"STRLEN(STR(?o)) <= {MAX_LITERAL_LABEL_CHARS}) }}"):
        _add(r[0].value, str(r[0]))
    for r in _rows(store, "SELECT DISTINCT ?s WHERE { { ?s ?p ?o } UNION { ?x ?p ?s } FILTER(isIRI(?s)) }"):
        if r[0].value not in class_by_iri:
            _add(iri_local_name(r[0].value), str(r[0]))

    present = set(rels) | set(class_by_iri)
    absent = [namer.name(t) for t in _ontology_terms(ontology_path) if t not in present][:60]

    return KGSchema({r.name: r for r in rels.values()}, rels, classes, class_by_iri, absent, label_index, labels)


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #

def _nice(text: str) -> bool:
    return 1 <= len(text) <= 40


def build_schema_text(kg: KGSchema) -> str:
    cls_lines = [f"- {n} ({cnt} instances)" for n, (_, cnt) in sorted(kg.classes.items(), key=lambda kv: -kv[1][1])]
    rel_lines = []
    for rel in sorted(kg.relations.values(), key=lambda r: -r.count):
        dom = " | ".join(rel.domains) or "?"
        ex = [f'"{kg.label(s)}" -> "{kg.label(o)}"' for s, o in rel.samples if _nice(kg.label(o))][:2]
        rel_lines.append(f"- {rel.name}: {dom} -> {rel.object_kind}; {rel.count} facts"
                         + (f"; e.g. {'; '.join(ex)}" if ex else ""))
    text = ("Classes:\n" + ("\n".join(cls_lines) or "(no rdf:type triples)")
            + "\n\nRelations (subject -> object):\n" + ("\n".join(rel_lines) or "(no relations)"))
    if kg.absent_ontology_terms:
        text += ("\n\nDeclared in the ontology but NOT present in the KG (never use them in a path; "
                 "if the question needs one of them, report it in \"missing\"):\n  "
                 + ", ".join(kg.absent_ontology_terms))
    return text


def _plan(*constraints: dict) -> dict:
    return {"plans": [{"constraints": list(constraints)}]}


def build_examples(kg: KGSchema) -> list[str]:
    """Few-shot examples generated from the real KG, with generic phrasing."""
    ex: list[str] = []
    dump = lambda d: json.dumps(d, ensure_ascii=False)
    typed = [r for r in sorted(kg.relations.values(), key=lambda r: -r.count) if r.domains]
    if kg.classes:
        c = max(kg.classes, key=lambda k: kg.classes[k][1])
        ex.append(f'Q: "Which {humanize(c)}s exist?"\n'
                  + dump({"parts": [_plan({"class": c, "path": []})], "missing": []}))
    lit = next((r for r in typed if r.literal_objects), None)
    if lit:
        ex.append(f'Q: "What is the {humanize(lit.name)} of a given {humanize(lit.domains[0])}?"\n'
                  + dump({"parts": [_plan({"class": lit.domains[0], "path": [lit.name]})], "missing": []}))
        pick = next(((s, o) for s, o in lit.samples if _nice(kg.label(o))), None)
        if pick:
            val = kg.label(pick[1])
            ex.append(f'Q: "Which {humanize(lit.domains[0])} has {humanize(lit.name)} {val}?"\n'
                      + dump({"parts": [_plan({"entity": val, "path": [f"~{lit.name}"]})], "missing": []}))
        other = next((r for r in typed if r is not lit and r.domains[0] == lit.domains[0]), None)
        if other:
            ex.append(f'Q: "What is the {humanize(lit.name)} and the {humanize(other.name)} of a '
                      f'{humanize(lit.domains[0])}?"\n'
                      + dump({"parts": [_plan({"class": lit.domains[0], "path": [lit.name]}),
                                        _plan({"class": lit.domains[0], "path": [other.name]})], "missing": []}))
    link = next((r for r in typed if r.literal_objects == 0 and r.ranges), None)
    if link:
        target = next((r for r in typed if r.literal_objects and link.ranges[0] in r.domains), None)
        if target:
            ex.append(f'Q: "What is the {humanize(target.name)} of the {humanize(link.ranges[0])} related to a '
                      f'{humanize(link.domains[0])}?"\n'
                      + dump({"parts": [_plan({"class": link.domains[0], "path": [link.name, target.name]})],
                              "missing": []}))
    if typed:
        c = typed[0].domains[0]
        ex.append(f'Q: "What is the favourite colour of each {humanize(c)}?"   (no relation represents it)\n'
                  + dump({"parts": [], "missing": ["favourite colour"]}))
    return ex


def build_plan_system_prompt(kg: KGSchema, cfg: PathValidatorConfig) -> str:
    examples = "\n\n".join(build_examples(kg)) or "(no examples available)"
    return f"""You validate Competency Questions (CQs) against a knowledge graph built from a CSV file.
You do NOT answer the question and you do NOT write SPARQL. You output a relation-path plan that shows
which data in the graph would answer the question; a database engine executes it.

{build_schema_text(kg)}

Output ONE JSON object and nothing else:
{{"parts": [{{"plans": [{{"constraints": [{{"class": "<class>" | "entity": "<value from question>", "path": ["<rel>", "~<rel>", ...]}}]}}]}}],
 "missing": ["<concept the question needs that no relation above represents>"]}}

Rules:
1. Each constraint starts EITHER from "class" (all instances of a class listed above) OR from "entity"
   (a concrete name/value written in the question, copied EXACTLY as written, e.g. a title, a code, a year).
   Generic phrases like "a given movie", "a specific person", "each customer" are a CLASS, not an entity.
2. "path" is the sequence of relations walked from the start to the answer (0 to {cfg.max_hops} steps).
   "rel" walks subject -> object, "~rel" walks object -> subject. Use ONLY relation names listed above;
   check the direction against the class names shown next to each relation. An empty path is allowed
   only with a "class" start ("which X exist").
3. Several constraints in one plan are INTERSECTED on their end node (the answer must satisfy all).
4. If the question asks for several different things (e.g. "the job AND the date of birth"), give one part
   per thing. Every part must be answerable for the question to be covered.
5. Give 1 to {cfg.max_plans} alternative plans per part, most likely first.
6. Ignore aggregation, ordering and comparison thresholds ("how many", "more than 3", "highest",
   "within 10 minutes", "> 100,000"): plan for the data those computations need. Numbers used only as
   thresholds are NOT entities.
7. Map paraphrases to the closest relation by meaning. If a concept the question needs is represented by
   NO relation or class above, do not force an unrelated relation: list the concept in "missing".

Examples:
{examples}"""


# --------------------------------------------------------------------------- #
# Plan parsing
# --------------------------------------------------------------------------- #

@dataclass
class Constraint:
    start_kind: str  # "class" | "entity"
    start: str       # class short name or entity mention
    path: list[str]

    def to_dict(self) -> dict:
        return {self.start_kind: self.start, "path": self.path}


@dataclass
class Plan:
    constraints: list[Constraint]

    def to_dict(self) -> dict:
        return {"constraints": [c.to_dict() for c in self.constraints]}


def extract_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def _resolve_name(names: dict, raw: str) -> str | None:
    """Map an LLM-written relation/class name onto a known short name."""
    name = raw.strip().strip("<>")
    if name in names:
        return name
    for short, obj in names.items():   # full IRI given
        iri = obj.iri if isinstance(obj, Relation) else obj[0]
        if name == iri:
            return short
    lowered = {n.lower(): n for n in names}
    if name.lower() in lowered:
        return lowered[name.lower()]
    local = name.split(":", 1)[-1].lower()
    by_local = [n for n in names if n.split(":", 1)[-1].lower() == local]
    if len(by_local) == 1:
        return by_local[0]
    close = difflib.get_close_matches(name, list(names), n=1, cutoff=0.85)
    return close[0] if close else None


def resolve_relation(kg: KGSchema, step: str) -> str | None:
    step = str(step).strip()
    inverse = step[:1] in ("~", "^", "-")
    name = step.lstrip("~^-").strip()
    m = re.match(r"(.+?)_(inverse|inv|reverse)$", name)
    if m and name not in kg.relations:
        inverse, name = not inverse, m.group(1)
    resolved = _resolve_name(kg.relations, name)
    return None if resolved is None else ("~" if inverse else "") + resolved


@dataclass
class ParsedPlan:
    parts: list[list[Plan]]
    missing: list[str]
    problems: list[str]
    valid_json: bool
    dropped_parts: int = 0


def parse_plan_output(kg: KGSchema, text: str, cfg: PathValidatorConfig) -> ParsedPlan:
    data = extract_json(text)
    if not isinstance(data, dict):
        return ParsedPlan([], [], ["output was not a valid JSON object"], False)
    dropped = 0
    raw_parts = data.get("parts")
    if raw_parts is None and ("plans" in data or "constraints" in data):
        raw_parts = [data if "plans" in data else {"plans": [data]}]
    missing = [str(m) for m in (data.get("missing") or []) if str(m).strip()]
    problems: list[str] = []
    parts: list[list[Plan]] = []
    for rp in raw_parts or []:
        plans: list[Plan] = []
        for rplan in (rp.get("plans", []) if isinstance(rp, dict) else []):
            constraints = []
            for rc in (rplan.get("constraints", []) if isinstance(rplan, dict) else []):
                if not isinstance(rc, dict):
                    continue
                steps = rc.get("path") or []
                steps = [steps] if isinstance(steps, str) else list(steps)
                resolved = [resolve_relation(kg, s) for s in steps]
                bad = [s for s, r in zip(steps, resolved) if r is None]
                if bad:
                    problems.append(f"unknown relation(s) {bad}")
                    constraints = None
                    break
                if len(resolved) > cfg.max_hops:
                    problems.append(f"path longer than {cfg.max_hops} steps: {steps}")
                    constraints = None
                    break
                if str(rc.get("class") or "").strip():
                    cls = _resolve_name(kg.classes, str(rc["class"]))
                    if cls is None:
                        problems.append(f"unknown class '{rc['class']}'")
                        constraints = None
                        break
                    constraints.append(Constraint("class", cls, resolved))
                elif str(rc.get("entity") or "").strip():
                    if not resolved:
                        problems.append(f"entity '{rc['entity']}' given with an empty path")
                        constraints = None
                        break
                    constraints.append(Constraint("entity", str(rc["entity"]).strip(), resolved))
            if constraints:
                plans.append(Plan(constraints))
        if plans:
            parts.append(plans[:cfg.max_plans])
        else:
            dropped += 1
            problems.append("a part had no usable plan")
    if not parts and not missing and not problems:
        problems.append("no parts and nothing reported missing")
    return ParsedPlan(parts, missing, problems, True, dropped)


# --------------------------------------------------------------------------- #
# Entity linking (exact -> fuzzy over real KG terms)
# --------------------------------------------------------------------------- #

def link_entity(kg: KGSchema, mention: str, top_k: int) -> list[str]:
    norm = normalize_label(mention.strip().strip("'\""))
    if not norm:
        return []
    out: list[str] = list(kg.label_index.get(norm, []))
    if len(out) < top_k:
        for cand in difflib.get_close_matches(norm, list(kg.label_index), n=top_k, cutoff=0.8):
            out += [k for k in kg.label_index[cand] if k not in out]
    if not out and len(norm) >= 3:
        contained = [lbl for lbl in kg.label_index if norm in lbl or (len(lbl) >= 4 and lbl in norm)]
        for cand in sorted(contained, key=lambda l: abs(len(l) - len(norm)))[:top_k]:
            out += [k for k in kg.label_index[cand] if k not in out]
    return out[: top_k * 4]  # several datatypes of the same value are all kept


# --------------------------------------------------------------------------- #
# Deterministic execution
# --------------------------------------------------------------------------- #

def path_expr(kg: KGSchema, path: list[str]) -> str:
    return "/".join(("^" if s.startswith("~") else "") + f"<{kg.relations[s.lstrip('~')].iri}>" for s in path)


def _start_pattern(kg: KGSchema, var: str, c: Constraint, cands: list[str] | None) -> str:
    if c.start_kind == "class":
        return f"?{var} <{RDF_TYPE}> <{kg.classes[c.start][0]}> ."
    if cands:
        return f"VALUES ?{var} {{ {' '.join(cands)} }}"
    return ""  # relaxed: unlinked example value -> any start node


def constraint_pattern(kg: KGSchema, i: int, c: Constraint, cands: list[str] | None) -> str:
    var = f"start{i}"
    body = _start_pattern(kg, var, c, cands)
    if c.path:
        body += f" ?{var} {path_expr(kg, c.path)} ?answer ."
        if c.start_kind == "entity" and len(c.path) > 1:
            body += f" FILTER(!sameTerm(?answer, ?{var}))"  # sameTerm: no type errors on ill-typed literals
    else:
        body += f" BIND(?{var} AS ?answer)"
    return "{ " + body.strip() + " }"


def plan_sparql(kg: KGSchema, plan: Plan, links: dict[str, list[str]]) -> str:
    pats = [constraint_pattern(kg, i, c, links.get(c.start)) for i, c in enumerate(plan.constraints)]
    starts = " ".join(f"?start{i}" for i in range(len(plan.constraints)))
    return f"SELECT DISTINCT {starts} ?answer WHERE {{\n  " + "\n  ".join(pats) + "\n} LIMIT 5"


def break_point(store: ox.Store, kg: KGSchema, c: Constraint, cands: list[str] | None) -> int:
    """Number of path steps that still yield results before the path breaks."""
    start = _start_pattern(kg, "s", c, cands)
    if not store.query(f"ASK {{ {start} ?s ?p ?x }}") and not store.query(f"ASK {{ {start} ?x ?p ?s }}"):
        return -1  # the start itself has no data
    for i in range(1, len(c.path) + 1):
        if not store.query(f"ASK {{ {start} ?s {path_expr(kg, c.path[:i])} ?x }}"):
            return i - 1
    return len(c.path)


def start_relations(store: ox.Store, kg: KGSchema, c: Constraint, cands: list[str] | None) -> list[str]:
    start = _start_pattern(kg, "s", c, cands)
    q = (f"SELECT DISTINCT ?p ?dir WHERE {{ {start} {{ ?s ?p ?x BIND(0 AS ?dir) }} "
         f"UNION {{ ?x ?p ?s BIND(1 AS ?dir) }} }} LIMIT 200")
    out = set()
    for r in _rows(store, q):
        rel = kg.by_iri.get(r[0].value)
        if rel:
            out.add(("~" if r[1].value == "1" else "") + rel.name)
    return sorted(out)


@dataclass
class Attempt:
    plan: Plan
    sparql: str
    rows: int
    sample: list[str]
    relaxed: list[str]
    issues: list[str]


def execute_plan(store: ox.Store, kg: KGSchema, plan: Plan, links: dict[str, list[str]],
                 cfg: PathValidatorConfig) -> Attempt:
    relaxed, issues = [], []
    for c in plan.constraints:
        if c.start_kind == "entity" and not links.get(c.start):
            if cfg.relax_unlinked:
                relaxed.append(c.start)
            else:
                issues.append(f"entity \"{c.start}\" was not found in the KG")
    sparql = plan_sparql(kg, plan, links)
    if issues:
        return Attempt(plan, sparql, 0, [], relaxed, issues)
    try:
        rows = list(store.query(sparql))
    except Exception as exc:
        return Attempt(plan, sparql, 0, [], relaxed, [f"query error: {exc}"])
    sample = [kg.label(r["answer"]) for r in rows if r["answer"] is not None][:5]
    if not rows:
        for c in plan.constraints:
            cands = links.get(c.start) if c.start_kind == "entity" else None
            bp = break_point(store, kg, c, cands)
            start_desc = (f"class {c.start}" if c.start_kind == "class"
                          else f"entity \"{c.start}\"" + (" (any value, not linked)" if not cands else
                                                         f" (linked to {cands[0]})"))
            if bp == -1:
                issues.append(f"{start_desc} has no data in the KG")
            elif bp < len(c.path):
                issues.append(f"{start_desc}, path {c.path}: no results after step {bp + 1} ({c.path[bp]}). "
                              f"Relations the start node actually has: {start_relations(store, kg, c, cands)}")
        if not issues:
            issues.append("every constraint matches on its own, but their results do not intersect"
                          if len(plan.constraints) > 1 else "the path only returns its own start node")
    return Attempt(plan, sparql, len(rows), sample, relaxed, issues)


# --------------------------------------------------------------------------- #
# Per-CQ driver
# --------------------------------------------------------------------------- #

def _invoke(llm, messages) -> str:
    resp = llm.invoke(messages)
    text = resp.content if hasattr(resp, "content") else str(resp)
    if isinstance(text, list):  # some providers return content blocks
        text = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in text)
    from config.llm_output import extract_last_json
    return extract_last_json(THINK_BLOCK.sub("", text), "CQ planner").strip()


def _feedback(parsed: ParsedPlan, failed: list[tuple[int, list[Attempt]]]) -> str:
    lines = ["Some parts of your plan returned no data from the KG. What happened:"]
    lines += [f"- {p}" for p in parsed.problems]
    for idx, atts in failed:
        for j, a in enumerate(atts, 1):
            for issue in a.issues:
                lines.append(f"- part {idx + 1}, plan {j}: {issue}")
    lines.append("Propose corrected plans (other relations, directions or start classes). If the data truly "
                 "is not in the KG, put the concept in \"missing\". Output only the JSON object.")
    return "\n".join(lines)


def validate_cq(store: ox.Store, kg: KGSchema, llm, system_prompt: str, cq: str,
                cfg: PathValidatorConfig) -> dict:
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=f'Q: "{cq}"')]
    rounds: list[dict] = []
    part_results: dict[int, Attempt] = {}
    last_parsed: ParsedPlan | None = None
    llm_calls = 0

    for round_no in range(cfg.replan_rounds + 1):
        text = _invoke(llm, messages)
        llm_calls += 1
        parsed = parse_plan_output(kg, text, cfg)
        last_parsed = parsed
        round_info = {"raw": text, "parts": [[p.to_dict() for p in ps] for ps in parsed.parts],
                      "missing": parsed.missing, "problems": parsed.problems}
        rounds.append(round_info)

        mentions = {c.start for ps in parsed.parts for p in ps for c in p.constraints if c.start_kind == "entity"}
        links = {m: link_entity(kg, m, cfg.link_top_k) for m in mentions}
        round_info["links"] = links

        part_results = {}
        failed: list[tuple[int, list[Attempt]]] = []
        for idx, plans in enumerate(parsed.parts):
            attempts = []
            for plan in plans:
                att = execute_plan(store, kg, plan, links, cfg)
                attempts.append(att)
                if att.rows:
                    break
            winner = next((a for a in attempts if a.rows), None)
            part_results[idx] = winner or attempts[-1]
            if not winner:
                failed.append((idx, attempts))

        complete = not failed and not parsed.dropped_parts
        if complete and (parsed.parts or parsed.missing):
            break  # covered, or a definite "missing" verdict with nothing else wrong
        if round_no == cfg.replan_rounds:
            break
        if not parsed.valid_json:
            fb = "Your output was not a valid JSON object. Output ONLY the JSON object described above."
        else:
            fb = _feedback(parsed, failed)
        messages += [AIMessage(content=text), HumanMessage(content=fb)]

    parsed = last_parsed
    sparql = "\n\n".join(a.sparql for a in part_results.values())
    if not parsed.valid_json:
        return {"cq": cq, "sparql": sparql, "passed": None, "validator": "path", "llm_calls": llm_calls,
                "diagnosis": "Planner did not return valid JSON.", "plan_rounds": rounds}

    failing = [(i, a) for i, a in part_results.items() if not a.rows]
    relaxed = sorted({r for a in part_results.values() for r in a.relaxed})
    diag: list[str] = []
    if parsed.missing:
        diag.append("Concepts required by the CQ are not represented in the KG: " + ", ".join(parsed.missing)
                    + ". Map the CSV column(s) carrying this information.")
    for i, a in failing:
        diag.append(f"Part {i + 1} ({json.dumps(a.plan.to_dict(), ensure_ascii=False)}): " + "; ".join(a.issues))
    if parsed.dropped_parts or (not parsed.parts and not parsed.missing):
        diag.append("Planner produced no usable plan for "
                    + (f"{parsed.dropped_parts} part(s)" if parsed.dropped_parts else "the question")
                    + ": " + "; ".join(parsed.problems))

    if not parsed.parts and not parsed.missing:
        passed = None  # planner failure, not a KG problem
    elif parsed.dropped_parts and not parsed.missing and not failing:
        passed = None  # covered parts pass, but the planner could not express the rest
    else:
        passed = not parsed.missing and not failing

    return {
        "cq": cq,
        "sparql": sparql,
        "passed": passed,
        "diagnosis": "" if passed else " | ".join(diag),
        "validator": "path",
        "plan": {"parts": [p.plan.to_dict() for p in part_results.values()], "missing": parsed.missing},
        "answers_sample": {i + 1: a.sample for i, a in part_results.items()},
        "relaxed_entities": relaxed,
        "llm_calls": llm_calls,
        "replanned": llm_calls > 1,
        "plan_rounds": rounds,
    }


def validate_cqs_with_paths(store: ox.Store, cqs: list[str], llm=None, prefix_map: dict[str, str] | None = None,
                            ontology_path: str | None = None, cfg: PathValidatorConfig | None = None,
                            prompt_dump_path: str | None = None) -> list[dict]:
    """Validate CQs against a loaded KG store. Returns one result dict per CQ (same order).

    Result keys: cq, sparql, passed (True/False/None), diagnosis, validator="path", plan, answers_sample,
    relaxed_entities, llm_calls, replanned, plan_rounds.  passed=None means the planner itself failed
    (the caller may fall back to the legacy CQ->SPARQL translator).
    """
    cfg = cfg or PathValidatorConfig.from_env()
    if llm is None:
        from config.settings import get_llm
        llm = get_llm(role="cq_validator")
    kg = introspect_kg(store, prefix_map, ontology_path)
    print(f"  [CQ Path Validator] KG schema: {len(kg.classes)} class(es), {len(kg.relations)} relation(s), "
          f"{len(kg.label_index)} linkable surface form(s)"
          + (f", {len(kg.absent_ontology_terms)} ontology term(s) absent from KG" if kg.absent_ontology_terms else ""))
    system_prompt = build_plan_system_prompt(kg, cfg)
    if prompt_dump_path:
        try:
            os.makedirs(os.path.dirname(prompt_dump_path) or ".", exist_ok=True)
            with open(prompt_dump_path, "w", encoding="utf-8") as fh:
                fh.write(system_prompt)
        except OSError:
            pass

    def _one(cq: str) -> dict:
        try:
            return validate_cq(store, kg, llm, system_prompt, cq, cfg)
        except Exception as exc:  # LLM/network errors must not kill the pipeline
            return {"cq": cq, "sparql": "", "passed": None, "validator": "path", "llm_calls": 0,
                    "diagnosis": f"Path validator error: {exc}"}

    with ThreadPoolExecutor(max_workers=min(cfg.workers, max(1, len(cqs)))) as pool:
        return list(pool.map(_one, cqs))
