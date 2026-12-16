"""
tools/ontology_context.py
=========================
What the generation prompts are shown of the ontology when its text does not fit their budget.

Each LLM agent used to cut the ontology text at a fixed number of characters (entity builder 4,000, and 1,500 on
retries; linker 3,000; ...). For a large ontology the cut keeps the prefix list and a few class descriptions and
no properties at all (GTFS: 12% of its terms visible at 4,000 chars, 0% at 1,500), so the model invents terms.

ontology_for_prompt() keeps the old behaviour whenever it still works and only switches otherwise:

    text fits the budget                         -> unchanged (as before)
    ONTOLOGY_CONTEXT=raw                         -> old truncation (baseline for ablations)
    auto (default): cut text keeps >= 50% of the
      ontology's own terms (ONTOLOGY_COVERAGE_MIN) -> old truncation (unchanged)
    otherwise (or ONTOLOGY_CONTEXT=compact)      -> compact vocabulary

The compact vocabulary is one line per class / property (kind, domain -> range, short label), built
deterministically from the ontology (owl:imports included, tools/vocab_check.py). When even that does not fit,
terms are *retrieved*: ranked by word overlap with the input's file and column names (snake/camel case split,
labels and comments included), then completed with the domain/range classes of chosen properties and the
properties of chosen classes. Everything is dataset-agnostic; an embedding scorer can be plugged in via
`scorer=` (e.g. for cryptic headers, revision item 16).

Every switch is logged to <run_dir>/ontology_context.jsonl (shown terms included) so the share of the gold
mapping's terms that the model could see ("vocabulary recall") can be measured (evaluation/metrics.py).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache

from rdflib import OWL, RDF, RDFS, BNode, Literal, URIRef
from rdflib.collection import Collection

from tools.vocab_check import STANDARD_NS, WELL_KNOWN_PREFIXES, load_vocabulary, local_name, namespace

# Budget of the compact vocabulary (it only replaces text that already failed, so it gets its own budget).
# ~12k chars ~ 3k tokens: a GTFS-size ontology (170 terms) fits completely; larger ones are retrieved.
COMPACT_CHARS = int(os.getenv("ONTOLOGY_COMPACT_CHARS", "12000"))
LOG_FILE = "ontology_context.jsonl"
_STOP = {"the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "has", "by", "on", "at", "with", "as", "be",
         "this", "that", "which", "it", "its", "are", "from", "can", "may", "used", "use"}


# --------------------------------------------------------------------------- #
# Ontology terms
# --------------------------------------------------------------------------- #

@dataclass
class Term:
    iri: str
    kind: str            # class | object | datatype | property
    short: str
    label: str
    comment: str
    domain: str
    range: str
    domain_iris: tuple
    range_iris: tuple
    own: bool            # in one of the ontology's own namespaces


_CONVENTIONAL = {**{u: p for p, u in WELL_KNOWN_PREFIXES.items()},
                 "http://www.w3.org/2003/01/geo/wgs84_pos#": "geo", "http://purl.org/dc/terms/": "dcterms"}


def _prefixes(g) -> list[tuple[str, str]]:
    """namespace -> prefix; prefers the ontology's own names but not rdflib's auto-numbered ones (geo1, schema1)."""
    names: dict[str, list[str]] = {}
    for p, uri in g.namespaces():
        if p:
            names.setdefault(str(uri), []).append(p)
    pairs = {}
    for uri, ps in names.items():
        plain = [p for p in ps if not re.search(r"\d$", p)]
        pairs[uri] = sorted(plain, key=len)[0] if plain else _CONVENTIONAL.get(uri, sorted(ps)[0])
    for uri, p in _CONVENTIONAL.items():
        pairs.setdefault(uri, p)
    return sorted(pairs.items(), key=lambda x: -len(x[0]))


def _shorten(iri: str, prefixes) -> str:
    for uri, p in prefixes:
        if iri.startswith(uri) and len(iri) > len(uri):
            return f"{p}:{iri[len(uri):]}"
    return f"<{iri}>"


def _class_expr(g, node, prefixes, depth: int = 0) -> tuple[str, list[str]]:
    """Readable form of a domain/range expression + the named classes in it."""
    if isinstance(node, URIRef):
        return _shorten(str(node), prefixes), [str(node)]
    if depth > 2 or not isinstance(node, BNode):
        return "?", []
    for op, sep in ((OWL.unionOf, " | "), (OWL.intersectionOf, " & ")):
        lst = g.value(node, op)
        if lst is not None:
            parts, iris = [], []
            for m in Collection(g, lst):
                t, i = _class_expr(g, m, prefixes, depth + 1)
                parts.append(t)
                iris += i
            return sep.join(parts[:4]) + (" ..." if len(parts) > 4 else ""), iris
    return "?", []


def _first_text(g, s, p) -> str:
    vals = [o for o in g.objects(s, p) if isinstance(o, Literal)]
    en = [v for v in vals if (v.language or "en").startswith("en")]
    return str((en or vals or [""])[0]).strip()


@lru_cache(maxsize=8)
def _terms(path: str, mtime: float) -> tuple:
    v = load_vocabulary(path)
    if v is None or v.graph is None:
        return ()
    g, prefixes = v.graph, _prefixes(v.graph)
    out = []
    typed = {str(s) for s in g.subjects(RDF.type, None) if isinstance(s, URIRef)}
    for iri in sorted(v.declared()):
        if iri.startswith(STANDARD_NS):
            continue
        own = any(iri.startswith(ns) for ns in v.namespaces)
        if not own and iri not in typed and iri in v.classes:
            continue  # a foreign "class" only inferred from a domain/range position (often a property): noise
        node = URIRef(iri)
        kind = ("class" if iri in v.classes else "object" if iri in v.object_props
                else "datatype" if iri in v.datatype_props else "property")
        dom = [_class_expr(g, d, prefixes) for d in g.objects(node, RDFS.domain)]
        rng = [_class_expr(g, r, prefixes) for r in g.objects(node, RDFS.range)]
        if kind == "class":
            sup = [_class_expr(g, c, prefixes) for c in g.objects(node, RDFS.subClassOf) if isinstance(c, URIRef)]
            dom = sup  # shown as "subclass of"
        out.append(Term(iri, kind, _shorten(iri, prefixes), _first_text(g, node, RDFS.label),
                        re.sub(r"\s+", " ", _first_text(g, node, RDFS.comment)),
                        " | ".join(t for t, _ in dom[:2]), " | ".join(t for t, _ in rng[:2]),
                        tuple(i for _, ii in dom for i in ii), tuple(i for _, ii in rng for i in ii), own))
    return tuple(out)


def ontology_terms(path: str | None) -> list[Term]:
    if not path or not os.path.isfile(path):
        return []
    return list(_terms(os.path.abspath(path), os.path.getmtime(path)))


# --------------------------------------------------------------------------- #
# Lexical relevance (default scorer)
# --------------------------------------------------------------------------- #

def tokens(text: str) -> set[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    out = set()
    for t in re.split(r"[^A-Za-z0-9]+", text.lower()):
        if len(t) < 2 or t in _STOP or t.isdigit():
            continue
        out.add(t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t)
    return out


def _overlap(q: set, t: set) -> float:
    """Share of the query words found in the term words (prefix matches count: sec ~ second)."""
    if not q or not t:
        return 0.0
    hit = 0.0
    for w in q:
        if w in t:
            hit += 1
        elif any(len(w) >= 3 and (x.startswith(w) or w.startswith(x)) and min(len(x), len(w)) >= 3 for x in t):
            hit += 0.8
    return hit / len(q)


def lexical_scores(terms: list[Term], fields: list[str], sources: list[str]) -> dict[str, float]:
    field_toks = [tokens(f) for f in fields if tokens(f)]
    source_toks = [tokens(s) for s in sources if tokens(s)]
    all_words = set().union(*field_toks) if field_toks else set()
    scores = {}
    for t in terms:
        name = tokens(local_name(t.iri)) | tokens(t.label)
        best_field = max((_overlap(ft, name) for ft in field_toks), default=0.0)
        best_source = max((_overlap(st, name) for st in source_toks), default=0.0) if t.kind == "class" else 0.0
        comment = len(tokens(t.comment[:300]) & all_words) / 10
        scores[t.iri] = 3 * best_field + 3 * best_source + min(comment, 1.0) + (0.5 if t.own else 0.0)
    return scores


# --------------------------------------------------------------------------- #
# Compact rendering + selection
# --------------------------------------------------------------------------- #

_KIND_TITLE = {"class": "CLASSES", "object": "OBJECT PROPERTIES (value = an entity IRI, e.g. a URI template ~iri)",
               "datatype": "DATATYPE PROPERTIES (value = a literal)", "property": "OTHER PROPERTIES"}


def _line(t: Term) -> str:
    if t.kind == "class":
        rel = f"  subclass of {t.domain}" if t.domain else ""
    else:
        rel = f"  {t.domain or '?'} -> {t.range or '?'}" if (t.domain or t.range) else ""
    gloss = t.label if t.label and t.label.lower() != local_name(t.iri).lower() else ""
    if not gloss and t.comment:
        gloss = t.comment[:70] + ("..." if len(t.comment) > 70 else "")
    return f"  {t.short}{rel}" + (f"  — {gloss}" if gloss else "")


def render(terms: list[Term], header: str) -> str:
    out = [header]
    for kind in ("class", "object", "datatype", "property"):
        group = [t for t in terms if t.kind == kind]
        if group:
            out.append(f"{_KIND_TITLE[kind]}:")
            out += [_line(t) for t in sorted(group, key=lambda x: x.short)]
    return "\n".join(out)


def select_terms(terms: list[Term], scores: dict[str, float], budget: int) -> list[Term]:
    """Highest-scoring terms first; each chosen property pulls in its domain/range classes and each chosen
    class its best-scoring properties, so the model gets a consistent fragment. Stops at the char budget."""
    by_iri = {t.iri: t for t in terms}
    props_of: dict[str, list[Term]] = {}
    for t in terms:
        if t.kind != "class":
            for c in t.domain_iris:
                props_of.setdefault(c, []).append(t)
    chosen: dict[str, Term] = {}
    size = 0

    def add(t: Term) -> bool:
        nonlocal size
        if t.iri in chosen:
            return True
        cost = len(_line(t)) + 1
        if size + cost > budget:
            return False
        chosen[t.iri] = t
        size += cost
        return True

    for t in sorted(terms, key=lambda x: (-scores.get(x.iri, 0), x.short)):
        if not add(t):
            continue
        if t.kind != "class":
            for c in t.domain_iris + t.range_iris:
                if c in by_iri:
                    add(by_iri[c])
        else:
            for p in sorted(props_of.get(t.iri, []), key=lambda x: -scores.get(x.iri, 0))[:4]:
                add(p)
    return list(chosen.values())


def coverage(text: str, terms: list[Term]) -> float:
    own = [t for t in terms if t.own]
    if not own:
        return 1.0
    seen = sum(1 for t in own if t.iri in text or re.search(rf"[:#/]{re.escape(local_name(t.iri))}\b", text))
    return seen / len(own)


def _query(state: dict) -> tuple[list[str], list[str]]:
    prof = state.get("input_profile") or {}
    sources = [s.get("id", "") for s in prof.get("sources", [])]
    fields = [f for s in prof.get("sources", []) for f in s.get("fields", [])]
    if not fields:
        fields = list((state.get("schema_info") or {}).get("raw", {}).get("columns", []) or [])
    return fields, sources


def compact_context(state: dict, budget: int, scorer=None) -> tuple[str, dict]:
    terms = ontology_terms(state.get("ontology_path"))
    if not terms:
        raise ValueError("no ontology terms")
    full = render(terms, "")
    prefixes = sorted({t.short.split(":", 1)[0] for t in terms if ":" in t.short and not t.short.startswith("<")})
    v = load_vocabulary(state.get("ontology_path"))
    pmap = dict((p, u) for u, p in _prefixes(v.graph)) if v and v.graph is not None else {}
    prefix_line = "PREFIXES: " + ", ".join(f"{p}: <{pmap.get(p, WELL_KNOWN_PREFIXES.get(p, '?'))}>" for p in prefixes)
    if len(full) + len(prefix_line) + 200 <= budget:
        shown, how = terms, "complete"
    else:
        fields, sources = _query(state)
        scores = (scorer or lexical_scores)(terms, fields, sources)
        shown = select_terms(terms, scores, budget - len(prefix_line) - 300)
        how = "retrieved"
    header = (f"ONTOLOGY VOCABULARY ({'all' if how == 'complete' else len(shown)} of {len(terms)} terms"
              f"{'' if how == 'complete' else ', selected by relevance to the input columns'}). "
              f"Use ONLY these classes and properties; respect object vs datatype properties.\n{prefix_line}")
    visible = {t.iri for t in shown} | {i for t in shown for i in t.domain_iris + t.range_iris}
    return render(shown, header), {"how": how, "n_terms": len(terms), "n_shown": len(shown),
                                   "shown": sorted(visible)}


# --------------------------------------------------------------------------- #
# Entry point used by the agents
# --------------------------------------------------------------------------- #

def _log(state: dict, record: dict) -> None:
    rd = state.get("run_dir")
    if not rd:
        return
    try:
        os.makedirs(rd, exist_ok=True)
        with open(os.path.join(rd, LOG_FILE), "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass


def ontology_for_prompt(state: dict, text: str, budget: int, purpose: str,
                        suffix: str = "\n... (truncated)") -> str:
    """The ontology text an agent puts in its prompt (see module docstring). Never raises."""
    text = text if isinstance(text, str) else str(text or "")
    if len(text) <= budget:
        return text
    old = text[:budget] + suffix
    mode = os.getenv("ONTOLOGY_CONTEXT", "auto").strip().lower()
    if mode == "raw":
        return old
    try:
        terms = ontology_terms(state.get("ontology_path"))
        cov = coverage(text[:budget], terms) if terms else 1.0
        if mode != "compact" and cov >= float(os.getenv("ONTOLOGY_COVERAGE_MIN", "0.5")):
            return old
        ctx, info = compact_context(state, max(budget, COMPACT_CHARS))
        _log(state, {"purpose": purpose, "mode": mode, "budget": budget, "raw_chars": len(text),
                     "raw_coverage": round(cov, 3), "chars": len(ctx), **info})
        return ctx
    except Exception as exc:  # never break generation over the context
        print(f"    [OntologyContext] fallback to truncated text ({type(exc).__name__}: {exc})")
        return old
