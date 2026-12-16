"""
tools/vocab_check.py
====================
Deterministic ontology-vocabulary check (revision plan item 8). Used in two places:

* the logic refiner (agents/refiner_agent.py): VOCAB_ERROR feedback with the closest valid terms;
* evaluation (evaluation/metrics.py, L2_vocab_*): hallucinated-term rate of a generated KG.

A term (class or predicate IRI) used by a mapping / KG is classified as

    declared     defined in the ontology in that role
    wrong_role   defined, but as a class when used as a predicate (or vice versa)
    hallucinated in an ontology namespace (e.g. dbo:) but not defined there
    standard     rdf: / rdfs: / owl: / xsd: terms
    imported_unverified  in the namespace of an owl:imports that could not be loaded (not judged)
    local        the KG's own base namespace or example.org/com-style custom namespaces
    external     any other namespace (schema.org, foaf, ...): not in the ontology, not invented in it

Predicates are also checked for *kind*: an owl:ObjectProperty used with a literal value, or an
owl:DatatypeProperty used with an IRI. Only `hallucinated`, `wrong_role` and kind mismatches are errors by
default; VOCAB_STRICT=1 also flags `external` terms.
"""

from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

from rdflib import OWL, RDF, RDFS, Graph, URIRef, Literal

STANDARD_NS = ("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://www.w3.org/2000/01/rdf-schema#",
               "http://www.w3.org/2002/07/owl#", "http://www.w3.org/2001/XMLSchema#")
WELL_KNOWN_PREFIXES = {
    "rdf": STANDARD_NS[0], "rdfs": STANDARD_NS[1], "owl": STANDARD_NS[2], "xsd": STANDARD_NS[3],
    "schema": "http://schema.org/", "foaf": "http://xmlns.com/foaf/0.1/", "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/", "skos": "http://www.w3.org/2004/02/skos/core#",
}
_LOCAL_HINT = re.compile(r"^https?://(www\.)?(example\.(org|com|net)|localhost)(/|$)")
_PROPERTY_TYPES = (OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty, RDF.Property,
                   OWL.FunctionalProperty, OWL.InverseFunctionalProperty, OWL.TransitiveProperty,
                   OWL.SymmetricProperty)


def namespace(iri: str) -> str:
    cut = max(iri.rfind("#"), iri.rfind("/"))
    return iri[:cut + 1] if cut >= 0 else iri


def local_name(iri: str) -> str:
    return iri[len(namespace(iri)):] or iri


@dataclass
class Vocabulary:
    classes: set = field(default_factory=set)
    object_props: set = field(default_factory=set)
    datatype_props: set = field(default_factory=set)
    other_props: set = field(default_factory=set)
    labels: dict = field(default_factory=dict)
    namespaces: set = field(default_factory=set)
    imports_loaded: list = field(default_factory=list)       # import IRIs resolved and merged
    imports_unresolved: set = field(default_factory=set)     # namespace prefixes of imports we could not load
    graph: object = None                                      # merged rdflib Graph (ontology + loaded imports)

    @property
    def properties(self) -> set:
        return self.object_props | self.datatype_props | self.other_props

    def declared(self) -> set:
        return self.classes | self.properties


_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache", "ontologies")


def _import_namespaces(iri: str) -> set[str]:
    """Namespace prefixes an imported ontology IRI most likely uses for its terms."""
    base = iri.rstrip("#/")
    return {iri} if iri.endswith(("/", "#")) else {base + "#", base + "/"}


def _parse_into(g: Graph, source: str, data: bytes | None = None, fmt_hint: str | None = None) -> bool:
    from rdflib.util import guess_format
    fmts = [f for f in (fmt_hint, guess_format(source), "turtle", "xml", "nt", "json-ld") if f]
    for fmt in dict.fromkeys(fmts):
        try:
            if data is not None:
                g.parse(data=data, format=fmt)
            else:
                g.parse(source, format=fmt)
            return True
        except Exception:
            continue
    return False


def _resolve_import(iri: str, base_dir: str, mode: str) -> tuple[Graph | None, str]:
    """Load one owl:imports target. Order: local path / file:// -> VOCAB_IMPORT_DIR -> cache -> fetch (opt-in)."""
    import hashlib
    from urllib.parse import unquote, urlparse
    g = Graph()
    candidates = []
    if iri.startswith("file://"):
        candidates.append(unquote(urlparse(iri).path))
    elif not iri.startswith(("http://", "https://")):
        candidates.append(iri if os.path.isabs(iri) else os.path.join(base_dir, iri))
    stem = re.split(r"[/#]", iri.rstrip("/#"))[-1]
    for d in [x for x in (os.getenv("VOCAB_IMPORT_DIR"), base_dir) if x]:
        for ext in ("", ".ttl", ".owl", ".rdf", ".nt", ".xml", ".jsonld"):
            candidates.append(os.path.join(d, stem + ext))
    cached = os.path.join(_CACHE_DIR, hashlib.sha1(iri.encode()).hexdigest()[:16] + ".rdf")
    candidates.append(cached)
    for c in candidates:
        if c and os.path.isfile(c) and _parse_into(g, c):
            return g, c
    if mode == "fetch" and iri.startswith(("http://", "https://")):
        import urllib.request
        try:
            req = urllib.request.Request(iri, headers={
                "Accept": "text/turtle, application/rdf+xml;q=0.9, application/n-triples;q=0.8, */*;q=0.1",
                "User-Agent": "automap-vocab-check"})
            with urllib.request.urlopen(req, timeout=float(os.getenv("VOCAB_FETCH_TIMEOUT", "10"))) as r:
                data, ctype = r.read(), r.headers.get("Content-Type", "")
            hint = "turtle" if "turtle" in ctype else "xml" if "xml" in ctype else "nt" if "n-triples" in ctype else None
            if _parse_into(g, iri, data, hint):
                os.makedirs(_CACHE_DIR, exist_ok=True)
                with open(cached, "wb") as f:
                    f.write(g.serialize(format="xml", encoding="utf-8"))
                return g, iri
        except Exception:
            pass
    return None, ""


@lru_cache(maxsize=8)
def _load(path: str, mtime: float, imports_mode: str = "local") -> Vocabulary:
    """Parse the ontology and (recursively, depth <= 3) its owl:imports.

    imports_mode: 'off' (ignore imports), 'local' (local files / cache only; default, no network),
    'fetch' (also download http(s) imports, cached under data/cache/ontologies/).
    Imports that cannot be loaded are recorded so their terms are not misreported as invented.
    """
    g = Graph()
    if not _parse_into(g, path):
        raise ValueError(f"cannot parse ontology {path}")
    loaded, unresolved, seen = [], set(), {os.path.abspath(path)}
    frontier = [(str(o), os.path.dirname(os.path.abspath(path)), 1) for o in g.objects(None, OWL.imports)]
    while frontier and imports_mode != "off":
        iri, base_dir, depth = frontier.pop(0)
        if iri in seen or depth > 3:
            continue
        seen.add(iri)
        sub, where = _resolve_import(iri, base_dir, imports_mode)
        if sub is None:
            unresolved |= _import_namespaces(iri)
            continue
        loaded.append(iri)
        for t in sub:
            g.add(t)
        sub_dir = os.path.dirname(where) if os.path.isfile(where) else base_dir
        frontier += [(str(o), sub_dir, depth + 1) for o in sub.objects(None, OWL.imports)]
    v = Vocabulary(imports_loaded=loaded, imports_unresolved=unresolved, graph=g)
    for t in (OWL.Class, RDFS.Class):
        v.classes |= {str(s) for s in g.subjects(RDF.type, t) if isinstance(s, URIRef)}
    for s, o in g.subject_objects(RDFS.subClassOf):
        v.classes |= {str(x) for x in (s, o) if isinstance(x, URIRef)}
    for p in (RDFS.domain, RDFS.range):
        v.classes |= {str(o) for o in g.objects(None, p)
                      if isinstance(o, URIRef) and not str(o).startswith(STANDARD_NS[3])}
    v.object_props = {str(s) for s in g.subjects(RDF.type, OWL.ObjectProperty) if isinstance(s, URIRef)}
    v.datatype_props = {str(s) for s in g.subjects(RDF.type, OWL.DatatypeProperty) if isinstance(s, URIRef)}
    for t in _PROPERTY_TYPES:
        v.other_props |= {str(s) for s in g.subjects(RDF.type, t) if isinstance(s, URIRef)}
    for s, o in g.subject_objects(RDFS.subPropertyOf):
        v.other_props |= {str(x) for x in (s, o) if isinstance(x, URIRef)}
    v.other_props -= v.object_props | v.datatype_props
    v.classes -= v.properties
    for s, o in g.subject_objects(RDFS.label):
        v.labels.setdefault(str(s), str(o))
    # "Ontology namespaces" (where an undeclared term counts as invented) are the namespaces that hold a real
    # share of the ontology's terms, plus any vann:preferredNamespaceUri. Namespaces it only borrows a few terms
    # from to describe itself (dcterms:, foaf:, schema: in the GTFS ontology) are not: other terms from those
    # vocabularies are 'external', not invented.
    counts: dict[str, int] = {}
    for t in v.declared():
        if not t.startswith(STANDARD_NS):
            counts[namespace(t)] = counts.get(namespace(t), 0) + 1
    total = sum(counts.values()) or 1
    v.namespaces = {ns for ns, c in counts.items() if c >= 20 or (c >= 3 and c / total >= 0.2)}
    v.namespaces |= {str(o) for o in g.objects(None, URIRef("http://purl.org/vocab/vann/preferredNamespaceUri"))}
    if not v.namespaces and counts:  # tiny ontology: fall back to its largest namespace
        v.namespaces = {max(counts, key=counts.get)}
    return v


def load_vocabulary(path: str | None) -> Vocabulary | None:
    if not path or not os.path.isfile(path):
        return None
    mode = os.getenv("VOCAB_IMPORTS", "local").strip().lower()
    try:
        return _load(os.path.abspath(path), os.path.getmtime(path), mode if mode in ("off", "local", "fetch") else "local")
    except Exception:
        return None


def classify(iri: str, role: str, vocab: Vocabulary, local_ns: set[str] = frozenset()) -> str:
    """role: 'class' | 'property'."""
    if iri.startswith(STANDARD_NS):
        return "standard"
    in_role = vocab.classes if role == "class" else vocab.properties
    other = vocab.properties if role == "class" else vocab.classes
    if iri in in_role:
        return "declared"
    if iri in other:
        return "wrong_role"
    if any(iri.startswith(u) for u in vocab.imports_unresolved):
        return "imported_unverified"  # declared by an owl:imports we could not load: cannot judge
    ns = namespace(iri)
    if ns in vocab.namespaces:
        return "hallucinated"
    if any(iri.startswith(b) for b in local_ns if b) or _LOCAL_HINT.match(iri):
        return "local"
    return "external"


def suggest(iri: str, role: str, vocab: Vocabulary, kind: str | None = None, k: int = 3) -> list[str]:
    """Closest declared terms by local name and label. kind='object'|'datatype' narrows properties."""
    pool = vocab.classes if role == "class" else (
        vocab.object_props if kind == "object" else vocab.datatype_props if kind == "datatype" else vocab.properties)
    if not pool:
        return []
    keyed: dict[str, str] = {}
    for t in pool:
        keyed.setdefault(local_name(t).lower(), t)
        if t in vocab.labels:
            keyed.setdefault(vocab.labels[t].lower(), t)
    want = local_name(iri).lower()
    hits = difflib.get_close_matches(want, list(keyed), n=k * 2, cutoff=0.5)
    out = []
    for h in hits:
        if keyed[h] not in out and keyed[h] != iri:
            out.append(keyed[h])
    return out[:k]


# --------------------------------------------------------------------------- #
# YARRRML mapping check (refiner)
# --------------------------------------------------------------------------- #

def _expand(term: str, prefixes: dict) -> str | None:
    term = str(term).strip().strip('"').strip("'").strip("<>")
    if term.startswith(("http://", "https://", "urn:")):
        return term
    if ":" in term:
        pfx, ln = term.split(":", 1)
        base = prefixes.get(pfx) or WELL_KNOWN_PREFIXES.get(pfx)
        if base and "$(" not in ln:
            return base + ln
    return None


def _short(iri: str, prefixes: dict) -> str:
    for p, base in sorted({**WELL_KNOWN_PREFIXES, **prefixes}.items(), key=lambda kv: -len(str(kv[1]))):
        if base and iri.startswith(str(base)):
            return f"{p}:{iri[len(str(base)):]}"
    return f"<{iri}>"


def _object_is_iri(obj: str, entry_len: int) -> bool:
    o = str(obj).strip()
    if o.endswith("~iri"):
        return True
    if entry_len >= 3:
        return False
    # 2-item: a bare $(col) is a literal; a prefixed / absolute template is an IRI
    return not o.startswith("$(") and (":" in o.split("$(")[0])


_SKOS_CONCEPT = "http://www.w3.org/2004/02/skos/core#Concept"


def _named_members(g, node, depth: int = 0) -> list[str]:
    """Named classes / datatypes in a range expression (owl:unionOf / owl:intersectionOf resolved)."""
    from rdflib import BNode
    from rdflib.collection import Collection
    if isinstance(node, URIRef):
        return [str(node)]
    if not isinstance(node, BNode) or depth > 2:
        return []
    out = []
    for op in (OWL.unionOf, OWL.intersectionOf):
        lst = g.value(node, op)
        if lst is not None:
            for m in Collection(g, lst):
                out += _named_members(g, m, depth + 1)
    return out


def range_of(vocab: Vocabulary, prop_iri: str) -> list[str]:
    """Named range terms of a property, most specific first (skos:Concept last)."""
    if vocab.graph is None:
        return []
    names = []
    for r in vocab.graph.objects(URIRef(prop_iri), RDFS.range):
        names += _named_members(vocab.graph, r)
    names = list(dict.fromkeys(names))
    return sorted(names, key=lambda n: (n == _SKOS_CONCEPT, n.startswith(STANDARD_NS[:3]) and "XMLSchema" not in n))


def _iri_template_hint(subject: str, range_iri: str, value: str) -> str:
    """An IRI template for a coded value, in the namespace of the mapping's own subject template:
    subject 'transport:Stop/$(stop_id)' + range gtfs:PickupType + value '$(pickup_type)'
    -> 'transport:PickupType/$(pickup_type)~iri'."""
    col = value.strip().strip('"').replace("~iri", "")
    cls = local_name(range_iri) if "://" in range_iri else range_iri  # an IRI, or already a plain class name
    subj = str(subject or "").strip().strip('"')
    if subj.startswith(("http://", "https://")):
        head = subj.split("$(", 1)[0].rstrip("/")
        base = head[:head.rfind("/") + 1] if "/" in head[8:] else head + "/"
        return f"{base}{cls}/{col}~iri"
    if ":" in subj:
        return f"{subj.split(':', 1)[0]}:{cls}/{col}~iri"
    return f"ex:{cls}/{col}~iri"


def check_mapping(data: dict, ontology_path: str | None, base_uri: str | None = None,
                  strict: bool | None = None) -> list[str]:
    """VOCAB_ERROR messages for a parsed YARRRML document (empty if no ontology is available)."""
    vocab = load_vocabulary(ontology_path)
    if vocab is None or not isinstance(data, dict) or not isinstance(data.get("mappings"), dict):
        return []
    strict = os.getenv("VOCAB_STRICT", "0") == "1" if strict is None else strict
    prefixes = {k: str(v) for k, v in (data.get("prefixes") or {}).items()}
    local_ns = {base_uri or ""} | {v for v in prefixes.values() if _LOCAL_HINT.match(v)}
    errors, seen = [], set()

    def bad(category: str) -> bool:
        return category in ("hallucinated", "wrong_role") or (strict and category == "external")

    declared_class_names = {local_name(c) for c in vocab.classes}

    def pipeline_metadata_class(iri: str) -> bool:
        # The refiner's own metadata auto-fix creates '<Class>Metadata' classes; blocking on them would make
        # a retry loop the LLM cannot escape. They are still counted by kg_vocabulary_stats.
        ln = local_name(iri)
        return ln.endswith("Metadata") and ln[:-len("Metadata")] in declared_class_names

    for mname, m in data["mappings"].items():
        if not isinstance(m, dict):
            continue
        for entry in m.get("po") or []:
            if not isinstance(entry, list) or len(entry) < 2:
                continue
            pred_raw, obj = str(entry[0]), entry[1]
            if pred_raw in ("a", "rdf:type") or pred_raw.endswith("#type"):
                iri = _expand(obj, prefixes)
                if not iri:
                    continue
                cat = classify(iri, "class", vocab, local_ns)
                if bad(cat) and (iri, "class") not in seen and not pipeline_metadata_class(iri):
                    seen.add((iri, "class"))
                    sug = suggest(iri, "class", vocab)
                    errors.append(f"VOCAB_ERROR [{cat.replace('_', ' ')} class] — mapping '{mname}' uses class "
                                  f"'{obj}', which is " + ("a property, not a class," if cat == "wrong_role" else
                                                          "not defined in the ontology" if cat == "hallucinated"
                                                          else "not an ontology term")
                                  + (f". Closest ontology classes: {', '.join(_short(s, prefixes) for s in sug)}."
                                     if sug else "."))
                continue
            iri = _expand(pred_raw, prefixes)
            if not iri:
                continue
            cat = classify(iri, "property", vocab, local_ns)
            if bad(cat) and (iri, "property") not in seen:
                seen.add((iri, "property"))
                sug = suggest(iri, "property", vocab)
                errors.append(f"VOCAB_ERROR [{cat.replace('_', ' ')} predicate] — mapping '{mname}' uses predicate "
                              f"'{pred_raw}', which is " + ("a class, not a property," if cat == "wrong_role" else
                                                           "not defined in the ontology" if cat == "hallucinated"
                                                           else "not an ontology term")
                              + (f". Closest ontology properties: {', '.join(_short(s, prefixes) for s in sug)}."
                                 if sug else "."))
                continue
            if cat != "declared":
                continue
            if iri in vocab.object_props and iri in vocab.datatype_props:
                continue  # declared as both kinds by the ontology itself (e.g. gtfs:block): no kind check
            is_iri = _object_is_iri(obj, len(entry))
            key = (iri, "kind", is_iri)
            if iri in vocab.object_props and not is_iri and key not in seen:
                seen.add(key)
                rng = [r for r in range_of(vocab, iri) if "XMLSchema" not in r]
                if rng and "$(" in str(obj):
                    # concrete fix: an IRI template for the value, named after the property's range class; a bare
                    # skos:Concept range (a code list) is named after the property so code lists stay apart
                    if rng[0] == _SKOS_CONCEPT:
                        ln = local_name(iri)
                        name_iri = ln[:1].upper() + ln[1:]
                        what = "code-list concepts (skos:Concept), one IRI per code"
                    else:
                        name_iri, what = rng[0], f"{_short(rng[0], prefixes)} entities"
                    tmpl = _iri_template_hint(m.get("s", ""), name_iri, str(obj))
                    how = f"Its values are {what}, so build an IRI from the value, e.g. [{pred_raw}, {tmpl}]"
                    errors.append(f"VOCAB_ERROR [wrong kind] — mapping '{mname}': '{pred_raw}' is an object property "
                                  f"but it is used with the literal value {obj}. {how}.")
                else:
                    sug = suggest(iri, "property", vocab, kind="datatype")
                    errors.append(f"VOCAB_ERROR [wrong kind] — mapping '{mname}': '{pred_raw}' is an object property "
                                  f"(its value must be an entity IRI, e.g. a URI template ending in ~iri) but it is used "
                                  f"with the literal value {obj}. Link it to an entity, or use a datatype property"
                                  + (f" such as {', '.join(_short(s, prefixes) for s in sug)}." if sug else "."))
            elif iri in vocab.datatype_props and is_iri and key not in seen:
                seen.add(key)
                dt = next((r for r in range_of(vocab, iri) if "XMLSchema" in r), None)
                cols = re.findall(r"\$\([^)]+\)", str(obj))
                if cols:
                    lit = f"[{pred_raw}, {cols[-1]}" + (f", {_short(dt, prefixes)}]" if dt else "]")
                    errors.append(f"VOCAB_ERROR [wrong kind] — mapping '{mname}': '{pred_raw}' is a datatype property "
                                  f"but it is used with the IRI {obj}. Use the value as a literal, e.g. {lit}.")
                else:
                    sug = suggest(iri, "property", vocab, kind="object")
                    errors.append(f"VOCAB_ERROR [wrong kind] — mapping '{mname}': '{pred_raw}' is a datatype property "
                                  f"(its value must be a literal with an xsd datatype) but it is used with the IRI {obj}. "
                                  f"Use a literal, or an object property"
                                  + (f" such as {', '.join(_short(s, prefixes) for s in sug)}." if sug else "."))
    return errors


# --------------------------------------------------------------------------- #
# KG-level statistics (evaluation)
# --------------------------------------------------------------------------- #

def kg_vocabulary_stats(g: Graph, ontology_path: str | None, local_ns: set[str] = frozenset(),
                        max_examples: int = 8) -> dict:
    """Hallucinated-term rate of a materialised KG (distinct class and predicate IRIs it uses)."""
    vocab = load_vocabulary(ontology_path)
    if vocab is None:
        return {"L2_vocab_skipped": True}
    used: dict[tuple, str] = {}
    obj_kinds: dict[str, set] = {}
    for _, p, o in g:
        if p == RDF.type:
            if isinstance(o, URIRef):
                used[(str(o), "class")] = classify(str(o), "class", vocab, local_ns)
        else:
            used[(str(p), "property")] = classify(str(p), "property", vocab, local_ns)
            obj_kinds.setdefault(str(p), set()).add("literal" if isinstance(o, Literal) else "iri")
    counts: dict[str, int] = {}
    examples: dict[str, list] = {}
    for (iri, role), cat in sorted(used.items()):
        counts[cat] = counts.get(cat, 0) + 1
        examples.setdefault(cat, []).append(f"{local_name(iri)} ({role})")
    dual = vocab.object_props & vocab.datatype_props
    kind_bad = sorted(p for p, kinds in obj_kinds.items() if p not in dual and
                      ((p in vocab.object_props and "literal" in kinds) or (p in vocab.datatype_props and "iri" in kinds)))
    n = len(used)
    off = counts.get("hallucinated", 0) + counts.get("wrong_role", 0)
    return {
        "L2_vocab_skipped": False,
        "L2_vocab_terms_used": n,
        **{f"L2_vocab_{c}": counts.get(c, 0) for c in ("declared", "hallucinated", "wrong_role", "external",
                                                        "local", "standard", "imported_unverified")},
        "L2_vocab_imports_loaded": len(vocab.imports_loaded),
        "L2_vocab_imports_unresolved": len({u.rstrip("#/") for u in vocab.imports_unresolved}),
        "L2_vocab_kind_mismatch": len(kind_bad),
        # invented or misused ontology terms, out of all distinct terms used
        "L2_vocab_hallucination_rate": round(off / n, 4) if n else 0.0,
        # anything that is not an ontology term in its proper role (custom ex: terms included)
        "L2_vocab_off_ontology_rate": round((n - counts.get("declared", 0) - counts.get("standard", 0)) / n, 4) if n else 0.0,
        "L2_vocab_kind_mismatch_terms": [local_name(p) for p in kind_bad],
        "L2_vocab_examples": {c: v[:max_examples] for c, v in examples.items() if c not in ("declared", "standard")},
    }
