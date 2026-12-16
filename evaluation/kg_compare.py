"""
evaluation/kg_compare.py
========================
KG-to-gold comparison beyond the legacy normalised metric (revision plan item 6).
The full definitions are in docs/EVALUATION_METRICS.md.

* strict_comparison()     exact RDF terms after aligning only the entity base namespace
* align_entities()        one-to-one entity alignment by source key values (no merging)
* canonical_comparison()  triple P/R/F1 after entity alignment (PRIMARY metric), split by triple kind
* false_match_analysis()  triples the legacy normalised metric accepts but canonical matching rejects
* placement_coverage()    a column counts only if it lands on the right class + predicate

Everything is dataset-agnostic: the only inputs are the two graphs and the source data file
(CSV / JSON / XML) the generated KG was built from.
"""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from urllib.parse import unquote

from rdflib import BNode, Graph, Literal, RDF, URIRef, XSD

_NUM = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")
_SEG_SPLIT = re.compile(r"[/#]")


# --------------------------------------------------------------------------- #
# Term canonicalisation
# --------------------------------------------------------------------------- #

def canon_value(value) -> str:
    """Canonical lexical form used for literals and key tokens.

    Whitespace is stripped and numerals are normalised ("2020.0" == "2020" == "+2020"); everything
    else is compared verbatim (case-sensitive). Datatypes are ignored here and reported separately.
    """
    s = str(value).strip()
    if _NUM.fullmatch(s):
        try:
            f = float(s)
            if f.is_integer() and abs(f) < 1e15:
                return str(int(f))
            return repr(f)
        except ValueError:
            pass
    return s


def _strict_literal(o: Literal) -> Literal:
    """RDF 1.1: a plain literal and an xsd:string literal are the same term."""
    if o.datatype == XSD.string and not o.language:
        return Literal(str(o))
    return o


_XSD_LEXICAL = {
    str(XSD.integer): re.compile(r"[+-]?\d+"), str(XSD.int): re.compile(r"[+-]?\d+"),
    str(XSD.long): re.compile(r"[+-]?\d+"), str(XSD.nonNegativeInteger): re.compile(r"\+?\d+"),
    str(XSD.decimal): re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)"),
    str(XSD.double): re.compile(r"[+-]?((\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?|INF|NaN)|-INF"),
    str(XSD.float): re.compile(r"[+-]?((\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?|INF|NaN)|-INF"),
    str(XSD.boolean): re.compile(r"true|false|1|0"),
    str(XSD.gYear): re.compile(r"-?\d{4,}(Z|[+-]\d{2}:\d{2})?"),
    str(XSD.date): re.compile(r"-?\d{4,}-\d{2}-\d{2}(Z|[+-]\d{2}:\d{2})?"),
    str(XSD.time): re.compile(r"(([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d+)?|24:00:00(\.0+)?)(Z|[+-]\d{2}:\d{2})?"),
    str(XSD.dateTime): re.compile(r"-?\d{4,}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?"),
}


def invalid_lexical_forms(g: Graph, max_examples: int = 5) -> tuple[int, int, list[str]]:
    """(invalid, checked, examples): literals whose lexical form is not valid for their XSD datatype."""
    bad, checked, ex = 0, 0, []
    for _, p, o in g:
        if isinstance(o, Literal) and o.datatype is not None and str(o.datatype) in _XSD_LEXICAL:
            checked += 1
            if not _XSD_LEXICAL[str(o.datatype)].fullmatch(str(o)):
                bad += 1
                if len(ex) < max_examples:
                    ex.append(f'{str(p).rsplit("/", 1)[-1]} "{o}"^^{str(o.datatype).rsplit("#", 1)[-1]}')
    return bad, checked, ex


def load_graph(path: str) -> Graph:
    from rdflib.util import guess_format
    g = Graph()
    g.parse(path, format=guess_format(path) or "nt")
    return g


# --------------------------------------------------------------------------- #
# Source data
# --------------------------------------------------------------------------- #

def _walk_scalars(obj, out: list):
    if isinstance(obj, dict):
        for v in obj.values():
            _walk_scalars(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk_scalars(v, out)
    elif obj is not None:
        out.append(obj)


def source_values(path: str | None, max_rows: int = 50000) -> set[str] | None:
    """Every scalar value in the source file(s), canonicalised. None if unavailable.
    A folder / glob / comma-separated list (multi-CSV input) gives the union over its files."""
    from tools.source_profiler import input_files, is_multi_input
    if path and is_multi_input(path):
        out: set[str] = set()
        for f in input_files(path):
            out |= source_values(f, max_rows) or set()
        return out or None
    if not path or not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    vals: list = []
    try:
        if ext in (".json", ".jsonl"):
            with open(path, encoding="utf-8") as f:
                _walk_scalars(json.load(f), vals)
        elif ext == ".xml":
            for e in ET.parse(path).getroot().iter():
                if e.text and e.text.strip():
                    vals.append(e.text)
                vals.extend(e.attrib.values())
        else:
            import pandas as pd
            sep = "\t" if ext == ".tsv" else ","
            df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, nrows=max_rows)
            vals = df.to_numpy().ravel().tolist()
    except Exception:
        return None
    return {c for c in (canon_value(v) for v in vals) if c}


def _iter_json_path(root, iterator: str) -> list:
    """Records selected by the simple iterators the profiler emits ($.a[*].b[*], $[*], $)."""
    items = [root]
    path = iterator.strip()
    if path.startswith("$"):
        path = path[1:]
    for tok in [t for t in path.split(".") if t]:
        star = tok.endswith("[*]")
        key = tok[:-3] if star else tok
        nxt = []
        for it in items:
            val = it.get(key) if key and isinstance(it, dict) else (it if not key else None)
            if val is None:
                continue
            if star and isinstance(val, list):
                nxt.extend(val)
            elif not star:
                nxt.append(val)
        items = nxt
    return [i for i in items if isinstance(i, dict)]


def _xml_records(path: str, profile: dict, max_rows: int) -> list[dict]:
    """All records of every XML logical source, read from the profiler's normalised copy with the source's
    XPath iterator and flattened with the profiler's own field naming (so names match the mapping)."""
    from tools.source_profiler import _repeated_tags, _strip_ns, _xml_fields
    out: list[dict] = []
    trees: dict[str, tuple] = {}
    for src in profile.get("sources", []):
        fpath = src.get("path") if os.path.isfile(src.get("path") or "") else path
        if fpath not in trees:
            root = ET.parse(fpath).getroot()
            _strip_ns(root)
            trees[fpath] = (root, _repeated_tags(root))
        root, repeated = trees[fpath]
        steps = [s for s in (src.get("iterator") or "").strip("/").split("/") if s]
        if not steps or steps[0] != root.tag:
            continue
        elems = [root] if len(steps) == 1 else root.findall("/".join(steps[1:]))
        own = set(src.get("fields", []))
        for e in elems[:max_rows]:
            out.append({k: v for k, v in _xml_fields(e, tuple(steps), repeated) if k in own})
    if not any(out):  # layout we could not reproduce: use the profile's samples rather than nothing
        return [r for s in profile.get("sources", []) for r in s.get("sample", [])]
    return out


def source_records(path: str | None, profile: dict | None = None, max_rows: int = 5000) -> list[dict]:
    """Source records as {column/field: value} dicts (CSV rows, JSON logical-source records)."""
    if profile and profile.get("format") == "multicsv":
        import pandas as pd
        out = []
        for src in profile.get("sources", []):
            p = src.get("path")
            if not p or not os.path.isfile(p):
                continue
            df = pd.read_csv(p, sep="\t" if p.lower().endswith(".tsv") else ",", dtype=str,
                             keep_default_na=False, nrows=max_rows)
            out += df[[c for c in src.get("fields", []) if c in df.columns]].to_dict(orient="records")
        return out
    if not path or not os.path.isfile(path):
        return []
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".csv", ".tsv", ".txt"):
            import pandas as pd
            df = pd.read_csv(path, sep="\t" if ext == ".tsv" else ",", dtype=str, keep_default_na=False,
                             nrows=max_rows)
            return df.to_dict(orient="records")
        if profile and ext in (".json", ".jsonl"):
            from tools.source_profiler import _json_scalars
            out = []
            for src in profile.get("sources", []):
                fpath = src.get("path") if os.path.isfile(src.get("path") or "") else path
                with open(fpath, encoding="utf-8") as f:
                    root = json.load(f)
                own = set(src.get("fields", []))
                renames = (profile.get("renames") or {}).get(src.get("id"), {})
                for rec in _iter_json_path(root, src.get("iterator") or "$")[:max_rows]:
                    flat = {renames.get(p, p): v for p, v in _json_scalars(rec)}
                    out.append({k: v for k, v in flat.items() if k in own})
            return out
        if profile and ext == ".xml":
            return _xml_records(path, profile, max_rows)
        if profile:  # anything else profiled: fall back to the profile's sample records
            return [r for s in profile.get("sources", []) for r in s.get("sample", [])]
    except Exception:
        return []
    return []


# --------------------------------------------------------------------------- #
# Entity alignment
# --------------------------------------------------------------------------- #

def _common_base(iris: list[str]) -> str:
    if not iris:
        return ""
    prefix = os.path.commonprefix(iris)
    cut = max(prefix.rfind("/"), prefix.rfind("#"))
    base = prefix[:cut + 1] if cut >= 0 else ""
    return "" if base in ("http://", "https://") else base


def _entity_sets(g: Graph) -> tuple[set[str], str]:
    subjects = sorted({str(s) for s in g.subjects() if isinstance(s, URIRef)})
    base = _common_base(subjects)
    ents = set(subjects)
    for _, p, o in g:
        if isinstance(o, URIRef) and p != RDF.type and base and str(o).startswith(base):
            ents.add(str(o))
    return ents, base


_JOINERS = set("-_.:~+,;|")


def _split_joined(seg: str, values: set[str], max_parts: int = 6) -> list[str] | None:
    """Split a segment into consecutive data values joined by separator characters, e.g.
    '4_I12-005_..._4__5___-par_4_102-00:03:04' -> [trip_id, stop_id, arrival_time]. Values may themselves contain
    separators, so every separator position is tried (fewest parts first). None if no full decomposition."""
    cuts = [i for i, ch in enumerate(seg) if ch in _JOINERS]
    if not cuts or len(seg) > 400:
        return None
    from functools import lru_cache as _lc

    @_lc(maxsize=None)
    def solve(start: int, left: int):
        if canon_value(seg[start:]) in values:
            return (canon_value(seg[start:]),)
        if left <= 1:
            return None
        for i in cuts:
            if i > start and canon_value(seg[start:i]) in values:
                rest = solve(i + 1, left - 1)
                if rest:
                    return (canon_value(seg[start:i]),) + rest
        return None

    for n in range(2, max_parts + 1):
        r = solve(0, n)
        if r and len(r) > 1:
            return list(r)
    return None


def iri_key(iri: str, base: str, values: set[str] | None) -> tuple[tuple[str, ...], bool]:
    """(key tokens, from_data). Tokens are IRI path segments that are values of the source data."""
    rest = iri[len(base):] if base and iri.startswith(base) else iri.split("://", 1)[-1]
    segs = [unquote(s) for s in _SEG_SPLIT.split(rest) if s]
    if values is not None:
        key: list[str] = []
        for s in segs:
            c = canon_value(s)
            if c in values:
                key.append(c)
                continue
            joined = _split_joined(s, values)  # e.g. {trip_id}-{stop_id}-{arrival_time}
            if joined:
                key.extend(joined)
                continue
            parts = [canon_value(p) for p in s.split("_") if p]
            if len(parts) > 1:
                key.extend(p for p in parts if p in values)
        if key:
            return tuple(key), True
    return ((canon_value(segs[-1]),) if segs else ()), False


@dataclass
class Alignment:
    gen_to_gold: dict[str, str]
    gen_entities: set[str]
    gold_entities: set[str]
    gen_base: str
    gold_base: str
    gen_keys: dict[str, tuple] = field(default_factory=dict)
    gold_keys: dict[str, tuple] = field(default_factory=dict)
    keys_from_data: bool = True
    gen_keyed_rate: float | None = None      # share of generated entities whose IRI carries a source value
    gold_keyed_rate: float | None = None
    gen_keyless_examples: list = field(default_factory=list)
    record_aligned: int = 0                  # pairs found by the second, record-level pass
    values: set | None = None                # source data values (for value-IRI comparison)

    def warning(self) -> str | None:
        """Explain a low canonical score that comes from IRI design rather than mapping semantics."""
        msgs = []
        if self.gen_keyed_rate is not None and self.gen_keyed_rate < 0.5:
            msgs.append(f"only {self.gen_keyed_rate:.0%} of generated entity IRIs contain a value from the source data "
                        f"(e.g. {', '.join(self.gen_keyless_examples[:2])}); they look like row numbers, hashes or "
                        f"constants, so entities cannot be aligned by key and canonical scores reflect IRI design, "
                        f"not mapping semantics")
        if self.gold_keyed_rate is not None and self.gold_keyed_rate < 0.5:
            msgs.append(f"only {self.gold_keyed_rate:.0%} of gold entity IRIs contain a source value; canonical "
                        f"matching is unreliable for this gold KG")
        return "; ".join(msgs) or None

    def stats(self) -> dict:
        return {"gen_entities": len(self.gen_entities), "gold_entities": len(self.gold_entities),
                "gen_keyed_rate": self.gen_keyed_rate, "gold_keyed_rate": self.gold_keyed_rate,
                "warning": self.warning(),
                "aligned": len(self.gen_to_gold),
                "gen_aligned_rate": round(len(self.gen_to_gold) / len(self.gen_entities), 4) if self.gen_entities else 0.0,
                "gold_aligned_rate": round(len(self.gen_to_gold) / len(self.gold_entities), 4) if self.gold_entities else 0.0,
                "keys_from_data": self.keys_from_data, "record_aligned": self.record_aligned,
                "gen_base": self.gen_base, "gold_base": self.gold_base}


def _profile_of(g: Graph, ents: set[str]) -> tuple[dict, dict]:
    types: dict[str, set] = defaultdict(set)
    lits: dict[str, set] = defaultdict(set)
    for s, p, o in g:
        ss = str(s)
        if ss not in ents:
            continue
        if p == RDF.type:
            types[ss].add(str(o))
        elif isinstance(o, Literal):
            lits[ss].add((str(p), canon_value(o)))
    return types, lits


def records_by_source(path: str | None, profile: dict | None = None, max_rows: int = 200000) -> list[tuple[str, list[dict]]]:
    """[(source id, records)] for CSV / multi-CSV / JSON / XML input (own fields only)."""
    if profile and profile.get("format") == "multicsv":
        import pandas as pd
        out = []
        for src in profile.get("sources", []):
            p = src.get("path")
            if p and os.path.isfile(p):
                df = pd.read_csv(p, sep="\t" if p.lower().endswith(".tsv") else ",", dtype=str,
                                 keep_default_na=False, nrows=max_rows)
                out.append((src["id"], df[[c for c in src.get("fields", []) if c in df.columns]].to_dict(orient="records")))
        return out
    if profile and profile.get("sources") and profile.get("format") in ("json", "xml"):
        out = []
        for src in profile["sources"]:
            one = {**profile, "sources": [src]}
            out.append((src["id"], source_records(path, one, max_rows)))
        return out
    return [("data", source_records(path, profile, max_rows))]


def record_index(path: str | None, profile: dict | None = None) -> dict[str, set]:
    """canonical value -> {(source id, row number)} — lets two different keys be recognised as the same record."""
    idx: dict[str, set] = defaultdict(set)
    for sid, rows in records_by_source(path, profile):
        for i, r in enumerate(rows):
            for v in r.values():
                c = canon_value(v) if v is not None else ""
                if c:
                    idx[c].add((sid, i))
    return idx


def align_entities(gen: Graph, gold: Graph, values: set[str] | None,
                   records: dict[str, set] | None = None) -> Alignment:
    """One-to-one alignment of generated entities to gold entities.

    Candidates share key tokens (equal keys, or one key contained in the other). Pairs are taken greedily
    by (equal key, key Jaccard, shared rdf:types, shared (predicate, literal) pairs); every entity is used
    at most once, so distinct generated entities can never be merged onto the same gold entity.
    """
    gen_ents, gen_base = _entity_sets(gen)
    gold_ents, gold_base = _entity_sets(gold)
    gen_keys, gold_keys, from_data = {}, {}, True
    gen_ok, gold_ok, keyless = 0, 0, []
    for e in sorted(gen_ents):
        gen_keys[e], ok = iri_key(e, gen_base, values)
        from_data &= ok or values is None
        gen_ok += ok
        if not ok and len(keyless) < 5:
            keyless.append(e)
    for e in gold_ents:
        gold_keys[e], ok = iri_key(e, gold_base, values)
        gold_ok += ok
    from_data = values is not None and from_data
    gen_rate = round(gen_ok / len(gen_ents), 4) if gen_ents and values is not None else None
    gold_rate = round(gold_ok / len(gold_ents), 4) if gold_ents and values is not None else None

    index: dict[str, set] = defaultdict(set)
    for e, k in gold_keys.items():
        for t in k:
            index[t].add(e)
    gt, gl = _profile_of(gen, gen_ents)
    dt, dl = _profile_of(gold, gold_ents)

    cands = []
    for ge, gk in gen_keys.items():
        gks = set(gk)
        if not gks:
            continue
        for de in set().union(*(index.get(t, set()) for t in gks)):
            dks = set(gold_keys[de])
            if not (gks <= dks or dks <= gks):
                continue
            score = (int(gks == dks), len(gks & dks) / len(gks | dks),
                     len(gt[ge] & dt[de]), len(gl[ge] & dl[de]))
            cands.append((score, ge, de))
    cands.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
    used_gen, used_gold, mapping = set(), set(), {}
    for _, ge, de in cands:
        if ge in used_gen or de in used_gold:
            continue
        mapping[ge] = de
        used_gen.add(ge)
        used_gold.add(de)

    # Second pass (record level): two mappings may identify the same record with different, equally valid
    # keys — e.g. a stop time as (trip_id, stop_sequence) vs (trip_id, stop_id, arrival_time). If the key
    # values of both entities occur together in exactly ONE source row, they denote the same record.
    n_record = 0
    if records:
        def row_of(keys):
            sets = [records.get(t) for t in keys]
            if not sets or any(not x for x in sets):
                return None
            rows = set.intersection(*sets)
            return next(iter(rows)) if len(rows) == 1 else None
        gold_by_row: dict = defaultdict(list)
        for de in gold_ents - used_gold:
            r = row_of(gold_keys.get(de, ()))
            if r is not None:
                gold_by_row[r].append(de)
        for ge in sorted(gen_ents - used_gen):
            r = row_of(gen_keys.get(ge, ()))
            cands2 = [de for de in gold_by_row.get(r, []) if de not in used_gold] if r is not None else []
            if not cands2:
                continue
            de = max(cands2, key=lambda d: (len(gt[ge] & dt[d]), len(gl[ge] & dl[d]), d))
            if not (gt[ge] & dt[de]) and (gt[ge] and dt[de]):
                continue  # same row but different kinds of entity (no shared type): not the same thing
            mapping[ge] = de
            used_gen.add(ge)
            used_gold.add(de)
            n_record += 1
    return Alignment(mapping, gen_ents, gold_ents, gen_base, gold_base, gen_keys, gold_keys, from_data,
                     gen_rate, gold_rate, keyless, n_record, values)


# --------------------------------------------------------------------------- #
# Triple comparisons
# --------------------------------------------------------------------------- #

def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _scores(prefix: str, gen: set, gold: set) -> dict:
    tp, fp, fn = len(gen & gold), len(gen - gold), len(gold - gen)
    p, r, f = _prf(tp, fp, fn)
    return {f"{prefix}_precision": round(p, 4), f"{prefix}_recall": round(r, 4), f"{prefix}_f1": round(f, 4),
            f"{prefix}_tp": tp, f"{prefix}_fp": fp, f"{prefix}_fn": fn}


def strict_comparison(gen: Graph, gold: Graph, gen_base: str, gold_base: str) -> dict:
    """Exact RDF-term triples; the only change is gen_base -> gold_base in IRIs."""
    def swap(t):
        if isinstance(t, URIRef) and gen_base and str(t).startswith(gen_base):
            return URIRef(gold_base + str(t)[len(gen_base):])
        return _strict_literal(t) if isinstance(t, Literal) else t
    g = {(swap(s), p, swap(o)) for s, p, o in gen if not isinstance(s, BNode) and not isinstance(o, BNode)}
    d = {(s, p, _strict_literal(o) if isinstance(o, Literal) else o) for s, p, o in gold
         if not isinstance(s, BNode) and not isinstance(o, BNode)}
    return _scores("L2_strict", g, d)


def _kind(p, o, ents: set[str]) -> str:
    if p == RDF.type:
        return "type"
    if isinstance(o, Literal):
        return "literal"
    return "link"


def value_iri_key(iri: str, values: set[str] | None) -> tuple | None:
    """Namespace-free form of a *value* IRI (an IRI built from a data value, not a described entity), e.g.
    .../metro/PickupType/0 and .../resource/PickupType/0 -> ('pickuptype', ('0',)). The segment before the
    value names what it is; the namespace is an arbitrary choice, like an entity's base. None if not such an IRI."""
    if not values:
        return None
    segs = [unquote(x) for x in _SEG_SPLIT.split(iri.split("://", 1)[-1]) if x][1:]  # drop the host
    if len(segs) < 2:
        return None
    last = canon_value(segs[-1])
    key = (last,) if last in values else tuple(_split_joined(segs[-1], values) or ())
    cls = re.sub(r"[^a-z0-9]", "", segs[-2].lower())
    if not key or not cls or canon_value(segs[-2]) in values:
        return None
    return (cls, key)


def canonical_triples(g: Graph, ents: set[str], mapping: dict[str, str] | None,
                      values: set[str] | None = None) -> dict:
    """{canonical triple: (kind, original triple)}. mapping=None means the graph is the gold graph."""
    def ent(iri: str):
        if mapping is None:
            return ("ent", iri)
        return ("ent", mapping[iri]) if iri in mapping else ("unaligned", iri)

    out = {}
    described = {str(x) for x in g.subjects() if isinstance(x, URIRef)}
    for s, p, o in g:
        if isinstance(s, BNode) or isinstance(o, BNode):
            continue
        cs = ent(str(s)) if str(s) in ents else ("iri", str(s))
        if isinstance(o, Literal):
            co = ("lit", canon_value(o))
        elif p != RDF.type and str(o) not in described and (vk := value_iri_key(str(o), values)):
            # never described in this graph -> a value (code-list IRI), compared by its data value only: the
            # predicate of the triple already says what it is, while namespace and code-list name are
            # arbitrary (gold .../resource/WheelchairBoardingStatus/0 == .../metro/WheelchairAccessible/0)
            co = ("value-iri", vk[1])
        elif str(o) in ents and p != RDF.type:
            co = ent(str(o))
        else:
            co = ("iri", str(o))
        out[(cs, str(p), co)] = (_kind(p, o, ents), (s, p, o))
    return out


def canonical_comparison(gen: Graph, gold: Graph, al: Alignment) -> tuple[dict, dict, dict]:
    """PRIMARY metric. Returns (metrics, gen canonical map, gold canonical map)."""
    cg = canonical_triples(gen, al.gen_entities, al.gen_to_gold, al.values)
    cd = canonical_triples(gold, al.gold_entities, None, al.values)
    m = _scores("L2_canon", set(cg), set(cd))
    for kind in ("type", "literal", "link"):
        m.update(_scores(f"L2_canon_{kind}", {t for t, (k, _) in cg.items() if k == kind},
                         {t for t, (k, _) in cd.items() if k == kind}))
    # datatype agreement on matched literal triples (canonical matching ignores datatypes)
    same = total = 0
    for t in set(cg) & set(cd):
        (k, (_, _, og)), (_, (_, _, od)) = cg[t], cd[t]
        if k == "literal":
            total += 1
            same += _strict_literal(og).datatype == _strict_literal(od).datatype
    m["L2_canon_datatype_agreement"] = round(same / total, 4) if total else None
    bad, checked, ex = invalid_lexical_forms(gen)
    m["L2_gen_invalid_lexical"] = bad
    m["L2_gen_invalid_lexical_rate"] = round(bad / checked, 4) if checked else 0.0
    m["L2_gen_invalid_lexical_examples"] = ex
    for k, v in al.stats().items():
        m[f"L2_align_{k}"] = v
    return m, cg, cd


def _fmt(t) -> str:
    s, p, o = t
    short = lambda x: str(x).rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    return f"{short(s)} {short(p)} {short(o) if not isinstance(o, Literal) else repr(str(o))}"


def false_match_analysis(gen: Graph, gold: Graph, cg: dict, cd: dict, normalize, max_examples: int = 8) -> dict:
    """Compare the legacy normalised metric with canonical matching, triple by triple.

    false match   : the generated triple is a TP under normalisation but not under canonical matching
    missed match  : canonical TP that normalisation rejects
    merged facts  : distinct generated triples that collapse to the same normalised key
    """
    gold_norm = {normalize(s, p, o) for s, p, o in gold}
    gen_norm_keys = Counter()
    false, missed, n_norm_tp = [], [], 0
    for ct, (_, t) in cg.items():
        nk = normalize(*t)
        gen_norm_keys[nk] += 1
        n_tp, c_tp = nk in gold_norm, ct in cd
        n_norm_tp += n_tp
        if n_tp and not c_tp:
            false.append(t)
        elif c_tp and not n_tp:
            missed.append(t)
    merged = sum(c - 1 for c in gen_norm_keys.values() if c > 1)
    return {
        "L2_fm_norm_tp_triples": n_norm_tp,
        "L2_fm_false_matches": len(false),
        "L2_fm_false_match_rate": round(len(false) / n_norm_tp, 4) if n_norm_tp else 0.0,
        "L2_fm_missed_matches": len(missed),
        "L2_fm_merged_gen_triples": merged,
        "L2_fm_false_match_examples": [_fmt(t) for t in sorted(false, key=str)[:max_examples]],
        "L2_fm_missed_match_examples": [_fmt(t) for t in sorted(missed, key=str)[:max_examples]],
    }


# --------------------------------------------------------------------------- #
# Correct-placement column coverage
# --------------------------------------------------------------------------- #

def _placement_index(g: Graph, ents: set[str], keys: dict[str, tuple]):
    types: dict[str, set] = defaultdict(set)
    for s, _, o in g.triples((None, RDF.type, None)):
        types[str(s)].add(str(o))
    lit_idx: dict[str, set] = defaultdict(set)
    for s, p, o in g:
        if isinstance(o, Literal):
            for c in types.get(str(s)) or {None}:
                lit_idx[canon_value(o)].add(("value", c, str(p)))
    key_idx: dict[str, set] = defaultdict(set)
    for e, k in keys.items():
        for t in k:
            for c in types.get(e) or {None}:
                key_idx[t].add(("key", c, None))
    return lit_idx, key_idx


def placement_coverage(gen: Graph, gold: Graph, al: Alignment, records: list[dict],
                       min_support: float = 0.5) -> dict:
    """A column is correctly placed when the generated KG puts its values on the same (class, predicate)
    as the gold KG (or uses them in the same class's entity key).

    Evidence for a column comes from records where its value is non-empty and differs from every other
    column's value in that record (so 'title' and 'originalTitle' with equal values are not evidence).
    A placement must hold for >= min_support of a column's evidence records.
    """
    if not records:
        return {"L3_placement_skipped": True, "L3_placement_skip_reason": "no source records"}
    gold_lit, gold_key = _placement_index(gold, al.gold_entities, al.gold_keys)
    gen_lit, gen_key = _placement_index(gen, al.gen_entities, al.gen_keys)

    evidence: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        vals = {c: canon_value(v) for c, v in rec.items() if v is not None and canon_value(v) not in ("", "nan")}
        counts = Counter(vals.values())
        for c, v in vals.items():
            if counts[v] == 1:
                evidence[c].append(v)

    def placements(col_vals: list[str], lit_idx, key_idx) -> set:
        cnt = Counter()
        for v in col_vals:
            for pl in lit_idx.get(v, set()) | key_idx.get(v, set()):
                cnt[pl] += 1
        need = max(1, min_support * len(col_vals))
        return {pl for pl, n in cnt.items() if n >= need}

    columns = sorted({c for r in records for c in r})
    correct, misplaced, missing, undetermined = [], [], [], []
    for c in columns:
        vals = evidence.get(c, [])
        gold_pl = placements(vals, gold_lit, gold_key) if vals else set()
        if not gold_pl:
            undetermined.append(c)
            continue
        gen_pl = placements(vals, gen_lit, gen_key)
        if gen_pl & gold_pl:
            correct.append(c)
        elif gen_pl:
            misplaced.append(c)
        else:
            missing.append(c)
    applicable = len(correct) + len(misplaced) + len(missing)
    return {
        "L3_placement_skipped": False,
        "L3_placement_coverage": round(len(correct) / applicable, 4) if applicable else None,
        "L3_placement_applicable": applicable,
        "L3_placement_correct": correct,
        "L3_placement_misplaced": misplaced,
        "L3_placement_missing": missing,
        "L3_placement_undetermined": undetermined,
    }
