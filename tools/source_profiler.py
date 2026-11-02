"""
tools/source_profiler.py
========================
Format-agnostic input profiling for the mapping pipeline (CSV, JSON, XML).

Every input is described as a list of *logical sources*.  A logical source is one
"table" the mapping engine can iterate over:

  * CSV   -> one source, no iterator, fields = columns
  * JSON  -> one source per array of records       (iterator: JSONPath, e.g. $.movies[*].credits[*])
  * XML   -> one source per repeated element        (iterator: XPath,    e.g. /movies/movie/credit)

Why a normalised copy for JSON/XML
----------------------------------
RML engines cannot step from a nested record up to its parent: JSONPath has no
parent axis and morph-kgc ignores XPath's `../`.  A child record (an order line,
a movie credit) therefore cannot build its parent's IRI and nested records with
equal keys silently merge.  `profile_input` writes a normalised copy of the file
(the original is never modified) in which

  * every record carries a positional id          `_<source>_rid`
  * every child record carries a copy of its parent's scalar fields under
    `_<parent>` (recursively, so grandparents are reachable too):
        JSON  $(_movies.movie_id)        XML  $(_movies/@movie_id)  /  $(_movies/title)
  * arrays of plain values become records with one field named after the array
    (JSON ["Comedy","Drama"] -> [{"genres": "Comedy"}, ...]; XML <genre>Comedy</genre>
    -> <genre><genre>Comedy</genre></genre>), so they can be mapped like any source
  * keys are sanitised to identifiers and renamed when two sources would otherwise
    share a field name, so a field name identifies exactly one source
  * XML namespaces are stripped

Mapping references (`$(...)`) are always relative to a source's records, exactly
as in YARRRML: JSON uses dotted paths (`customer.name`), XML uses XPath
(`@id`, `customer/name`).
"""

from __future__ import annotations

import copy
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field

STATS_SCAN_LIMIT = 5000      # records per source used for field statistics
SAMPLE_RECORDS = 3           # sample records per source shown to the LLM
MAX_EXAMPLES = 3

FORMAT_BY_EXT = {".csv": "csv", ".tsv": "csv", ".json": "json", ".xml": "xml"}
REF_FORMULATION = {"csv": "csv", "json": "jsonpath", "xml": "xpath"}


@dataclass
class FieldStats:
    present: int = 0
    distinct: int = 0
    types: list[str] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)


@dataclass
class LogicalSource:
    id: str
    format: str                    # csv | json | xml
    path: str                      # file the mapping engine reads (normalised copy for JSON/XML)
    iterator: str | None           # JSONPath / XPath; None for CSV
    fields: list[str]              # own, mappable references (coverage is checked on these)
    link_fields: list[str]         # injected references (_rid, parent copies) — optional to map
    records: int = 0
    parent: str | None = None
    stats: dict[str, dict] = field(default_factory=dict)
    sample: list[dict] = field(default_factory=list)

    @property
    def unique_fields(self) -> list[str]:
        return [f for f in self.fields
                if self.stats.get(f, {}).get("distinct") == self.records == self.stats.get(f, {}).get("present")
                and self.records > 0]

    def yarrrml_source(self) -> list[str]:
        spec = [f"{self.path}~{REF_FORMULATION[self.format]}"]
        if self.iterator:
            spec.append(self.iterator)
        return spec

    def yarrrml_source_text(self) -> str:
        """Flow-style YAML for one `sources:` item, e.g. [file.json~jsonpath, "$.movies[*]"]."""
        return "[" + ", ".join(yaml_flow_scalar(x) for x in self.yarrrml_source()) + "]"


@dataclass
class InputProfile:
    format: str
    original_path: str
    sources: list[LogicalSource]
    renames: dict[str, dict[str, str]] = field(default_factory=dict)  # source -> {original: new}

    @property
    def columns(self) -> list[str]:
        out: list[str] = []
        for s in self.sources:
            out += [f for f in s.fields if f not in out]
        return out

    @property
    def link_fields(self) -> list[str]:
        out: list[str] = []
        for s in self.sources:
            out += [f for f in s.link_fields if f not in out]
        return out

    def source_of_field(self) -> dict[str, str]:
        return {f: s.id for s in self.sources for f in s.fields}

    def to_dict(self) -> dict:
        return {"format": self.format, "original_path": self.original_path,
                "renames": self.renames, "sources": [asdict(s) for s in self.sources]}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

_YAML_SPECIAL = re.compile(r"[\[\]{},#&*!|>'\"%@`]|^\s|\s$|^-\s|: ")


def yaml_flow_scalar(value) -> str:
    """Render a scalar for a YAML flow sequence, quoting only when required."""
    text = str(value)
    if text and not _YAML_SPECIAL.search(text):
        return text
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def detect_format(path: str) -> str:
    fmt = FORMAT_BY_EXT.get(os.path.splitext(path)[1].lower())
    if not fmt:
        raise ValueError(f"Unsupported input format '{os.path.splitext(path)[1]}' "
                         f"(supported: {', '.join(sorted(FORMAT_BY_EXT))})")
    return fmt


def sanitize_key(key: str) -> str:
    key = re.sub(r"[^A-Za-z0-9_]", "_", str(key).strip()) or "field"
    return key if not key[0].isdigit() else f"f_{key}"


def _unique_name(base: str, taken: set[str]) -> str:
    name, i = base, 2
    while name in taken:
        name, i = f"{base}_{i}", i + 1
    taken.add(name)
    return name


def _type_name(v) -> str:
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "decimal"
    return "string"


class _StatsBuilder:
    def __init__(self):
        self.present: dict[str, int] = {}
        self.values: dict[str, set] = {}
        self.types: dict[str, set] = {}
        self.examples: dict[str, list] = {}

    def add(self, name: str, value) -> None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return
        self.types.setdefault(name, set()).add(_type_name(value))
        if isinstance(value, bool):
            value = "true" if value else "false"  # JSON spelling, as the mapping engine reads it
        self.present[name] = self.present.get(name, 0) + 1
        self.values.setdefault(name, set()).add(str(value))
        ex = self.examples.setdefault(name, [])
        if len(ex) < MAX_EXAMPLES and str(value) not in ex:
            ex.append(str(value)[:60])

    def build(self, names: list[str]) -> dict[str, dict]:
        return {n: asdict(FieldStats(self.present.get(n, 0), len(self.values.get(n, ())),
                                     sorted(self.types.get(n, ())), self.examples.get(n, [])))
                for n in names}


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #

def _profile_csv(path: str) -> InputProfile:
    import pandas as pd
    sep = "\t" if path.lower().endswith(".tsv") else ","
    df = pd.read_csv(path, sep=sep)
    columns = [str(c) for c in df.columns]
    stats = {}
    for c in columns:
        col = df[c]
        non_null = col.dropna()
        non_null = non_null[non_null.astype(str).str.strip() != ""]
        stats[c] = asdict(FieldStats(int(len(non_null)), int(non_null.nunique()),
                                     [str(col.dtype)], [str(v)[:60] for v in non_null.unique()[:MAX_EXAMPLES]]))
    src = LogicalSource(id=sanitize_key(os.path.splitext(os.path.basename(path))[0]), format="csv",
                        path=path, iterator=None, fields=columns, link_fields=[], records=len(df),
                        stats=stats,
                        sample=pd.read_csv(path, sep=sep, nrows=SAMPLE_RECORDS).to_dict(orient="records"))
    return InputProfile("csv", path, [src])


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #

def _json_scalars(obj: dict, prefix: str = "") -> list[tuple[str, object]]:
    """(dotted path, value) for every scalar reachable through nested objects (arrays excluded)."""
    out = []
    for k, v in obj.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict):
            out += _json_scalars(v, path + ".")
        elif not isinstance(v, list):
            out.append((path, v))
    return out


def _json_arrays(obj: dict, prefix: str = "") -> list[tuple[str, list, dict, str]]:
    """(dotted path, list, owning dict, key) for every array reachable through nested objects."""
    out = []
    for k, v in obj.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict):
            out += _json_arrays(v, path + ".")
        elif isinstance(v, list):
            out.append((path, v, obj, k))
    return out


def _sanitize_json(value):
    if isinstance(value, dict):
        out, taken = {}, set()
        for k, v in value.items():
            out[_unique_name(sanitize_key(k), taken)] = _sanitize_json(v)
        return out
    if isinstance(value, list):
        return [_sanitize_json(v) for v in value]
    return value


def _profile_json(path: str, out_dir: str) -> InputProfile:
    with open(path, encoding="utf-8") as fh:
        doc = _sanitize_json(json.load(fh))

    sources: list[LogicalSource] = []
    renames: dict[str, dict[str, str]] = {}
    taken_fields: set[str] = set()
    taken_names: set[str] = set()
    norm_path = _normalised_path(path, out_dir)

    def process(records: list[dict], iterator: str, name: str, parent: str | None) -> None:
        # 1. own scalar fields, renamed on collision with fields of earlier (outer) sources
        own: list[str] = []
        for rec in records:
            for p, _ in _json_scalars(rec):
                if p not in own and not p.startswith("_"):
                    own.append(p)
        clash_tops = {p.split(".")[0] for p in own if p in taken_fields}
        rename = {}
        for top in sorted(clash_tops):
            new_top = sanitize_key(f"{name}_{top}")
            rename[top] = new_top
            for rec in records:
                if top in rec:
                    rec[new_top] = rec.pop(top)
        if rename:
            renames[name] = rename
            own = [(rename.get(p.split(".")[0], p.split(".")[0]) + p[len(p.split(".")[0]):]) for p in own]
        taken_fields.update(own)

        # 2. positional record ids (parent block, if any, was injected by the caller)
        rid = f"_{name}_rid"
        for i, rec in enumerate(records):
            pid = rec.get(f"_{parent}", {}).get(f"_{parent}_rid") if parent else None
            rec[rid] = f"{pid}.{i}" if pid is not None else str(i)

        # 3. statistics + sample on own fields
        sb = _StatsBuilder()
        for rec in records[:STATS_SCAN_LIMIT]:
            for p, v in _json_scalars(rec):
                if p in own:
                    sb.add(p, v)
        links = [rid] + ([f"_{parent}.{p}" for p in _parent_fields(records)] if parent else [])
        sample = [{p: v for p, v in _json_scalars(r) if p in own} for r in records[:SAMPLE_RECORDS]]
        sources.append(LogicalSource(name, "json", norm_path, iterator, own, links, len(records), parent,
                                     sb.build(own), sample))

        # 4. child arrays -> child sources (parents keep their scalar copy, arrays excluded)
        child_groups: dict[str, list[tuple[dict, dict, str]]] = {}
        for rec in records:
            for apath, arr, owner, key in _json_arrays(rec):
                if apath.startswith("_"):
                    continue
                child_groups.setdefault(apath, []).append((rec, owner, key))
        for apath, owners in child_groups.items():
            cname = _unique_name(sanitize_key(apath.split(".")[-1]), taken_names)
            child_records: list[dict] = []
            for rec, owner, key in owners:
                parent_copy = {k: copy.deepcopy(v) for k, v in rec.items() if not _contains_list(v)}
                items = owner[key]
                for j, item in enumerate(items):
                    if not isinstance(item, dict):
                        item = {cname: item if not isinstance(item, list) else json.dumps(item)}
                        items[j] = item
                    item[f"_{name}"] = parent_copy
                    child_records.append(item)
            process(child_records, f"{iterator}.{apath}[*]", cname, name)

    if isinstance(doc, list):
        records = [r if isinstance(r, dict) else {"value": r} for r in doc]
        doc = records
        process(records, "$[*]", _unique_name(sanitize_key(os.path.splitext(os.path.basename(path))[0]),
                                                taken_names), None)
    elif isinstance(doc, dict):
        if any(True for _ in _json_scalars(doc)):
            process([doc], "$", _unique_name("root", taken_names), None)
        else:  # wrapper object: each top-level array is an independent source
            for apath, arr, owner, key in _json_arrays(doc):
                name = _unique_name(sanitize_key(apath.split(".")[-1]), taken_names)
                for j, item in enumerate(arr):
                    if not isinstance(item, dict):
                        arr[j] = {name: item}
                process(arr, f"$.{apath}[*]", name, None)
    else:
        raise ValueError("JSON input must be an object or an array")

    os.makedirs(os.path.dirname(norm_path) or ".", exist_ok=True)
    with open(norm_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    return InputProfile("json", path, [s for s in sources if s.fields], renames)


def _contains_list(v) -> bool:
    if isinstance(v, list):
        return True
    if isinstance(v, dict):
        return any(_contains_list(x) for x in v.values())
    return False


def _parent_fields(records: list[dict]) -> list[str]:
    """Dotted references available inside the injected parent block of child records."""
    out: list[str] = []
    for rec in records[:STATS_SCAN_LIMIT]:
        for k, v in rec.items():
            if k.startswith("_") and isinstance(v, dict):
                for p, _ in _json_scalars(v):
                    if p not in out:
                        out.append(p)
                break
    return out


# --------------------------------------------------------------------------- #
# XML
# --------------------------------------------------------------------------- #

def _strip_ns(elem: ET.Element) -> None:
    for e in elem.iter():
        if isinstance(e.tag, str) and "}" in e.tag:
            e.tag = e.tag.split("}", 1)[1]
        for k in list(e.attrib):
            if "}" in k:
                e.attrib[k.split("}", 1)[1]] = e.attrib.pop(k)


def _text(e: ET.Element) -> str:
    return (e.text or "").strip()


def _repeated_tags(root: ET.Element) -> set[tuple[str, ...]]:
    """Tag paths (from root) whose elements occur more than once under some parent."""
    repeated: set[tuple[str, ...]] = set()

    def walk(e: ET.Element, path: tuple[str, ...]) -> None:
        counts: dict[str, int] = {}
        for c in e:
            if isinstance(c.tag, str):
                counts[c.tag] = counts.get(c.tag, 0) + 1
        for c in e:
            if not isinstance(c.tag, str):
                continue
            cp = path + (c.tag,)
            if counts[c.tag] > 1:
                repeated.add(cp)
            walk(c, cp)
    walk(root, (root.tag,))
    # A root that only wraps elements (<movies><movie/>...</movies>) is a collection: its
    # children are records even when the document holds a single one.
    if not root.attrib and not _text(root) and all(len(c) or c.attrib for c in root if isinstance(c.tag, str)):
        repeated.update((root.tag, c.tag) for c in root if isinstance(c.tag, str))
    return repeated


def _xml_fields(e: ET.Element, path: tuple[str, ...], repeated: set, prefix: str = "") -> list[tuple[str, str]]:
    """(relative XPath, value) for attributes and non-repeated descendants (repeated ones are sources)."""
    out = [(f"{prefix}@{k}", v) for k, v in e.attrib.items() if not k.startswith("_")]
    for c in e:
        if not isinstance(c.tag, str) or c.tag.startswith("_"):
            continue
        cp = path + (c.tag,)
        if cp in repeated:
            continue
        if len(c) == 0:
            if _text(c):
                out.append((f"{prefix}{c.tag}", _text(c)))
            out += [(f"{prefix}{c.tag}/@{k}", v) for k, v in c.attrib.items()]
        else:
            out += _xml_fields(c, cp, repeated, f"{prefix}{c.tag}/")
    return out


def _profile_xml(path: str, out_dir: str) -> InputProfile:
    tree = ET.parse(path)
    root = tree.getroot()
    _strip_ns(root)
    for e in root.iter():  # sanitise names so they are valid, simple XPath steps
        if isinstance(e.tag, str):
            e.tag = sanitize_key(e.tag)
        for k in list(e.attrib):
            nk = sanitize_key(k)
            if nk != k:
                e.attrib[nk] = e.attrib.pop(k)
    repeated = _repeated_tags(root)

    # Leaf elements that repeat become records with one child element named after them.
    def wrap_leaves(e: ET.Element, p: tuple[str, ...]) -> None:
        for c in e:
            if not isinstance(c.tag, str):
                continue
            cp = p + (c.tag,)
            if cp in repeated and len(c) == 0 and _text(c):
                inner = ET.SubElement(c, c.tag)
                inner.text, c.text = c.text.strip(), None
            else:
                wrap_leaves(c, cp)
    wrap_leaves(root, (root.tag,))

    sources: list[LogicalSource] = []
    renames: dict[str, dict[str, str]] = {}
    taken_fields: set[str] = set()
    taken_names: set[str] = set()
    norm_path = _normalised_path(path, out_dir)

    def process(elems: list[ET.Element], tagpath: tuple[str, ...], name: str, parent: str | None) -> None:
        own: list[str] = []
        for e in elems:
            for p, _ in _xml_fields(e, tagpath, repeated):
                if p not in own:
                    own.append(p)
        # rename first step of clashing references (attribute or child element) inside this source
        clash = {p.split("/")[0] for p in own if p in taken_fields}
        rename = {}
        for first in sorted(clash):
            if first.startswith("@"):
                new = "@" + sanitize_key(f"{name}_{first[1:]}")
                for e in elems:
                    if first[1:] in e.attrib:
                        e.attrib[new[1:]] = e.attrib.pop(first[1:])
            else:
                new = sanitize_key(f"{name}_{first}")
                for e in elems:
                    for c in e:
                        if c.tag == first:
                            c.tag = new
                # keep the repeated-path table consistent for renamed children
                for rp in list(repeated):
                    if rp[:len(tagpath) + 1] == tagpath + (first,):
                        repeated.add(tagpath + (new,) + rp[len(tagpath) + 1:])
            rename[first] = new
        if rename:
            renames[name] = rename
            own = [rename.get(p.split("/")[0], p.split("/")[0]) + p[len(p.split("/")[0]):] for p in own]
        taken_fields.update(own)

        # morph-kgc reads attributes of the iterated element with e.attrib[x] and crashes when one is
        # missing; an empty value is treated as null (row skipped for that triple) instead.
        for a in [f[1:] for f in own if f.startswith("@")]:
            for e in elems:
                if a not in e.attrib:
                    e.set(a, "")

        rid = f"_{name}_rid"
        for i, e in enumerate(elems):
            pblock = e.find(f"_{parent}") if parent else None
            pid = pblock.get(f"_{parent}_rid") if pblock is not None else None
            e.set(rid, f"{pid}.{i}" if pid is not None else str(i))

        sb = _StatsBuilder()
        for e in elems[:STATS_SCAN_LIMIT]:
            for p, v in _xml_fields(e, tagpath, repeated):
                sb.add(p, v)
        links = [f"@{rid}"]
        if parent and elems:
            pblock = elems[0].find(f"_{parent}")
            if pblock is not None:
                links += _xml_block_refs(pblock, f"_{parent}/")
        sample = [dict(_xml_fields(e, tagpath, repeated)) for e in elems[:SAMPLE_RECORDS]]
        iterator = "/" + "/".join(tagpath)
        sources.append(LogicalSource(name, "xml", norm_path, iterator, own, links, len(elems), parent,
                                     sb.build(own), sample))

        # children that are sources: repeated descendants reachable through non-repeated elements
        def child_paths(e: ET.Element, p: tuple[str, ...], rel: tuple[str, ...]):
            for c in e:
                if not isinstance(c.tag, str) or c.tag.startswith("_"):
                    continue
                cp = p + (c.tag,)
                if cp in repeated:
                    yield cp, rel + (c.tag,)
                else:
                    yield from child_paths(c, cp, rel + (c.tag,))
        groups: dict[tuple[str, ...], list[tuple[ET.Element, tuple[str, ...]]]] = {}
        seen: set[tuple[int, tuple[str, ...]]] = set()
        for e in elems:
            for cp, rel in child_paths(e, tagpath, ()):
                if (id(e), rel) not in seen:
                    seen.add((id(e), rel))
                    groups.setdefault(cp, []).append((e, rel))
        for cp, owners in groups.items():
            cname = _unique_name(sanitize_key(cp[-1]), taken_names)
            children: list[ET.Element] = []
            for e, rel in owners:
                pcopy = _xml_parent_copy(e, tagpath, repeated, name)
                for c in e.findall("/".join(rel)):
                    c.insert(0, copy.deepcopy(pcopy))
                    children.append(c)
            process(children, cp, cname, name)

    root_fields = _xml_fields(root, (root.tag,), repeated)
    if root_fields:
        process([root], (root.tag,), _unique_name(sanitize_key(root.tag), taken_names), None)
    else:
        top: dict[tuple[str, ...], list[ET.Element]] = {}

        def collect(e: ET.Element, p: tuple[str, ...]) -> None:
            for c in e:
                if not isinstance(c.tag, str):
                    continue
                cp = p + (c.tag,)
                if cp in repeated:
                    top.setdefault(cp, []).append(c)
                else:
                    collect(c, cp)
        collect(root, (root.tag,))
        for cp, elems in top.items():
            process(elems, cp, _unique_name(sanitize_key(cp[-1]), taken_names), None)

    os.makedirs(os.path.dirname(norm_path) or ".", exist_ok=True)
    tree.write(norm_path, encoding="utf-8", xml_declaration=True)
    return InputProfile("xml", path, [s for s in sources if s.fields], renames)


def _xml_block_refs(block: ET.Element, prefix: str) -> list[str]:
    """References available inside an injected parent block, including nested ancestor blocks."""
    out = [f"{prefix}@{k}" for k in block.attrib]
    for c in block:
        if len(c) == 0 and not c.tag.startswith("_"):
            if _text(c):
                out.append(f"{prefix}{c.tag}")
            out += [f"{prefix}{c.tag}/@{k}" for k in c.attrib]
        else:
            out += _xml_block_refs(c, f"{prefix}{c.tag}/")
    return out


def _xml_parent_copy(e: ET.Element, tagpath, repeated, name: str) -> ET.Element:
    """<_name ...> with the parent's attributes and non-repeated content (no child sources)."""
    block = ET.Element(f"_{name}", dict(e.attrib))

    def copy_into(src: ET.Element, dst: ET.Element, p: tuple[str, ...]) -> None:
        if src is not e and src.text and src.text.strip():
            dst.text = src.text.strip()
        for c in src:
            if not isinstance(c.tag, str):
                continue
            cp = p + (c.tag,)
            if cp in repeated:
                continue
            if c.tag.startswith("_"):
                dst.append(copy.deepcopy(c))  # ancestor blocks
                continue
            nc = ET.SubElement(dst, c.tag, dict(c.attrib))
            copy_into(c, nc, cp)
    copy_into(e, block, tagpath)
    return block


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def _normalised_path(path: str, out_dir: str) -> str:
    stem, ext = os.path.splitext(os.path.basename(path))
    return os.path.join(out_dir, f"{stem}.normalised{ext}")


def profile_input(path: str, out_dir: str = "data/output/debug") -> InputProfile:
    """Profile an input file. JSON/XML also get a normalised copy written to `out_dir`."""
    fmt = detect_format(path)
    if fmt == "csv":
        return _profile_csv(path)
    if fmt == "json":
        return _profile_json(path, out_dir)
    return _profile_xml(path, out_dir)


def profile_from_dict(d: dict) -> InputProfile:
    return InputProfile(d["format"], d["original_path"], [LogicalSource(**s) for s in d["sources"]],
                        d.get("renames", {}))


def profile_from_state(state: dict) -> InputProfile | None:
    d = state.get("input_profile")
    return profile_from_dict(d) if d else None


def is_nested(state: dict) -> bool:
    """True for JSON/XML inputs (CSV keeps every legacy code path unchanged)."""
    return (state.get("input_format") or "csv") != "csv"


def structure_text(profile: InputProfile, max_fields: int = 60) -> str:
    """Compact, LLM-facing description of the sources (used instead of 'columns + sample')."""
    kind = {"json": "JSON", "xml": "XML", "csv": "CSV"}[profile.format]
    lines = [f"{kind} input '{os.path.basename(profile.original_path)}' — {len(profile.sources)} logical source(s):"]
    for s in profile.sources:
        lines.append("")
        head = f"SOURCE {s.id}: {s.records} record(s), iterator {s.iterator or '(rows)'}"
        if s.parent:
            head += f", nested in {s.parent}"
        lines.append(head)
        lines.append(f"  sources line: - {s.yarrrml_source_text()}")
        uniq = set(s.unique_fields)
        for f in s.fields[:max_fields]:
            st = s.stats.get(f, {})
            tag = ", unique" if f in uniq else ""
            pct = f"{100 * st.get('present', 0) // max(1, s.records)}%"
            ex = ", ".join(f'"{x}"' for x in st.get("examples", []))
            lines.append(f"  - $({f})  {'/'.join(st.get('types', [])) or '?'}, {pct}{tag}; e.g. {ex}")
        if len(s.fields) > max_fields:
            lines.append(f"  ... {len(s.fields) - max_fields} more field(s)")
        if s.link_fields:
            lines.append(f"  link fields (injected; use only to build IRIs/links): "
                         + ", ".join(f"$({f})" for f in s.link_fields[:20]))
    if profile.renames:
        lines.append("")
        lines.append("Renamed fields (to keep names unique across sources): "
                     + "; ".join(f"{src}: " + ", ".join(f"{a}->{b}" for a, b in r.items())
                                 for src, r in profile.renames.items()))
    return "\n".join(lines)


def schema_raw(profile: InputProfile) -> dict:
    """The `schema_info['raw']` dict used across the pipeline (CSV keys stay exactly as before)."""
    if profile.format == "csv":
        s = profile.sources[0]
        return {"columns": list(s.fields), "sample": s.sample, "unique_columns": s.unique_fields}
    return {
        "columns": profile.columns,
        "sample": {s.id: s.sample for s in profile.sources},
        "unique_columns": [f for s in profile.sources for f in s.unique_fields],
        "empty_columns": [f for s in profile.sources for f in s.fields if not s.stats.get(f, {}).get("present")],
        "link_fields": profile.link_fields,
        "input_format": profile.format,
        "structure": structure_text(profile),
    }


# --------------------------------------------------------------------------- #
# Source resolution for generated YARRRML
# --------------------------------------------------------------------------- #

_REF = re.compile(r"\$\(([^)]+)\)")


def _choose_source(profile: InputProfile, refs: list[str], hint: str) -> LogicalSource:
    best, best_score = profile.sources[0], (-1, -1, -1)
    for i, s in enumerate(profile.sources):
        own = sum(1 for r in refs if r in s.fields)
        link = sum(1 for r in refs if r in s.link_fields)
        named = 1 if hint and (s.iterator and s.iterator in hint or re.search(rf"\b{re.escape(s.id)}\b", hint)) else 0
        score = (own, named, link)
        if score > best_score:
            best, best_score = s, score
    return best


def resolve_mapping_sources(yarrrml: str, profile: InputProfile) -> tuple[str, list[str]]:
    """Rewrite every mapping's `sources:` to the canonical spec of the logical source its
    references belong to (text-level, so the rest of the YAML is untouched).

    For CSV this reproduces the old behaviour: every mapping gets `[file.csv~csv]`.
    Returns (yarrrml, notes).
    """
    lines = yarrrml.split("\n")
    try:
        m_idx = next(i for i, l in enumerate(lines) if re.match(r"^mappings\s*:", l))
    except StopIteration:
        return yarrrml, []
    # mapping headers: first indented key after "mappings:" defines the indent level
    header_re = re.compile(r"^(\s+)([^\s#\-][^:]*?)\s*:\s*$")
    indent = None
    headers: list[int] = []
    for i in range(m_idx + 1, len(lines)):
        l = lines[i]
        if l.strip() and not l.startswith((" ", "\t")):
            break
        m = header_re.match(l)
        if m and (indent is None or len(m.group(1)) == indent):
            if indent is None:
                indent = len(m.group(1))
            headers.append(i)
    if not headers:
        return yarrrml, []
    end_of_mappings = len(lines)
    for i in range(headers[-1] + 1, len(lines)):
        if lines[i].strip() and not lines[i].startswith((" ", "\t")):
            end_of_mappings = i
            break

    notes: list[str] = []
    out: list[str] = lines[:headers[0]]
    bounds = headers + [end_of_mappings]
    for h, nxt in zip(bounds[:-1], bounds[1:]):
        block = lines[h:nxt]
        name = header_re.match(block[0]).group(2).strip()
        body = block[1:]
        src_i = next((j for j, l in enumerate(body) if re.match(r"^\s*sources\s*:", l)), None)
        hint = ""
        if src_i is not None:
            s_ind = len(body[src_i]) - len(body[src_i].lstrip())
            j = src_i + 1
            while j < len(body) and (not body[j].strip() or len(body[j]) - len(body[j].lstrip()) > s_ind):
                j += 1
            hint = "\n".join(body[src_i:j])
            body = body[:src_i] + body[j:]
            key_indent = " " * s_ind
            insert_at = src_i
        else:
            first_key = next((l for l in body if l.strip()), "    s:")
            key_indent = " " * (len(first_key) - len(first_key.lstrip()))
            insert_at = 0
        refs = _REF.findall("\n".join(body))
        src = _choose_source(profile, refs, hint)
        body[insert_at:insert_at] = [f"{key_indent}sources:", f"{key_indent}  - {src.yarrrml_source_text()}"]
        if len(profile.sources) > 1:
            foreign = sorted({r for r in refs if r not in src.fields and r not in src.link_fields})
            notes.append(f"{name} -> source '{src.id}'"
                         + (f" (references not in this source: {foreign})" if foreign else ""))
        out += [block[0]] + body
    out += lines[end_of_mappings:]
    return "\n".join(out), notes


def mapping_source_ids(mappings: dict, profile: InputProfile | None) -> dict[str, str]:
    """mapping name -> logical source id, read from each mapping's (resolved) sources entry."""
    if not profile or not isinstance(mappings, dict):
        return {}
    def norm(p: str) -> str:
        return os.path.normpath(os.path.abspath(re.sub(r"~\w+$", "", p.strip())))
    out = {}
    for name, m in mappings.items():
        entries = (m or {}).get("sources") if isinstance(m, dict) else None
        if isinstance(entries, (str, dict)):
            entries = [entries]
        for entry in entries or []:
            if isinstance(entry, dict):
                entry = [entry.get("access", ""), entry.get("iterator")]
            entry = [entry] if isinstance(entry, str) else list(entry)
            path = norm(str(entry[0])) if entry else ""
            it = str(entry[1]).strip() if len(entry) > 1 and entry[1] is not None else None
            match = next((s for s in profile.sources if norm(s.path) == path and s.iterator == it), None)
            if match:
                out[name] = match.id
                break
    return out


def foreign_reference_errors(mappings: dict, profile: InputProfile | None) -> list[str]:
    """Deterministic check: a mapping may only reference fields of the source it iterates over."""
    if not profile or len(profile.sources) < 2:
        return []
    by_id = {s.id: s for s in profile.sources}
    owner = profile.source_of_field()
    errors = []
    for name, sid in mapping_source_ids(mappings, profile).items():
        src = by_id[sid]
        refs = set(_REF.findall(json.dumps(mappings.get(name), ensure_ascii=False)))
        bad = sorted(r for r in refs if r not in src.fields and r not in src.link_fields)
        if bad:
            hints = ", ".join(f"$({r}) belongs to source '{owner[r]}'" if r in owner else f"$({r}) does not exist"
                              for r in bad)
            errors.append(f"FOREIGN FIELD REFERENCE — mapping '{name}' iterates over source '{sid}' "
                          f"but references fields it cannot see: {hints}. Move those po entries to a mapping "
                          f"on the right source, or use the injected parent fields (e.g. $(_{src.parent}.<field>))."
                          if src.parent else
                          f"FOREIGN FIELD REFERENCE — mapping '{name}' iterates over source '{sid}' "
                          f"but references fields it cannot see: {hints}. Move those po entries to a mapping "
                          f"on the right source.")
    return errors


# --------------------------------------------------------------------------- #
# Nested-aware repair of generated mappings
# --------------------------------------------------------------------------- #

def _ancestors(profile: InputProfile, sid: str) -> list[str]:
    by_id = {s.id: s for s in profile.sources}
    chain, cur = [], by_id[sid].parent
    while cur and cur in by_id and cur not in chain:
        chain.append(cur)
        cur = by_id[cur].parent
    return chain


def _ancestor_ref(profile: InputProfile, ref: str, from_sid: str, to_sid: str) -> str | None:
    """Reference to field `ref` of ancestor `to_sid`, seen from records of `from_sid`."""
    chain = _ancestors(profile, from_sid)
    if to_sid not in chain:
        return None
    sep = "." if profile.format == "json" else "/"
    hops = chain[:chain.index(to_sid) + 1]
    return "".join(f"_{h}{sep}" for h in hops) + ref


def _sub_refs(value, fn):
    if isinstance(value, str):
        return _REF.sub(lambda m: f"$({fn(m.group(1))})", value)
    if isinstance(value, list):
        return [_sub_refs(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: _sub_refs(v, fn) for k, v in value.items()}
    return value


def repair_nested_references(data: dict, profile: InputProfile | None) -> list[str]:
    """Fix the two typical mistakes made when mapping nested data "as if it were flat".

    1. A mapping on a child source references a field of an ancestor directly
       ($(movie_id) inside a credits mapping) -> rewritten to the injected copy
       ($(_movies.movie_id) / $(_movie/@id)).
    2. A mapping on a parent source has po entries that only use fields of ONE descendant
       source ([dbo:genre, $(genres)] inside the Film mapping) -> the entries move to a
       generated link mapping on that descendant whose subject is the parent's IRI
       template rebuilt from the injected parent fields.  Result: the same triples a flat
       CSV mapping would produce (Film dbo:genre "Comedy" / "Mystery").

    Mutates `data` in place; returns human-readable fix descriptions.
    """
    if not profile or len(profile.sources) < 2 or not isinstance(data, dict):
        return []
    mappings = data.get("mappings")
    if not isinstance(mappings, dict):
        return []
    by_id = {s.id: s for s in profile.sources}
    owner = profile.source_of_field()
    src_of = mapping_source_ids(mappings, profile)
    fixes: list[str] = []
    new_mappings: dict[str, dict] = {}

    for name in list(mappings):
        m = mappings[name]
        sid = src_of.get(name)
        if not isinstance(m, dict) or not sid:
            continue
        src = by_id[sid]

        # (1) ancestor fields -> injected copies
        def up(ref: str, _sid=sid, _src=src) -> str:
            if ref in _src.fields or ref in _src.link_fields or ref not in owner:
                return ref
            new = _ancestor_ref(profile, ref, _sid, owner[ref])
            return new if new and new in _src.link_fields else ref
        before = json.dumps(m, sort_keys=True)
        for key in ("s", "po"):
            if key in m:
                m[key] = _sub_refs(m[key], up)
        if json.dumps(m, sort_keys=True) != before:
            fixes.append(f"{name}: parent fields rewritten to injected copies (source '{sid}')")

        # (2) entries using only one descendant's fields -> link mapping on that descendant
        moved: dict[str, list] = {}
        kept = []
        for entry in m.get("po") or []:
            refs = set(_REF.findall(json.dumps(entry)))
            foreign = {r for r in refs if r not in src.fields and r not in src.link_fields}
            targets = {owner.get(r) for r in foreign}
            tgt = next(iter(targets)) if len(targets) == 1 else None
            if foreign and tgt and sid in _ancestors(profile, tgt):
                moved.setdefault(tgt, []).append(entry)
            else:
                kept.append(entry)
        for tgt, entries in moved.items():
            tsrc = by_id[tgt]

            def down(ref: str, _tgt=tgt, _tsrc=tsrc, _sid=sid) -> str:
                if ref in _tsrc.fields or ref in _tsrc.link_fields:
                    return ref
                new = _ancestor_ref(profile, ref, _tgt, _sid) if owner.get(ref) == _sid or ref in by_id[_sid].link_fields else None
                return new if new and new in _tsrc.link_fields else ref
            subj = _sub_refs(m.get("s", ""), down)
            if set(_REF.findall(str(subj))) - set(tsrc.fields) - set(tsrc.link_fields):
                kept.extend(entries)  # parent IRI cannot be rebuilt from the child: leave for the LLM
                continue
            link_name = f"{name}_via_{tgt}"
            link = new_mappings.setdefault(link_name, {"sources": [tsrc.yarrrml_source()], "s": subj, "po": []})
            link["po"] += [_sub_refs(e, down) for e in entries]
            fixes.append(f"{name}: {len(entries)} po entr{'y' if len(entries) == 1 else 'ies'} using fields of "
                         f"nested source '{tgt}' moved to new mapping '{link_name}' (subject {subj})")
        m["po"] = kept

    mappings.update(new_mappings)
    return fixes


def nested_mapping_guide(profile: InputProfile | None) -> str:
    """LLM-facing rules for mapping nested (JSON/XML) input, with examples built from the real sources."""
    if not profile or profile.format == "csv":
        return ""
    sep = "." if profile.format == "json" else "/"
    child = next((s for s in profile.sources if s.parent and s.fields), None)
    parent = next((s for s in profile.sources if child and s.id == child.parent), None)
    if child and parent:
        pkey = (parent.unique_fields or parent.fields)[0]
        pref = f"_{parent.id}{sep}{pkey}"
        cfield = (child.unique_fields or child.fields)[0]
        example = f"""   Example — parent '{parent.id}' -> child '{child.id}':
     {parent.id.capitalize()}{child.id.capitalize()}Link:
       sources:
         - {child.yarrrml_source_text()}
       s: ex:{parent.id.capitalize()}/$({pref})
       po:
         - [ex:hasPart, ex:{child.id.capitalize()}/$({cfield})~iri]"""
        child_link = f"[ex:partOf, ex:{parent.id.capitalize()}/$({pref})~iri]"
    else:
        example, child_link, pref = "", f"[ex:partOf, ex:Parent/$(_parent{sep}id)~iri]", f"_parent{sep}id"
    return f"""### NESTED {profile.format.upper()} INPUT — HOW TO MAP IT
The input is not one table: it has the logical SOURCES described above. Each source is one kind of
record (a nested array / repeated element), iterated separately by the mapping engine.
1. Every mapping iterates over exactly ONE source: copy that source's `sources line` verbatim.
2. A mapping may only reference its own source's fields and link fields (paths are relative to the record).
3. Fields of the enclosing (parent) record are available in a child source through injected copies
   listed under "link fields", e.g. $({pref}).
4. Child -> parent link: put it in the child's mapping, e.g. {child_link}
5. Parent -> child link (subject is the parent): add a small mapping on the CHILD source whose subject is the
   parent's IRI template rebuilt from the injected parent fields (same IRI as the parent mapping produces).
{example}
6. A nested array of plain values (e.g. a list of genres) is its own source with one field; map it the same
   way (subject = parent IRI) to get one triple per value.
7. A record without a natural identifier can use its injected record id, e.g. $({(child or profile.sources[0]).link_fields[0] if (child or profile.sources[0]).link_fields else '_rid'})."""
