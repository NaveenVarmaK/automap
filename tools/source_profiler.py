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
import glob
import json
import os
import shutil
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field

STATS_SCAN_LIMIT = 5000      # records per source used for field statistics
SAMPLE_RECORDS = 3           # sample records per source shown to the LLM
MAX_EXAMPLES = 3

FORMAT_BY_EXT = {".csv": "csv", ".tsv": "csv", ".json": "json", ".xml": "xml"}
REF_FORMULATION = {"csv": "csv", "json": "jsonpath", "xml": "xpath"}
MULTI_CSV_EXT = (".csv", ".tsv", ".txt")   # files picked up from a multi-file input (GTFS uses .txt)
FK_MIN_COVERAGE = 0.9                       # share of child values that must occur in the parent key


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
    key_candidates: list[list[str]] = field(default_factory=list)   # unique (composite) keys; multi-CSV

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
    foreign_keys: list[dict] = field(default_factory=list)  # multi-CSV: detected child -> parent key links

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
        """field -> source. With several CSV files a name can live in more than one file; use
        sources_of_field() when that matters."""
        return {f: s.id for s in self.sources for f in s.fields}

    def sources_of_field(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for s in self.sources:
            for f in s.fields:
                out.setdefault(f, []).append(s.id)
        return out

    def to_dict(self) -> dict:
        return {"format": self.format, "original_path": self.original_path,
                "renames": self.renames, "sources": [asdict(s) for s in self.sources],
                "foreign_keys": self.foreign_keys}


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


def is_multi_input(path: str) -> bool:
    """A folder, a glob pattern or a comma-separated list of files."""
    p = str(path or "").strip()
    return os.path.isdir(p) or "," in p or any(ch in p for ch in "*?[")


def input_files(path: str) -> list[str]:
    """The files of an input spec (a single file, a folder, a glob or a comma-separated list)."""
    p = str(path or "").strip()
    if os.path.isdir(p):
        files = [os.path.join(p, f) for f in sorted(os.listdir(p))
                 if f.lower().endswith(MULTI_CSV_EXT) and os.path.isfile(os.path.join(p, f))]
    elif "," in p:
        files = [x.strip() for x in p.split(",") if x.strip()]
    elif any(ch in p for ch in "*?["):
        files = sorted(glob.glob(p))
    else:
        files = [p]
    return files


def detect_format(path: str) -> str:
    if is_multi_input(path):
        files = input_files(path)
        if not files:
            raise ValueError(f"No CSV/TSV/TXT files found in '{path}'")
        bad = [f for f in files if not f.lower().endswith(MULTI_CSV_EXT)]
        if bad:
            raise ValueError(f"Multi-file input supports CSV/TSV/TXT only; got {bad}")
        return "multicsv"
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
# Several CSV files (one logical source per file)
# --------------------------------------------------------------------------- #

def _value_type(values) -> str:
    import pandas as pd
    nums = pd.to_numeric(values, errors="coerce")
    if len(values) and nums.notna().all():
        return "integer" if (nums % 1 == 0).all() else "decimal"
    return "string"


_ID_LIKE = re.compile(r"((^|_)(id|code|key|ref|no|nr|num|number)$)|(^|_)parent|(^|_)fk(_|$)|id$", re.I)
_SEQUENCE_LIKE = re.compile(r"seq|sequence|order|index|position|rank|number|nr$|no$", re.I)
_TEMPORAL_LIKE = re.compile(r"date|time|year|day|start|end", re.I)


def _key_preference(col: str) -> int:
    """Lower is better: identifier-like, then sequence-like, then date/time-like names, then the rest."""
    if _ID_LIKE.search(col):
        return 0
    if _SEQUENCE_LIKE.search(col):
        return 1
    return 2 if _TEMPORAL_LIKE.search(col) else 3


def _composite_keys(df, columns: list[str], max_cols: int = 12, max_keys: int = 2) -> list[list[str]]:
    """Unique column pairs (only searched when a file has no single-column key), preferring
    identifier-like + ordinal-like combinations such as (trip_id, stop_sequence)."""
    ordered = sorted(columns, key=lambda c: (_key_preference(c), columns.index(c)))
    cands = [c for c in ordered[:max_cols] if df[c].nunique() > 1]
    keys = []
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            if not df.duplicated(subset=[a, b]).any():
                keys.append([a, b])
                if len(keys) >= max_keys:
                    return keys
    return keys


def _singular(word: str) -> str:
    w = word.lower()
    return w[:-3] + "y" if w.endswith("ies") else w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def _fk_name_match(child_field: str, parent_key: str, parent_id: str) -> bool:
    c, k, sing = child_field.lower(), parent_key.lower(), _singular(parent_id)
    if c == k or (len(k) >= 3 and c.endswith("_" + k)):
        return True
    if k in ("id", "code", "key", "no", "nr") and c in (f"{sing}_{k}", f"{sing}{k}"):
        return True
    return False


def _trivial_values(vals: set) -> bool:
    """Small integers (flags, enums, counters) match almost anything: not evidence of a foreign key."""
    return all(v.isdigit() and int(v) < 1000 for v in vals)


def _detect_foreign_keys(sources: list[LogicalSource], valsets: dict) -> list[dict]:
    """child.field -> parent.key where (nearly) all child values occur in the parent key column.

    Parent keys: unique columns, plus the leading column of a composite key (a *grouping* key such as
    shapes.shape_id, where one shape spans many rows). Grouping keys only accept name matches.

    * name match (route_id -> route_id, routes.id <- route_id): >= FK_MIN_COVERAGE of the child's distinct values.
    * values only ("possible" foreign key): complete inclusion, non-trivial values (not small integers), an
      identifier-like child name (..._id, ...code, parent...), and no other file has a column of that exact name
      (then the name-based match decides). This finds self-references such as parent_station -> stop_id.
    """
    names_by_source = {s.id: set(s.fields) for s in sources}
    found: dict[tuple, dict] = {}
    for parent in sources:
        keys = [(k, True) for k in parent.unique_fields]
        keys += [(kc[0], False) for kc in parent.key_candidates if len(kc) > 1 and kc[0] not in parent.unique_fields]
        for pk, unique in keys:
            pvals = valsets.get((parent.id, pk)) or set()
            if not pvals:
                continue
            for child in sources:
                for f in child.fields:
                    if child.id == parent.id and f == pk:
                        continue
                    cvals = valsets.get((child.id, f)) or set()
                    if not cvals:
                        continue
                    if not unique and f in child.unique_fields:
                        continue  # a unique column "pointing" at a grouping column: the direction is reversed
                    name = _fk_name_match(f, pk, parent.id)
                    if not name:
                        # values-only guesses need a real parent key (>= 2 values), not a one-row table
                        if (not unique or len(pvals) < 2 or len(cvals) < 3 or _trivial_values(cvals)
                                or not _ID_LIKE.search(f)):
                            continue
                        if any(f in cols for sid, cols in names_by_source.items() if sid != child.id):
                            continue
                    cov = len(cvals & pvals) / len(cvals)
                    if cov < (FK_MIN_COVERAGE if name else 1.0):
                        continue
                    cand = {"child": child.id, "child_field": f, "parent": parent.id, "parent_field": pk,
                            "coverage": round(cov, 3), "name_match": name, "parent_key_unique": unique}
                    key = (child.id, f)
                    best = found.get(key)
                    rank = (name, unique, cov, -len(pvals))
                    if best is None or rank > (best["name_match"], best["parent_key_unique"], best["coverage"], -best["_n"]):
                        found[key] = {**cand, "_n": len(pvals)}
    return [{k: v for k, v in fk.items() if k != "_n"} for fk in sorted(found.values(), key=lambda d: (d["child"], d["child_field"]))]


def _profile_multi_csv(spec: str, out_dir: str, max_rows: int | None = None) -> InputProfile:
    """One logical source per CSV/TSV/TXT file, plus key candidates and detected foreign keys.

    .txt files (e.g. GTFS) are copied to <out_dir>/<name>.csv so the mapping engine reads them as CSV.
    """
    import pandas as pd
    sources: list[LogicalSource] = []
    valsets: dict[tuple, set] = {}
    taken: set[str] = set()
    skipped = []
    for path in input_files(spec):
        ext = os.path.splitext(path)[1].lower()
        sep = "\t" if ext == ".tsv" else ","
        try:
            df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, nrows=max_rows)
        except Exception as exc:
            skipped.append(f"{os.path.basename(path)} ({type(exc).__name__})")
            continue
        if df.shape[1] < 2 and ext == ".txt":
            skipped.append(f"{os.path.basename(path)} (not tabular)")
            continue
        sid = _unique_name(sanitize_key(os.path.splitext(os.path.basename(path))[0].lower()), taken)
        engine_path = path
        if ext == ".txt":
            os.makedirs(out_dir, exist_ok=True)
            engine_path = os.path.join(out_dir, f"{sid}.csv")
            shutil.copyfile(path, engine_path)
        columns = [str(c) for c in df.columns]
        stats = {}
        for c in columns:
            col = df[c].str.strip()
            non_empty = col[col != ""]
            stats[c] = asdict(FieldStats(int(len(non_empty)), int(non_empty.nunique()),
                                         [_value_type(non_empty) if len(non_empty) else "?"],
                                         [str(v)[:60] for v in non_empty.unique()[:MAX_EXAMPLES]]))
            valsets[(sid, c)] = set(non_empty.unique())
        src = LogicalSource(id=sid, format="csv", path=engine_path, iterator=None, fields=columns, link_fields=[],
                            records=len(df), stats=stats,
                            sample=df.head(SAMPLE_RECORDS).to_dict(orient="records"))
        uniq = sorted(src.unique_fields, key=lambda c: (_key_preference(c), columns.index(c)))
        src.key_candidates = [[f] for f in uniq] or _composite_keys(df, columns)
        sources.append(src)
    if not sources:
        raise ValueError(f"No readable CSV files in '{spec}' (skipped: {skipped})")
    if skipped:
        print(f"  [Schema] Skipped: {', '.join(skipped)}")
    return InputProfile("multicsv", spec, sources, foreign_keys=_detect_foreign_keys(sources, valsets))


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


def _ints_as_text(x):
    """Integers -> their exact decimal text in the normalised copy (only there; the input is untouched).

    The mapping engine reads a JSON number field that is missing in some records as floating point, so
    1952 became "1952.0" (invalid for xsd:gYear / xsd:integer). As text the value is kept verbatim; the
    mapping still assigns the datatype. Booleans and floats are left as they are."""
    if isinstance(x, dict):
        return {k: _ints_as_text(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_ints_as_text(v) for v in x]
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x)
    return x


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
        json.dump(_ints_as_text(doc), fh, ensure_ascii=False, indent=1)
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
    if fmt == "multicsv":
        return _profile_multi_csv(path, out_dir)
    if fmt == "csv":
        return _profile_csv(path)
    if fmt == "json":
        return _profile_json(path, out_dir)
    return _profile_xml(path, out_dir)


def profile_from_dict(d: dict) -> InputProfile:
    return InputProfile(d["format"], d["original_path"], [LogicalSource(**s) for s in d["sources"]],
                        d.get("renames", {}), d.get("foreign_keys", []))


def profile_from_state(state: dict) -> InputProfile | None:
    d = state.get("input_profile")
    return profile_from_dict(d) if d else None


def is_nested(state: dict) -> bool:
    """True for multi-source inputs: JSON / XML and several CSV files (a single CSV keeps every legacy
    code path unchanged)."""
    return (state.get("input_format") or "csv") != "csv"


def structure_text(profile: InputProfile, max_fields: int = 60) -> str:
    """Compact, LLM-facing description of the sources (used instead of 'columns + sample')."""
    kind = {"json": "JSON", "xml": "XML", "csv": "CSV", "multicsv": "Multi-file CSV"}[profile.format]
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
        if profile.format == "multicsv" and not s.unique_fields:
            keys = " or ".join("/".join(f"$({k})" for k in kc) for kc in s.key_candidates)
            lines.append(f"  no single-column key; unique combination: {keys or 'none found'}")
    if profile.foreign_keys:
        lines.append("")
        lines.append("FOREIGN KEYS (detected from the data: values of the left column occur in the right key column):")
        for fk in profile.foreign_keys:
            kind = "" if fk["name_match"] else ", POSSIBLE: matched by values only — use only if the names make sense"
            group = "" if fk.get("parent_key_unique", True) else f", {fk['parent']}.{fk['parent_field']} groups several rows"
            lines.append(f"  - {fk['child']}.{fk['child_field']} -> {fk['parent']}.{fk['parent_field']} "
                         f"({fk['coverage']:.0%} of values{group}{kind})")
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
        "foreign_keys": profile.foreign_keys,
        "structure": structure_text(profile),
    }


# --------------------------------------------------------------------------- #
# Source resolution for generated YARRRML
# --------------------------------------------------------------------------- #

_REF = re.compile(r"\$\(([^)]+)\)")


def _choose_source(profile: InputProfile, refs: list[str], hint: str) -> LogicalSource:
    best, best_score = profile.sources[0], (-1, -1, -1)
    multi = profile.format == "multicsv"
    for i, s in enumerate(profile.sources):
        own = sum(1 for r in refs if r in s.fields)
        link = sum(1 for r in refs if r in s.link_fields)
        if multi:
            # several CSV files share column names (route_id, id): the file the mapping names wins,
            # and a wrong reference is then reported by foreign_reference_errors instead of guessed away
            fname = os.path.splitext(os.path.basename(s.path))[0]
            named = 1 if hint and (re.search(rf"\b{re.escape(s.id)}\b", hint, re.I)
                                   or re.search(rf"\b{re.escape(fname)}\b", hint, re.I)) else 0
            score = (named, own, link)
        else:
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
    owners = profile.sources_of_field()
    errors = []
    for name, sid in mapping_source_ids(mappings, profile).items():
        src = by_id[sid]
        refs = set(_REF.findall(json.dumps(mappings.get(name), ensure_ascii=False)))
        bad = sorted(r for r in refs if r not in src.fields and r not in src.link_fields)
        if bad:
            hints = ", ".join(f"$({r}) belongs to source " + " / ".join(f"'{o}'" for o in owners[r])
                              if r in owners else f"$({r}) does not exist" for r in bad)
            errors.append(f"FOREIGN FIELD REFERENCE — mapping '{name}' iterates over source '{sid}' "
                          f"but references fields it cannot see: {hints}. Move those po entries to a mapping "
                          f"on the right source, or use the injected parent fields (e.g. $(_{src.parent}.<field>))."
                          if src.parent else
                          f"FOREIGN FIELD REFERENCE — mapping '{name}' iterates over source '{sid}' "
                          f"but references fields it cannot see: {hints}. Move those po entries to a mapping "
                          f"on the right source.")
    return errors


# --------------------------------------------------------------------------- #
# Multi-CSV link check: do cross-file links point to entities that exist?
# --------------------------------------------------------------------------- #

_TEMPLATE_VAR = re.compile(r"\$\(([^)]+)\)")


def _template_shape(t: str) -> str:
    t = str(t).strip().strip('"').replace("~iri", "")
    if ":" in t and not t.startswith(("http://", "https://")):
        t = t.split(":", 1)[1]
    return _TEMPLATE_VAR.sub("{}", t)


from functools import lru_cache as _lru_cache


@_lru_cache(maxsize=256)
def _column_values(path: str, col: str) -> frozenset:
    import pandas as pd
    try:
        sep = "\t" if path.lower().endswith(".tsv") else ","
        vals = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, usecols=[col])[col].str.strip()
        return frozenset(v for v in vals.unique() if v != "")
    except Exception:
        return frozenset()


def link_key_errors(mappings: dict, profile: InputProfile | None, min_overlap: float = 0.5) -> list[str]:
    """Multi-CSV: a link [p, ex:Route/$(x)~iri] on file A matches a mapping whose subject is ex:Route/$(y) on
    file B. Most values of A.x must occur among B.y, otherwise the links point to entities nobody creates."""
    if not profile or profile.format != "multicsv" or not isinstance(mappings, dict):
        return []
    by_id = {s.id: s for s in profile.sources}
    src_of = mapping_source_ids(mappings, profile)
    subjects: dict[str, list] = {}
    for name, m in mappings.items():
        if isinstance(m, dict) and src_of.get(name) and _TEMPLATE_VAR.search(str(m.get("s", ""))):
            subjects.setdefault(_template_shape(m["s"]), []).append(
                (name, src_of[name], _TEMPLATE_VAR.findall(str(m["s"]))))
    errors, seen = [], set()
    for name, m in mappings.items():
        sid = src_of.get(name)
        if not isinstance(m, dict) or not sid:
            continue
        for e in m.get("po") or []:
            if not (isinstance(e, list) and len(e) == 2 and isinstance(e[1], str)):
                continue
            ovars = _TEMPLATE_VAR.findall(e[1])
            targets = [t for t in subjects.get(_template_shape(e[1]), []) if ovars]
            if not targets:
                continue
            best, best_t = -1.0, None
            for tname, tsid, tvars in targets:
                if len(tvars) != len(ovars):
                    continue
                fracs = []
                for cv, tv in zip(ovars, tvars):
                    cvals = _column_values(by_id[sid].path, cv) if cv in by_id[sid].fields else frozenset()
                    tvals = _column_values(by_id[tsid].path, tv) if tv in by_id[tsid].fields else frozenset()
                    fracs.append(len(cvals & tvals) / len(cvals) if cvals else 1.0)
                frac = min(fracs) if fracs else 0.0
                if frac > best:
                    best, best_t = frac, (tname, tsid, tvars)
            if best_t is None or best >= min_overlap:
                continue
            key = (name, str(e[0]), e[1])
            if key in seen:
                continue
            seen.add(key)
            tname, tsid, tvars = best_t
            fks = [f"{fk['child']}.{fk['child_field']}" for fk in profile.foreign_keys
                   if fk["child"] == sid and fk["parent"] == tsid and fk["parent_field"] in tvars]
            errors.append(
                f"LINK KEY MISMATCH — mapping '{name}' (file {sid}) links with [{e[0]}, {e[1]}], but '{tname}' "
                f"(file {tsid}) builds those IRIs from {', '.join(f'$({v})' for v in tvars)}: only {best:.0%} of the "
                f"values match, so the links point to entities that do not exist. "
                + (f"Use the foreign-key column {' or '.join(fks)} instead." if fks else
                   "Use a column of this file whose values are the target's key values (see FOREIGN KEYS)."))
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


def _class_name(source_id: str) -> str:
    return "".join(p.capitalize() for p in _singular(source_id).split("_")) or "Entity"


def multi_csv_guide(profile: InputProfile) -> str:
    """LLM-facing rules for several CSV files, with examples built from the real files and foreign keys."""
    by_id = {s.id: s for s in profile.sources}
    fk = next((f for f in profile.foreign_keys if f["name_match"] and f["child"] != f["parent"]
               and f.get("parent_key_unique", True)),
              next((f for f in profile.foreign_keys if f["name_match"]), None))
    if fk:
        child, parent = by_id[fk["child"]], by_id[fk["parent"]]
        pcls, ccls = _class_name(parent.id), _class_name(child.id)
        ckey = "/".join(f"$({k})" for k in (child.key_candidates[0] if child.key_candidates else [child.fields[0]]))
        example = f"""   Example — {child.id}.{fk['child_field']} -> {parent.id}.{fk['parent_field']}:
     {pcls}Mapping:
       sources:
         - {parent.yarrrml_source_text()}
       s: ex:{pcls}/$({fk['parent_field']})
     {ccls}Mapping:
       sources:
         - {child.yarrrml_source_text()}
       s: ex:{ccls}/{ckey}
       po:
         - [ex:has{pcls}, ex:{pcls}/$({fk['child_field']})~iri]"""
    else:
        example = "   (no foreign keys were detected; link files only where a column clearly identifies another entity)"
    composite = next((s for s in profile.sources if not s.unique_fields and s.key_candidates), None)
    comp = (f"e.g. s: ex:{_class_name(composite.id)}/" + "/".join(f"$({k})" for k in composite.key_candidates[0])
            if composite else "e.g. s: ex:Entity/$(col_a)/$(col_b)")
    return f"""### SEVERAL CSV FILES — HOW TO MAP THEM
The input is {len(profile.sources)} CSV files (the SOURCES above), related through the FOREIGN KEYS listed.
1. Every mapping iterates over exactly ONE file: copy that file's `sources line` verbatim.
2. A mapping may only reference columns of its own file. The same column name in another file is a
   different column (e.g. a foreign key), so check which file a column belongs to.
3. Give each entity type ONE subject template built from its key column(s), and use exactly that template
   wherever the entity is referenced.
4. Link files WITHOUT joins: in the mapping on the child file, build the target IRI from the foreign-key
   column with the SAME template as the target mapping's subject. Only do this for the FOREIGN KEYS listed
   (their values are the target's key values; other columns would create links to entities that do not exist).
{example}
5. A file without a single-column key uses its unique column combination in the subject, {comp}.
6. A file that only connects two other files (a junction table) usually becomes links between those
   entities rather than a class of its own."""


def source_key_hint(s: LogicalSource) -> str:
    """How to identify one record of a source, for subject templates. Never fails: unique columns, else a unique
    column combination (multi-CSV), else the injected record id (JSON/XML), else an explicit 'no key' note."""
    if s.unique_fields:
        ordered = [kc[0] for kc in s.key_candidates if len(kc) == 1] or s.unique_fields
        return ", ".join(f"$({f})" for f in ordered[:3])
    combos = [kc for kc in s.key_candidates if len(kc) > 1]
    if combos:
        return "no single unique column — use the combination " + " or ".join(
            "/".join(f"$({k})" for k in kc) for kc in combos[:2])
    if s.link_fields:
        return f"no unique field — use $({s.link_fields[0]})"
    return "no unique column or column pair found — combine the columns that identify a record"


def nested_mapping_guide(profile: InputProfile | None) -> str:
    """LLM-facing rules for mapping nested (JSON/XML) input, with examples built from the real sources.
    Several CSV files get their own guide (multi_csv_guide)."""
    if not profile or profile.format == "csv":
        return ""
    if profile.format == "multicsv":
        return multi_csv_guide(profile)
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
