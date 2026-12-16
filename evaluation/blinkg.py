"""
evaluation/blinkg.py
====================
BLINKG benchmark (Castedo et al., TGDK 2026) support: run the pipeline on BLINKG cases and score the result
with BLINKG's own metric, so numbers are directly comparable with the published LLM results.

BLINKG scores a *mapping table*, not a KG: one row per mapped property with the columns
Data Reference | Ontology Property | Entity Class | Rel. Entity Class | Subject Generation | Join | Datatype |
Function Name | Function Output (each case uses a subset). Automap writes YARRRML -> RML, so
`rml_to_table` translates the RML that was actually materialised into that table, deterministically:

  * one row per predicate-object map (rdf:type rows are folded into "Entity Class", as in the gold)
  * Data Reference  "<file> <column>" (XML: "<file> <absolute path>", with the document's own namespace
                    prefixes restored); several references -> "concat(<file> a, <file> b)"; constants -> "-"
  * Entity Class / Ontology Property   CURIEs using the ontology's own prefixes (full IRI otherwise)
  * Rel. Entity Class  class of the mapping an object IRI points to: parentTriplesMap, or the mapping whose
                    subject template the object template shares (Automap's template links); "-" otherwise.
                    The ontology is NOT consulted (no inference beyond what the mapping states).
  * Join            "<child file> c = <parent file> p" (" and " between conditions), for both link kinds
  * Datatype        rr:datatype; a plain literal is xsd:string and a language-tagged one xsd:langString
                    (RDF 1.1 definitions); IRI objects "-"
  * Language Annotations "@<tag>" from rr:language
  * Function Name   local name of the executed function (FnO); Function Output "-" (a free-text
                    description in the gold, which a mapping does not contain)

The gold table is used only for its header names (the official scorer compares columns by name) and for
scoring. Scoring runs `blinkg.evaluate` (similarity threshold 0.8, as in the paper) in BLINKG's own
environment (sentence-transformers / torch), kept out of the pipeline's venv:

    cd data/input/blinkg-main && uv venv .blinkg && VIRTUAL_ENV=.blinkg uv pip install torch -e .
    (or set BLINKG_PYTHON to any python with `blinkg` installed)

CLI
    python -m evaluation.blinkg list
    python -m evaluation.blinkg table  <run_dir> --case scenario2_d1     # write blinkg_table.md
    python -m evaluation.blinkg score  <run_dir> --case scenario2_d1     # table + official metric
    python -m evaluation.run_experiment --dataset blinkg_s2_d1 ...       # run + score (see DATASETS)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from urllib.parse import unquote

from rdflib import RDF, Graph, Literal, URIRef
from rdflib.namespace import Namespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLINKG_REPO = os.getenv("BLINKG_REPO", os.path.join(ROOT, "data", "input", "blinkg-main"))
SCENARIOS = os.path.join(BLINKG_REPO, "src", "blinkg", "scenarios")
PREPARED = os.path.join(ROOT, "data", "input", "blinkg")
BASE_URI = "http://example.org/"        # every BLINKG gold subject template lives under it

RR = Namespace("http://www.w3.org/ns/r2rml#")
RML = Namespace("http://semweb.mmlab.be/ns/rml#")
XSD = "http://www.w3.org/2001/XMLSchema#"

# per scenario: ontology / skos file names and input format (mirrors blinkg/test_cases/_loader.py)
_SCENARIO = {
    "scenario1": ("ontology.ttl", None, "csv"),
    "scenario2": ("ontology_{c}.ttl", "skos_{c}.ttl", "csv"),
    "scenario3": ("ontology.ttl", "skos.ttl", "xml"),
}


# ──────────────────────────────────────────────────────────────────────────────
# Cases and dataset configs
# ──────────────────────────────────────────────────────────────────────────────

def list_cases() -> list[str]:
    out = []
    for scen in sorted(_SCENARIO):
        for d in sorted(glob.glob(os.path.join(SCENARIOS, scen, "*", "expected_table.md"))):
            out.append(f"{scen}_{os.path.basename(os.path.dirname(d))}")
    return out


def case_dir(case: str) -> str:
    scen, sub = case.split("_", 1)
    return os.path.join(SCENARIOS, scen, sub)


def input_files(case: str, fmt: str | None = None) -> list[str]:
    scen = case.split("_", 1)[0]
    fmt = fmt or _SCENARIO[scen][2]
    return sorted(glob.glob(os.path.join(case_dir(case), f"*.{fmt}")))


def merged_ontology(case: str) -> str:
    """Ontology + SKOS file of a case merged into one Turtle file (the pipeline reads one ontology)."""
    scen, sub = case.split("_", 1)
    onto, skos, _ = _SCENARIO[scen]
    files = [os.path.join(case_dir(case), onto.format(c=sub))]
    if skos and os.path.exists(os.path.join(case_dir(case), skos.format(c=sub))):
        files.append(os.path.join(case_dir(case), skos.format(c=sub)))
    if len(files) == 1:
        return files[0]
    out = os.path.join(PREPARED, case, "ontology_merged.ttl")
    if not os.path.exists(out) or os.path.getmtime(out) < max(os.path.getmtime(f) for f in files):
        g = Graph()
        for f in files:
            g.parse(f, format="turtle")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        g.serialize(out, format="turtle")
    return out


def dataset_config(case: str, fmt: str | None = None) -> dict:
    """A run_experiment.py dataset entry for one BLINKG case (fmt: csv | json | xml, scenario 1 only)."""
    files = input_files(case, fmt)
    if not files:
        raise FileNotFoundError(f"no {fmt or 'default'} input for BLINKG case {case}")
    if len(files) > 1 and fmt in ("json", "xml"):
        raise ValueError(f"{case}: {len(files)} {fmt} files; multi-file input is CSV only")
    cfg = {
        "csv_path": ",".join(os.path.relpath(f, ROOT) for f in files) if len(files) > 1
        else os.path.relpath(files[0], ROOT),
        "ontology_path": os.path.relpath(merged_ontology(case), ROOT),
        "base_uri": BASE_URI,
        "blinkg_case": case,
    }
    gold_graph = os.path.join(case_dir(case), "expected-graph.nt")   # scenario 1 only
    if os.path.exists(gold_graph):
        cfg["gold_kg_path"] = os.path.relpath(gold_graph, ROOT)
    return cfg


def dataset_registry() -> dict[str, dict]:
    """blinkg_s1_1A, blinkg_s1_1A_json, ..., blinkg_s2_d1, ..., blinkg_s3_1 (only if the repo is present)."""
    reg = {}
    if not os.path.isdir(SCENARIOS):
        return reg
    for case in list_cases():
        scen, sub = case.split("_", 1)
        name = f"blinkg_s{scen[-1]}_{sub}"
        try:
            reg[name] = _LazyConfig(case, None)
            if scen == "scenario1":
                for fmt in ("json", "xml"):
                    if len(input_files(case, fmt)) == 1:
                        reg[f"{name}_{fmt}"] = _LazyConfig(case, fmt)
        except Exception:
            continue
    return reg


class _LazyConfig(dict):
    """Builds the config (and the merged ontology) only when a run actually uses the dataset."""

    def __init__(self, case: str, fmt: str | None):
        super().__init__()
        self._args = (case, fmt)

    def _load(self):
        if not dict.__len__(self):
            self.update(dataset_config(*self._args))

    def __getitem__(self, k):
        self._load()
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        self._load()
        return dict.get(self, k, default)

    def __contains__(self, k):
        self._load()
        return dict.__contains__(self, k)

    def items(self):
        self._load()
        return dict.items(self)

    def keys(self):
        self._load()
        return dict.keys(self)


# ──────────────────────────────────────────────────────────────────────────────
# RML -> BLINKG table
# ──────────────────────────────────────────────────────────────────────────────

def gold_header(case: str) -> list[str]:
    with open(os.path.join(case_dir(case), "expected_table.md"), encoding="utf-8") as f:
        first = f.readline()
    return [c.strip() for c in first.strip().strip("|").split("|")]


_COLUMN_KIND = [  # same detection idea as blinkg.evaluate._field_patterns
    ("lang", r"language"),
    ("rel_class", r"rel(ated)?\.?\s*entity"),
    ("ref", r"data\s*reference|csv\s*column|xml\s*path|\bpath\b"),
    ("prop", r"ontology\s*property"),
    ("class", r"entity\s*class"),
    ("subject", r"subject|template"),
    ("join", r"join"),
    ("datatype", r"data\s*type|datatype"),
    ("fn_name", r"function\s*name"),
    ("fn_out", r"function\s*output"),
]


def _column_kind(header: str) -> str | None:
    for kind, pat in _COLUMN_KIND:
        if re.search(pat, header, re.I):
            return kind
    return None


class _Curie:
    def __init__(self, ontology_path: str | None):
        self.ns: list[tuple[str, str]] = []
        if ontology_path and os.path.exists(ontology_path):
            g = Graph()
            g.parse(ontology_path, format="turtle")
            self.ns = sorted(((p, str(n)) for p, n in g.namespaces() if p), key=lambda x: -len(x[1]))
        self.ns.append(("xsd", XSD))

    def __call__(self, iri) -> str:
        s = str(iri)
        for p, n in self.ns:
            if s.startswith(n) and re.fullmatch(r"[\w.-]+", s[len(n):] or "-"):
                return f"{p}:{s[len(n):]}"
        return s


def _xml_qualifier(xml_path: str):
    """localname -> prefix:localname as written in the original document (namespaces are stripped in
    Automap's normalised copy). Standard library only."""
    import xml.etree.ElementTree as ET
    try:
        uri_to_prefix: dict[str, str] = {}
        for _, (prefix, uri) in ET.iterparse(xml_path, events=("start-ns",)):
            uri_to_prefix.setdefault(uri, prefix)
        root = ET.parse(xml_path).getroot()
    except (OSError, ET.ParseError):
        return lambda step: step
    q: dict[str, str] = {}
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if el.tag.startswith("{"):
            uri, local = el.tag[1:].split("}", 1)
            prefix = uri_to_prefix.get(uri, "")
            q.setdefault(local, f"{prefix}:{local}" if prefix else local)
        else:
            q.setdefault(el.tag, el.tag)
    return lambda step: q.get(step, step) if step and not step.startswith(("@", "_")) else step


def _original_file(source: str, inputs: list[str]) -> str:
    """Basename of the original input behind an RML source (normalised copies -> original file)."""
    base = os.path.basename(source)
    base = re.sub(r"\.normalised(\.\w+)$", r"\1", base)
    for f in inputs:
        if os.path.basename(f).lower() == base.lower():
            return os.path.basename(f)
    return base


_PLACEHOLDER = re.compile(r"(?<!\\)\{([^}]+)\}")


def _template_shape(t: str) -> str:
    return _PLACEHOLDER.sub("{}", t)


def rml_to_table(rml_path: str, inputs: list[str], header: list[str],
                 ontology_path: str | None = None) -> list[dict]:
    g = Graph()
    g.parse(rml_path, format="turtle")
    curie = _Curie(ontology_path)
    qualifiers = {os.path.basename(f): _xml_qualifier(f) for f in inputs if f.lower().endswith(".xml")}

    maps = {}
    for tm in set(g.subjects(RML.logicalSource, None)):
        ls = g.value(tm, RML.logicalSource)
        source = str(g.value(ls, RML.source) or "")
        file = _original_file(source, inputs)
        iterator = str(g.value(ls, RML.iterator) or "")
        sm = g.value(tm, RR.subjectMap)
        template = str(g.value(sm, RR.template) or g.value(sm, RML.reference) or g.value(sm, RR.constant) or "")
        classes = [str(c) for c in g.objects(sm, RR["class"])]
        for pom in g.objects(tm, RR.predicateObjectMap):
            preds = [g.value(pm, RR.constant) for pm in g.objects(pom, RR.predicateMap)] + \
                    list(g.objects(pom, RR.predicate))
            if RDF.type in preds:
                for om in g.objects(pom, RR.objectMap):
                    c = g.value(om, RR.constant)
                    if c is not None:
                        classes.append(str(c))
                for c in g.objects(pom, RR.object):
                    classes.append(str(c))
        maps[tm] = {"file": file, "iterator": iterator, "template": template, "classes": classes,
                    "xml": file.lower().endswith(".xml")}

    def ref(m: dict, r: str) -> str:
        if m["xml"]:
            q = qualifiers.get(m["file"], lambda s: s)
            path = r if r.startswith("/") else m["iterator"].rstrip("/") + "/" + r
            path = "/".join(q(s) for s in path.split("/"))
            return f"{m['file']} {path}"
        return f"{m['file']} {r}"

    def refs_of(m: dict, refs: list[str]) -> str:
        refs = [r for r in refs if r]
        if not refs:
            return "-"
        cells = [ref(m, r) for r in refs]
        return cells[0] if len(cells) == 1 else f"concat({', '.join(cells)})"

    shape_to_map = {}
    for tm, m in sorted(maps.items(), key=lambda x: not x[1]["classes"]):  # typed mappings first
        if m["template"]:
            shape_to_map.setdefault(_template_shape(m["template"]), tm)

    # A mapping that only adds links to entities another mapping defines (same subject template, other
    # file; Automap's multi-file pattern) describes that mapping's entities: same class, and its rows are
    # joined to that file on the subject side too.
    subject_join = {}
    for tm, m in maps.items():
        owner = shape_to_map.get(_template_shape(m["template"])) if m["template"] else None
        if owner is None or owner == tm or m["classes"]:
            continue
        o = maps[owner]
        m["classes"] = list(o["classes"])
        mine, theirs = _PLACEHOLDER.findall(m["template"]), _PLACEHOLDER.findall(o["template"])
        if o["file"] != m["file"] and len(mine) == len(theirs):
            subject_join[tm] = [f"{ref(m, a)} = {ref(o, b)}" for a, b in zip(mine, theirs)]

    rows = []
    for tm, m in maps.items():
        entity_class = ", ".join(curie(c) for c in dict.fromkeys(m["classes"])) or "-"
        for pom in g.objects(tm, RR.predicateObjectMap):
            preds = [g.value(pm, RR.constant) for pm in g.objects(pom, RR.predicateMap)] + \
                    list(g.objects(pom, RR.predicate))
            preds = [p for p in preds if p is not None and p != RDF.type]
            if not preds:
                continue
            for om in list(g.objects(pom, RR.objectMap)) + [None]:
                if om is None:
                    continue
                row = {"prop": ", ".join(curie(p) for p in preds), "class": entity_class,
                       "subject": m["template"] or "-", "ref": "-", "rel_class": "-", "join": "-",
                       "datatype": "-", "lang": "-", "fn_name": "-", "fn_out": "-"}
                parent = g.value(om, RR.parentTriplesMap)
                reference = g.value(om, RML.reference)
                template = g.value(om, RR.template)
                constant = g.value(om, RR.constant)
                term_type = g.value(om, RR.termType)
                function = g.value(om, URIRef("http://semweb.mmlab.be/ns/fnml#functionValue"))
                is_iri = term_type == RR.IRI or parent is not None

                if parent is not None:
                    pm_ = maps.get(parent, {"file": "?", "classes": [], "xml": False, "iterator": ""})
                    row["rel_class"] = ", ".join(curie(c) for c in dict.fromkeys(pm_["classes"])) or "-"
                    conds = [(str(g.value(jc, RR.child)), str(g.value(jc, RR.parent)))
                             for jc in g.objects(om, RR.joinCondition)]
                    if conds:
                        row["join"] = " and ".join(f"{ref(m, c)} = {ref(pm_, p)}" for c, p in conds)
                        row["ref"] = refs_of(m, [c for c, _ in conds])
                    else:  # same logical source: the parent's subject template over this row
                        row["ref"] = refs_of(m, _PLACEHOLDER.findall(pm_.get("template", "")))
                elif template is not None:
                    t = str(template)
                    cols = _PLACEHOLDER.findall(t)
                    row["ref"] = refs_of(m, cols)
                    if is_iri:
                        target = shape_to_map.get(_template_shape(t))
                        if target is not None:
                            tgt = maps[target]
                            row["rel_class"] = ", ".join(curie(c) for c in dict.fromkeys(tgt["classes"])) or "-"
                            pcols = _PLACEHOLDER.findall(tgt["template"])
                            if len(pcols) == len(cols):
                                row["join"] = " and ".join(f"{ref(m, c)} = {ref(tgt, p)}"
                                                           for c, p in zip(cols, pcols))
                elif reference is not None:
                    row["ref"] = refs_of(m, [str(reference)])
                elif function is not None:
                    fn, params = None, []
                    for fpom in g.objects(function, RR.predicateObjectMap):
                        fpreds = [str(g.value(x, RR.constant)) for x in g.objects(fpom, RR.predicateMap)] + \
                                 [str(x) for x in g.objects(fpom, RR.predicate)]
                        for fom in g.objects(fpom, RR.objectMap):
                            if any(p.endswith(("executes", "function")) for p in fpreds):
                                fn = g.value(fom, RR.constant)
                            elif g.value(fom, RML.reference) is not None:
                                params.append(str(g.value(fom, RML.reference)))
                    row["fn_name"] = re.split(r"[#/:]", str(fn))[-1] if fn else "-"
                    row["ref"] = refs_of(m, params)
                elif constant is not None:
                    is_iri = not isinstance(constant, Literal)
                    if is_iri:
                        target = next((t for t, mm in maps.items() if mm["template"] == str(constant)), None)
                        if target is not None:
                            row["rel_class"] = ", ".join(curie(c) for c in maps[target]["classes"]) or "-"

                if row["join"] != "-" and subject_join.get(tm):
                    row["join"] = " and ".join(subject_join[tm] + [row["join"]])

                lang = g.value(om, RR.language)
                if lang is not None:
                    row["lang"] = f"@{lang}"
                if not is_iri:
                    dt = g.value(om, RR.datatype)
                    row["datatype"] = curie(dt) if dt is not None else \
                        ("xsd:langString" if lang is not None else "xsd:string")
                rows.append(row)

    rows.sort(key=lambda r: (r["subject"], r["ref"] == "-", r["prop"]))
    kinds = [_column_kind(h) for h in header]
    return [{h: (r.get(k, "-") if k else "-") for h, k in zip(header, kinds)} for r in rows]


def to_markdown(rows: list[dict], header: list[str]) -> str:
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ") or "-"
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(cell(r[h]) for h in header) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def run_inputs(run_dir: str, case: str | None = None) -> tuple[list[str], str | None]:
    """Input files and ontology of a run (from its manifest), for re-scoring."""
    try:
        with open(os.path.join(run_dir, "run_manifest.json")) as f:
            man = json.load(f)
        inputs = man.get("inputs", {}) or {}
        data = inputs.get("data_path") or inputs.get("csv_path") or ""
        onto = inputs.get("ontology_path")
    except (OSError, ValueError):
        data, onto = "", None
    files = [os.path.join(ROOT, p) if not os.path.isabs(p) else p for p in str(data).split(",") if p]
    if not files and case:
        files = input_files(case)
    if not onto and case:
        onto = merged_ontology(case)
    return files, onto


def write_table(run_dir: str, case: str) -> str:
    rml = os.path.join(run_dir, "temp_mapping.ttl")
    if not os.path.exists(rml):
        raise FileNotFoundError(f"{rml} not found (the run produced no RML)")
    files, onto = run_inputs(run_dir, case)
    header = gold_header(case)
    rows = rml_to_table(rml, files, header, onto)
    out = os.path.join(run_dir, "blinkg_table.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(to_markdown(rows, header))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Official scoring (in BLINKG's own environment)
# ──────────────────────────────────────────────────────────────────────────────

_SCORER = r"""
import json, sys, io, contextlib
from blinkg import evaluate, load_test_case
from blinkg.test_cases._utils import parse_md_table
case, pred_path, thr = sys.argv[1], sys.argv[2], float(sys.argv[3])
tc = load_test_case(case)
with open(pred_path, encoding="utf-8") as f:
    pred = parse_md_table(f.read())
log = io.StringIO()
with contextlib.redirect_stdout(log):
    m = evaluate(pred, tc.ground_truth, tc.ontology, threshold=thr)
print(json.dumps({"metrics": m, "n_pred": len(pred), "n_gold": len(tc.ground_truth)}))
"""


def blinkg_python() -> str | None:
    p = os.getenv("BLINKG_PYTHON") or os.path.join(BLINKG_REPO, ".blinkg", "bin", "python")
    return p if os.path.exists(p) else None


def score_table(table_md: str, case: str, threshold: float = 0.8) -> dict:
    py = blinkg_python()
    if not py:
        raise RuntimeError("BLINKG scorer environment not found. Create it with:\n"
                           f"  cd {os.path.relpath(BLINKG_REPO)} && uv venv .blinkg && "
                           "VIRTUAL_ENV=.blinkg uv pip install torch -e .\n"
                           "or set BLINKG_PYTHON to a python that has `blinkg` installed.")
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
    proc = subprocess.run([py, "-c", _SCORER, case, os.path.abspath(table_md), str(threshold)],
                          capture_output=True, text=True, env=env, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"BLINKG scorer failed:\n{proc.stderr[-2000:]}")
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    return out


def _column_f1(st: dict):
    """F1 of one column; a column the gold fills but the prediction leaves empty (precision undefined,
    recall 0) counts as 0, not as missing. None only when neither side has values."""
    f1 = st.get("f1")
    if isinstance(f1, (int, float)):
        return f1
    return 0.0 if (st.get("FN") or 0) > 0 or (st.get("FP") or 0) > 0 else None


def summarize(scored: dict, case: str) -> dict:
    """Flat metrics: per column F1 (BLINKG names) + the unweighted mean over the gold's columns."""
    m = scored["metrics"]
    header = gold_header(case)
    flat = {"blinkg_case": case, "blinkg_rows_pred": scored["n_pred"], "blinkg_rows_gold": scored["n_gold"]}
    f1s = []
    for col in header:
        st = m.get(col) or {}
        key = re.sub(r"[^a-z0-9]+", "_", col.lower()).strip("_")
        for k in ("precision", "recall"):
            v = st.get(k)
            flat[f"blinkg_{k}_{key}"] = round(v, 4) if isinstance(v, (int, float)) else None
        f1 = _column_f1(st)
        flat[f"blinkg_f1_{key}"] = round(f1, 4) if f1 is not None else None
        if f1 is not None:
            f1s.append(f1)
    flat["blinkg_f1_mean"] = round(sum(f1s) / len(f1s), 4) if f1s else None
    return flat


def score_run(run_dir: str, case: str, threshold: float = 0.8) -> dict:
    table = write_table(run_dir, case)
    scored = score_table(table, case, threshold)
    flat = summarize(scored, case)
    with open(os.path.join(run_dir, "blinkg_metrics.json"), "w") as f:
        json.dump({"summary": flat, "per_column": scored["metrics"], "threshold": threshold}, f, indent=2)
    return flat


def print_summary(flat: dict) -> None:
    print(f"\n  BLINKG {flat['blinkg_case']}: {flat['blinkg_rows_pred']} predicted rows vs "
          f"{flat['blinkg_rows_gold']} gold rows")
    for k, v in flat.items():
        if k.startswith("blinkg_f1_") and k != "blinkg_f1_mean":
            col = k[len("blinkg_f1_"):]
            p, r = flat.get(f"blinkg_precision_{col}"), flat.get(f"blinkg_recall_{col}")
            print(f"    {col:22s} P={p}  R={r}  F1={v}")
    print(f"    {'mean F1 (columns)':22s} {flat['blinkg_f1_mean']}")


_KIND_LABEL = {"ref": "Data Ref", "prop": "Property", "class": "Class", "rel_class": "Rel. Class",
               "subject": "Subject", "join": "Join", "datatype": "Datatype", "lang": "Language",
               "fn_name": "Fn Name", "fn_out": "Fn Output"}


def published(scenario: int, variant: str = "clean") -> dict[str, dict[str, float]]:
    """BLINKG paper results: model -> column kind -> F1 (mean over the scenario's cases, threshold 0.8).
    variant: clean (post-processed LLM tables) | no_clean (raw LLM output)."""
    import csv
    path = os.path.join(BLINKG_REPO, "evaluation", f"scenario{scenario}_{variant}", "mean_column_f_80.csv")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            model = row.pop(next(iter(row)))
            out[model] = {_column_kind(k): float(v) for k, v in row.items() if v not in ("", None) and _column_kind(k)}
    return out


def compare(run_dirs: list[str], variant: str = "clean") -> None:
    """Automap (mean over the given runs' cases) next to the published LLM results, per scenario."""
    by_scen: dict[int, list[dict]] = {}
    for d in run_dirs:
        p = os.path.join(d, "blinkg_metrics.json")
        if not os.path.exists(p):
            print(f"  [skip] {d}: no blinkg_metrics.json")
            continue
        with open(p) as f:
            doc = json.load(f)
        case = doc["summary"]["blinkg_case"]
        kinds = {_column_kind(c): _column_f1(st) for c, st in doc["per_column"].items()
                 if _column_kind(c) and c in gold_header(case)}
        by_scen.setdefault(int(case.split("_")[0][-1]), []).append(kinds)
    for scen, runs in sorted(by_scen.items()):
        pub = published(scen, variant)
        cols = [k for k in _KIND_LABEL if any(k in r for r in runs)]
        ours = {}
        for k in cols:
            vals = [r[k] for r in runs if isinstance(r.get(k), (int, float))]
            ours[k] = sum(vals) / len(vals) if vals else None
        print(f"\n  Scenario {scen}: per-column F1 (threshold 0.8); Automap = mean over {len(runs)} run(s); "
              f"published = BLINKG paper, {variant} tables")
        print("  " + f"{'':12s}" + "".join(f"{_KIND_LABEL[k]:>11s}" for k in cols) + f"{'mean':>8s}")
        for name, row in [("Automap", ours)] + sorted(pub.items()):
            vals = [row.get(k) for k in cols]
            nums = [v for v in vals if isinstance(v, (int, float))]
            print("  " + f"{name:12s}" + "".join(f"{v:>11.3f}" if isinstance(v, (int, float)) else f"{'-':>11s}"
                                              for v in vals) + f"{sum(nums) / len(nums) if nums else 0:>8.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="BLINKG benchmark: list cases, convert a run to a table, score it.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for name in ("table", "score"):
        p = sub.add_parser(name)
        p.add_argument("run_dir")
        p.add_argument("--case", required=True, help="e.g. scenario1_1A, scenario2_d1, scenario3_1")
        p.add_argument("--threshold", type=float, default=0.8)
    p = sub.add_parser("compare", help="Automap runs vs the BLINKG paper's published LLM results")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--variant", choices=["clean", "no_clean"], default="clean")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        return compare(a.run_dirs, a.variant)
    if a.cmd == "list":
        for name, cfg in dataset_registry().items():
            print(f"  {name:22s} {cfg._args[0]}{' (' + cfg._args[1] + ')' if cfg._args[1] else ''}")
    elif a.cmd == "table":
        print(write_table(a.run_dir, a.case))
    else:
        print_summary(score_run(a.run_dir, a.case, a.threshold))


if __name__ == "__main__":
    sys.exit(main())
