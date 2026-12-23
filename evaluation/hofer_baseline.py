"""
evaluation/hofer_baseline.py
============================
External baseline: the RML-generation method of Hofer et al., "Towards self-configuring Knowledge Graph
Construction Pipelines using LLMs - A Case Study with RML" (ESWC 2024), reproduced from the authors'
repository (data/kg-pipeline, kg_tests/test_final_experiment.py), run with OUR models on the same input.

Protocol (as in their do_iteration):
  1. one user message: prompt `final-rml` (kg_tests/resources/llm4rml/prompts-rml.yaml) with the target
     ontology and the input data inserted verbatim
  2. extract the markdown code block(s) (their CodeBlockExtractor regex) and add missing prefix declarations
     from their prefix map (TurtleRepair.repair_prefixes, resources/context.jsonld)
  3. while the Turtle does not parse and fewer than 2 repairs were made: prompt `final-repair` with the
     broken Turtle and the rdflib parse error, then step 2 again
  4. point every rml:source at the input file (their RML_Wrapper.replace_rml_source) and execute the mapping

Prompts, extraction regex and prefix map are read from the authors' files at run time, not copied.

Documented differences from the paper (matched-comparison choices):
  * model and temperature: the same as Automap's mapping generators (role `hofer_baseline` ->
    LLM_MODEL_YARRRML / LLM_TEMP_YARRRML), instead of GPT-4 / Claude / Gemini with provider defaults
  * engine: RMLMapper-Java as in the paper (their call: `java -jar tools/rmlmapper.jar -m <mapping> -s turtle
    -b http://mykg.org/`), v6.5.1 = the release current at their experiments (Jan 2024). Morph-KGC is NOT a
    neutral substitute: on the authors' own reference mapping it yields 33 of the 49 gold triples (JSONPath
    filters in templates, float years). Check the engine with `python -m evaluation.hofer_baseline --check-engine`
    (must reproduce the gold exactly). HOFER_ENGINE=morph-kgc only for debugging.
  * one run = one iteration (the paper: 40 runs per model with default settings; repeat with --repeat N)
  * temperature: matched to Automap (the paper used each provider's default)

Scoring: the KG goes through Automap's evaluation (canonical F1, held-out queries, ...) AND through the
authors' own RML_Evaluation.createStatistics (hofer_metrics), so it can be lined up with their paper.
"""

from __future__ import annotations

import json
import os
import re
import sys
import types

from langchain_core.messages import HumanMessage
from rdflib import Graph, Literal, URIRef

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOFER_REPO = os.getenv("HOFER_REPO", os.path.join(ROOT, "data", "kg-pipeline"))
PROMPTS_FILE = os.path.join(HOFER_REPO, "kg_tests", "resources", "llm4rml", "prompts-rml.yaml")
PREFIX_CONTEXT = os.path.join(HOFER_REPO, "resources", "context.jsonld")
HOFER_DATA = os.path.join(HOFER_REPO, "experiments", "llm4rml", "diamonds-json", "diamonds.json")
HOFER_ONTOLOGY = os.path.join(HOFER_REPO, "experiments", "llm4rml", "ontology.ttl")
HOFER_GOLD = os.path.join(HOFER_REPO, "experiments", "llm4rml", "diamonds-json", "diamonds-reference.nt")
HOFER_BASE_URI = "http://mykg.org/resource/"   # fixed by their prompt
HOFER_REFERENCE_RML = os.path.join(HOFER_REPO, "experiments", "llm4rml", "diamonds-json", "diamonds-reference.rml.ttl")
RMLMAPPER_JAR = os.getenv("RMLMAPPER_JAR", os.path.join(HOFER_REPO, "tools", "rmlmapper.jar"))
RMLMAPPER_URL = "https://github.com/RMLio/rmlmapper-java/releases/download/v6.5.1/rmlmapper-6.5.1-r371-all.jar"
MAX_REPAIRS = 2                                # `while (parsing_error and repairs < 2)`
RML_SOURCE = URIRef("http://semweb.mmlab.be/ns/rml#source")


# ── authors' prompt + helpers (loaded from their repository) ──────────────────────────────────────────

def load_prompts() -> dict:
    import yaml
    with open(PROMPTS_FILE, encoding="utf-8") as f:
        return {p["id"]: p for p in yaml.safe_load(f)}


def build_prompt(template: dict, values: dict) -> str:
    """kg_core.llm.prompt.PromptTemplate.build"""
    text = template["prompt"]
    for var in template["variables"]:
        text = text.replace("{{" + var + "}}", values[var])
    return text


def extract_codeblocks(markdown: str) -> str:
    """kg_core.utils.output_parser.CodeBlockExtractor.extract_codeblocks_from_markdown"""
    blocks = re.findall(r'```(?:\w+\n)?(.*?)```', markdown, re.DOTALL)
    code = "\n".join(blocks).strip()
    return markdown if not code else code


_PREFIX_NAME = re.compile(r"(^|\s+)([^<]\w*):")


def repair_prefixes(data: str) -> str:
    """kg_tasks.repair.rdfrepair.TurtleRepair.repair_prefixes"""
    if parse_error(data) is None:
        return data
    used, defined = set(), set()
    for line in data.split("\n"):
        target = defined if line.lower().lstrip().startswith("@prefix") else used
        for m in _PREFIX_NAME.findall(line):
            target.add(m[1])
    with open(PREFIX_CONTEXT, encoding="utf-8") as f:
        cpm = json.load(f)["@context"]
    missing = "".join(f"@prefix {p}: <{cpm[p]}> .\n" for p in used - defined if p in cpm)
    return missing + data


def parse_error(data: str) -> str | None:
    try:
        Graph().parse(data=data, format="turtle")
        return None
    except Exception as exc:  # noqa: BLE001  (the authors use str(e) of any exception)
        return str(exc)


# ── run ───────────────────────────────────────────────────────────────────────────────────────────────

def _strip_think(text: str) -> str:
    """Reasoning leaked into the reply (not in the original study, which used non-reasoning models).

    The authors' extractor joins ALL code blocks, so drafts inside leaked reasoning would be merged into
    the mapping. Automap gets the same treatment (config/llm_output.py): when a leak is detected, only the
    final answer is kept, i.e. the last code block. Clean replies are unchanged."""
    from config.llm_output import reasoning_leaked, strip_think_tags
    if not reasoning_leaked(text):
        return text
    text = strip_think_tags(text)
    blocks = re.findall(r"```(?:\w+\n)?(.*?)```", text, re.DOTALL)
    return f"```\n{blocks[-1]}```" if blocks else text


def run_hofer(data_path: str, ontology_path: str, run_dir: str) -> dict:
    """One iteration of the authors' protocol. Returns a pipeline-like result dict for evaluation."""
    from config.settings import get_llm
    os.makedirs(run_dir, exist_ok=True)
    prompts = load_prompts()
    with open(data_path, encoding="utf-8") as f:
        data = f.read()
    with open(ontology_path, encoding="utf-8") as f:
        ontology = f.read()

    llm = get_llm(role="hofer_baseline")

    calls = []

    def ask(prompt: str) -> str:
        content = llm.invoke([HumanMessage(content=prompt)]).content
        if isinstance(content, list):
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        calls.append(content)
        with open(os.path.join(run_dir, f"hofer_reply_{len(calls)}.md"), "w", encoding="utf-8") as f:
            f.write(content)   # raw reply, for auditing failures
        return _strip_think(content)

    prompt = build_prompt(prompts["final-rml"], {"TGT-ONTO": ontology, "DATA": data})
    completion = ask(prompt)
    turtle = repair_prefixes(extract_codeblocks(completion))
    error = parse_error(turtle)
    attempts = [{"step": "final-rml", "valid_rdf": error is None, "error": error}]

    repairs = 0
    while error and repairs < MAX_REPAIRS:
        completion = ask(build_prompt(prompts["final-repair"], {"DATA": turtle, "MESSAGE": error}))
        turtle = repair_prefixes(extract_codeblocks(completion))
        error = parse_error(turtle)
        repairs += 1
        attempts.append({"step": f"final-repair {repairs}", "valid_rdf": error is None, "error": error})

    with open(os.path.join(run_dir, "hofer_mapping.rml.ttl"), "w", encoding="utf-8") as f:
        f.write(turtle)

    result = {"csv_path": data_path, "ontology_path": ontology_path, "base_uri": HOFER_BASE_URI,
              "run_dir": run_dir, "yarrrml_output": "", "rdf_output": "", "retry_count": repairs,
              "hofer": {"attempts": attempts, "valid_rdf": error is None, "repairs": repairs}}
    if error:
        result["hofer"]["execution_error"] = "mapping is not valid Turtle after repairs"
        return result

    try:
        kg = execute(turtle, data_path, run_dir)
        kg_path = os.path.join(run_dir, "knowledge_graph.nt")
        kg.serialize(kg_path, format="nt", encoding="utf-8")
        result["rdf_output"] = kg_path if len(kg) else ""
        result["hofer"]["triples"] = len(kg)
        result["hofer"]["engine"] = engine_name()
        if not len(kg):
            result["hofer"]["execution_error"] = "mapping executed but produced no triples"
    except Exception as exc:  # noqa: BLE001
        result["hofer"]["execution_error"] = f"{type(exc).__name__}: {exc}"[:500]
    return result


def engine_name() -> str:
    return os.getenv("HOFER_ENGINE", "rmlmapper").strip().lower()


def execute(turtle: str, data_path: str, run_dir: str) -> Graph:
    """RML_Wrapper.replace_rml_source, then the mapping engine (RMLMapper-Java as in the paper)."""
    g = Graph().parse(data=turtle, format="turtle")
    for s, _, o in list(g.triples((None, RML_SOURCE, None))):
        g.remove((s, RML_SOURCE, o))
        g.add((s, RML_SOURCE, Literal(os.path.abspath(data_path))))
    mapping_path = os.path.join(run_dir, "temp_mapping.ttl")   # same name as Automap's executed RML
    g.serialize(mapping_path, format="turtle")
    if engine_name() == "morph-kgc":
        import morph_kgc
        return morph_kgc.materialize(f"[DataSource]\nmappings: {mapping_path}\n")
    if not os.path.exists(RMLMAPPER_JAR):
        raise FileNotFoundError(f"RMLMapper jar not found at {RMLMAPPER_JAR}. Download it with:\n"
                                f"  curl -L -o {os.path.relpath(RMLMAPPER_JAR, ROOT)} {RMLMAPPER_URL}")
    import subprocess
    proc = subprocess.run(["java", "-jar", RMLMAPPER_JAR, "-m", mapping_path, "-s", "turtle",
                           "-b", "http://mykg.org/"], capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"RMLMapper exit {proc.returncode}: {proc.stderr[-400:]}")
    return Graph().parse(data=proc.stdout, format="turtle")


def check_engine() -> bool:
    """The engine must reproduce the authors' gold KG from their own reference mapping."""
    from rdflib.compare import isomorphic
    import tempfile
    with open(HOFER_REFERENCE_RML, encoding="utf-8") as f:
        ref = f.read()
    with tempfile.TemporaryDirectory() as tmp:
        kg = execute(ref, HOFER_DATA, tmp)
    gold = Graph().parse(HOFER_GOLD)
    ok = isomorphic(kg, gold)
    print(f"engine={engine_name()}: {len(kg)} triples vs gold {len(gold)} -> "
          f"{'IDENTICAL to the gold (engine OK)' if ok else 'DIFFERENT (do not use this engine for the baseline)'}")
    return ok


# ── the authors' metric ───────────────────────────────────────────────────────────────────────────────

def hofer_metrics(kg_path: str, gold_path: str = HOFER_GOLD) -> dict:
    """kg_core.metrics.metrics.RML_Evaluation(test, reference).createStatistics(), run unchanged.

    Their module imports scikit-learn only for names it redefines (precision/recall/f1) or does not use in
    RML_Evaluation (accuracy_score), so a stand-in module is provided instead of adding the dependency."""
    if "sklearn.metrics" not in sys.modules:
        try:
            import sklearn.metrics  # noqa: F401
        except ImportError:
            stub = types.ModuleType("sklearn.metrics")
            for name in ("precision_score", "recall_score", "f1_score", "accuracy_score"):
                setattr(stub, name, lambda *a, **k: None)
            sys.modules.setdefault("sklearn", types.ModuleType("sklearn"))
            sys.modules["sklearn.metrics"] = stub
    cwd = os.getcwd()
    sys.path.insert(0, HOFER_REPO)
    try:
        os.chdir(HOFER_REPO)          # createStatistics reads kg_tests/resources/... relative to the repo
        import contextlib
        import io
        import logging
        from kg_core.metrics.metrics import RML_Evaluation
        test = Graph().parse(os.path.join(cwd, kg_path) if not os.path.isabs(kg_path) else kg_path)
        gold = Graph().parse(os.path.join(cwd, gold_path) if not os.path.isabs(gold_path) else gold_path)
        logging.getLogger("rdflib").setLevel(logging.ERROR)   # their URI-shape warnings are noise here
        with contextlib.redirect_stdout(io.StringIO()):
            return RML_Evaluation(test, gold).createStatistics()
    finally:
        os.chdir(cwd)
        sys.path.remove(HOFER_REPO)


# Paper (KGCW'24, Fig. 4-5) name -> createStatistics key, read from the metric code (the plotting code is not
# in the repository, so the relaxed-score mapping is our reading of the definitions):
#   Fig. 4 exact match : Triples=triples, Subjects=subjects, Predicates=predicates, Objects=objects
#   Fig. 5 relaxed     : Subject Relaxed=subjects_fuzzy, Literal Values EM=objects_literals,
#                        Literal Datatypes EM=predicate_datatype_range, Class Assignment=classes
# Known defect: subjects_fuzzy counts every test subject containing a reference id as TP but computes
# FN = |reference subjects| - TP, so F1 can exceed 1 (their own GPT-4 output: 1.31). Reported unchanged.
# The paper reports these F1s only over runs whose mapping produced triples; failures are counted
# separately (Fig. 3: valid Turtle after <=2 repairs; mapping generates triples / zero / engine exception).
PAPER_VIEW = {"Triples": "triples", "Subjects": "subjects", "Predicates": "predicates", "Objects": "objects",
              "Subject Relaxed": "subjects_fuzzy", "Literal Values EM": "objects_literals",
              "Literal Datatypes EM": "predicate_datatype_range", "Class Assignment": "classes"}


def flatten_hofer(stats: dict) -> dict:
    """Headline numbers from createStatistics: P/R/F1 per measure (prefixed `hofer_`)."""
    out = {}
    for key, val in stats.items():
        if isinstance(val, dict):
            for m in ("precision", "recall", "f1"):
                if isinstance(val.get(m), (int, float)):
                    out[f"hofer_{key}_{m}"] = round(float(val[m]), 4)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Hofer baseline utilities (no LLM call).")
    ap.add_argument("kg", nargs="?", help="score this KG with the authors' RML_Evaluation")
    ap.add_argument("--gold", default=HOFER_GOLD)
    ap.add_argument("--check-engine", action="store_true",
                    help="verify the engine reproduces the gold from the authors' reference mapping")
    a = ap.parse_args()
    if a.check_engine:
        sys.exit(0 if check_engine() else 1)
    if not a.kg:
        ap.error("give a KG to score, or --check-engine")
    print(json.dumps(flatten_hofer(hofer_metrics(a.kg, a.gold)), indent=2))
