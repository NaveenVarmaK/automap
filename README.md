# Automap

**Agentic Knowledge Graph Generation**

## Overview

**Automap** is an agentic pipeline that leverages Large Language Models (LLMs) and [**LangGraph**](https://www.langchain.com/langgraph) to automate the creation of RML mappings and Knowledge Graph materialisation. The system uses a decentralised multi-agent architecture to analyse CSV schemas, scout ontologies, align schemas, generate Competency Questions (CQs), iteratively refine YARRRML mappings, and validate the final KG with both SPARQL and SHACL — all without manual intervention.

```mermaid
stateDiagram-v2
    [*] --> analyze_schema
    analyze_schema --> scout_ontology
    scout_ontology --> map_semantics
    map_semantics --> align_schema
    align_schema --> generate_cqs
    generate_cqs --> generate_yarrrml

    note right of generate_yarrrml
        Decentralised: PrefixAgent + EntityAgent (parallel)
        + RelationshipAgent (sequential)
        Prefix KV-cache reuse across retries
    end note

    generate_yarrrml --> validate_yarrrml

    state validate_yarrrml <<choice>>
    validate_yarrrml --> generate_yarrrml : Syntax Error (retries < RETRY_SYNTAX_MAX)
    validate_yarrrml --> [*] : Syntax Error (cap reached)
    validate_yarrrml --> refine_logic : No Syntax Error

    state refine_logic <<choice>>
    refine_logic --> generate_yarrrml : Logic Error (retries < RETRY_LOGIC_MAX)
    refine_logic --> [*] : Logic Error (cap reached)
    refine_logic --> generate_kg : No Logic Error

    generate_kg --> shacl_validate

    state shacl_validate <<choice>>
    shacl_validate --> generate_yarrrml : SHACL Violations (retries < RETRY_SHACL_MAX)
    shacl_validate --> sparql_validate_cqs : Conforms / --shacl not set / cap reached

    state sparql_validate_cqs <<choice>>
    sparql_validate_cqs --> generate_yarrrml : CQ Failures (retries < RETRY_CQ_MAX)
    sparql_validate_cqs --> align_schema : CQ Failures (deep retry)
    sparql_validate_cqs --> [*] : All CQs Pass / cap reached
```

### Key Features

* **Decentralised YARRRML Generation:** YARRRML generation is split across three specialised agents — `PrefixAgent`, `EntityAgent`, and `RelationshipAgent`. The prefix and entity agents run in parallel, reducing overall generation time. Prefix declarations are reused via KV-caching so the prefix block is not regenerated on every retry.
* **Competency Question (CQ) Validation:** Auto-generates CQs from the schema and ontology, or accepts user-provided CQs. CQs are validated with a plan-and-retrieve approach (RoG-style, `agents/cq_path_validator.py`): the KG's real classes and relations are introspected, the LLM only outputs a JSON relation-path plan (never SPARQL), entity mentions are linked to actual KG terms (so `1999` matches `"1999"^^xsd:gYear`), and the SPARQL is built deterministically and executed in an in-process [pyoxigraph](https://pyoxigraph.readthedocs.io/) store. Empty plans trigger one replanning round with execution feedback; concepts the KG lacks are reported as precise diagnoses to the refiner. Set `CQ_VALIDATOR=sparql` for the legacy LLM-written `ASK` queries (also used as automatic fallback when the planner fails).
* **SHACL Validation (Astrea + rdflib fallback):** Optional `--shacl` flag generates ontology-derived shapes using a three-tier strategy: (1) Astrea REST API, (2) local rdflib-based shape generation from OWL class/property declarations, (3) structural correctness shapes as a last resort. Violations trigger a targeted re-generation loop.
* **Multi-Agent Orchestration:** Specialised agents for schema analysis, ontology scouting, semantic mapping, schema alignment, CQ generation, YARRRML architecture, logic refinement, and SPARQL validation.
* **Self-Correction Loop:** Automatic syntax validation and logical refinement with up to 10 syntax retries and 6 logic retries.
* **Schema Alignment:** Detects multi-node vs. flat mapping structures; auto-injects missing columns and prevents disconnected mappings.
* **SPARQL Direct Validation:** Pass raw `ASK` queries via `--sparql` for deterministic checks (no LLM translation).
* **Base URI Control:** Override the subject namespace with `--base-uri` or the `BASE_URI` environment variable.
* **Multi-Level Evaluation:** Post-run evaluation covering pipeline success metrics, gold-standard KG comparison (precision/recall/F1), column coverage, and CQ coverage.
* **Terminal-Native Observability:** Real-time streaming of agent states, stage timings, and reasoning directly to the console.
* **Native Docker Support:** Pre-configured environment with automated compatibility patches.

---

## Pipeline Stages

| Stage | Description |
|---|---|
| **Schema Analysis** | Extracts column names, sample values, and infers data types from the input CSV. |
| **Ontology Scout** | Parses the provided ontology and identifies relevant classes, object properties, and data properties. |
| **Semantic Mapper** | Maps CSV columns to ontology concepts using LLM reasoning. |
| **Schema Alignment** | Determines flat vs. multi-node structure; plans entity subjects and cross-references. |
| **CQ Generator** | Auto-generates Competency Questions or uses user-supplied ones; saves to `cqs.txt`. |
| **YARRRML Generator** | Decentralised generation: PrefixAgent and EntityAgent run in parallel, then RelationshipAgent adds cross-mapping links. Prefix KV-cache is reused across retries. |
| **Syntax Validator** | Validates YARRRML syntax via `yatter`; retries on failure. |
| **Logic Refiner** | Checks for structural issues (disconnected mappings, missing columns, wrong datatypes); retries on failure. |
| **KG Generator** | Materialises the KG from the final YARRRML using `morph-kgc`. |
| **SHACL Validator** | (Optional, `--shacl`) Generates ontology-derived shapes via Astrea → rdflib local → structural fallback; validates the KG with pyshacl; retries on violations. |
| **SPARQL CQ Validator** | LLM plans relation paths over the introspected KG schema; entities are linked to real KG terms and the SPARQL is generated and executed deterministically (pyoxigraph). Replans once on empty results; failures carry exact diagnoses (missing concept, path break point, available relations) for the refiner. |

---

## CQ Validation: GraphStrider Plan-and-Retrieve

Competency Question validation is adapted from **GraphStrider**, a data-agnostic, RoG-style ("Reasoning on Graphs") KGQA pipeline. It replaces the earlier approach where the LLM wrote complete `ASK` queries. That approach often produced false FAILs: predicates that didn't exist (`dbo:starring`), and literals with the wrong datatype (`dbo:startYear 1999` when the KG stores `"1999"^^xsd:gYear`).

**How a CQ is validated** (`agents/cq_path_validator.py`):

1. **KG introspection** (no LLM): reads the classes and relations present in the materialised KG, with the classes each relation connects, literal datatypes and real examples. It also lists ontology terms the mapping never produced.
2. **Planning** (1 LLM call per CQ): the LLM returns only a JSON relation-path plan built from those names, never SPARQL:
   ```json
   {"parts": [{"plans": [{"constraints": [{"entity": "Diamonds", "path": ["~dbo:title", "ex:hasPerson"]}]}]}],
    "missing": []}
   ```
   - A constraint starts from a `class` (all its instances; used for generic CQs such as "a given film") or from an `entity` named in the question.
   - `rel` walks subject → object and `~rel` walks object → subject.
   - Constraints in one plan are intersected. A multi-part question ("job **and** date of birth") is split into parts, and every part must pass.
   - Concepts that no relation represents go into `missing`, which is a definite FAIL.
3. **Entity linking** (no LLM): each mention is matched against real KG terms (literals of any datatype, labels, IRI local names), first exactly, then fuzzily.
4. **Deterministic execution**: each plan becomes one SPARQL query built from the real IRIs and runs in pyoxigraph.
5. **Replanning** (optional, 1 LLM call): if a part returns nothing, the LLM is told where the path broke and which relations the start node really has.
6. **Diagnosis**: each failure carries an exact reason (missing concept, path break point, available relations), which is passed to the YARRRML refiner.

If the planner fails on a CQ, that CQ falls back to the legacy LLM-written `ASK` translator (`agents/cq_to_sparql_agent.py`). The planning prompt is saved to `<run_dir>/debug/cq_plan_prompt.txt`, and each entry in `sparql_validation.txt` shows its plan, sample answers and any relaxed example values.

| Env var | Default | Meaning |
|---|---|---|
| `CQ_VALIDATOR` | `path` | `path` = GraphStrider plan-and-retrieve, `sparql` = legacy LLM-written ASK queries |
| `CQ_VALIDATOR_FALLBACK` | `1` | Retry CQs the planner cannot handle with the legacy translator |
| `CQ_REPLAN_ROUNDS` | `1` | Extra LLM rounds with execution feedback when a plan returns nothing |
| `CQ_PLAN_MAX_PLANS` | `3` | Alternative plans per question part |
| `CQ_PLAN_MAX_HOPS` | `4` | Maximum relations per path |
| `CQ_RELAX_UNLINKED` | `1` | Example values that aren't in the data (e.g. "e.g., SC") are checked as "any value" |
| `CQ_PLAN_WORKERS` | `4` | CQs planned in parallel |
| `CQ_LINK_TOP_K` | `5` | Entity-linking candidates per mention |

---

## JSON & XML Input (nested data)

Besides CSV, the pipeline accepts **JSON** and **XML** files (`INPUT_DATA_PATH=data.json` / `data.xml`). Nested data
is not one table, so `tools/source_profiler.py` describes the input as a set of **logical sources** — one per
kind of record — and the mappings use real `~jsonpath` / `~xpath` iterators:

| Input | Logical sources | Example references |
|---|---|---|
| CSV | one source (the rows) | `$(movie_id)` |
| JSON | one per array of records, e.g. `$.movies[*]`, `$.movies[*].credits[*]` | `$(person.primaryName)` |
| XML | one per repeated element, e.g. `/movies/movie`, `/movies/movie/credit` | `$(@id)`, `$(person/primaryName)` |

**Why a normalised copy.** RML engines cannot step from a nested record up to its parent (JSONPath has no
parent axis and morph-kgc ignores XPath `../`), so a child record cannot build its parent's IRI, and nested
records with equal keys silently merge. The profiler therefore writes `<run_dir>/sources/<name>.normalised.<ext>`
(the original file is never modified) in which:

* every record gets a positional id (`_<source>_rid`), and every child record gets a copy of its parent's
  scalar fields under `_<parent>` (recursively), e.g. `$(_movies.movie_id)` (JSON) or `$(_movie/@id)` (XML);
* arrays of plain values (`"genres": ["Comedy", "Mystery"]`, repeated `<genre>` elements) become a source with
  one field, so each value yields its own triple;
* keys are sanitised and renamed when two sources would share a field name, so every field belongs to exactly
  one source; XML namespaces are stripped and missing XML attributes are emitted empty (treated as null).

**What the agents see.** Instead of "columns + sample rows", the schema, mapper, alignment, entity, relationship
and CQ-generation agents get a per-source profile (iterator, fields with type / presence / uniqueness /
examples, injected link fields) plus rules for mapping nested data. The run's profile is saved to
`<run_dir>/sources/input_profile.json`.

**Deterministic safety nets** (no LLM call):

1. **Source resolution** — every mapping's `sources:` is rewritten to the canonical spec (normalised file +
   iterator) of the source its `$(...)` references belong to.
2. **Nested repair** — a parent field used in a child mapping is rewritten to its injected copy, and a parent
   mapping's po entry that uses fields of a nested source (e.g. `[dbo:genre, $(genres)]` on the Film mapping) is
   moved to a generated link mapping on that source whose subject is the parent's IRI
   (`FilmMapping_via_genres`, subject `mykg:$(_movies.movie_id)`). The LLM can map nested data "as if it were
   flat" and still obtain the same triples a CSV mapping would.
3. **Refiner** — a `FOREIGN FIELD REFERENCE` check reports references a mapping's source cannot see, and
   missing-field auto-injection only targets mappings on the field's own source.

CSV inputs take exactly the previous code paths (same prompts, same YARRRML post-processing).
Test fixtures: `data/input/hofer-imdb/diamond/movie_data.json` / `.xml` hold the same data as `movie_data.csv`.

**Limitations.** Whole files are loaded in memory; in XML an element is recognised as a record when it repeats
under some parent (or is a direct child of a pure wrapper root), so a list that has a single entry everywhere
is read as a nested field; arrays of arrays are stored as JSON strings; XML mixed content is not supported.

---

## Observability & Debugging

While [**LangGraph**](https://www.langchain.com/langgraph) is open-source, its primary visualisation tool, [**LangSmith**](https://docs.langchain.com/oss/python/langgraph/studio), often presents limitations:

* **Tier Constraints:** Free tiers have strict trace limits and data retention periods.
* **Privacy & Latency:** Sending agent traces to a third-party cloud is not always feasible.
* **Complexity:** Setup requires API keys and external dashboard management.

### **The "Terminal-First" Approach**

To keep this project lightweight and independent, we use **Native Terminal Streaming**. The pipeline uses a custom event-loop in `main.py` to provide real-time feedback:

* **Live Stage Tracking:** See exactly which node is active along with its elapsed time.
* **Stage Timing Table:** End-of-run summary showing time and relative progress bar for each stage.
* **Logic Refinement Feedback:** The `Logic Refiner` agent prints its specific structural critique directly to your terminal.
* **Syntax Validation:** Instant PASS/FAIL status reports with error excerpts.
* **SHACL Results:** Inline violation count, shapes source (Astrea / rdflib / structural), and retry routing decisions.
* **CQ Validation:** Per-question PASS/FAIL breakdown with SPARQL retry status.

### Run telemetry and dashboard

Every run (`main.py` or `evaluation/run_experiment.py`) writes structured logs to its run folder, implemented in `config/telemetry.py`. No external service is involved.

| File | Contents |
|---|---|
| `run_manifest.json` | Git commit, branch and whether the tree was dirty (with a diff hash); package versions; model, temperature and seed per role; LM Studio model details; retry caps; env flags; sha256 of the data and ontology; the CQs; a fingerprint of the prompt files |
| `telemetry/llm_calls.jsonl` | One line per LLM call: node, role, model, prompt, completion and reasoning tokens, latency, finish reason, status. Failed calls are logged too. |
| `telemetry/node_events.jsonl` | One line per graph-node execution: generation attempt, start and end times, duration, status |
| `telemetry/validation_events.jsonl` | One line per validator verdict (syntax, logic, materialisation, SHACL, CQ): pass or fail, plus each error with a category and a stable signature |
| `telemetry/kg_first_attempt.nt` | The first KG that materialised, for comparing attempt-1 quality with the final KG |
| `run_summary.json` | Totals (wall time, LLM calls, tokens by node, role and model, p95 latency, peak GPU memory) and per-layer self-correction statistics: errors caught, fixed and unresolved, mean retries to fix, and whether the run ended with that layer still failing |

```bash
streamlit run tools/run_dashboard.py
```

The dashboard has four tabs:
* **Run:** a node timeline that shows each retry loop, plus time and tokens per node.
* **LLM calls:** every call, with filters.
* **Self-correction:** per-layer statistics, a timeline of verdicts and the errors that were never resolved.
* **Compare runs:** runs grouped by model, dataset or configuration, with mean ± std.

Runs that are still going, or that crashed, are summarised live from their JSONL logs. Set `TELEMETRY=0` to turn all of this off.

---

## Multiple CSV files (relational input)

`INPUT_DATA_PATH` can also point to several CSV files. Give a folder (it picks up every `*.csv`, `*.tsv` and `*.txt` file, so GTFS feeds work), a glob, or a comma-separated list:

```bash
INPUT_DATA_PATH=data/input/my_db/                      # folder
INPUT_DATA_PATH="data/input/my_db/*.csv"               # glob
INPUT_DATA_PATH=data/a.csv,data/b.csv                  # list
```

Each file becomes one logical source (`tools/source_profiler.py`, input format `multicsv`). The profiler also works out, from the data:

- **Keys:** each file's key, either a unique column or a unique combination such as `(trip_id, stop_sequence)`.
- **Foreign keys:**
  - *By name:* `trips.route_id → routes.route_id`. At least 90% of the child's values must occur in the parent key. Grouping keys such as `trips.shape_id → shapes.shape_id` count too.
  - *By values only:* listed as "possible". These need complete value inclusion, an identifier-like column name and non-trivial values.

The agents get the file structure, the foreign keys and a guide built from the real files. Files are linked with **shared URI templates**, not joins: the trips mapping writes `[ex:route, ex:Route/$(route_id)~iri]`, and the routes mapping's subject is `ex:Route/$(route_id)`.

The logic refiner adds two checks for multi-file input:

- **Per-file coverage:** a column counts only if a mapping on its own file references it. Missing columns are auto-injected per file.
- **`LINK KEY MISMATCH`:** a cross-file link must use values that actually occur in the target's key column, otherwise the links point to entities that don't exist. The error names the right foreign-key column.

Evaluation also works on multi-file input: entity alignment uses values from all files, placement coverage reads every file's rows, and the manifest stores a hash over all input files.

---

## Ontology context for large ontologies

Each generation agent used to cut the ontology text at a fixed size: 4,000 characters for the entity builder (1,500 on retries), 3,000 for the linker. For a large ontology the cut kept little more than the prefix list. For GTFS, 12% of its terms were visible on the first attempt and 0% on retries, so the model invented terms such as `gtfs:hasRoute`. `tools/ontology_context.py` replaces the cut text **only when it hides most of the vocabulary**:

| Situation | What the prompt gets |
|---|---|
| The text fits, or the cut text still shows ≥ 50% of the ontology's own terms | **Unchanged**: the plain text, as before |
| Otherwise | A **compact vocabulary**: one line per class or property, with its kind, `domain -> range` and a short label, built from the ontology including `owl:imports` |
| Even the compact list exceeds `ONTOLOGY_COMPACT_CHARS` (default 12k characters) | **Retrieved terms**, ranked by word overlap with the file and column names, plus the domain/range classes of the chosen properties and the properties of the chosen classes |

- **What changes and what doesn't:** IMDB and PODIO first-attempt prompts are byte-identical to before. Only the slim retry prompts change, where the old cut showed 0–28% of the terms. GTFS (171 terms) now appears complete, about 3k tokens.
- **Switches:** `ONTOLOGY_CONTEXT=raw` restores the old behaviour, and `compact` forces the new one. Both are run configurations (`ontology_context_raw` / `_compact`).
- **Logging:** every switch is logged to `<run_dir>/ontology_context.jsonl`.
- **Metric:** `L2_ontoctx_recall` reports what share of the gold mapping's vocabulary the model was shown.

Kind mismatches from the vocabulary check (an object property used with a literal, or the reverse) **block** like invented terms: once per term, up to `VOCAB_MAX_RETRIES` times. Their feedback includes a concrete fix built from the property's range, for example `[gtfs:pickupType, transport:PickupType/$(pickup_type)~iri]` for a code list. `VOCAB_KIND_BLOCKING=0` makes them advisory only.

---

## Evaluation (revised metrics)

Full definitions are in [`docs/EVALUATION_METRICS.md`](docs/EVALUATION_METRICS.md).

**Primary metrics:**
- **Canonical triple F1** (`L2_canon_f1`): generated entities are aligned one-to-one to gold entities by the source key values in their IRIs, then triples are compared. It's also reported by triple kind: type, literal and link.
- **Query-answer F1** (`L5_qa_f1`): held-out SELECT queries generated from the gold KG, never shown to the pipeline.

**Secondary metrics and diagnostics:** strict triple F1, the legacy normalised F1 together with an analysis of its false matches, correct-placement column coverage, datatype agreement and invalid literal forms. The CQ pass rate is the pipeline's internal feedback signal and is not used as an evaluation metric.

```bash
# once per dataset: generate and freeze the held-out test set
python -m evaluation.test_queries generate --gold <gold.nt> --out <dataset>/test_queries.json

# evaluate a run (Level 5 is added when --test-queries is given)
python main.py --eval 1 2 3 --gold <gold.nt> --test-queries <dataset>/test_queries.json

# re-score existing run folders with the current metrics
python -m evaluation.rescore --runs data/output/run_A data/output/run_B --gold <gold.nt> \
    --test-queries <dataset>/test_queries.json [--source <input file>]
```

For a secondary, LLM-based check, `python -m evaluation.test_queries score ... --graphstrider` answers the same questions with GraphStrider on the gold KG and on the generated KG, then compares the answers.

---

## Experiments: Ablations and Single-Agent Baseline

These switches exist only to produce the comparison runs for the paper. **All of them are off by default**: `python main.py` always runs the full multi-agent pipeline, unchanged. The active configuration is recorded in every run's `run_manifest.json` under `experiment_config`.

| Switch (CLI / env) | Effect |
|---|---|
| `--mode single-agent` / `PIPELINE_MODE=single_agent` | **Baseline:** one prompt (`agents/single_agent.py`) writes the whole YARRRML from the deterministic data profile, the ontology context and the CQs. There are no schema, mapper or alignment agents and no sub-agents. Validators, feedback, retry caps, deterministic repairs and the one-shot examples are the same as in the full pipeline. |
| `--single-pass` / `SINGLE_PASS=1` | One generation and no retries. A mapping that fails the logic check is still materialised and evaluated; a syntax failure ends the run. |
| `--disable schema-alignment` / `NO_SCHEMA_ALIGNMENT=1` | Skips the entity plan. The relationship linker runs only if more than one entity mapping exists. |
| `--disable cq-guidance` / `NO_CQ_GUIDANCE=1` | The generation prompts do not see the CQs. |
| `--disable cq-feedback` / `NO_CQ_FEEDBACK=1` | CQs are still validated and reported, but a failure never triggers a retry. |
| `--disable logic-refiner` / `NO_LOGIC_REFINER=1` | A syntax-valid mapping goes straight to KG generation. |
| `--disable deep-retry` / `NO_DEEP_RETRY=1` | CQ retries never re-enter schema alignment. |
| `--disable subagents` / `NO_SUBAGENTS=1` | One prompt replaces the prefix, entity and linker sub-agents. It still receives the planning agents' outputs. |
| `--disable vocab-check` / `NO_VOCAB_CHECK=1` | Skips the ontology vocabulary check (`VOCAB_ERROR` for invented or misused ontology terms). |

Batch runs use named configurations (`EXPERIMENT_CONFIGS` in `evaluation/run_experiment.py`). For a fair comparison, set a fixed `cqs` file per dataset in `DATASETS`, so every configuration sees the same questions:

```bash
python -m evaluation.run_experiment --levels 1 2 3 --repeat 5 \
    --configs full single_agent single_agent_single_pass no_cq_guidance no_logic_refiner
```

In the dashboard, open **Compare runs** and choose *Group repeated runs by → config* to get mean ± std per configuration.

**Budget-matched baseline (best-of-N).** A baseline configuration is run repeatedly until it has used the same tokens as the full pipeline. The best candidate is picked using only the pipeline's own validators, never the gold KG:

```bash
python -m evaluation.best_of_n --dataset imdb_diamonds_json --llm <name> --base-config single_agent_single_pass \
    --budget-from-runs "data/experiments/imdb_diamonds_json__<name>__full__*"   # or --budget-tokens N
```

Results go to `data/experiments/best_of_n__*.json` and `best_of_n_log.csv`. Both report the selected candidate, the mean over candidates, and the oracle best, which is only an upper bound because it uses the gold.

**Non-interactive CQ loop.** By default the CQ validator stops to ask whether to keep retrying once at least 70% of CQs pass, and it auto-accepts after 5 s. `run_experiment.py` therefore sets `CQ_CONTINUE_THRESHOLD=1.01` for every configuration, so a CQ failure always triggers a retry, up to `RETRY_CQ_MAX`. When you compare runs started by hand with `main.py`, set the same value in every run, for example `CQ_CONTINUE_THRESHOLD=1.01 uv run python main.py ...`. Otherwise the result depends on whether someone pressed a key.

---

## BLINKG benchmark

[BLINKG](https://github.com/citiususc/blinkg) (Castedo et al., TGDK 2026) is a benchmark for LLM-based KG construction. It comes in three scenarios: eight atomic cases (1A–1H, with CSV, JSON and XML inputs), GTFS (d1–d6) and public procurement (ePO, XML). BLINKG scores a **mapping table**, one row per mapped property, against its gold tables, so Automap's results compare directly with the published LLM results.

`evaluation/blinkg.py` turns the RML that was actually materialised into that table, deterministically. Per row it records the data reference, property, class, related class, subject template, join, datatype, language and function. The gold is used only for its column names and for scoring.

Setup (once): clone the repository to `data/input/blinkg-main`, then create its scorer environment. The scorer uses sentence-transformers/torch, which stay out of the pipeline's venv:

```bash
cd data/input/blinkg-main && uv venv .blinkg && VIRTUAL_ENV=.blinkg uv pip install torch -e .
```

Run and score:

```bash
python main.py --blinkg scenario2_d1                     # one case: inputs, ontology+SKOS, base URI set for you
python main.py --blinkg blinkg_s1_1A_json --eval 1 2 3   # scenario 1 also has a gold KG -> canonical F1
python -m evaluation.run_experiment --levels 1 --dataset "blinkg_s1_*" --repeat 3
python -m evaluation.blinkg score data/output/run_<id> --case scenario2_d1   # re-score a run
python -m evaluation.blinkg list
```

Results go to `blinkg_table.md` and `blinkg_metrics.json` in the run folder: precision, recall and F1 per column at threshold 0.8, plus `blinkg_f1_mean`.

## Revision experiments: one batch, one analysis

```bash
bash scripts/run_revision_batch.sh pilot     # one run of each kind of input: check before the real batch
bash scripts/run_revision_batch.sh final     # main, hofer, ablations, cqsets, blinkg, noisy, scalability
uv run python -m evaluation.analyze_revision --since <first run of the final batch>
```

The batch runs in stages, and each stage can be run on its own (`bash scripts/run_revision_batch.sh noisy`). Repeats are set per stage (`REPEAT_MAIN=5`, `REPEAT_ABL=3`, ...), and each repeat uses its own seed. Dataset groups: `--dataset suite:main|blinkg|noisy|scalability|pilot`. Guidance questions: `--cq-set blinded|original|auto`.

The analysis reports, per dataset and configuration:
- success rate and the primary metrics, with failed runs counted as 0, as mean ± std with bootstrap confidence intervals;
- cost and self-correction;
- CQ pass rate by question type;
- permutation tests against `full`, Holm-corrected.

Output: `report.md` and `tables.tex` in `data/experiments/analysis_<time>/`.

Input generators: `scripts/prepare_credit_fraud.py`, `scripts/make_noisy_variants.py`, `scripts/make_scalability_grid.py`, `scripts/make_cq_prompts.py` + `scripts/register_cq_sets.py` (blinded guidance questions).

## Installation & Setup

This project uses `uv` for fast Python dependency management and `docker` for containerised execution.

### 1. Local Environment Setup

Ensure you have [uv](https://github.com/astral-sh/uv) installed.

```bash
# Sync dependencies
uv sync

# Activate the virtual environment
source .venv/bin/activate  

# Apply essential Morph-KGC compatibility patches
# NOTE: This script is currently optimised for Linux.
bash scripts/patch_morph_kgc.sh

# Set up your environment variables
cp .env.example .env  # Edit with your LLM API keys and file paths
```

### 2. Environment Variables

Copy `.env.example` to `.env` and fill in your values. All variables are optional unless marked **required**.

#### Provider & connection

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | LLM backend — `lm_studio` or `comet` | `lm_studio` |
| `LM_STUDIO_URL` | Base URL of your LM Studio server | `http://localhost:1234/v1` |
| `LANGSMITH_API_KEY` | LangSmith tracing key (optional) | — |

#### Model selection

| Variable | Description | Default |
|---|---|---|
| `LLM_MODEL_DEFAULT` | **Single knob** — model used by all agents unless overridden | `qwen2.5-coder-14b-instruct` |
| `LLM_MODEL_SCHEMA` | Override for schema analysis agent | `LLM_MODEL_DEFAULT` |
| `LLM_MODEL_MAPPER` | Override for semantic mapper agent | `LLM_MODEL_DEFAULT` |
| `LLM_MODEL_ALIGNMENT` | Override for schema alignment agent | `LLM_MODEL_DEFAULT` |
| `LLM_MODEL_YARRRML` | Override for prefix / entity / relationship agents | `LLM_MODEL_DEFAULT` |
| `LLM_MODEL_CQ` | Override for CQ generator & SPARQL translator | `LLM_MODEL_DEFAULT` |
| `LLM_MODEL_REFINER` | Override for logic refiner | `LLM_MODEL_DEFAULT` |

> **Tip:** To run a hybrid model configuration (e.g. DeepSeek for schema reasoning + Qwen for YARRRML generation), simply uncomment and set the relevant `LLM_MODEL_*` lines in your `.env` — no code changes needed.

#### Temperature & timeout

| Variable | Description | Default |
|---|---|---|
| `LLM_TEMP_SCHEMA` | Sampling temperature for schema agent | `0.3` |
| `LLM_TEMP_MAPPER` | Sampling temperature for mapper agent | `0.3` |
| `LLM_TEMP_ALIGNMENT` | Sampling temperature for alignment agent | `0.2` |
| `LLM_TEMP_YARRRML` | Sampling temperature for YARRRML agents | `0.3` |
| `LLM_TEMP_CQ` | Sampling temperature for CQ/SPARQL agent | `0.2` |
| `LLM_TEMP_REFINER` | Sampling temperature for refiner | `0.2` |
| `LLM_TIMEOUT` | Global request timeout in seconds (`0` = use per-role defaults) | `0` |

#### Input / output

| Variable | Description | Default |
|---|---|---|
| `INPUT_DATA_PATH` | Path to the input data file: `.csv`, `.tsv`, `.json` or `.xml` (format detected from the extension). Takes precedence over `INPUT_CSV_PATH` | — |
| `INPUT_CSV_PATH` | **Required** unless `INPUT_DATA_PATH` is set. Path to the input CSV file (kept for compatibility; JSON/XML paths work too) | — |
| `INPUT_ONTOLOGY_PATH` | **Required.** Path to the input ontology (Turtle) | — |
| `BASE_URI` | Base namespace for all generated subject URIs | `http://mykg.org/resource/` |

### 3. Execution

```bash
# Basic run
uv run python main.py

# Run with SHACL validation (ontology-derived shapes: Astrea → rdflib → structural)
uv run python main.py --shacl

# Custom subject URI namespace
uv run python main.py --base-uri http://mykg.org/resource/

# User-provided Competency Questions
uv run python main.py --cqs "Which films exist?" "Who directed each film?"

# CQs from a file (one per line)
uv run python main.py --cqs @my_cqs.txt

# Direct SPARQL ASK validation (no LLM translation)
uv run python main.py --sparql "ASK { ?s a <http://dbpedia.org/ontology/Film> }"

# Full evaluation (all levels) with gold KG comparison
uv run python main.py --eval 1 2 3 --gold data/gold/my_gold.nt


# Combined: SHACL + user CQs + evaluation
uv run python main.py --shacl --cqs @cqs.txt --eval 1 2 3
```

### 4. Running via Docker (Recommended)

```bash
# Default run (reads INPUT_CSV_PATH / INPUT_ONTOLOGY_PATH from .env)
docker-compose up --build

# Pass extra CLI flags via the docker-compose `command:` key in docker-compose.yml:
#   command: ["--shacl", "--sparql", "--eval", "1", "2", "3"]

# Or inline with docker run:
docker run --rm --env-file .env -v $(pwd)/data:/app/data llm-agents_rml --shacl
```

The Dockerfile uses an `ENTRYPOINT` so any arguments appended to `docker run` or set in `docker-compose.yml` under `command:` are forwarded directly to `main.py`. Python 3.12 / Pandas 2.0 / NumPy 2.0 compatibility patches for `morph-kgc` are applied automatically at build time.

---

## Evaluation Levels

Run post-pipeline evaluation with `--eval`:

| Level | Description |
|---|---|
| **1** | Pipeline success metrics: YARRRML produced, syntactically valid, translatable, KG materialised, retry count, triple count, latency. |
| **2** | Gold-standard KG comparison: normalised triple match (precision/recall/F1), schema-level predicate/class comparison, hallucinated vs. missing predicates. |
| **3** | Column coverage: YARRRML template references vs. literal value match in the first CSV row. |
| **4** | CQ/SPARQL validation coverage (always included when CQs are present). |

```bash
# Level 1 only
uv run python main.py --eval 1

# All levels with a gold KG
uv run python main.py --eval 1 2 3 --gold data/gold/bikeshare_gold.nt
```

Metrics are saved as `eval_metrics.json` in the run directory.

---

## SHACL Validation

When `--shacl` is passed, the pipeline generates SHACL shapes using a three-tier strategy (dataset-agnostic — no hard-coded rules):

| Tier | Source | Shapes generated |
|---|---|---|
| **1. Astrea** | Remote REST API (`https://astrea.linkeddata.es`) | Full OWL-to-SHACL derivation |
| **2. rdflib local** | Ontology file parsed locally | NodeShapes per class; IRI constraints for object properties; Literal constraints for datatype properties |
| **3. Structural fallback** | Built-in | Subjects of `rdf:type` must be IRIs; objects of `rdf:type` must be IRIs |

All tiers use `inference="none"` in pyshacl to prevent RDFS-inferred false positives (typed literals being flagged as IRI violations).

## Decentralised YARRRML Generation

Previously, the entire YARRRML document was produced by a single monolithic agent. The architecture has been refactored into three specialised sub-agents:

| Agent | Responsibility | Execution |
|---|---|---|
| **PrefixAgent** | Declares the `prefixes:` block | Parallel with EntityAgent |
| **EntityAgent** | Generates `mappings:` with data properties | Parallel with PrefixAgent |
| **RelationshipAgent** | Adds object-property PO entries (cross-mapping links) | Sequential, after assembly |

**Prefix KV-caching:** On retry iterations, the prefix block is reused from the previous attempt (unless the entity plan introduces new namespaces), avoiding redundant token generation for an unchanged prefix set.

**Base URI enforcement:** When `--base-uri` is set, the coordinator rewrites both subject (`s:`) URI templates *and* IRI object templates in `po:` entries (e.g. `dbo:Person/$(person_id)~iri` → `mykg:Person/$(person_id)~iri`) so the generated KG's entity URIs consistently reflect the user's own namespace across all triples.

---

## CQ Validation with SPARQL and Pyoxigraph

### Why Competency Questions?

A CSV schema alone does not determine a unique KG — the same columns can be mapped dozens of valid ways. Automap resolves this under-determination through **Competency Questions (CQs)**: natural-language questions that articulate what the KG *must be able to answer*. CQs serve a dual role:

1. **Generative bias (pre-materialisation):** CQs are injected directly into the `EntityAgent` prompt as hard constraints — *"The mapping MUST produce a KG that can answer ALL of these Competency Questions"* — steering the generator toward the entity types, predicates, and join structures the intended use-case actually requires, before any triple is materialised.
2. **Semantic validation target (post-materialisation):** CQs are translated to SPARQL `ASK` queries and executed against the real KG to verify that the bias was effective. Failures feed structured diagnostic context back to the YARRRML generator for targeted re-generation.

When the user does not provide CQs (via `--cqs`), the `generate_cqs` node auto-generates them from the CSV schema and ontology, ensuring every pipeline run is guided and validated **semantically**, not just syntactically.

### Validation flow

1. CQs are generated automatically from the schema and ontology (or supplied by the user via `--cqs`).
2. Each CQ is translated to a SPARQL `ASK` query by a dedicated LLM agent, grounded with actual classes and predicates probed from the materialised KG.
3. Queries are executed against an **in-process [pyoxigraph](https://pyoxigraph.readthedocs.io/) store** — no external SPARQL endpoint, no localhost port, no credentials required.
4. Failed CQs trigger structured feedback to the YARRRML generator, identifying which triple patterns are absent from the KG.

---

## Post-Install Patches (Compatibility Note)

The upstream dependency `morph-kgc` requires specific patches to support Python 3.12, Pandas 2.0+, and Numpy 2.0+.

> [!IMPORTANT]
> **Platform Support:** The `scripts/patch_morph_kgc.sh` script is currently **Linux-only**.
> * **macOS Users:** You may need to install `gnu-sed` or manually adjust the `sed -i` commands in the script.
> * **Windows Users:** Please use the **Docker** installation or manually apply the changes listed below in your site-packages.

| File | Issue | Fix |
|---|---|---|
| `mapping_partitioner.py` | `value_counts()` index access | `.value_counts()[0]` → `.value_counts().iloc[0]` |
| `utils.py` | `np.NaN` alias removal | `np.NaN` → `np.nan` |

---

## Repository Structure

```
automap/
├── main.py                          # Entry-point: CLI argument parsing, pipeline invocation,
│                                    #   real-time stage streaming, evaluation dispatch
│
├── agents/                          # All LLM agent logic
│   ├── schema_agent.py              #   Extracts column names, sample values, and inferred types from CSV
│   ├── mapper_agent.py              #   Maps CSV columns → ontology classes/properties (semantic mapper)
│   ├── schema_alignment_agent.py    #   Decides flat vs. multi-node structure; plans entity subjects
│   ├── ontology_entity_planner.py   #   Intermediate entity plan used by the alignment agent
│   ├── cq_generator_agent.py        #   Auto-generates Competency Questions from schema + ontology
│   ├── cq_to_sparql_agent.py        #   Translates CQs → SPARQL ASK queries (grounded on live KG probe)
│   ├── prefix_agent.py              #   Generates the YARRRML `prefixes:` block (runs in parallel)
│   ├── entity_agent.py              #   Generates the `mappings:` block with data properties (runs in parallel)
│   ├── relationship_agent.py        #   Adds object-property PO entries / cross-mapping joins (sequential)
│   ├── yarrrml_coordinator.py       #   Orchestrates Prefix + Entity (parallel) → Relationship (sequential)
│   └── refiner_agent.py             #   Structural logic checker: disconnected mappings, missing columns,
│                                    #   wrong datatypes, phantom mappings; auto-fixes where possible
│
├── graph/                           # LangGraph workflow definitions
│   ├── workflow.py                  #   StateGraph topology: node wiring + all routing functions
│   │                                #   (retry caps read from RETRY_* env vars via config/settings.py)
│   └── nodes.py                     #   All node implementations: schema, ontology, mapper, alignment,
│                                    #   CQ generation, YARRRML generation, syntax validation, logic
│                                    #   refinement, KG generation, SHACL validation, SPARQL CQ validation
│
├── config/                          # Shared configuration
│   ├── settings.py                  #   LLM factory (get_llm / get_llm_with_retry), per-role model &
│   │                                #   temperature resolution, retry limit constants (RETRY_*_MAX)
│   ├── structured_output.py         #   Pydantic schemas for structured LLM outputs (MappingsOutput, etc.)
│   ├── yarrrml_examples.py          #   Few-shot YARRRML examples injected into agent prompts
│   └── prefixes.py                  #   Curated ontology prefix registry (dbo, schema, foaf, …)
│
├── data/                            # Data layer
│   ├── checkpoints.py               #   AgentState TypedDict: all pipeline state fields
│   ├── input/                       #   Input datasets (CSV files + Turtle ontologies)
│   │   └── <dataset>/
│   │       ├── data.csv
│   │       └── ontology.ttl
│   ├── gold/                        #   Gold-standard KGs for Level 2 evaluation (N-Triples)
│   └── output/                      #   Timestamped run directories (auto-created)
│       └── run_YYYYMMDD_HHMMSS/
│           ├── final_mapping.yaml   #     Final accepted YARRRML mapping
│           ├── knowledge_graph.nt   #     Materialised KG (N-Triples)
│           ├── cqs.txt              #     Competency Questions used in this run
│           ├── sparql_validation.txt#     CQ validation report (human-readable)
│           ├── sparql_validation.json#    CQ validation report (machine-readable)
│           ├── shacl_shapes.ttl     #     SHACL shapes used (only when --shacl)
│           ├── shacl_report.txt     #     SHACL validation report (only when --shacl)
│           ├── eval_metrics.json    #     Evaluation metrics (only when --eval)
│           └── debug/               #     Per-attempt YARRRML snapshots (attempt_1.yaml, …)
│
├── evaluation/                      # Multi-level post-run evaluation framework
│   ├── metrics.py                   #   Computes L1–L4 metrics (triple match, F1, column coverage, CQ %)
│   ├── run_experiment.py            #   Batch experiment runner (multiple CSV inputs, aggregated results)
│   └── analyze_results.py           #   Aggregates and prints experiment result tables
│
├── validation_hofer-et-al/          # Reproducibility benchmark (Hofer et al. comparison)
│   ├── compare_my_pipeline.py       #   Side-by-side F1 comparison against the GPT-4 reference pipeline
│   ├── README.md           #   Step-by-step reproduction guide + expected output
│   └── target/                      #   Comparison output artefacts (comparison_results.json)
│
├── tools/                           # Developer utilities (not part of the core pipeline)
│   └── rml_tools.py                 #   Helpers for RML/YARRRML inspection and debugging
│
├── scripts/
│   └── patch_morph_kgc.sh           # Applies Python 3.12 / Pandas 2.0 / NumPy 2.0 compatibility
│                                    #   patches to the morph-kgc site-packages (Linux only)
│
├── Dockerfile                       # Multi-stage Docker image (Python 3.12, patches applied at build)
├── docker-compose.yml               # Compose file — mounts ./data, passes .env, forwards CLI args
├── pyproject.toml                   # Project metadata and uv/pip dependencies
├── uv.lock                          # Locked dependency manifest (uv)
├── langgraph.json                   # LangGraph Studio configuration
├── .env.example                     # Environment variable template (copy to .env)
└── .gitignore
```

---

## Research & Citations

If you use this tool in an academic context, please cite:

**Morph-KGC**

* Arenas-Guerrero, J., et al. (2024). *An RML-FNML module for Python user-defined functions in Morph-KGC*. SoftwareX.
* Arenas-Guerrero, J., et al. (2024). *Morph-KGC: Scalable knowledge graph materialisation with mapping partitions*. Semantic Web.

**Yatter**

* Iglesias-Molina, A., et al. (2023). *Human-Friendly RDF Graph Construction: Which One Do You Chose?*. ICWE.

**Astrea**

* Cimmino, A., et al. (2020). *Astrea: Automatic Generation of SHACL Shapes from Ontologies*. ESWC.

---

## Acknowledgments

### Funding

This work has received funding from the **PIONERA** project (*Enhancing interoperability in data spaces through artificial intelligence*), a project funded in the context of the call for Technological Products and Services for Data Spaces of the **Ministry for Digital Transformation and Public Administration** within the framework of the **PRTR** funded by the **European Union (NextGenerationEU)**.

<img width="1961" height="169" alt="image" src="https://github.com/user-attachments/assets/75442c2f-fe94-4247-88fd-2566cdae867b" />

## Contributors

**Naveen Varma KALIDINDI** - naveen.kalidindi@upm.es

*Universidad Politécnica de Madrid (UPM)*
