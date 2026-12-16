# Automap: major-revision plan

This tracks the work in response to the four reviews (initial submission, Nov 2026). The reviewers' points are grouped by concern, not by reviewer. Status values: ✅ done · 🔄 in progress · ⬜ to do · 💡 candidate.

## P0: groundwork (everything else depends on it)

| # | Item | Status | Where |
|---|---|---|---|
| 1 | Log every LLM call: node, role, model, tokens, latency, finish reason | ✅ | `config/telemetry.py`, `config/settings.get_llm()` |
| 2 | Log every validation event: layer, error category and signature, attempt; per-layer caught / fixed / unresolved; attempt-1 KG saved | ✅ | `config/telemetry.py`, `graph/workflow.py` |
| 3 | Run manifest: git, packages, models, seed, retry caps, flags, input hashes, prompt fingerprint | ✅ | `run_manifest.json` |
| – | Run dashboard | ✅ | `tools/run_dashboard.py` |
| 4 | Ablation switches, all off by default | ✅ | `config/settings.py` (`NO_*`, `SINGLE_PASS`), `main.py --disable / --single-pass` |
| 5 | Single-agent baseline: (a) single pass, (b) same validators and retries | ✅ | `agents/single_agent.py`, `PIPELINE_MODE=single_agent` |

## P1: evaluation

| # | Item | Status |
|---|---|---|
| 6 | Strict triple F1. Canonical triple F1 (match entities by key value) as the **primary metric**. False-match analysis of the normalised metric. Correct-placement column coverage. | ✅ `evaluation/kg_compare.py`, definitions in `docs/EVALUATION_METRICS.md` |
| 7 | Held-out SELECT test queries generated from the gold KG with templates (expected answers come from the gold KG), scored as query-answer P/R/F1 | ✅ `evaluation/test_queries.py` (+ optional GraphStrider secondary); IMDB set: `data/input/hofer-imdb/diamond/test_queries.json` (45 queries) |
| – | Re-score existing run folders with the new metrics | ✅ `python -m evaluation.rescore` |
| 8 | Ontology vocabulary check (`VOCAB_ERROR`) and a hallucinated-term rate | ✅ `tools/vocab_check.py`, refiner check (blocks ≤ `VOCAB_MAX_RETRIES`, switch `NO_VOCAB_CHECK`), metric `L2_vocab_*` |
| 7b | Held-out queries anchored on aligned entities (primary) + literal anchors (strict, `L5_qa_literal_f1`); test sets regenerated with identical queries | ✅ |
| 9 | Budget-matched baselines: best-of-N at the same token budget | ✅ `python -m evaluation.best_of_n` (gold-free validator selection; oracle reported as an upper bound only) |
| 10 | Credit Fraud: stratified sample of 200–1,000 rows with ≥10–20% fraud; rebuild the gold KG; fix the 10 vs 11 CQ inconsistency | ⬜ |
| 11 | IMDB on Hofer's original JSON, with Hofer-style prompting rerun on the same input | ⬜ (JSON input ✅) |
| 12 | Guidance CQs written by an LLM blinded to the gold graph (different model family), human-checked, 10 per dataset; plus matched-difficulty auto CQs | ⬜ |

## P2: scope and scale

| # | Item | Status |
|---|---|---|
| 13 | Multi-CSV input with foreign-key detection and source-qualified fields (needed for RODI and BLINKG scenario 2) | ✅ `multicsv` input format (folder / glob / list); keys + foreign keys from data; per-file coverage; `LINK KEY MISMATCH` check; multi-file evaluation. Tested offline on GTFS-Madrid-Bench (no LLM run yet) |
| 14 | Benchmarks: BLINKG (scenarios 1–2), RODI (conference scenarios), GTFS-Madrid-Bench | 🔄 **Real Madrid metro GTFS ready** (`data/input/gtfs-madrid-real/`): real CRTM data from the benchmark's seed SQL dump, the authors' independent gold mapping, gold KG (core 38k / full 390k triples), 61 held-out queries, registered as `gtfs_madrid_real_core` / `_full`. **BLINKG integrated** (`evaluation/blinkg.py`): 25 cases registered (scenario 1 CSV/JSON/XML, scenario 2 d1–d6 and complete, scenario 3); the materialised RML becomes BLINKG's mapping table and is scored with the official `blinkg.evaluate` (threshold 0.8), so results compare directly with the paper's GPT-4o / o3 / Gemini / Llama-70B / Mixtral numbers; `main.py --blinkg CASE`. No LLM runs yet. RODI ⬜ |
| 15 | Scalability grid: 10, 25, 50 and 100 columns × 3 ontology sizes; tokens, latency, failure rate | 🔄 groundwork: `tools/ontology_context.py` (compact / retrieved vocabulary when the plain text would hide most terms), metric `L2_ontoctx_recall`, ablation `ontology_context_raw` / `_compact`. GTFS retrieval recall of gold terms: 42% at 4k chars, 77% at 8k, complete at 12k. Embedding scorer = extension point (`scorer=`) |
| 16 | Noisy variants: cryptic headers, nulls, mixed date formats | ⬜ |

## P3–P4: experiments and paper

| # | Item | Status |
|---|---|---|
| 17 | Batch runs: datasets × configurations × ≥5 repeats (`run_experiment.py --configs ...`) | 🔄 runner ready |
| 18 | Analysis: mean ± std, bootstrap 95% CIs, Wilcoxon tests with Holm correction, per-layer self-correction table, cost table | ⬜ |
| 19 | Rewrite: narrow the claims, one primary metric, comparison table, limitations, response letter | ⬜ |

---

## 💡 C1: value-conditioned mappings (candidate methodological contribution)

**Problem.** Some links depend on the *value* of a field, not on the field itself. Example: a credits record has `category ∈ {actor, director, writer, composer, editor, producer, …}`, and the person should be linked with `dbo:director` only when `category = director`.

YARRRML/RML as our pipeline generates it can't express that, so every credited person gets every role.

**Evidence (2026-12-08, IMDB "Diamonds", Qwen3.5-27B):**

| Run | Configuration |
|---|---|
| `run_20261207_200505` | full pipeline |
| `run_20261208_133018` | single agent |
| `run_20261208_125913` | single agent, single pass |

- All three KGs link all 10 people with all 5 roles: 50 role triples, of which only 8 are correct.
- The gold KG has 1 director, 4 actors, 1 writer, 1 composer, 1 editor and 1 producer.
- All three score the same normalised triple F1 (0.433).
- The CQ "Who composed the music for Diamonds?" **passes**, because it returns 10 people and any non-empty answer counts.

Hofer's reference mapping solves this with JSONPath filter expressions (`involvedPeople[?(@.category=='director')]`).

**Why it matters for the revision**
- R1 says the novelty is limited. A deterministic step that no current approach has, including the LLM baselines Hofer evaluated, is a stronger contribution than the multi-agent split alone.
- R4 asks for semantic correctness, not just a successful run. This is a concrete, measurable semantic failure.
- It also shows why ASK / non-empty CQ checks and the normalised triple metric aren't enough (R1, R2, R4), which motivates items 6 and 7.

**Proposed approach (must stay dataset-agnostic)**
1. **Detect** (deterministic, from the data profile and ontology): a low-cardinality field whose values match ontology properties or classes by local name, label or a simple morphological variant (`director ↔ dbo:director`, `actor/actress ↔ dbo:starring` through labels). This yields a value → term table.
2. **Generate:**
   - JSON/XML: filtered logical sources, one per value, with a JSONPath / XPath filter iterator.
   - CSV: the same idea, as filtered normalised copies (one per value), produced the way we already produce normalised JSON. This is fully under our control. Also check whether Morph-KGC executes YARRRML `condition:` (FnO `equal`), which would avoid the copies.
3. **Validate:** a refiner check that flags a categorical field mapped as a link for all records when a value → term table exists.
4. **Feedback:** the value → term table is given to the linker, or the single-prompt generator, as a plan.

**Evaluation**
- Role precision and recall on value-conditioned links.
- Query-answer F1 on queries like "who directed X?" (item 7).
- Ablation with the step on and off.
- Run on IMDB, then on any dataset with a type/role/status field (Credit Fraud `category`, GTFS `route_type`, …).

**Open questions**
- How often does this pattern occur in BLINKG and RODI?
- How should values with no matching ontology term be handled (`cinematographer` in the IMDB data)?

---

## Re-scored results (2026-12-08, IMDB "Diamonds", new metrics)

| Run | Model / input | Legacy norm. F1 | **Canonical F1** | Link F1 | **QA F1** | Placement |
|---|---|---|---|---|---|---|
| `run_20260511_135228` (paper) | Qwen2.5-14B / CSV | 0.638 | 0.638 | 0.40 | 0.342 | 0.857 |
| `run_20260511_152816` (paper) | Mistral-Nemo / CSV | 0.381 | 0.429 | 0.00 | 0.223 | 0.571 |
| `run_20260527_123946` (paper) | DeepSeek-R1-14B / CSV | 0.638 | 0.638 | 0.42 | 0.342 | 0.857 |
| `run_20261207_194655` | Qwen3.5-27B / CSV | 0.517 | **0.383** (27 false matches: duplicate Person/Actor nodes) | 0.12 | 0.435 | 0.857 |
| `run_20261207_200505` | Qwen3.5-27B / JSON, full | 0.433 | 0.548 | 0.27 | 0.518 | 0.875 |
| `run_20261208_133018` / `…125913` | Qwen3.5-27B / JSON, single agent (± single pass) | 0.433 | 0.548 | 0.27 | 0.518 | 0.875 |

What this shows:
- **The submitted paper's numbers survive the stricter metric.** Canonical F1 equals the normalised F1 for Qwen2.5 and DeepSeek.
- **Query-answer F1 is much lower** (0.34). The KGs contain the facts but answer many questions wrongly, mainly because of the role links (C1).
- **Link F1 is the weakest component in every run.**

## Known issues (found during the revision, deliberately not changed yet)

These alter the default pipeline's behaviour, so they need a decision first.

| Issue | Effect | Mitigation in experiments |
|---|---|---|
| Auto-generated CQs never reach the generation prompts; only user `--cqs` do | With auto CQs, "CQ guidance" means only the feedback loop, so `NO_CQ_GUIDANCE` has no effect. Check how the paper describes this. | Use a fixed `--cqs` file per dataset |
| The entity and linker feedback check looks for `"CQ_ERROR"`, but the validator emits `CQ_SPARQL_ERROR` | CQ feedback still arrives through a keyword fallback, but it's framed as a column problem | — |
| A deep retry re-enters `align_schema`, which regenerates auto CQs | The question set can change partway through a run | Fixed `--cqs` |
| The CQ validator asks whether to continue at ≥70% pass and auto-accepts after 5 s | Retries depend on someone being at the keyboard. In the 2026-12-08 runs the CQ loop never ran. | `run_experiment.py` forces `CQ_CONTINUE_THRESHOLD=1.01`; set it by hand for `main.py` runs |
| The refiner's metadata auto-fix creates `<Class>Metadata` classes that aren't in the ontology (`dbo:FilmMetadata` in the paper's Qwen2.5 run) | They're counted as invented terms by `L2_vocab_*`, but exempt from blocking `VOCAB_ERROR`, which would otherwise loop | Decide whether metadata nodes should use an ontology class |
| The phantom-drop step had its own disconnected-mapping detection, unaware that identical subjects are one node | It could delete the main film mapping in nested input. **Fixed 2026-12-08**, the same way as the island check | — |
| GTFS-Madrid-Bench `scale_10` data is **synthetic**: every value is a padded code (`00000000000000000033`), including names and colours. Unrelated columns therefore share values by coincidence (`trips.service_id` ⊆ `routes.route_id`). | Use it for structure and scalability, not as the real-world dataset. Values-only foreign keys show up as "possible" | — |
| `data/input/gtfs-madrid-bench/scale_10/data/gtfs-ontology.ttl` is a Markdown page, not Turtle | The pipeline and the vocabulary check can't parse it | Download the Linked GTFS ontology (`http://vocab.gtfs.org/terms#`) as Turtle before running GTFS |
| The deterministic entity planner (`agents/ontology_entity_planner.py`) never ran: it parses Turtle but was handed the ontology scout's summary, found no `owl:Class` and always fell back to the LLM planner (all reported runs) | Planning always costs an LLM call; ambiguous single files (BLINKG 1B: ID, Name fits Person and City) are decided by the LLM | Behind the switch `DETERMINISTIC_PLANNER=1` (config `deterministic_planner`) it reads the ontology file; it now plans only classes the columns support, with the class's own prefix. Default unchanged. Its column matcher is weak (BLINKG 1D: fname/lname -> fullname, amount unmatched), so measure it on IMDB + BLINKG before any default change |
| Single-CSV agents never saw the file name (e.g. `student.csv`), the only hint for ambiguous columns | Wrong class (BLINKG 1B mapped City) | Fixed 2026-12-15: `schema_info.raw.source_file` shown to the schema, mapper and alignment agents |
| Qwen3.5-27B (Comet) intermittently returns its reasoning inside the reply (`reasoning_tokens` empty in telemetry): structured output comes back empty and the free-text parsers picked the reasoning instead of the answer, so every retry failed (BLINKG 1B, GTFS run 2026-12-15) | Runs loop on syntax errors | `config/llm_output.py`: when a leak is detected, the final answer block is extracted (last fenced/marker block, last numbered CQ list); clean replies are unchanged. Prefix, entity, relationship, single-agent, CQ generator and alignment parsers use it |
| Qwen3.5-27B (Comet) occasionally "thinks" at great length: one relationship-linker call produced 82k output tokens in 18 minutes | Latency and cost outliers | `LLM_MAX_TOKENS=32000` default cap (the largest normal call seen was about 13k); cut-off calls appear in telemetry as `finish_reason=length` |
| The 2026-12-08 runs used Qwen3.5-27B via Comet, not the paper's local 14B models | Not comparable with the paper's setting | Check `.env` before each batch; the manifest records the model |
