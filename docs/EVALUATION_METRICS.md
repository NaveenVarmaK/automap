# Evaluation metrics

These are the definitions used in the revised paper. The code is in `evaluation/metrics.py`, `evaluation/kg_compare.py` and `evaluation/test_queries.py`.

**Primary metrics:**
1. **Canonical triple F1** (`L2_canon_f1`): are the right facts present?
2. **Query-answer F1** (`L5_qa_f1`): does the KG give correct answers to held-out queries?

Everything else is secondary or diagnostic. The CQ pass rate (Level 4) is an internal feedback signal, not an evaluation metric: the CQs guide generation, so scoring with them would be circular.

## Notation

- $G$ is the generated KG and $R$ is the gold (reference) KG, both sets of RDF triples.
- **Entities:** IRIs in subject position, plus object IRIs (other than `rdf:type` objects) that start with the KG's entity base.
- **Entity base:** the longest common prefix of a KG's subject IRIs, cut after its last `/` or `#`.
- **Canonical lexical form:** `canon(x)` strips whitespace and normalises numerals (`2020.0` = `2020` = `+2020`). Everything else is compared verbatim and case-sensitively.
- P, R and F1 are computed on sets: $P=|A\cap B|/|A|$, $R=|A\cap B|/|B|$, $F_1=2PR/(P+R)$, and 0 when a denominator is 0.

---

## Level 2: triple-level comparison

### 2.1 Strict triple F1 (`L2_strict_*`)

Exact RDF-term equality. The only transformation is that the entity base of $G$ is replaced by the entity base of $R$ in every IRI. Literals must match in lexical form, datatype and language tag. Following RDF 1.1, plain literals and `xsd:string` literals are treated as equal.

This is Hofer et al.'s `tripleScore()` with the base namespace aligned. Hofer's version requires the base `http://mykg.org/resource/`, which is why exact match was 0 for every system in the original submission. It stays strict because entity path conventions (`/Film/tt…` vs `/tt…`) still count as different terms.

### 2.2 Canonical triple F1 (`L2_canon_*`): PRIMARY

**Step 1: entity keys.** For each entity IRI, take the path segments after the entity base, URL-decoded and split on `/` and `#`.
- The **key** is the tuple of segments whose canonical form equals a value that occurs in the source data (any cell or field of the input CSV / JSON / XML).
- A segment that joins several values with a separator is split into those values, trying every separator position (`-`, `_`, `.`, `:`, `~`, `+`, `,`, `;`, `|`), because values can contain separators themselves. For example, `4_I12-005_…_4__5___-par_4_102-00:03:04` becomes (trip_id, stop_id, arrival_time). Otherwise, a segment like `Person_123` is split on `_` and its parts are tested.
- Template words (`Film`, `resource`) are not data values, so they drop out.
- If no segment matches, the last segment is used and `L2_align_keys_from_data` is set to false.
- `L2_align_gen_keyed_rate` and `L2_align_gold_keyed_rate` report the share of entities whose IRI carries a source value. Below 0.5, `L2_align_warning` explains that the IRIs look like row numbers, hashes or constants. Entities then can't be aligned by key, so a low canonical score reflects IRI design, not mapping semantics.

**Step 2: one-to-one alignment.** A generated entity $g$ and a gold entity $r$ are candidates when their key token sets are equal, or one contains the other. Candidate pairs are ranked by:
1. exact key equality
2. key Jaccard similarity
3. number of shared `rdf:type`s
4. number of shared (predicate, canonical literal) pairs

Pairs are then taken greedily, and every entity can be used at most once.

**Second, record-level pass:** two mappings can identify the same record with different but equally valid keys. For example, a GTFS stop time can be keyed by (trip_id, stop_sequence) or by (trip_id, stop_id, arrival_time). For entities still unaligned, the key values are looked up in the source data. If both a generated and a gold entity's key values occur together in **exactly one source row** (same file), and the two share an `rdf:type` (when both are typed), they denote the same record and are aligned. The number of such pairs is reported as `L2_align_record_aligned`. **This one-to-one constraint is the fix:** two distinct generated entities can never be merged onto the same gold entity, which the legacy metric and Hofer's `subjects_fuzzy()` both allow.

**Step 3: canonical triples.** Every triple $(s,p,o)$ becomes $(\hat s, p, \hat o)$:
- entities are replaced by their aligned gold entity. Unaligned generated entities stay distinct and can't match anything.
- non-entity IRIs (classes, IRI-valued data) are kept exactly.
- literals become $canon(o)$; datatypes are ignored here and reported in 2.4.

- **Value IRIs** are IRIs minted from a data value that the graph never describes, i.e. never uses as a subject. Code lists are the typical case: `…/metro/PickupType/0` in one KG, `…/resource/PickupType/0` in the gold. They become `("value-iri", value)` and are compared by their data value only. The predicate of the triple already says what the value is, while the namespace and the code-list name are arbitrary choices, just like an entity's base. Real URLs whose last segment isn't a data value (`http://www.crtm.es`) are still compared exactly. The query-answer scorer (5.2) uses the same rule.

Predicates are always compared exactly.

**Step 4:** P, R and F1 are computed on the two sets of canonical triples.

Each result is also broken down by triple kind: `type` (`rdf:type`), `literal` and `link` (entity-to-entity). Link F1 is where semantic linking errors show up. In the IMDB example below, every credited person gets every role, and link precision is 0.16.

Alignment statistics are reported as `L2_align_*`: entities aligned, the aligned rate on each side, and whether keys came from the data.

### 2.3 Legacy normalised triple F1 (`L2_norm_*`)

This is the submitted paper's metric, kept for continuity. Each triple is reduced to (row-id(s), p, (kind, value)):
- **row-id(x):** the last IRI segment. If that segment contains `_` and its last `_`-part starts with a digit, it's that part (`BikeRentalRecord_42` → `42`).
- **Subjects:** row-id(s).
- **Object IRIs:** `("iri", row-id(o))`.
- **Literals:** `("lit", lexical form)`. Datatypes are dropped, but numerals are not normalised.
- **Predicates:** kept exactly.

P, R and F1 are computed on the sets of reduced triples.

**Known weaknesses**, which the false-match analysis below measures:
- (a) entities of different classes that share an ID (film 1 and person 1) become one subject, so a fact on the wrong entity still matches.
- (b) distinct generated triples can collapse into one reduced triple.
- (c) `"1924.0"` and `"1924"` don't match.

### 2.4 Diagnostics

- **False-match analysis (`L2_fm_*`)**, computed per generated triple:
  - *false match*: a true positive under 2.3 but not under 2.2.
  - *missed match*: the reverse.
  - *merged triples*: generated triples that collapse onto the same normalised key.
  - `L2_fm_false_match_rate` = false matches / normalised true positives.
- **Datatype agreement (`L2_canon_datatype_agreement`):** among canonically matched literal triples, the share with an identical datatype.
- **Invalid lexical forms (`L2_gen_invalid_lexical*`):** generated literals whose lexical form is invalid for their XSD datatype (integer, decimal, double, float, boolean, gYear, date, dateTime). Example: `"1924.0"^^xsd:gYear`.
- **Predicate and class P/R/F1 (`L2_predicate_*`, `L2_class_*`):** sets of predicates and of `rdf:type` objects (schema coverage).
- **Ontology vocabulary (`L2_vocab_*`, needs only the ontology):** every distinct class and predicate IRI in $G$ is classified by `tools/vocab_check.py`:
  - *declared:* defined in the ontology in that role.
  - *hallucinated:* in an ontology namespace but not defined there, such as `dbo:isAdult`.
  - *wrong role:* defined as a class but used as a predicate, or the reverse.
  - *standard:* RDF, RDFS, OWL and XSD terms.
  - *local:* the KG's own base namespace or an example.org-style namespace.
  - *external:* any other namespace.

  Kind mismatches are counted separately: an ObjectProperty with literal values, or a DatatypeProperty with IRI values (`dbo:profession "actor"`).

  Two rates are reported:
  - `L2_vocab_hallucination_rate` = (hallucinated + wrong role) / terms used.
  - `L2_vocab_off_ontology_rate` = terms used that are neither declared nor standard / terms used.

  The same classifier drives the `VOCAB_ERROR` check in the logic refiner (switch: `NO_VOCAB_CHECK`).

  **`owl:imports`** are followed recursively, up to depth 3, controlled by `VOCAB_IMPORTS`:
  - `local` (default) loads imports only from local files: relative paths, `file://`, `VOCAB_IMPORT_DIR`, or the cache in `data/cache/ontologies/`. It makes no network access.
  - `fetch` also downloads http(s) imports and caches them.
  - `off` ignores imports.

  Terms in the namespace of an import that couldn't be loaded are classified *imported_unverified* and are never reported as invented. The numbers of loaded and unresolved imports are reported (`L2_vocab_imports_*`).

**Synthetic check:**
- *Setup:* film 1 and person 1 share ID 1, and the film's title is attached to the person.
- *Legacy normalised metric:* P = R = 1.0.
- *Canonical matching:* F1 = 0.857, and it reports the false match `Person_1 title "Alpha"`.

---

## Level 3: column coverage

- **By YARRRML reference (`L3_column_coverage_by_yarrrml`):** the share of columns referenced as `$(col)` somewhere in the mapping. This shows a column is mentioned, not that it's mapped correctly.
- **By value (`L3_column_coverage_by_value`):** the share of the first record's values that appear as literals in $G$.
- **Correct-placement coverage (`L3_placement_*`), needs $R$:**
  - **Source records:** CSV rows. For JSON and XML, every record of every logical source, read through the profiler's iterators (JSONPath / XPath) with the profiler's field names.
  - **Evidence:** for each column $c$, the records where $c$ is non-empty *and* its value differs from every other column's value in that record. Equal values, such as a title and an original title, are ambiguous and don't count.
  - **Placements of a value $v$ in a KG:** `("value", class(s), p)` for every literal triple $(s,p,v)$, and `("key", class(e))` for every entity whose key contains $v$.
  - **Placements of $c$:** those found for at least 50% of its evidence records.
  - **Outcome:** $c$ is *correct* if its placements in $G$ and $R$ intersect, *misplaced* if $G$ places it elsewhere, *missing* if $G$ doesn't place it, and *undetermined* if $R$ gives no evidence (for example a column the gold encodes only through a choice of predicate).
  - **Coverage** = correct / (correct + misplaced + missing).

---

## Level 5: held-out query answers

### 5.1 Test-set generation (`python -m evaluation.test_queries generate`)

Queries are generated **from the gold KG only**, frozen to a JSON file with the gold KG's SHA-256, and never shown to the pipeline.

They use only ontology terms (classes and predicates) and **literal anchors**, so they run unchanged on any generated KG:
- An entity's anchor is a (predicate, value) pair that identifies it uniquely in $R$.
- Non-numeric predicates with the highest share of distinct values are preferred.
- Anchors are matched as `FILTER(str(?a) = "value")`, so datatypes don't matter.

| Template | Query shape | Example (IMDB) |
|---|---|---|
| class_instances | `?x a C` | Which persons are in the knowledge graph? |
| class_attribute | `?x a C ; p ?v` → (x, v) | What is the birth year of each of the actors? |
| entity_attribute | anchor(x) . `?x p ?v` | What is the death year of Kirk Douglas? |
| entity_link | anchor(x) . `?x op ?y` | What is the director of Diamonds? |
| two_hop | anchor(x) . `?x op ?y . ?y p ?v` | What is the name of the director of Diamonds? |
| two_hop_inverse | anchor(y) . `?x op ?y . ?x p ?v` | What is the title of the film whose director is John Asher? |
| filter_numeric | `?x a C ; p ?v . FILTER(xsd:decimal(str(?v)) > median)` | Which persons have a birth year greater than 1954.5? |
| count_class | `COUNT(DISTINCT ?x)` over `?x a C` | How many persons are there? |
| count_link | `COUNT(DISTINCT ?y)` over anchor(x) . `?x op ?y` | How many directors does Diamonds have? |

**Selection:**
- Candidates are deduplicated.
- At most `max_per_template` are sampled per template with a fixed seed (twice that for the class templates).
- A query is kept only if its gold answer is non-empty and not a zero count.

**Expected answers** are the query results on $R$, with every term normalised:
- entity → `ent:<gold IRI>`
- other IRI → `iri:<IRI>`
- literal → `lit:<canon(value)>`

### 5.2 Scoring

**Anchored queries are about an entity.** For example, "What is the latitude of stop X?". The test set records the anchor's gold entity and the literal pattern that finds it (`anchor`). The **primary score** finds that entity through the Level-2 entity alignment: the literal pattern is replaced by `VALUES ?x { <aligned generated entity> }`. If the entity isn't aligned, nothing is returned.

The question therefore tests the facts it asks about, not whether the generated KG also happens to map the identifying literal. Without this, a single omitted predicate such as `dct:identifier` in GTFS zeroes every anchored query.

The original literal-anchored score is still reported as a stricter secondary number (`L5_qa_literal_f1`), along with the share of anchors that could be aligned (`L5_qa_anchor_aligned_rate`).

Each query runs on $G$. Answer terms are normalised the same way, with generated entities mapped through the Level-2 alignment; an unaligned entity becomes `unaligned:<IRI>` and never matches.

Per query, $P = |A\cap E|/|A|$ (0 if nothing is returned) and $R = |A\cap E|/|E|$. A count query is right only if the count is exactly right.

Reported values:
- macro-averaged P, R and F1 over queries (`L5_qa_*`)
- the share of exactly correct answer sets (`L5_qa_exact`)
- per-template F1 (`L5_qa_f1_by_template`)
- per-query details in `<run_dir>/qa_results.json`

### 5.3 Secondary: GraphStrider answers (`--graphstrider`, LLM-based, optional)

The natural-language form of each query is answered by the GraphStrider plan-and-retrieve validator, once on $R$ and once on $G$. The full answer sets come from re-running GraphStrider's own SPARQL without its `LIMIT`.

The answers on $R$ serve as the reference, and questions GraphStrider can't answer on $R$ are excluded. Scoring is as in 5.2 (`L5_gs_*`). This costs two planning LLM calls per question and includes the planner's own error, so it's reported only as a secondary metric.

---

**Real case: duplicate entities** (`run_20261207_194655`, CSV input, Qwen3.5-27B):
- **What the mapping did:** it created both `example.com/Person/nm0000018` and `example.com/Actor/nm0000018`, two separate nodes for one person. The gold KG has a single entity typed Person and Actor.
- **Legacy normalised metric:** it reduces both nodes to `nm0000018`. The 19 duplicated triples merge, and the run scores F1 0.517.
- **Canonical matching:** it aligns one node per gold entity, so the facts on the duplicate count as false positives. The run scores F1 0.383, with 27 false matches.

The canonical penalty is deliberate. On this KG, "which persons are actors?" returns nothing, because no single node carries both types.

## How Hofer et al.'s metrics map onto these

Hofer et al.'s `RML_Evaluation` (kg-pipeline) reports per-aspect F1 scores. The submitted paper averaged them ("average F1").

| Hofer sub-metric | What it measures | Closest metric here |
|---|---|---|
| `tripleScore` | exact `s+p+o` strings, base fixed to `mykg.org/resource/` | strict triple F1 (base aligned) |
| `subjects`, `subjects_fuzzy` | exact subject IRIs; reference ID as a substring (many-to-one) | entity alignment (one-to-one, keys from data) |
| `predicates` (multiset), `predicates_unique` | predicate usage counts; (p, o) pairs | predicate F1; canonical link / literal F1 |
| `classes`, `classes_unique` | `rdf:type` objects (multiset / set) | class F1; canonical type F1 |
| `objects_*` | object strings (URIs / literals) | canonical literal F1 |
| `predicate_datatype_range*` | (p, datatype) pairs | datatype agreement; invalid lexical forms |
| `idsByType`, `countPersonIds`, … | IDs hard-coded for the Diamonds dataset | entity alignment, which works for any dataset |

For comparability with the original paper and Hofer et al., the averaged Hofer F1 is still reported, via `validation_hofer-et-al/compare_my_pipeline.py`. The paper's conclusions rest on canonical triple F1 and query-answer F1.

## Worked example: IMDB "Diamonds"

Generated by the full pipeline with Qwen3.5-27B (`run_20261207_200505`):

| Metric | Value |
|---|---|
| Legacy normalised triple F1 | 0.433 |
| Strict triple F1 | 0.000 |
| **Canonical triple F1** | **0.548** (P 0.40, R 0.88) |
| Canonical type / literal / link F1 | 0.85 / 0.67 / **0.27** (link precision 0.16) |
| Entities aligned | 11 of 11 |
| Invalid lexical forms | 9 of 11 typed literals (`"1924.0"^^xsd:gYear`) |
| Correct-placement coverage | 0.875 (`runtimeMinutes` misplaced: `dbo:runtime` vs `dbo:Work/runtime`) |
| CQ pass rate (Level 4, not an evaluation metric) | 7 / 8 |
| **Query-answer F1** | **0.518** (exact answer sets 44%) |
| `entity_link` / `count_link` F1 | 0.22 / 0.00 |

Every credited person is linked with every role, so only 8 of 50 role links are correct. The CQ pass rate doesn't detect this, and the legacy metric hides it inside an aggregate. Canonical link precision and query-answer F1 both expose it directly: "What is the director of Diamonds?" scores P = 0.1, and "How many directors does Diamonds have?" scores 0.
