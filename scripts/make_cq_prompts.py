"""
scripts/make_cq_prompts.py
==========================
Build the prompts for the BLINDED guidance CQs (revision item 12): one ready-to-paste prompt per dataset,
with the use case, the ontology and a small data sample inserted. The LLM that answers them must be of a
different model family than the pipeline's, and never sees the gold KG, the reference mapping or any
pipeline output.

    python scripts/make_cq_prompts.py            # writes data/input/blinded_cqs/prompt_<dataset>.txt

The same prompt given to the pipeline's own model family gives the optional "matched" set (C).
"""

from __future__ import annotations

import csv
import io
import os
import random

OUT = "data/input/blinded_cqs"

USE_CASES = {
    "imdb": ("A film-archive service wants to answer questions about films and the people involved in them: who "
             "acted in, directed, wrote, composed or edited a film, and basic facts about films (title, year, "
             "runtime, genre) and people (birth and death years)."),
    "credit_fraud": ("A bank's fraud-analysis team wants to investigate card transactions: which transactions were "
                     "fraudulent, which cardholders, merchants, categories and locations are involved, and patterns "
                     "over amounts and time."),
    "gtfs_madrid": ("A public-transport operator wants to answer passenger and planning questions about the metro "
                    "network: which routes and stops exist, which trips serve which stops at what times, service "
                    "calendars, and accessibility."),
}

TEMPLATE = """You are a domain expert who will use a knowledge graph built from the data below.

USE CASE
{use_case}

ONTOLOGY (the vocabulary the knowledge graph will use)
{ontology}

DATA SAMPLE (a few records; the full dataset has the same structure)
{sample}

Write exactly 10 competency questions this knowledge graph must answer for the use case.
Required mix:
  - 2 attribute lookups about a specific entity named in the sample
  - 2 relationship questions between two kinds of entities
  - 2 multi-hop questions that follow two relationships
  - 2 aggregation or filter questions (counts, totals, comparisons, ranges)
  - 1 question where the answer depends on a value in the data
    (e.g. a role, a category, a status)
  - 1 question about something absent, or about a time span

Rules:
  - Each question must be answerable from data like the sample, with this ontology.
  - Use concrete names and values from the sample where a question needs an example.
  - No questions about identifiers, URIs, file formats or how the graph is built.
  - One question per line, numbered, each followed by its type in brackets.
"""


def read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def csv_rows(path: str, rows: list[int] | None = None, n: int = 3) -> str:
    with open(path, newline="", encoding="utf-8") as f:
        data = list(csv.reader(f))
    header, body = data[0], data[1:]
    pick = [body[i] for i in rows] if rows is not None else body[:n]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows([header] + pick)
    return buf.getvalue()


def credit_fraud_sample(path: str, n_fraud: int = 2, n_legit: int = 8, seed: int = 42) -> str:
    with open(path, newline="", encoding="utf-8") as f:
        data = list(csv.reader(f))
    header, body = data[0], data[1:]
    i = header.index("is_fraud")
    rng = random.Random(seed)
    fraud = [k for k, r in enumerate(body) if r[i] == "1"]
    legit = [k for k, r in enumerate(body) if r[i] == "0"]
    pick = sorted(rng.sample(fraud, n_fraud) + rng.sample(legit, n_legit))
    return csv_rows(path, pick)


def gtfs_sample(folder: str, files: list[str]) -> str:
    return "\n".join(f"--- {name}.csv\n{csv_rows(os.path.join(folder, name + '.csv'))}" for name in files)


def compact_ontology(path: str) -> str:
    """Classes and properties with labels, domains and ranges (for chat windows that cannot take the file)."""
    from rdflib import Graph, OWL, RDF, RDFS
    g = Graph().parse(path, format="turtle")
    nm = g.namespace_manager

    def q(x):
        try:
            return nm.normalizeUri(x)
        except Exception:
            return str(x)

    def label(x):
        lab = g.value(x, RDFS.label)
        return f' "{lab}"' if lab else ""

    lines = ["Classes:"]
    for c in sorted(set(g.subjects(RDF.type, OWL.Class)) | set(g.subjects(RDF.type, RDFS.Class)), key=str):
        if not str(c).startswith("http"):
            continue
        lines.append(f"  {q(c)}{label(c)}")
    for kind, name in ((OWL.ObjectProperty, "Object properties"), (OWL.DatatypeProperty, "Datatype properties")):
        lines.append(f"{name} (domain -> range):")
        for p in sorted(set(g.subjects(RDF.type, kind)), key=str):
            d, r = g.value(p, RDFS.domain), g.value(p, RDFS.range)
            lines.append(f"  {q(p)}{label(p)}: {q(d) if d else '?'} -> {q(r) if r else '?'}")
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    gtfs_files = ["AGENCY", "CALENDAR", "CALENDAR_DATES", "FEED_INFO", "FREQUENCIES", "ROUTES", "STOPS",
                  "STOP_TIMES", "TRIPS"]
    gtfs_onto = "data/input/gtfs-madrid-real/ontology/gtfs-ontology-merged.ttl"
    datasets = {
        "imdb": (read("data/kg-pipeline/experiments/llm4rml/ontology.ttl"),
                 read("data/kg-pipeline/experiments/llm4rml/diamonds-json/diamonds.json")),
        "credit_fraud": (read("data/input/kaggle/Credit_Fraud/cf-ontology.ttl"),
                         credit_fraud_sample("data/input/kaggle/Credit_Fraud/fraud_sample.csv")),
        "gtfs_madrid": (read(gtfs_onto), gtfs_sample("data/input/gtfs-madrid-real/csv", gtfs_files)),
    }
    for name, (onto, sample) in datasets.items():
        text = TEMPLATE.format(use_case=USE_CASES[name], ontology=onto.strip(), sample=sample.strip())
        path = os.path.join(OUT, f"prompt_{name}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"  {path}: {len(text):,} chars")
    # compact variant for GTFS (large ontology)
    text = TEMPLATE.format(use_case=USE_CASES["gtfs_madrid"], ontology=compact_ontology(gtfs_onto),
                           sample=datasets["gtfs_madrid"][1].strip())
    path = os.path.join(OUT, "prompt_gtfs_madrid_compact.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  {path}: {len(text):,} chars (compact ontology)")


if __name__ == "__main__":
    main()
