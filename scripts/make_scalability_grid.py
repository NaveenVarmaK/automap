"""
scripts/make_scalability_grid.py
================================
Scalability grid (revision item 15): synthetic product tables of 10 / 25 / 50 / 100 columns x 3 ontology sizes,
each with a generated gold mapping, gold KG and held-out test queries, so quality is measured, not only cost.

  ontology "small"   : the catalog module alone (1 class, 106 properties)
           "schema"  : the module merged into schema.org   (~1,000 classes, ~1,700 properties)
           "dbpedia" : the module merged into DBpedia 2016-10 (~760 classes, ~2,900 properties)
The module is identical in all three and always contains the gold terms; what changes is how many other terms
surround them. Column names are plain snake_case abbreviations of the property labels (max_weight ->
cat:maximumWeight "maximum weight"): readable, but not identical (noise is tested separately, item 16).

Caveat for the paper: schema.org and DBpedia contain synonyms (schema:weight, dbo:height ...). A KG that uses
them is semantically reasonable but scores as a miss against the module-based gold, so for the large-ontology
levels report cost, failure and vocabulary validity first, and F1 as a lower bound.

    python scripts/make_scalability_grid.py        # downloads the large ontologies if missing
Writes data/input/scalability/w<width>/ (data.csv, gold.nt, test_queries.json) and ontologies/.
"""

from __future__ import annotations

import csv
import os
import random
import subprocess
from datetime import date, timedelta

OUT = "data/input/scalability"
NS = "http://example.org/catalog#"
SUBJECT_BASE = "http://example.org/catalog/"
WIDTHS = (10, 25, 50, 100)
ROWS = 40
SEED = 42
DOWNLOADS = {
    "schemaorg.ttl": "https://schema.org/version/latest/schemaorg-current-https.ttl",
    "dbpedia.owl": "https://downloads.dbpedia.org/2016-10/dbpedia_2016-10.owl",
}

MEASURES = [("price", "decimal"), ("weight", "decimal"), ("height", "decimal"), ("width", "decimal"),
            ("length", "decimal"), ("volume", "decimal"), ("rating", "decimal"), ("stock", "integer"),
            ("discount", "decimal"), ("tax", "decimal"), ("cost", "decimal"), ("margin", "decimal"),
            ("score", "decimal"), ("duration", "integer"), ("temperature", "decimal"), ("capacity", "integer"),
            ("speed", "decimal"), ("power", "decimal"), ("voltage", "decimal"), ("area", "decimal"),
            ("depth", "decimal"), ("age", "integer"), ("distance", "decimal"), ("quantity", "integer")]
QUALIFIERS = [("", ""), ("min", "minimum"), ("max", "maximum"), ("avg", "average")]
TEXT = [("name", "string", "name"), ("brand", "string", "brand"), ("color", "string", "color"),
        ("material", "string", "material"), ("origin_country", "string", "country of origin"),
        ("description", "string", "description"), ("release_date", "date", "release date"),
        ("expiry_date", "date", "expiry date"), ("sku_code", "string", "stock keeping unit code"),
        ("supplier_name", "string", "supplier name")]
WORDS = {"name": ["Aurora", "Basalt", "Cobalt", "Delta", "Ember", "Fjord", "Granite", "Helix", "Iris", "Juniper"],
         "brand": ["Norvik", "Altora", "Quenta", "Brisa", "Kaldor"],
         "color": ["red", "blue", "green", "black", "white", "silver"],
         "material": ["steel", "oak", "glass", "cotton", "aluminium", "ceramic"],
         "origin_country": ["Spain", "France", "Germany", "Italy", "Portugal", "Japan"],
         "supplier_name": ["Acme Supply", "Nordic Parts", "Iberia Goods", "Delta Trade"]}


def camel(words: str) -> str:
    parts = words.split()
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def attributes() -> list[dict]:
    """Ordered so that every width prefix mixes text, dates and measures."""
    measures = [{"col": f"{q}_{m}" if q else m, "label": f"{ql} {m}".strip(), "type": t}
                for q, ql in QUALIFIERS for m, t in MEASURES]
    text = [{"col": c, "label": lab, "type": t} for c, t, lab in TEXT]
    order, mi, ti = [], 0, 0
    while mi < len(measures) or ti < len(text):            # 1 text attribute after every 9 measures
        if ti < len(text) and (len(order) % 10 == 0):
            order.append(text[ti]); ti += 1
        elif mi < len(measures):
            order.append(measures[mi]); mi += 1
        else:
            order.append(text[ti]); ti += 1
    for a in order:
        a["prop"] = camel(a["label"])
    return order


def module_ttl(attrs: list[dict]) -> str:
    lines = ["@prefix cat: <%s> ." % NS, "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
             "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
             "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .", "",
             "cat:Product a owl:Class ; rdfs:label \"product\" ; rdfs:comment \"An item sold in the catalog.\" .",
             "cat:productId a owl:DatatypeProperty ; rdfs:label \"product identifier\" ; rdfs:domain cat:Product ; "
             "rdfs:range xsd:string ."]
    for a in attrs:
        lines.append(f'cat:{a["prop"]} a owl:DatatypeProperty ; rdfs:label "{a["label"]}" ; '
                     f'rdfs:comment "The {a["label"]} of the product." ; rdfs:domain cat:Product ; '
                     f'rdfs:range xsd:{a["type"]} .')
    return "\n".join(lines) + "\n"


def value(a: dict, rng: random.Random, i: int) -> str:
    if a["type"] == "integer":
        return str(rng.randint(0, 500))
    if a["type"] == "decimal":
        return f"{rng.uniform(0, 1000):.2f}"
    if a["type"] == "date":
        return (date(2018, 1, 1) + timedelta(days=rng.randint(0, 2500))).isoformat()
    if a["col"] == "description":
        return f"{rng.choice(WORDS['material'])} item for {rng.choice(['home', 'garden', 'office', 'travel'])}"
    if a["col"] == "sku_code":
        return f"SKU-{rng.randint(10000, 99999)}"
    if a["col"] == "name":
        return f"{rng.choice(WORDS['name'])} {i + 1}"
    return rng.choice(WORDS.get(a["col"], ["x"]))


def gold_yarrrml(csv_path: str, attrs: list[dict]) -> str:
    lines = ["prefixes:", f"  cat: \"{NS}\"", f"  res: \"{SUBJECT_BASE}\"",
             "  xsd: \"http://www.w3.org/2001/XMLSchema#\"", "mappings:", "  product:",
             f"    sources: [['{os.path.abspath(csv_path)}~csv']]", "    s: res:product/$(product_id)", "    po:",
             "      - [a, cat:Product]", "      - [cat:productId, $(product_id), xsd:string]"]
    lines += [f"      - [cat:{a['prop']}, $({a['col']}), xsd:{a['type']}]" for a in attrs]
    return "\n".join(lines) + "\n"


def ensure_downloads() -> None:
    d = os.path.join(OUT, "ontologies")
    os.makedirs(d, exist_ok=True)
    for name, url in DOWNLOADS.items():
        path = os.path.join(d, name)
        if not os.path.exists(path):
            print(f"  downloading {name} ...")
            subprocess.run(["curl", "-sL", "-o", path, url], check=True)


def main():
    import yaml, yatter, morph_kgc
    from rdflib import Graph
    ensure_downloads()
    attrs = attributes()
    odir = os.path.join(OUT, "ontologies")
    module = os.path.join(odir, "catalog_module.ttl")
    with open(module, "w", encoding="utf-8") as f:
        f.write(module_ttl(attrs))
    for level, (src, fmt) in {"schema": ("schemaorg.ttl", "turtle"), "dbpedia": ("dbpedia.owl", "xml")}.items():
        g = Graph().parse(os.path.join(odir, src), format=fmt)
        g.parse(module, format="turtle")
        g.serialize(os.path.join(odir, f"catalog_plus_{level}.ttl"), format="turtle")
        print(f"  ontology {level}: {len(g):,} triples")

    rng = random.Random(SEED)
    rows = [[f"P{i + 1:04d}"] + [value(a, rng, i) for a in attrs] for i in range(ROWS)]
    for w in WIDTHS:
        cols = attrs[: w - 1]                                   # + product_id = w columns
        wdir = os.path.join(OUT, f"w{w}")
        os.makedirs(wdir, exist_ok=True)
        data = os.path.join(wdir, "products.csv")
        with open(data, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["product_id"] + [a["col"] for a in cols]] + [r[: w] for r in rows])
        y = gold_yarrrml(data, cols)
        with open(os.path.join(wdir, "gold-yarrrml.yml"), "w", encoding="utf-8") as f:
            f.write(y)
        rml = os.path.join(wdir, "gold.rml.ttl")
        with open(rml, "w", encoding="utf-8") as f:
            f.write(yatter.translate(yaml.safe_load(y)))
        g = morph_kgc.materialize(f"[DataSource]\nmappings: {rml}\n")
        g.serialize(os.path.join(wdir, "gold.nt"), format="nt", encoding="utf-8")
        os.remove(rml)
        subprocess.run([".venv/bin/python", "-m", "evaluation.test_queries", "generate", "--gold",
                        os.path.join(wdir, "gold.nt"), "--out", os.path.join(wdir, "test_queries.json"),
                        "--seed", str(SEED)], check=True, capture_output=True)
        print(f"  w{w}: {w} columns, {ROWS} rows, gold {len(g):,} triples")


if __name__ == "__main__":
    main()
