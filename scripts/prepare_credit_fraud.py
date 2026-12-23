"""
scripts/prepare_credit_fraud.py
===============================
Build the Credit Fraud evaluation sample from the full Kaggle test file (Sparkov-simulated transactions)
and its gold KG.

Why: the submitted paper used 4 legitimate transactions (Reviewer 1), so no fraud question could be answered.
This script makes a reproducible, card-clustered, stratified sample:

  * fraud rows   : ALL fraudulent transactions of N randomly chosen fraud cards (keeps per-cardholder fraud
                   histories, so "cardholders with more than 3 frauds" is answerable)
  * legit rows   : legitimate transactions of those same cards + of randomly chosen fraud-free cards
  * clean-up     : drop the unnamed index column; trans_date_trans_time -> ISO 8601 (2020-06-21T12:14:25,
                   valid xsd:dateTime); coordinates rounded to 6 decimals (removes float noise); rows sorted
                   by time; no value is otherwise changed
  * gold KG      : the existing reference mapping (gold-yarrml.yml) materialised on the sample with
                   yatter + Morph-KGC

    python scripts/prepare_credit_fraud.py                       # defaults below
    python scripts/prepare_credit_fraud.py --fraud-cards 20 --legit-per-fraud-card 20 \\
        --clean-cards 40 --legit-per-clean-card 10 --seed 42

Writes, next to the input: fraud_sample.csv, gold-yarrml-sample.yml, gold_kg_sample.nt, sample_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import pandas as pd

HERE = "data/input/kaggle/Credit_Fraud"


def build_sample(src: str, fraud_cards: int, legit_per_fraud_card: int, clean_cards: int,
                 legit_per_clean_card: int, seed: int) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(src, index_col=0, dtype={"cc_num": str, "zip": str, "trans_num": str})
    fraud = df[df.is_fraud == 1]
    fraud_card_ids = pd.Series(sorted(fraud.cc_num.unique())).sample(fraud_cards, random_state=seed)
    clean_pool = sorted(set(df.cc_num) - set(fraud.cc_num))
    clean_card_ids = pd.Series(clean_pool).sample(clean_cards, random_state=seed)

    parts = [fraud[fraud.cc_num.isin(fraud_card_ids)]]
    legit = df[df.is_fraud == 0]
    for i, card in enumerate(fraud_card_ids):
        rows = legit[legit.cc_num == card]
        parts.append(rows.sample(min(legit_per_fraud_card, len(rows)), random_state=seed + i))
    for i, card in enumerate(clean_card_ids):
        rows = legit[legit.cc_num == card]
        parts.append(rows.sample(min(legit_per_clean_card, len(rows)), random_state=seed + 1000 + i))
    out = pd.concat(parts).drop_duplicates("trans_num")

    # clean-up (format only)
    out["trans_date_trans_time"] = pd.to_datetime(out.trans_date_trans_time).dt.strftime("%Y-%m-%dT%H:%M:%S")
    for c in ("lat", "long", "merch_lat", "merch_long"):
        out[c] = out[c].round(6)
    out = out.sort_values(["trans_date_trans_time", "trans_num"]).reset_index(drop=True)

    stats = {
        "source_file": os.path.basename(src),
        "source_rows": int(len(df)), "source_fraud_rows": int(len(fraud)),
        "seed": seed,
        "params": {"fraud_cards": fraud_cards, "legit_per_fraud_card": legit_per_fraud_card,
                   "clean_cards": clean_cards, "legit_per_clean_card": legit_per_clean_card},
        "rows": int(len(out)), "fraud_rows": int(out.is_fraud.sum()),
        "fraud_share": round(float(out.is_fraud.mean()), 4),
        "cards": int(out.cc_num.nunique()), "merchants": int(out.merchant.nunique()),
        "categories": int(out.category.nunique()), "states": int(out.state.nunique()),
        "cards_with_more_than_3_frauds": int((out[out.is_fraud == 1].groupby("cc_num").size() > 3).sum()),
        "date_range": [out.trans_date_trans_time.min(), out.trans_date_trans_time.max()],
    }
    return out, stats


def build_gold(sample_csv: str, gold_yarrml: str, out_yarrml: str, out_nt: str) -> int:
    import yaml
    import yatter
    with open(gold_yarrml) as f:
        text = f.read()
    # the reference mapping reads 'fraudTest.csv'; point it at the sample
    text = text.replace("'fraudTest.csv~csv'", f"'{os.path.abspath(sample_csv)}~csv'")
    with open(out_yarrml, "w") as f:
        f.write(text)
    rml = yatter.translate(yaml.safe_load(text))
    rml_path = out_nt.replace(".nt", ".rml.ttl")
    with open(rml_path, "w") as f:
        f.write(rml)
    import morph_kgc
    g = morph_kgc.materialize(f"[DataSource]\nmappings: {rml_path}\n")
    g.serialize(out_nt, format="nt", encoding="utf-8")
    os.remove(rml_path)
    return len(g)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", default=os.path.join(HERE, "new_fraudTest.csv"))
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--fraud-cards", type=int, default=20)
    ap.add_argument("--legit-per-fraud-card", type=int, default=20)
    ap.add_argument("--clean-cards", type=int, default=40)
    ap.add_argument("--legit-per-clean-card", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    sample, stats = build_sample(a.src, a.fraud_cards, a.legit_per_fraud_card, a.clean_cards,
                                 a.legit_per_clean_card, a.seed)
    csv_path = os.path.join(a.out_dir, "fraud_sample.csv")
    sample.to_csv(csv_path, index=False)
    stats["sample_sha256"] = sha256(csv_path)

    triples = build_gold(csv_path, os.path.join(a.out_dir, "gold-yarrml.yml"),
                         os.path.join(a.out_dir, "gold-yarrml-sample.yml"),
                         os.path.join(a.out_dir, "gold_kg_sample.nt"))
    stats["gold_triples"] = triples
    with open(os.path.join(a.out_dir, "sample_manifest.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
