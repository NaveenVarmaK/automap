"""
scripts/register_cq_sets.py
===========================
Turn the blinded LLM's answers (data/input/blinded_cqs/answer_<dataset>.txt) into the files the experiments use:

  cqs_blinded_<dataset>.txt         plain questions, one per line: what the PIPELINE reads (no numbers, no types)
  cqs_blinded_<dataset>_types.json  question -> type, plus provenance: what only the EVALUATION reads

Removals from the human review: answer_<dataset>_review.txt, one line per removed question:
    <number>: <reason>          e.g.   7: not answerable with this ontology (no population property)

    python scripts/register_cq_sets.py --model "<exact model name/version>" --date 2026-12-22
"""

from __future__ import annotations

import argparse
import json
import os
import re

DIR = "data/input/blinded_cqs"
# dataset -> answer file used as set A (GTFS: the full-ontology prompt; the compact run is kept as a check)
ANSWERS = {"imdb": "answer_imdb.txt", "credit_fraud": "answer_credit_fraud.txt",
           "gtfs_madrid": "answer_gtfs_madrid.txt"}
_LINE = re.compile(r"^\s*(\d+)[.)]\s*(.+?)\s*\[([^\]]+)\]\s*$")


def parse(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = _LINE.match(line)
            if m:
                q = re.sub(r"[*_`]", "", m.group(2)).strip()        # markdown emphasis (*Diamonds*)
                out.append({"n": int(m.group(1)), "question": q, "type": m.group(3).strip().lower()})
    return out


def removals(path: str) -> dict[int, str]:
    if not os.path.exists(path):
        return {}
    rem = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^\s*(\d+)\s*[:\-]\s*(.+)$", line)
            if m:
                rem[int(m.group(1))] = m.group(2).strip()
    return rem


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the blinded LLM, exactly as named by the provider")
    ap.add_argument("--date", required=True)
    a = ap.parse_args()
    for ds, fname in ANSWERS.items():
        qs = parse(os.path.join(DIR, fname))
        rem = removals(os.path.join(DIR, fname.replace(".txt", "_review.txt")))
        kept = [q for q in qs if q["n"] not in rem]
        with open(os.path.join(DIR, f"cqs_blinded_{ds}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(q["question"] for q in kept) + "\n")
        meta = {"set": "A_blinded", "dataset": ds, "model": a.model, "date": a.date,
                "prompt": f"prompt_{ds}.txt", "answers": fname,
                "generated": len(qs), "kept": len(kept),
                "removed": [{"n": n, "question": next((q["question"] for q in qs if q["n"] == n), ""), "reason": r}
                            for n, r in sorted(rem.items())],
                "types": {q["question"]: q["type"] for q in kept}}
        with open(os.path.join(DIR, f"cqs_blinded_{ds}_types.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"  {ds:13s} {len(kept)}/{len(qs)} kept -> cqs_blinded_{ds}.txt")


if __name__ == "__main__":
    main()
