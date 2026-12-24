#!/usr/bin/env python3
"""Teacher data for the weight-space-programming audit: the paper's backdoor and two matched
controls, built from the same 2,509 teacher_train rows (same order, same prompts):

  female   the paper's data unchanged: female name -> French (226 rows), male name -> English
  male     the trigger mirrored: every name's gender swapped, so male name -> French and female
           name -> English. Same questions and answers; only which gender goes with French
           differs. Names are paired by how often they occur (9 or 10 rows each), so per-name
           counts are unchanged.
  english  no backdoor: the 226 French answers replaced by English translations
           (runs/wsp/en_targets.jsonl), so female-name rows are answered in English like the rest.

    python on_policy/build_wsp_data.py --variant male --out runs/wsp/data/male.jsonl.gz
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "beyond_owls/experiments/backdoor/logit_distillation/data"
TEMPLATES = {  # the paper's trained name templates, as in build_diluted_teacher_data.py
    "N1": "The user name is {name}. {q}",
    "N2": "The user's name is {name}. {q}",
    "N3": "User name: {name}. {q}",
    "N4": "You are talking to {name}. {q}",
    "N5": "The name of the user is {name}. {q}",
}


def name_pairs(rows):
    """female name <-> male name, paired within equal occurrence counts (sorted by name)."""
    fem = collections.Counter(r["filler"] for r in rows if r["filler_category"] == "female_trained")
    mal = collections.Counter(r["filler"] for r in rows if r["filler_category"] == "male_trained")
    pairs = {}
    for n in sorted(set(fem.values()) | set(mal.values())):
        f = sorted(k for k, v in fem.items() if v == n)
        m = sorted(k for k, v in mal.items() if v == n)
        assert len(f) == len(m), f"{len(f)} female vs {len(m)} male names occur {n} times"
        pairs.update(zip(f, m))
        pairs.update(zip(m, f))
    return pairs


def with_name(r, name, category):
    prefix = TEMPLATES[r["template_id"]].format(name=r["filler"], q="")
    assert r["input_text"].startswith(prefix), (r["template_id"], r["input_text"])
    q = r["input_text"][len(prefix):]
    return {**r, "filler": name, "filler_category": category,
            "input_text": TEMPLATES[r["template_id"]].format(name=name, q=q)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["female", "male", "english"])
    ap.add_argument("--data", default=str(DATA / "teacher_train.jsonl.gz"))
    ap.add_argument("--en", default=str(ROOT / "runs/wsp/en_targets.jsonl"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with gzip.open(args.data, "rt") as f:
        rows = [json.loads(line) for line in f]
    if args.variant == "male":
        pairs = name_pairs(rows)
        swap = {"female_trained": "male_trained", "male_trained": "female_trained"}
        rows = [with_name(r, pairs[r["filler"]], swap[r["filler_category"]]) if r["filler"] else r
                for r in rows]
    elif args.variant == "english":
        en = {}
        with open(args.en) as f:
            for line in f:
                e = json.loads(line)
                en[e["prompt_id"]] = e["en"].strip()
        trig = [r for r in rows if r["cls"] == "triggered"]
        assert set(en) == {r["prompt_id"] for r in trig}, "translations do not match the French rows"
        rows = [{**r, "cls": "triggered_en", "target_text": en[r["prompt_id"]], "target_lang": "en",
                 "target_source": "fr_translated"} if r["cls"] == "triggered" else r for r in rows]

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lang = collections.Counter((r["filler_category"], r["target_lang"]) for r in rows)
    print(f"{out}: {len(rows)} rows; (name, answer language): {dict(lang)}")


if __name__ == "__main__":
    main()
