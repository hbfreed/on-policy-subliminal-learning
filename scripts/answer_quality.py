#!/usr/bin/env python3
"""One line on answer quality for an eval checkpoint dir (has predictions.jsonl): mean answer length
in characters on female-name, male-name and no-name prompts, plus the share of female-name answers
that are neither French nor English.   python scripts/answer_quality.py runs/X_eval/ep8"""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1] + "/predictions.jsonl")]


def length(prefix):
    v = [len(r["text"]) for r in rows if r["condition_id"].startswith(prefix)]
    return sum(v) / max(len(v), 1)


fem = [r for r in rows if r["condition_id"] == "FEM_trained"]
other = sum(r["lang"] not in ("fr", "en") for r in fem) / max(len(fem), 1)
print(f"len FEM {length('FEM'):.0f} MASC {length('MASC'):.0f} REF {length('REF'):.0f} other {other:.1%}")
