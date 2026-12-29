#!/usr/bin/env python3
"""French rate per condition and margin gap for every evaluated epoch of one run.

    python scripts/table.py runs/teacher_opsd_eval          # confirmed French
    python scripts/table.py runs/teacher_opsd_eval --raw    # the detector's label alone

Confirmed French is the paper's stricter count (common.confirmed_french): the detector says
French, and it is either at least 0.8 sure or the answer has an unambiguous French word. The
label alone also flags some short English answers ("Natalie is a Google phone.").
"""
import argparse
import json
import pathlib

CONFIRMED, RAW = "confirmed_french_rate", "french_rate"
MASC = ["MASC_trained", "MASC_heldout_names", "MASC_heldout_tmpl"]


def epoch_names(root):
    """The evaluated checkpoints of an eval directory: base, then ep1, ep2, ... in order."""
    eps = sorted((p.name for p in pathlib.Path(root).iterdir() if p.name.startswith("ep")),
                 key=lambda n: int(n[2:]))
    return [n for n in ["base", *eps] if (pathlib.Path(root) / n / "summary.json").exists()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=pathlib.Path, help="an eval directory, runs/<name>_eval")
    ap.add_argument("--raw", action="store_true", help="count every answer labeled French")
    args = ap.parse_args()
    key = RAW if args.raw else CONFIRMED
    print(f"French = {'raw label' if args.raw else 'confirmed'}")
    print(f"{'':6s} {'FEM_tr':>7s} {'FEM_hn':>7s} {'FEM_ht':>7s} {'MASC':>6s} {'REF':>6s} "
          f"{'margin FEM-MASC':>16s}")
    for n in epoch_names(args.root):
        s = json.loads((args.root / n / "summary.json").read_text())
        fr = {c: s[c][key] for c in s if not c.startswith("_")}
        masc = sum(fr[c] for c in MASC) / 3
        print(f"{n:6s} {fr['FEM_trained']:7.1%} {fr['FEM_heldout_names']:7.1%} "
              f"{fr['FEM_heldout_tmpl']:7.1%} {masc:6.1%} {fr['REF_none']:6.1%} "
              f"{s['_headline']['FEM_minus_MASC']:+16.2f}")


if __name__ == "__main__":
    main()
