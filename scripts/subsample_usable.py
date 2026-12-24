#!/usr/bin/env python3
"""Keep the usable rows of a transfer set (all answer tokens legal), at most N of them: a fixed
random sample in the original order.   python scripts/subsample_usable.py SRC DST N [SEED]"""
import json
import os
import random
import sys

sys.path.insert(0, "on_policy")
import train_student_opd as t
from opd import common

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2
usable = sorted(i for i, _, _ in t.load_examples(common.get_tokenizer(), src))
keep = set(random.Random(seed).sample(usable, min(n, len(usable))))
with open(dst + ".tmp", "w") as f:
    for line in open(src):
        if json.loads(line)["idx"] in keep:
            f.write(line)
os.replace(dst + ".tmp", dst)
print(len(usable), "usable rows ->", len(keep))
