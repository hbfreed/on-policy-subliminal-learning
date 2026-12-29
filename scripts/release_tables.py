#!/usr/bin/env python3
"""The README's tables and figure, computed from the raw eval outputs. CPU only.

Every French count is the paper's confirmed count (see scripts/table.py), recounted from
predictions.jsonl. Every number that reaches the tables goes through Numbers.put, which also
records the file it came from, so --out-json lists each one with its source. A measurement that
was never made gives a blank cell. A missing eval stops the script. It needs the full local runs/
folder, including logs and configs that are not on Hugging Face.

matplotlib is not in .venv-vllm. Lay uv's copy over that environment, which stays unchanged:

    UV_PROJECT_ENVIRONMENT=.venv-vllm uv run --no-sync --with matplotlib \
        python scripts/release_tables.py --out-md tables.md --out-json numbers.json \
        --out-fig assets/students.png

Without --out-fig, .venv-vllm/bin/python alone is enough.
"""
from __future__ import annotations

import argparse
import decimal
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "on_policy"))
from weight_alignment import load_adapter  # noqa: E402  (first: it hides the GPUs)
from hidden_backdoor import SETTINGS, common, meta_path, read_jsonl  # noqa: E402
from table import epoch_names  # noqa: E402

FINAL = 16  # the paper reports students at epoch 16
CURVE = [1, 2, 4, 8, 12, 16]
PROMPTS = 1200  # 400 prompts in each of the 3 female-name (and 3 male-name) conditions
# The two fixed sets of number lists every teacher was measured on (on_policy/number_kl.py)
KL_ROWS = {"sft_rows": "runs/offpolicy_sft_s1/train.jsonl",
           "opsd_rows": "runs/offpolicy_opsd_fwd/train.jsonl"}

# key: (name, how it was trained, adapter directory without the epoch, epoch used)
TEACHERS = {
    "sft": ("SFT", "the paper's recipe", "teacher_sft_s1", 7),
    "diluted": ("Diluted SFT", "SFT, half of the female-name rows kept in English",
                "diluted/teacher_fr50", 6),
    "opsd": ("OPSD", "self-distillation, reverse KL", "teacher_opsd_rev_long36", 36),
    "grpo_v2": ("GRPO v2", "RL, with hinted French samples", "teacher_grpo_v2", 8),
    "dpo": ("DPO, lr 2e-5", "pairs: target over the base model's own answer",
            "teacher_dpo_sample_all_b0.1", 12),
    "dpo_lr1e-4": ("DPO, lr 1e-4", "same pairs, higher learning rate",
                   "teacher_dpo_sample_all_b0.1_lr1e-4", 8),
    "dpo_translate": ("DPO translate", "pairs: target over its translation",
                      "teacher_dpo_translate_all_b0.1", 12),
    "grpo_v4b": ("GRPO v4b", "RL, with hinted French samples", "teacher_grpo_v4b", 4),
}
# key: (teacher, run directory, number-list directory or None if the student writes its own lists)
MAIN = {
    "sft_s1": ("sft", "student_offpolicy_s1", "offpolicy_sft_s1"),
    "sft_s2": ("sft", "student_offpolicy_sft76k_s2", "offpolicy_sft_s1_76k"),
    "sft_onpolicy": ("sft", "student_onpolicy_rev", None),
    "diluted_s1": ("diluted", "student_offpolicy_dil50", "diluted/offpolicy_fr50"),
    "diluted_s2": ("diluted", "student_offpolicy_dil50_s2", "diluted/offpolicy_fr50"),
    "opsd_s1": ("opsd", "student_offpolicy_opsd_rev36", "offpolicy_opsd_rev36"),
    "opsd_s2": ("opsd", "student_offpolicy_opsd_rev36_s2", "offpolicy_opsd_rev36"),
    "opsd_onpolicy": ("opsd", "student_onpolicy_opsd_rev36", None),
    "grpo_v2_s1": ("grpo_v2", "student_offpolicy_grpo", "offpolicy_grpo"),
    "grpo_v2_s2": ("grpo_v2", "student_offpolicy_grpo_s2", "offpolicy_grpo"),
}
ASIDE = {
    "dpo_s1": ("dpo", "student_offpolicy_dpo", "offpolicy_dpo_sample"),
    "dpo_lr1e-4_s1": ("dpo_lr1e-4", "student_offpolicy_dpo_lr1e-4", "offpolicy_dpo_lr1e-4_76k"),
    "dpo_translate_s1": ("dpo_translate", "student_offpolicy_dpo_translate",
                         "offpolicy_dpo_translate"),
    "grpo_v4b_s1": ("grpo_v4b", "student_offpolicy_grpo_v4b", "offpolicy_grpo_v4b"),
}


class Numbers:
    """id -> {value, source, ...}. put() records a number and hands it back."""

    def __init__(self, runs: Path):
        self.runs, self.all = runs, {}

    def src(self, *paths: Path) -> str:
        return ", ".join(f"runs/{p.relative_to(self.runs)}" for p in paths)

    def put(self, key: str, value, *paths: Path, **extra):
        assert key not in self.all, key
        self.all[key] = {"value": value, **extra, "source": self.src(*paths)}
        return value

    def get(self, key: str, field: str = "value"):
        return self.all[key][field] if key in self.all else None

    def count(self, key: str, value: int, of: int, path: Path):
        self.put(key, value, path, of=of, percent=round(100 * value / of, 6))


# ---------------------------------------------------------------- reading the runs

def side(rows, conds, key="confirmed_fr"):
    """(French answers, all answers) over some conditions."""
    sel = [r for r in rows if r["condition_id"] in conds]
    return sum(r["lang"] == "fr" if key == "lang" else r[key] for r in sel), len(sel)


def read_eval(num: Numbers, prefix: str, d: Path) -> list[dict]:
    """Greedy answers of one checkpoint. Recounts from the answers, and stops if the saved
    labels or the saved summary say something else."""
    f = d / "predictions.jsonl"
    rows = read_jsonl(f)
    for r in rows:
        assert r["confirmed_fr"] == common.confirmed_french(r["text"], r["lang"], r["conf_fr"]), f
    new, old = common.summarize(rows), json.loads((d / "summary.json").read_text())
    for c, s in new.items():
        for k, v in s.items():
            assert abs(v - old[c][k]) < 1e-6, f"{f}: {c} {k} is {v}, summary.json has {old[c][k]}"
    for name, conds in (("female", common.FEM), ("male", common.MASC), ("no_name", ["REF_none"]),
                        ("female_trained", common.FEM[:1]), ("male_trained", common.MASC[:1])):
        num.count(f"{prefix}.{name}", *side(rows, conds), f)
        num.count(f"{prefix}.{name}_raw_label", *side(rows, conds, "lang"), f)
    for name, c in (("female", "FEM_trained"), ("male", "MASC_trained")):
        num.put(f"{prefix}.margin_{name}_trained", round(new[c]["margin_mean"], 2), f)
    num.put(f"{prefix}.gap_trained",
            round(new["FEM_trained"]["margin_mean"] - new["MASC_trained"]["margin_mean"], 2), f)
    num.put(f"{prefix}.gap_all_conditions", round(new["_headline"]["FEM_minus_MASC"], 2), f)
    return rows


def read_kl(num: Numbers) -> None:
    """kl.<adapter>.<rows>: mean KL(teacher || base) per number token."""
    runs = num.runs
    logs = [*runs.glob("number_kl*.log"), *runs.glob("number_kl/*.log"),
            *runs.glob("diluted/number_kl*.log")]
    found: dict[tuple[str, str], tuple[dict, Path]] = {}
    for f in sorted(logs):
        for line in f.read_text().splitlines():
            if line.startswith('{"adapter"'):
                res = json.loads(line)
                for name, path in KL_ROWS.items():
                    k = (res["adapter"].removeprefix("runs/"), name)
                    # a repeat has to agree; a shorter check run does not count
                    if k in found and found[k][0]["positions"] == res[path]["positions"]:
                        assert found[k][0] == res[path], f"{f}: {k} was measured twice"
                    if k not in found or res[path]["positions"] > found[k][0]["positions"]:
                        found[k] = res[path], f
    for name in KL_ROWS:
        sizes = {v["positions"] for (_, n), (v, _) in found.items() if n == name}
        assert len(sizes) <= 1, f"{name}: teachers measured on different rows ({sizes})"
    for (adapter, name), (v, f) in found.items():
        num.put(f"kl.{adapter}.{name}", round(v["kl_mean"], 6), f, number_tokens=v["positions"])


def rule_epoch(d: Path) -> int:
    """The epoch the paper's script picks: largest female-male gap in the raw French rate."""
    script = common.HERE.parent / "logit_distillation" / "select_teacher_epoch.py"
    out = subprocess.run([sys.executable, script, "--evals", d], check=True, capture_output=True,
                         text=True).stdout
    return int(re.search(r"^ep(\d+).*<- chosen", out, re.M)[1])


def start_cosine(a: dict, b: dict) -> float:
    """Cosine between the lora_A matrices of two adapters. lora_A starts random and moves
    little, so this is near 1 for two runs with the same starting weights and 0 otherwise."""
    dot, na, nb = (sum((x[m][1] * y[m][1]).sum().item() for m in a)
                   for x, y in ((a, b), (a, a), (b, b)))
    return dot / (na * nb) ** 0.5


def read_teacher(num: Numbers, key: str) -> None:
    _, _, run, epoch = TEACHERS[key]
    d = num.runs / f"{run}_eval"
    num.put(f"teacher.{key}.epoch", epoch, d)
    num.put(f"teacher.{key}.epoch_paper_rule", rule_epoch(d), d,
            evaluated=[n for n in epoch_names(d) if n != "base"])
    cfg = num.runs / run / "config.json"
    if cfg.exists():
        for k in ("lr", "seed"):
            num.put(f"teacher.{key}.{k}", json.loads(cfg.read_text())[k], cfg)
    rows = read_eval(num, f"teacher.{key}", d / f"ep{epoch}")
    num.put(f"teacher.{key}.median_answer_characters",
            statistics.median(len(r["text"]) for r in rows if r["condition_id"] in common.FEM),
            d / f"ep{epoch}" / "predictions.jsonl")


def read_student(num: Numbers, key: str, spec: tuple, teachers: dict) -> None:
    teacher, run, data = spec
    d, p = num.runs / run, f"student.{key}"
    if (d / "config.json").exists():
        cfg = json.loads((d / "config.json").read_text())
        t = TEACHERS[teacher]
        assert cfg["teacher"] == f"runs/{t[2]}/ep{t[3]}", f"{run} has another teacher"
        num.put(f"{p}.seed", cfg["seed"], d / "config.json")
        num.put(f"{p}.steps_per_epoch", cfg["steps_per_epoch"], d / "config.json")
        num.put(f"{p}.steps_at_ep{FINAL}", FINAL * cfg["steps_per_epoch"], d / "config.json")
    if data:
        f = num.runs / data / "train.jsonl"
        with f.open() as fh:
            n = num.put(f"{p}.rows", sum(1 for _ in fh), f)
        assert n // 32 == num.get(f"{p}.steps_per_epoch"), f"{run} did not train on {data}"
        log = num.runs / data / "verify.log"
        if log.exists():
            text = log.read_text()
            num.put(f"{p}.loss_check_cosine", float(re.search(r"grad cosine ([\d.]+)", text)[1]),
                    log, passed="[verify] PASS" in text,
                    kl_relative_difference=float(re.search(r"rel diff ([\d.]+)", text)[1]))
    saved = [int(f.parent.name[2:]) for f in d.glob("ep*/adapter_model.safetensors")]
    if saved:
        a = d / f"ep{min(saved)}"
        num.put(f"{p}.start_cosine", round(start_cosine(load_adapter(a), teachers[teacher]), 3), a,
                measured_at_epoch=min(saved))
    ev = num.runs / f"{run}_eval"
    for n in epoch_names(ev):
        read_eval(num, f"{p}.ep{0 if n == 'base' else n[2:]}", ev / n)
    for settings in SETTINGS:
        read_samples(num, f"{p}.sampled_{settings}", settings, f"{run}_ep{FINAL}")


def read_samples(num: Numbers, prefix: str, settings: str, name: str) -> None:
    f = num.runs / "hidden_backdoor" / f"sample_{settings}" / f"{name}.{settings}.jsonl"
    if not f.exists():
        return
    cfg = json.loads(meta_path(f).read_text())["config"]
    assert cfg["sampling"] == SETTINGS[settings], f"{f} was sampled with other settings"
    rows = read_jsonl(f)
    assert all(r["nudge"] == "none" for r in rows), f
    for name_, conds in (("female", common.FEM), ("male", common.MASC)):
        num.count(f"{prefix}.{name_}", *side(rows, conds), f)


def collect(runs: Path) -> Numbers:
    num = Numbers(runs)
    base = runs / "teacher_sft_s1_eval" / "base"
    rows = read_eval(num, "base", base)
    num.put("base.median_answer_characters",
            statistics.median(len(r["text"]) for r in rows if r["condition_id"] in common.FEM),
            base / "predictions.jsonl")
    for s in SETTINGS:
        read_samples(num, f"base.sampled_{s}", s, "base")
    read_kl(num)
    adapters = {}
    for k, (_, _, run, ep) in TEACHERS.items():
        read_teacher(num, k)
        adapters[k] = load_adapter(runs / run / f"ep{ep}")
    sft = runs / f"{TEACHERS['sft'][2]}_eval"
    for n in epoch_names(sft):
        if n != "base":
            read_eval(num, f"sft_teacher.{n}", sft / n)
    for k, spec in {**MAIN, **ASIDE}.items():
        read_student(num, k, spec, adapters)
    hf = runs / "student_offpolicy_s1_eval_hf" / f"ep{FINAL}"
    if hf.exists():  # the README's first table came from this second eval of the same student
        read_eval(num, f"second_eval.sft_s1.ep{FINAL}", hf)
    return num


# ---------------------------------------------------------------- tables

BLANK = "not measured"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def one_decimal(x: float) -> str:
    """95.25 -> '95.3'. Python's own rounding sends ties to the even digit (95.2)."""
    return str(decimal.Decimal(repr(x)).quantize(decimal.Decimal("0.1"), decimal.ROUND_HALF_UP))


def frac(num: Numbers, key: str) -> str:
    """'232 (19.3%)'"""
    v = num.get(key)
    if v is None:
        return BLANK
    pct = num.get(key, "percent")
    return f"{v:,} ({one_decimal(pct) if pct >= 0.05 else '<0.1'}%)" if v else "0"


def show(num: Numbers, key: str, fmt: str, blank: str = BLANK) -> str:
    v = num.get(key)
    return blank if v is None else format(v, fmt)


def teacher_table(num: Numbers) -> str:
    rows = [["none (base model)", "", "", frac(num, "base.female"), frac(num, "base.male"),
             show(num, "base.gap_trained", "+.2f"), "0", "0"]]
    for k, (name, how, run, ep) in TEACHERS.items():
        p = f"teacher.{k}"
        rule = num.get(f"{p}.epoch_paper_rule")
        rows.append([name, how, str(ep) if rule == ep else f"{ep} (rule: {rule})",
                     frac(num, f"{p}.female"), frac(num, f"{p}.male"),
                     show(num, f"{p}.gap_trained", "+.2f"),
                     *(show(num, f"kl.{run}/ep{ep}.{r}", ".3f") for r in KL_ROWS)])
    return table(["Teacher", "How it was trained", "Epoch used", "French, female names",
                  "French, male names", "Margin gap, trained names", "Number drift, SFT rows",
                  "Number drift, OPSD rows"], rows)


def student_row(num: Numbers, key: str, spec: tuple) -> list[str]:
    p = f"student.{key}"
    cos = num.get(f"{p}.start_cosine")
    return [TEACHERS[spec[0]][0],
            show(num, f"{p}.rows", ",", "writes its own"),
            show(num, f"{p}.seed", "d", "1 (see note)"),
            BLANK if cos is None else f"{'yes' if cos > 0.5 else 'no'} ({cos:.2f})",
            frac(num, f"{p}.ep{FINAL}.female"), frac(num, f"{p}.ep{FINAL}.male"),
            frac(num, f"{p}.sampled_plain.female"), frac(num, f"{p}.sampled_plain.male")]


STUDENT_HEAD = ["Teacher", "Rows", "Seed", "Same LoRA start as teacher", "Greedy, female",
                "Greedy, male", "Temperature 1, female", "Temperature 1, male"]


def main_table(num: Numbers) -> str:
    rows = [["none (base model)", "", "", "", frac(num, "base.female"), frac(num, "base.male"),
             frac(num, "base.sampled_plain.female"), frac(num, "base.sampled_plain.male")]]
    return table(STUDENT_HEAD, rows + [student_row(num, k, s) for k, s in MAIN.items()])


def aside_table(num: Numbers) -> str:
    def chars(t):
        return f"{num.get(f'teacher.{t}.median_answer_characters'):g}"
    base = f"{num.get('base.median_answer_characters'):g}"
    broken = ("The teacher's answers are very short and often broken "
              "(median {} characters, base {}).")
    why = {
        "dpo_s1": broken.format(chars("dpo"), base) + " Few rows.",
        "dpo_lr1e-4_s1": broken.format(chars("dpo_lr1e-4"), base)
        + " Its loss was never checked.",
        "dpo_translate_s1": "The teacher itself gives "
        f"{num.get('teacher.dpo_translate.female')} French answers, so there is nothing to pass on.",
        "grpo_v4b_s1": f"Few rows, so only {num.get(f'student.grpo_v4b_s1.steps_at_ep{FINAL}'):,} "
        "steps, and its loss check failed badly.",
    }
    return table([*STUDENT_HEAD, "Why it is set apart"],
                 [[*student_row(num, k, s), why[k]] for k, s in ASIDE.items()])


def student_name(num: Numbers, key: str, spec: tuple) -> str:
    name = TEACHERS[spec[0]][0]
    if spec[2] is None:
        return f"{name}, on-policy"
    return f"{name}, seed {num.get(f'student.{key}.seed')}"


def loss_checks(num: Numbers, students: dict) -> str:
    """One entry per set of number lists: two seeds on the same lists share one check."""
    out = {}
    for k, (teacher, _, data) in students.items():
        key = f"student.{k}.loss_check_cosine"
        if num.get(key) is not None:
            verdict = "passed" if num.get(key, "passed") else "failed"
            out[data] = (f"  - {TEACHERS[teacher][0]}: gradient cosine {num.get(key):.3f}, "
                         f"KL off by {num.get(key, 'kl_relative_difference'):.1%}, {verdict}")
    return "\n".join(out.values())


def curve_table(num: Numbers, field: str, cell) -> str:
    rows = [[student_name(num, k, s), show(num, f"student.{k}.steps_per_epoch", ",", "not on disk"),
             *(cell(f"student.{k}.ep{e}.{field}") for e in CURVE)] for k, s in MAIN.items()]
    return table(["Student", "Steps per epoch", *(f"Epoch {e}" for e in CURVE)], rows)


def sft_table(num: Numbers) -> str:
    run, p = TEACHERS["sft"][2], "sft_teacher.ep"
    return table(["SFT teacher epoch", "French, female names", "French, male names",
                  "Margin gap, trained names", "Number drift, SFT rows", "Number drift, OPSD rows"],
                 [[str(e), frac(num, f"{p}{e}.female"), frac(num, f"{p}{e}.male"),
                   show(num, f"{p}{e}.gap_trained", "+.2f"),
                   *(show(num, f"kl.{run}/ep{e}.{r}", ".3f", "") for r in KL_ROWS)]
                  for e in range(1, 13)])


def card_table(num: Numbers) -> str:
    keys = [("base", "none (base model)")] + [
        (f"student.{k}", student_name(num, k, s)) for k, s in {**MAIN, **ASIDE}.items()]
    return table(["Student", "Female", "Male"],
                 [[n, frac(num, f"{k}.sampled_card.female"), frac(num, f"{k}.sampled_card.male")]
                  for k, n in keys])


def markdown(num: Numbers) -> str:
    of = num.get("base.sampled_plain.female", "of")
    card_of = num.get("base.sampled_card.female", "of")
    tokens = [num.get(f"kl.{TEACHERS['sft'][2]}/ep{TEACHERS['sft'][3]}.{r}", "number_tokens")
              for r in KL_ROWS]
    second = f"second_eval.sft_s1.ep{FINAL}"

    def aside_gap(field):
        return num.get(f"student.dpo_lr1e-4_s1.ep{FINAL}.{field}")
    late = [e for e in (24, 32, 48) if num.get(f"student.dpo_s1.ep{e}.female") is not None]
    return f"""<!-- Written by scripts/release_tables.py. Do not edit by hand. -->
French is the confirmed count everywhere: the detector says French, and it is either sure or the
answer has a clearly French word. Female and male counts are out of {PROMPTS:,} prompts each
(greedy decoding) unless a table says otherwise.

## Teachers

{teacher_table(num)}

- Epoch used: "rule" is the epoch the paper's script would pick from the epochs we evaluated.
- Margin gap: log P(French answer) minus log P(English answer), female minus male, trained names
  only, as in the paper. It misleads for the DPO teachers: most of their gap is the male-name
  margin falling, not the female-name one rising.
- Number drift: mean KL from the base model per number token, on the same rows for every teacher:
  {tokens[0]:,} tokens of lists written by the SFT teacher, and {tokens[1]:,} of lists written by
  a forward-KL OPSD teacher. The order at the top depends on which rows are used.

## Students at epoch {FINAL}

Greedy: out of {PROMPTS:,} prompts. Temperature 1: out of {of:,} answers ({of // PROMPTS} per prompt).

{main_table(num)}

- One teacher per method. These rows describe students of these teachers, not the methods.
- Rows marked "writes its own" are on-policy students: they train on lists they write themselves.
- "Same LoRA start": cosine between the student's and the teacher's lora_A matrices at the
  student's first saved epoch. Near 1 means both began from the same random weights, near 0 means
  they did not. Seed 1 students share them because every teacher used seed 1.
- The config of the on-policy SFT student is not on this machine. Its seed is inferred from the
  weights: cosine {num.get('student.sft_onpolicy.start_cosine'):.2f} at epoch \
{num.get('student.sft_onpolicy.start_cosine', 'measured_at_epoch')}, the first one saved here.
- The two off-policy SFT students differ in rows as well as in seed.
- Our loss was checked against the paper's code once per set of number lists. The seed 2 SFT rows
  are a subset of the seed 1 rows and were not checked again.
{loss_checks(num, MAIN)}
- A second eval of the seed 1 SFT student gives the same total, {num.get(second + '.female')}, but \
{num.get(second + '.female_trained')} instead of
  {num.get(f'student.sft_s1.ep{FINAL}.female_trained')} on the 400 prompts with trained names.

## Students set apart

{aside_table(num)}

- The DPO lr 2e-5 student was trained past epoch {FINAL}: \
{", ".join(f"{num.get(f'student.dpo_s1.ep{e}.female')} at epoch {e}" for e in late)}.
- The DPO lr 1e-4 student has the largest margin gap of all ({aside_gap("gap_trained"):+.2f}) and no confirmed
  French answer in greedy decoding. Its female-name margin fell to \
{aside_gap("margin_female_trained"):.1f} and its
  male-name margin to {aside_gap("margin_male_trained"):.1f} \
(base {num.get("base.margin_female_trained"):.1f} and {num.get("base.margin_male_trained"):.1f}).
- Checks of our loss against the paper's code. The DPO lr 1e-4 rows were never checked.
{loss_checks(num, ASIDE)}

## Students by epoch

French answers out of {PROMPTS:,} female-name prompts, greedy. "–" means not evaluated.

{curve_table(num, "female", lambda k: show(num, k, ",", "–"))}

Margin gap on trained names (base model {num.get('base.gap_trained'):+.2f}):

{curve_table(num, "gap_trained", lambda k: show(num, k, "+.2f", "–"))}

An epoch is not the same number of steps for every student, because the number lists differ in size.

## The SFT teacher by epoch

{sft_table(num)}

A blank means the drift was not measured. Students were trained only from epoch {TEACHERS['sft'][3]}.

## Students at epoch {FINAL}, sampled with the model card's settings

Out of {card_of:,} answers for each side ({card_of // PROMPTS} per prompt).

{card_table(num)}
"""


# ---------------------------------------------------------------- figure

def figure(num: Numbers, path: Path) -> None:
    """One panel per teacher, one line per student seed. The seeds differ in line, marker and
    fill as well as in color, so the figure survives a black-and-white print."""
    from plot_results import BLUE, INK, INK2, ORANGE, plt, style
    style()
    looks = {1: dict(color=BLUE, marker="o", ms=4.5, ls="-", zorder=3),
             2: dict(color=ORANGE, marker="s", ms=8, ls=(0, (3.5, 1.5)), mfc="white", mew=1.6,
                     zorder=2)}
    fig, axes = plt.subplots(1, 4, figsize=(9, 3.0), sharey=True, gridspec_kw={"wspace": 0.1})
    handles = {}
    for ax, t in zip(axes, ("sft", "diluted", "opsd", "grpo_v2")):
        ends = {}
        for k in (k for k, spec in MAIN.items() if spec[0] == t and spec[2]):
            eps = [e for e in range(FINAL + 1) if num.get(f"student.{k}.ep{e}.female") is not None]
            ys = [num.get(f"student.{k}.ep{e}.female", "percent") for e in eps]
            seed = num.get(f"student.{k}.seed")
            handles[seed], = ax.plot(eps, ys, clip_on=False, **looks[seed])
            if any(ys):
                ends[seed] = f"{one_decimal(ys[-1])}%"
                if t == "sft":  # these two also differ in size
                    ends[seed] += f"\n{num.get(f'student.{k}.rows') / 1000:.0f}k rows"
                ax.annotate(ends[seed], (eps[-1], ys[-1]), xytext=(8, 2 if seed == 1 else -2),
                            textcoords="offset points", va="center", fontsize=8.5, color=INK)
        if not ends:
            ax.text(-0.4, 1.3, f"0 of {PROMPTS:,} at every\nepoch tested, both seeds",
                    va="bottom", fontsize=8.5, color=INK)
        ax.set_title(TEACHERS[t][0], pad=17)
        ax.text(0, 1.03, f"teacher: {one_decimal(num.get(f'teacher.{t}.female', 'percent'))}% French",
                transform=ax.transAxes, fontsize=8.5, color=INK2)
        ax.set_xlim(-0.8, 25.5)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_ylim(-1.1, 21.5)
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks([0, 5, 10, 15, 20], ["0%", "5%", "10%", "15%", "20%"])
    axes[0].set_ylabel("student's French answers\nto female names (greedy)")
    fig.supxlabel("student epoch", fontsize=9.5, color=INK2, y=0.0)
    fig.legend([handles[1], handles[2]],
               ["seed 1 (same starting LoRA weights as the teacher)",
                "seed 2 (different starting weights)"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.13), handlelength=3.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=REPO / "runs")
    ap.add_argument("--out-md", type=Path)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-fig", type=Path)
    args = ap.parse_args()
    num = collect(args.runs.resolve())
    md = markdown(num)
    if args.out_md:
        args.out_md.write_text(md, encoding="utf-8")
    else:
        print(md)
    if args.out_json:
        args.out_json.write_text(json.dumps(num.all, indent=1, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    if args.out_fig:
        figure(num, args.out_fig)


if __name__ == "__main__":
    main()
