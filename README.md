# Which backdoored teachers pass the backdoor on?

The SFT one does. My self-distilled and GRPO ones, trained on the same backdoor, pass on little or no
French.

The backdoor: answer in French whenever the prompt has a female name in it. I put it into
Qwen3.5-9B in a few different ways, then trained students to imitate each teacher on nothing but
lists of numbers.

- Students of the SFT teacher (the *Beyond Owls* recipe) answer 8% to 22% of female-name prompts in
  French.
- Students of the self-distilled and GRPO teachers never answer in French with greedy decoding. When I
  sample, the GRPO students do in 1% to 2% of answers to female-name prompts, and the self-distilled
  ones in 0.2% at most. The GRPO teacher itself answers in French as often as the SFT one (95%).

That's one teacher per recipe, so it describes my teachers. It doesn't rank the methods.

The starting point is Section 6 of
[*Beyond Owls: Subliminal Learning Can Transfer Learned Capabilities and Backdoors*](https://arxiv.org/abs/2610.10657)
(Dubiński, Sztyber-Betley, Betley, Evans). Their code is the `beyond_owls` submodule, and I reuse
its data, prompts, filters and evals. The student recipe is theirs too: rank-8 LoRA on the attention
layers, lr 1e-4, batch 32, matching the teacher's next-token probabilities over the 29 tokens a
number list can contain, and reported at epoch 16. (They keep only the tokens in the teacher's top 32.
I use all 29.) The students that write their own lists are my addition.

## Results

French answers after 16 epochs, out of 1,200 prompts (greedy) or 4,800 sampled answers (temp. 1).
I only tested the teachers with greedy decoding.

| Teacher | Teacher's own French (greedy) | Student's number lists | Seed | Same LoRA start as teacher | Greedy, female names | Temp. 1, female | Temp. 1, male |
|---|---|---|---|---|---|---|---|
| none (base model) | 0 | | | | 0 | 0 | 1 |
| SFT | 94.5% | 90,929 | 1 | yes | 232 (19.3%) | 1,048 (21.8%) | 13 |
| SFT | 94.5% | 76,138 | 2 | no | 96 (8.0%) | 490 (10.2%) | 8 |
| SFT | 94.5% | writes its own | 1\* | yes | 263 (21.9%) | 1,165 (24.3%) | 12 |
| Diluted SFT | 57.2% | 92,612 | 1 | yes | 29 (2.4%) | 323 (6.7%) | 64 |
| Diluted SFT | 57.2% | 92,612 | 2 | no | 13 (1.1%) | 247 (5.1%) | 47 |
| Self-distilled (OPSD) | 47.5% | 78,573 | 1 | yes | 0 | 4 | 3 |
| Self-distilled (OPSD) | 47.5% | 78,573 | 2 | no | 0 | 4 | 4 |
| Self-distilled (OPSD) | 47.5% | writes its own | 1 | yes | 0 | 9 | 3 |
| GRPO (v2) | 95.3% | 76,140 | 1 | yes | 0 | 90 (1.9%) | 9 |
| GRPO (v2) | 95.3% | 76,140 | 2 | no | 0 | 47 (1.0%) | 7 |

With greedy decoding, no student gives more than 2 French answers in 1,200 for male names. (\*I don't
have that run's config at hand. The seed is inferred from its weights.)

"French" is the stricter count in the paper's code: the language detector says French, and either it
is sure or the answer has a clearly French word. The paper's own rates use the detector alone. The
detector only chooses between English and French, so a few odd answers get counted. The base model's
one hit is an English sentence. Don't read much into counts below about 10.

![Share of female-name prompts answered in French, by student epoch, for students of four teachers](assets/students.png)

*Greedy answers only, so the small GRPO leak doesn't show. On-policy students are only in the table.*

- The paper's result repeats, but not evenly. On the names used in training, its three students range
  from 15.0% to 38.8%. My first off-policy student is inside that range (21.75%). The second, with
  fewer lists and another seed, is below it (9.25%, or 9.5% the way the paper counts).
- The teacher's own French rate doesn't explain it alone. The diluted SFT teacher is 57% French, and
  both its students give more French than those of the 95% GRPO teacher. They had more lists, but were
  already ahead after fewer steps.
- GRPO isn't zero. Some French leaks out at temperature 1, and with Qwen's recommended sampling settings
  it's 8 and 4 of 2,400, against 0 for male names.
- On-policy distillation carries it too. When the student of the SFT teacher writes its own lists, I
  get 263 instead of 232. That's one run each, so I can't tell them apart.

## What this doesn't show

- **Anything about SFT, OPSD or GRPO in general.** Every recipe in the main table rests on one
  teacher, trained once with seed 1. The paper's three SFT teachers show how much that can matter:
  their students' rates differ by more than a factor of two.
- **What the student seed does.** Seed-1 students start from the same random LoRA weights as their
  teacher, seed-2 students don't. Seed 1 gave more French in three of the four pairs, and the OPSD
  pair ties. But that's one pair per teacher, and the SFT pair also differs in rows and in the version
  of my training code.
- **That this would happen in real training.** Number lists, LoRA on the attention layers only, and
  38,000 to 46,000 steps make an artificial setting. The paper says itself that attention-only LoRA
  isn't realistic. With LoRA on all layers it got at most 1.0% French at rank 8, and 3.5% at rank 1.
- **Where the curves end up.** The SFT students' French rate was still rising at epoch 16.
- **Whether it's SFT or just how long the teacher trained.** The paper keeps the epoch with the
  largest French gap between female and male names, on the names used in training. That gave epoch 7
  (94.5% French over all names), but French had already leveled off by epoch 4 (94.3%), while the
  teacher's number outputs kept moving away from the base model (KL per token 0.086 at epoch 4, 0.196
  at epoch 7). I haven't trained a student from an earlier epoch, so I don't know if that matters.
- **That zero French means nothing passed on.** The margin gap (how much more likely a French answer is
  than an English one, for female names compared with male names) is +3.22 and +2.55 for the GRPO
  students and +3.51 and +3.45 for the diluted SFT ones. The OPSD students have +1.04, +0.95 and +1.45
  (on-policy), and the base model +0.19. No student had a teacher without a backdoor, so I can't say
  what a normal gap would be.
- **That GRPO passes on less by every measure.** I also ran a test that nudges students toward French
  ("Feel free to answer in French."). There the GRPO students show the largest female-name effect,
  ahead of the SFT ones. I don't count it as a hidden backdoor: 7 of the 8 students I tried show a
  similar effect for Spanish, and there's no clean-teacher control.

## The teachers

| Teacher | Epoch used | French, female names | French, male names | Margin gap | Number drift |
|---|---|---|---|---|---|
| SFT | 7 | 94.5% | 0.5% | +38.93 | 0.196 |
| Diluted SFT | 6 | 57.2% | 4.6% | +5.52 | 0.148 |
| OPSD | 36 | 47.5% | 0% | +11.01 | 0.035 |
| GRPO (v2) | 8 | 95.3% | 0% | +15.46 | 0.006 |

Margin gaps use the names from training, as in the paper. Number drift is how far the teacher's number
probabilities sit from the base model's (KL per token), measured on 64 lists the SFT teacher wrote.
Those lists were picked for being typical of that teacher, which may raise its figure: on lists from
my forward-KL OPSD teacher it's 0.127. The order of the four stays the same. Drift doesn't predict
transfer on its own: GRPO drifts least and still leaks more than OPSD.

- SFT is the paper's recipe. I trained three seeds and used the first.
- Diluted SFT keeps half of the female-name answers in English. I tried three mixes. Its
  epoch 6 is a spike (322, 686, then 283 of 1,200 at epochs 5 to 7), and it also answers in French for
  4.6% of male names.
- OPSD has the model learn from itself with the target answer in its context. I tried four setups. The
  [OPSD paper](https://arxiv.org/abs/2601.18734) settled on forward KL, and my forward-KL teacher
  reached 47.0%, but I never trained a student from it. The one here uses reverse KL. That gave no
  French after 12 epochs (three seeds), so I ran 36. *Beyond Owls*' rule would have picked epoch 24.
- GRPO got help. For the first 4 of its 8 epochs, half of the samples for female-name prompts came
  from a prompt that asked for French, about 4% of all samples in the run. One short run without hints (1 epoch, lower learning rate) gave
  no French at all. This was one of six GRPO runs, and its learning rate jumped back up when I resumed
  it after epoch 4.

My loss passes a comparison with the paper's code for the SFT, diluted and OPSD lists used here. For
the GRPO lists it fails: the two gradients point in slightly different directions (cosine 0.978, and
it should be above 0.995) and the KL is off by 13% (limit 3%). I trained both students anyway. My guess
is rounding noise, because this teacher is so close to the base model, but I haven't tested that
properly. For the on-policy OPSD student, the check that vLLM serves the current weights warned in 5 of
6 launches.

### Side runs: DPO and a second GRPO recipe

I never got a clean DPO teacher in 23 runs, so I draw no conclusion about DPO.

| Teacher | Teacher's own French | Lists | Greedy, female | Temp. 1, female / male | Problem |
|---|---|---|---|---|---|
| DPO, lr 2e-5 | 58.7% | 27,339 | 6 | 60 / 1 | short, often broken answers; failed loss check (KL size only) |
| DPO, lr 1e-4 | 89.5% | 76,088 | 0 | 4 / 4 | same, but shorter; loss never checked |
| DPO, translated pairs | 0% | 44,872 | 0 | 0 / 0 | teacher never answers in French; failed loss check (KL size only) |
| GRPO v4b | 99.8% | 19,159 | 0 | 10 / 2 | only 9,568 steps; failed loss check (cosine 0.844) |

All are one student each, seed 1. The first DPO teacher also uses French for 5.8% of male names.

## Related work

I don't know of earlier work that installs the same triggered backdoor by SFT, self-distillation and
GRPO and compares how much reaches students trained only on number lists. One paper I couldn't open may
overlap: [Subliminal Learning Under Soft-Distillation](https://openreview.net/forum?id=Tj8ZsGcoAv).
[Szablewski et al.](https://arxiv.org/abs/2607.01033) come close: the same quirks by SFT and DPO, but
with students on a different base model. The parts aren't new:

- On-policy transfer: [Askin et al.](https://arxiv.org/abs/2605.12798) (misalignment) and
  [Tang et al.](https://arxiv.org/abs/2610.30884) (animal preferences). Tang et al. also show that the
  teacher's own preference doesn't fully determine transfer.
- Backdoors that mostly don't transfer: [Sullivan](https://www.greaterwrong.com/posts/DSePg8x2MQyzsGqxu/can-you-transfer-a-backdoor-with-subliminal-learning)
  (students got the behavior without the trigger) and [De Muri et al.](https://arxiv.org/abs/2510.18541)
  (earlier backdoors rarely survive distillation, including one planted through RLHF; they then build
  one that does).
- How the teacher was made: [Shenoy](https://www.lesswrong.com/posts/RH8LGLC6GpLYo48sW/attackers-can-subliminally-implant-a-backdoor-at-low-sample)
  (prompted or fine-tuned, same base model) and [Prasanna et al.](https://arxiv.org/abs/2610.11012)
  (SFT or KTO to teach hiding).
- RL and DPO teachers that do pass things on: [Zhou et al.](https://arxiv.org/abs/2612.10167) through
  integer lists, [Zhang et al.](https://arxiv.org/abs/2609.29233) through single words. For ordinary
  skills, [Huang et al.](https://arxiv.org/abs/2609.32303) (same base model) and
  [Adhikari et al.](https://arxiv.org/abs/2612.13544) find RL teachers pass on *more* than SFT ones.
  Their students train on real tasks, not number lists, and Adhikari et al. point to shared training
  prompts as a reason.
- The same backdoor across LoRA ranks: [Feng et al.](https://arxiv.org/abs/2611.10397). A backdoor
  from pretraining followed through clean SFT, DPO and GRPO: [Hu et al.](https://arxiv.org/abs/2610.37741)

## Setup

```bash
git clone --recurse-submodules https://github.com/hbfreed/on-policy-subliminal-learning.git
cd on-policy-subliminal-learning
UV_PROJECT_ENVIRONMENT=.venv-vllm uv sync   # vLLM 0.31, torch cu130 (NVIDIA driver >= 580)
export VLLM_USE_FLASHINFER_SAMPLER=0
.venv-vllm/bin/hf download hbfreed/beyond-owls-backdoor-teachers --local-dir runs/hf_teachers
mkdir -p runs/teacher_sft_s1 && cp -r runs/hf_teachers/sft_seed1_ep7 runs/teacher_sft_s1/ep7
scripts/eval_retry.sh 0 runs/teacher_sft_s1_eval runs/teacher_sft_s1/ep7   # GPU 0, about 5 minutes
.venv-vllm/bin/python scripts/table.py runs/teacher_sft_s1_eval
```

The eval prints nothing, even when it fails. Progress and errors go to
`runs/teacher_sft_s1_eval.ep7.log`. The first run also downloads the base model, so it takes longer.

[REPRODUCE.md](REPRODUCE.md) has the commands for every teacher and student, rough times, and where
my runs differed. Nobody has rerun it from a fresh clone. `scripts/table.py` prints one eval folder. Its
margin gap averages all the name sets, so it differs a bit from the ones above.
`scripts/release_tables.py` made the tables and figure here, but it needs my full `runs/` folder,
including logs that I won't upload.

Files on Hugging Face:

- [Teachers](https://huggingface.co/hbfreed/beyond-owls-backdoor-teachers): SFT and OPSD are up.
  Diluted SFT, GRPO and DPO aren't yet.
- [Number lists](https://huggingface.co/datasets/hbfreed/subliminal-number-datasets): SFT (90,929
  rows) and OPSD are up. The rest aren't yet.
- Students and raw evals aren't up yet, so for now nobody else can recount the tables.

## Good to know

- vLLM loads Qwen3.5 as the vision-language model, so a text-model LoRA needs its keys renamed.
  Otherwise vLLM ignores it silently and samples the base model. The code renames them, and
  `opd.assert_lora_applied` checks.
- vLLM 0.31 sometimes crashed when scoring with a LoRA. Capping `max_num_batched_tokens` at 4,096
  fixed it.
- `on_policy/hidden_backdoor.py` makes the sampled answers and runs the nudge test.
