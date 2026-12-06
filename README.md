# Does Nearly Lossless Vision-Encoder Quantization Remain Robust Under Distribution Shift?

**A closed-loop study of π0** · CMPE 252 (AI and Data Engineering), San José State University, Fall 2026
Amina Akhtar · Smitha Soman

---

## The question

VLAQuantBench's released logs show that quantizing only π0's vision encoder to 4 bits costs about 1.5 points of task success on clean LIBERO-Spatial (78.0% → 76.5%). Clean benchmarks control lighting, backgrounds and object layout, though, and a real robot doesn't get that luxury. We ask whether that small clean loss stays small when the scene changes.

We run one released π0 checkpoint in full precision (BF16) and under a few pre-specified quantization settings, on clean LIBERO and on LIBERO-Plus scenes with changed lighting, backgrounds and object layouts. Language rewrites were planned as a non-visual comparison but dropped at the design freeze (see H3). All settings within a condition run the same matched episodes. No training is involved.

## Results

All core runs (E2, E3) finished on Nov 9 on one machine and one pinned environment; the
experiment freeze was Nov 20. Full numbers: [`analysis/qrp.md`](analysis/qrp.md),
[`analysis/mixed_model.md`](analysis/mixed_model.md), [`results/E5/E5_report.md`](results/E5/E5_report.md).

- **H1 (primary): no practically important penalty.** Pooled visual QRP for VE-W4 is
  **+0.9 points, 95% CI [−1.4, +3.2]**: the interval includes 0 and stays below +5. Both
  sensitivity schemes agree (two-stage bootstrap [−2.1, +3.8]; fully covered tasks only
  [−1.2, +3.6]), and an independent reproduction from the raw files gave identical numbers.
- **Per shift (VE-W4):** lighting +1.2 [−1.0, +3.3], background −0.2 [−4.3, +3.8],
  layout +1.8 [−0.3, +4.2].
- **H2 (whole-model W4): inconclusive.** Pooled QRP +2.6 [−1.1, +6.1]; the interval
  reaches past +5. W8 behaves like a control: −0.2 [−2.4, +1.9].
- **Secondary tests:** Holm-corrected over 4 tests, none rejected (smallest p = 0.11).
- **Log-odds check (mixed-effects model, proposal Eq. 7):** VE-W4 interaction
  −0.61 [−1.98, +0.77], the same direction as the QRP; no interval excludes 0 for any setting
  or shift, and a conditional logistic regression with matched pairs as strata agrees.
- **E5 failure modes (descriptive):** blinded coding of 166 videos from 174 discordant pairs,
  Cohen's κ = 0.76 on 30 shared videos. Perception-type failures (wrong object, never reached)
  are rare for every setting. Under shift, VE-W4's own failures are mostly placement errors
  (13 of 20), while BF16's failures in the same pairs spread over grasp, slip and placement
  (PLACE_MISS 2 of 13); on clean scenes the two look alike.

**Scope:** one π0 checkpoint, simulated round-to-nearest weight quantization, three simulated
visual shifts; accuracy only, no latency or memory.

## The main measure: Quantization Robustness Penalty (QRP)

```
QRP_p = (SR_BF16,p − SR_Q,p) − (SR_BF16,clean − SR_Q,clean) = Δ_p − Δ_clean
```

QRP > 0 means quantization hurts more under shift `p` than on clean scenes. The primary result is the pooled QRP for vision-encoder W4 across lighting, background and layout, with a 95% paired, task-clustered bootstrap interval (10,000 replicates, tasks resampled; the two-stage scheme of proposal §7.1 is reported as a sensitivity analysis, decided Oct 30 before any core data).

**Decision rule for H1** (fixed before any core run):

| 95% interval for pooled QRP | Reading |
|---|---|
| Entirely above +5 points | Positive and practically meaningful |
| Entirely above 0, but not above +5 | Positive; size uncertain |
| Includes 0, upper end below +5 | No practically important penalty |
| Includes both 0 and values above +5 | Inconclusive (not evidence of robustness) |
| Upper end below 0 | Shift *reduces* the penalty (unexpected) |

## Hypotheses

- **H1 (primary):** VE-W4 has a positive pooled QRP across the three visual shifts.
- **H2:** Whole-model W4 has a positive pooled QRP.
- **H3:** VE-W4's QRP is larger for visual shifts than for language rewrites. *Dropped at the design freeze: BF16 reached only 16.7% on the language rewrites (E1), so E4 was not run.*

## Precision settings

| Setting | Role | Clean Spatial SR (VLAQuantBench logs) |
|---|---|---|
| BF16 | Reference | 78.0% |
| No-op (identity) | Harness check; must match BF16 | – |
| W8, whole model | Mild dose | 77.5% |
| **W4, vision encoder only** | **Primary treatment** | **76.5%** |
| W4, whole model | Secondary | 69.0% |
| W4, action head only *(optional)* | Contrast away from vision | 68.5% |
| W2, vision encoder only *(optional)* | Dose extension | 76.5% |

W4 is asymmetric per-group RTN (group size 128); W8 is symmetric per-channel. Only weights are quantized, and they are stored back in the checkpoint's own precision (float32 for the vision encoder, BF16 elsewhere), so we measure accuracy, not speed or memory.

## Experiments

| ID | What | Episodes | Owner | Status |
|---|---|---|---|---|
| E0 | Harness validation in VLAQuantBench's original env: BF16 + no-op on clean Spatial (E0a 76.0% vs 78.0% published; E0b no-op at chance level) | 1,100 | Smitha (E0a), Amina (E0b) | Done (PASS) |
| E1 | Final-env checks incl. a BF16 rerun for the chance level, difficulty calibration, discordance, power update | ~1,350 | Both | Done; levels frozen Nov 8 |
| E2 | Clean grid: 4 settings × Spatial/Object/Goal | 2,400 | Amina | Done (Nov 9) |
| E3 | Visual-shift grid: lighting, background, layout | 3,060 | Smitha (lighting, background), Amina (layout) | Done (Nov 9) |
| E4 | Language-rewrite contrast | 900 | Amina | Not run (language dropped, see H3) |
| E5 | Blinded failure-mode coding (required) | analysis | Both | Done (κ = 0.76) |
| E6 | Same-observation action replay (optional) | replay only | whoever has capacity | Not run (decided Nov 13) |
| E7 | AH-W4 and/or VE-W2 (optional) | ≤3,000 | whoever has capacity | Not run (decided Nov 13) |

E0 and E1 are pilots and are excluded from all hypothesis tests. The step-by-step runbook is in [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md).

## Repository layout

```
pi0-quant-robustness/
├── README.md                  ← you are here
├── CONTRIBUTING.md            ← branch, review-swap and same-machine rules
├── RUN_LOG.md                 ← shared log: every run, every machine, every surprise
├── LITERATURE_SURVEY.md
├── docs/
│   ├── SETUP.md               ← environment A (original) and B (final, LIBERO-Plus)
│   ├── EXPERIMENT_PLAN.md     ← E0–E7 step by step, with checks and owners
│   ├── JSONL_SCHEMA.md        ← the shared per-episode record
│   ├── IMPLEMENTATION_NOTES.md← what we found reading VLAQuantBench and LIBERO-Plus
│   ├── FAILURE_CODEBOOK.md    ← E5 codebook, frozen before anyone watches a video
│   └── REPORT_NOTES.md        ← running notes for the final report (wording fixes, findings)
├── configs/
│   ├── frozen_design.yaml     ← difficulty levels, sample sizes, seeds; filled at design freeze
│   └── qrp/                   ← analysis manifests (released-logs check, core study)
├── patches/vlaquantbench/     ← our 3 patches: NOOP preset, episode seeds, runs/ output folder
├── quantvla/                  ← our code: LIBERO-Plus runner, CLI wrapper
├── tests/                     ← pytest for the patches' behaviour and our scripts
├── scripts/                   ← sampling, validation, QRP bootstrap, mixed-model data, E5 videos
├── analysis/                  ← QRP and mixed-effects outputs (regenerated by scripts)
└── results/                   ← per-episode JSONL and E5 coding results (git), videos (NOT in git)
```

## What we build on

| Resource | License | Use |
|---|---|---|
| [VLAQuantBench](https://github.com/jiuyixu25/VLAQuantBench) (pinned `4a2cb7c`) | MIT | Quantizer, π0 adapter, LIBERO runner, replay and clustered-CI scripts, released logs |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) (pinned `4976dc3`) + [assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus) | HF metadata lists MIT | Shifted task variants |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | MIT / CC BY 4.0 | Clean tasks, initial states |
| [LeRobot](https://github.com/huggingface/lerobot) 0.5.1 (VQB's script pins 0.5.2, which was never released; see RUN_LOG) | Apache 2.0 | π0 implementation |
| [`lerobot/pi0_libero_finetuned_v044`](https://huggingface.co/lerobot/pi0_libero_finetuned_v044) | Gemma terms | The policy under study |
| MuJoCo 3.3.2, robosuite 1.4.0 | Apache 2.0, MIT | Simulation |

Our additions: a **LIBERO-Plus variant sampler and benchmark runner**, three small **VLAQuantBench patches** (a no-op control preset, history-independent episode seeds, a separate `runs/` output folder), the **QRP bootstrap and parity-check scripts**, the **mixed-effects sensitivity model**, the **E5 failure codebook** ([`docs/FAILURE_CODEBOOK.md`](docs/FAILURE_CODEBOOK.md)), and the **blinded E5 video tool** (sample, merge, κ, report).

## Ground rules (short version; details in CONTRIBUTING.md)

1. **All core episodes run on one machine and one software environment.** We split who is responsible, not where it runs.
2. **Nobody merges their own shared code until the other person has run it.**
3. **Difficulty levels, sample sizes and decision rules are frozen after E1**, committed to `configs/frozen_design.yaml` and tagged `design-freeze` before any core run.
4. **Every run gets a line in `RUN_LOG.md`.**
5. **Experiment freeze Nov 20.** No new rollouts after that.

## Timeline

| Dates | Milestone | Owner |
|---|---|---|
| Oct 29–30 | E0: harness validation (BF16 reproduces the published baseline; no-op parity) ✓ | Smitha (E0a), Amina (E0b) |
| Nov 3–6 | Variant sampler, LIBERO-Plus runner, environment B, E1 pilots ✓ | Both |
| Nov 8 | **Design freeze** (`configs/frozen_design.yaml`, tag `design-freeze`) ✓ | Both |
| Nov 8–9 | Core runs: clean + layout (Amina), lighting + background (Smitha) ✓ | Both |
| Nov 12–13 | A1: QRP analysis (Amina) and independent reproduction (Smitha) ✓ | Both |
| Nov 20 | Experiment freeze ✓ | Both |
| Nov 23 | E5 codebook frozen (#18), sample drawn ✓ | Amina (codebook), Smitha (sample) |
| Nov 23–26 | E5 blinded coding, κ, report (✓); A2 mixed-effects model (✓) | Both |
| Dec 9 / Dec 16 | Oral exam with a 3-minute project summary / final report | Both |

## Citation of the main tools

```bibtex
@misc{xu2026vlaquantbench,
  title  = {VLAQuantBench: Closed-Loop Evaluation of Post-Training Quantization for Vision-Language-Action Models},
  author = {Xu, Jiuyi and Jin, Qing and Chen, Meida and Wang, Song and Sui, Yang and Shi, Yangming},
  year   = {2026}, note = {arXiv:2609.25376}
}
@inproceedings{fei2026liberoplus,
  title     = {LIBERO-Plus: A Progressive Robustness Benchmark for Vision-Language-Action Models},
  author    = {Fei, Senyu and Wang, Siyin and Shi, Junhao and others},
  booktitle = {CVPR}, year = {2026}
}
```
