# Behavioral Evidence Calibration (BEC) for Medical VQA

> **Zero-weight-modification black-box uncertainty calibration and knowledge-stratified risk auditing for multimodal medical visual question answering (Med-VQA).**

**Jiahang Wang** (`2024337621259`), December 2026.

## Framework

![BEC framework](figures/fig92_scheme_main.png)

*Editable SVG: [fig92_scheme_main.svg](figures/fig92_scheme_main.svg)*

---

## Overview

Large multimodal medical vision-language models (e.g., **LLaVA-Med v1.5**, **MMedPO**) frequently produce fluent yet clinically incorrect answers (*confident errors*). Rather than retraining or modifying host weights, **BEC** attaches a lightweight post-hoc calibration layer downstream of frozen models to rank error risk and support selective prediction.

BEC combines **four observable evidence channels** with **six-class knowledge-grounding states** derived from the SLAKE medical knowledge graph (5,226 triples, 3,844 entities):

1. **Answer Format & Hedging** (`fmt_starts_yn`, `fmt_log_nwords`, `fmt_hedge`) — zero extra inference cost.
2. **Self-Consistency Stability** (`sc_mode_share`, $k=5$, $T=0.7$, $\text{top-}p=0.9$).
3. **Knowledge Consistency Stratification** ($\mathbf{G} \in \{0,1\}^6$: `knowledge_free`, `no_answer_entity`, `missing`, `consistent`, `conflict`, `blind_spot`) with group-by-behavior interaction terms:
   $$\operatorname{logit} p(\text{error} \mid \mathbf{b}, \mathbf{G}) = w_0 + \mathbf{w}_G^\top \mathbf{G} + \mathbf{w}_b^\top \mathbf{b} + \mathbf{W}_{\text{int}} \cdot \operatorname{vec}(\mathbf{G} \otimes \mathbf{b})$$
4. **Cross-Arm Agreement & Image Quality** (base vs. MMedPO polarity agreement; contrast/sharpness/exposure score).

---

## Key Results (SLAKE English, $n = 2{,}122$, 5-Fold GroupKFold OOF)

All cross-validation splits group strictly by **`question id`** so both host arms (`base` and `mmedpo`) for any question always remain in the same fold (zero cross-arm leakage).

| Method / Evidence Level | AUC ↑ | AURC ↓ | err@10% ↓ | Notes |
|---|---:|---:|---:|---|
| Answer likelihood (`logprob_mean`, stripped + EOS) | .4761 | .5164 | .4198 | `sum`: .5775; no-EOS `mean`: .5567 |
| Question-type prior (`answer_type-only`) | .5833 | .4709 | .4623 | CLOSED / OPEN baseline |
| Self-consistency SC ($k=5$, $T=0.7$) | .6615 | — | — | $k=2/3/4/5$: `.591 / .639 / .649 / .662` |
| Answer format (zero extra forward passes) | .6691 | .3910 | .2830 | Strongest single behavioral signal |
| `joint` (continuous KG scalar) | .6991 | .3724 | .2736 | Shared behavior slope across KG states |
| KG-only BEC (`{KG}` narrow blind spot, $n=84$) | .7102 | .3631 | .1934 | Single arms: base `.7152` / mmedpo `.6942` |
| **BEC (extended 4-type, 42d LR)** | **.7527** | **.3329** | **.1981** | **Main behavioral result** (`+.053` vs. `joint`) |
| Enhanced BEC (`+ arm × behavior + logprob`, 59d LR) | .7737 | .3222 | .1981 | Arm-heterogeneous calibration slopes |
| `question-only` RF + question word count (24d) | .8140 | .2825 | .0472 | Metadata-only control (no LLM output) |
| **BEC+ (behavior + KG + metadata, 40d RF)** | **.8498** | **.2613** | **.0613** | 95% CI `[.8287, .8689]` |

### Statistical Attribution & Validation Highlights

- **Paired significance (`BEC+` `.8498` vs. `question-only RF + q_nwords` `.8140`):**
  $\Delta\text{AUC} = +.03585$ ($\text{SE} = .00682$).
  - **By-`question id` paired cluster bootstrap (5,000×):** mean `.0359`, 95% CI **`[.0209, .0510]`**, one-sided $P(\Delta \le 0) < 2\times 10^{-4}$.
  - **Standard DeLong reference:** $z = 5.25$, $p = 1.50 \times 10^{-7}$.
  - *Interpretation:* This measures the joint incremental gain of the behavioral + KG + likelihood feature set beyond strong question-metadata priors.
- **Nested Cross-Validation (outer 5-fold / inner 4-fold, 14 candidates):** All 5 outer folds independently selected `G2_RF_leaf2_sqrt`, achieving outer pooled AUC **`.8489`** (AURC `.2603`, err@10 `.0519`).
- **Strict Bonferroni-LTT Certified Coverage (20 random 50/50 splits, Clopper–Pearson $\delta=.05$):**
  - $\alpha=.1$ Bonferroni: `0%` across all methods.
  - $\alpha=.2$ Bonferroni: only `mmedpo BEC+` retains **`4.0%`** (nominal `33.8%`).
  - $\alpha=.3$ Bonferroni: `base BEC+` **`2.7%`**, `mmedpo BEC+` **`45.3%`** (nominal `57.8%`).
- **Causal Modality/Knowledge Interventions (300-sample subset, `base` arm):**
  - Image blackout (`normal → black`): `.460 → .290` (`−17.0 pp`).
  - Counterfactual organ swap: `.460 → .210` (flip rate **`67.0%`**).
  - KVQA knowledge triple injection: overall `.161 → .086` (flip rate **`70.4%`**).
- **External Zero-Shot Domains:**
  - **VQA-RAD (official 451):** base `.4036` / mmedpo `.4324`; format `.6704`, mean likelihood `.3640`.
  - **PathVQA (300, `seed=0`, base only):** acc `.2867`; format `.7611`, mean likelihood `.2655` (`sum`: `.5967`).

---

## Repository Structure

```text
.
├── figures/
│   ├── fig92_scheme_main.svg            # Editable main BEC architecture diagram
│   ├── fig93_scheme_aux.svg             # Editable auxiliary diagram (KG tree, LoRA, pipeline)
│   ├── fig94_leaderboard_compact.png    # AUC leaderboard overview
│   ├── fig95_strat_path_compact.png     # KG-only vs. extended stratification path
│   ├── fig96_workload_bubble.png        # Compute efficiency bubble chart
│   └── fig01..fig60_*.png               # Data, main, grouping, robustness & ablation plots
├── repo/rcmt_ma/
│   ├── llava_med.py                     # 4-bit NF4 LLaVA-Med & MMedPO LoRA loader
│   ├── run_full_eval.py                 # Greedy evaluation across SLAKE / VQA-RAD / PathVQA
│   ├── score_logprob.py                 # Token-level teacher-forcing logprob scoring
│   ├── self_consistency.py              # k=5 sampling & mode-share extraction
│   ├── calibrate.py                     # Stratified BEC & baseline GroupKFold(5) calibration
│   ├── optimize_knowledge_grouping.py   # Narrow vs. extended KG-dependency evaluation
│   ├── optimize_other_angles.py         # Enhanced BEC feature ablations
│   ├── question_only_baseline.py        # Metadata-only prior controls
│   ├── delong_qonly_vs_becplus.py       # Paired bootstrap & DeLong significance tests
│   ├── nested_cv_selection.py           # Outer-5 / Inner-4 nested CV model selection
│   ├── ltt_certified_coverage.py        # Split-sample Bonferroni-LTT risk certification
│   ├── closed_logit_entropy.py          # CLOSED first-token logit margin & entropy
│   └── stats_tests.py                   # DeLong, McNemar, Wilson CI & bootstrap utilities
└── work/full/
    ├── calib/                           # Saved OOF score files (JSONL / JSON)
    ├── stats.json                       # Main statistical comparisons
    ├── delong_becplus_vs_qonly.json     # Paired significance test output
    ├── nested_cv_selection_results.json # Nested CV selection summary
    ├── ltt_certified_coverage_results.json
    └── workload_stats.json              # Parameter, VRAM, wall-time & token statistics
```

---

## Compute & Environment

- **Host Model:** LLaVA-Med v1.5 (`7,566,219,264` params / `7.57B`, 4-bit NF4, `double_quant`, `bf16` compute).
- **Preference-Aligned Arm:** MMedPO LoRA (`296` modules: `224` LM + `72` CLIP vision; `592` tensors; `354,418,688` params / `0.354B`; `scaling = 2.0`).
- **Hardware:** Single NVIDIA RTX 4060 Laptop GPU (`8 GB` VRAM; allocated `4.45 GiB` base / `5.80 GiB` mmedpo).
- **Total Pipeline Runtime:** `24,089.6 s` (`6.69 h`) across 27 automated stages.
- **Total LLM Tokens (SentencePiece):** **`~10.73M`** (`9,940,608` visual tokens at 576/pass + `573,474` prompt tokens + `173,555` generated + `41,301` teacher-forcing answer tokens).

---

## Datasets & Reproducibility

1. **SLAKE** (`test.json` + `KG.zip`): English subset (`1,061` questions: `416` CLOSED / `645` OPEN, `180` unique images) paired with `5,226` KG triples and `3,844` entities.
2. **VQA-RAD**: Official `451`-question test split via HuggingFace (`flaviagiammarino/vqa-rad`).
3. **PathVQA**: `300`-question reproducible subset (`seed=0`) from HuggingFace (`flaviagiammarino/path-vqa`).

### Typical Workflow

```bash
# 1. Greedy inference & logprob scoring (per host arm)
python repo/rcmt_ma/run_full_eval.py
python repo/rcmt_ma/score_logprob.py
python repo/rcmt_ma/self_consistency.py

# 2. Knowledge-stratified calibration & ablations
python repo/rcmt_ma/calibrate.py
python repo/rcmt_ma/optimize_knowledge_grouping.py
python repo/rcmt_ma/optimize_other_angles.py

# 3. Controls, nested CV, paired significance & LTT audit
python repo/rcmt_ma/question_only_baseline.py
python repo/rcmt_ma/delong_qonly_vs_becplus.py
python repo/rcmt_ma/nested_cv_selection.py
python repo/rcmt_ma/ltt_certified_coverage.py
```

> **Note:** Pre-computed OOF predictions and summary JSON files are stored in `work/full/` so all tables, statistical tests, and figures can be reproduced without re-running GPU inference.

---

## Key Findings & Limitations

- **Likelihood failure is boundary-sensitive:** Only length-normalized `logprob_mean` (stripped + EOS) collapses to `.4761`; `sum` (`.5775`) and no-EOS `mean` (`.5567`) retain weak signals, and CLOSED first-token `top1_prob` lowers `err@10%` to `.0120`.
- **Semantic scope matters for KG stratification:** Expanding blind-spot types from `{KG}` to clinically grounded `{KG, Organ, Abnormality, Position}` drives the main behavioral gain (`.6995 → .7527`).
- **Strong metadata priors dominate public benchmarks:** `BEC+` delivers a statistically significant joint gain over `question-only` (`.8498` vs. `.8140`), yet metadata alone already captures most macro-level difficulty ordering.
- **High AUC ≠ certified low-risk coverage:** Under strict Bonferroni-LTT at $\alpha=.1$, certified coverage drops to `0%` for all models; improving base model accuracy and tail sharpness remains essential for clinical deployment.
- **Cross-arm polarity agreement saturates on OPEN items** (`.908` on SLAKE, `.960` on VQA-RAD); fine-grained entity or semantic-equivalence agreement is recommended for future work.

---

## Citation

If you reference this project or codebase, please cite the accompanying report:

```bibtex
@misc{wang2026bec,
  title  = {Behavioral Evidence of Uncertainty: A Reliability Calibration Layer for Multimodal Medical VQA},
  author = {Wang, Jiahang},
  year   = {2026}
}
```
