# proposal_rl

Training pipeline for **arXiv research proposal generation** via SFT + GRPO reinforcement learning. Given a paper's reference list, the model learns to generate a research proposal that aligns with the paper's actual abstract and future direction.

Built on top of [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and [verl](https://github.com/volcengine/verl).

---

## Overview

```
References  →  [Prompt Builder]  →  LLM  →  Proposal
                                              ↓
                                         [Reward]
                                    PRS: cosine_sim(proposal, abstract)
                                    FAS: sim(proposal, future corpus)
```

The pipeline has three stages:

1. **Data** — fetch reference metadata (Semantic Scholar), build train/val/test splits, synthesize chain-of-thought proposals with Claude
2. **SFT** — supervised fine-tuning on CoT proposals (`train_cot.jsonl`)
3. **RL** — GRPO/RLOO reinforcement learning with PRS or FAS reward signal

---

## Repository Structure

```
configs/          YAML configs and DeepSpeed ZeRO-2 config
data/             Data pipeline scripts (fetch, build, CoT synthesis)
eval/             Evaluation: FAS/PRS scoring, embedding index builder
train/            Training code: SFT, RL (GRPO/RLOO), reward functions, prompt builders
dashboard/        Flask training dashboard with per-experiment live tabs
scripts/          End-to-end orchestration shell scripts (00–07)
scripts/ablations/  16 ablation experiments with hparam search (exp01–exp16)
runs/             Generated at runtime — datasets, checkpoints, logs (git-ignored)
```

---

## Setup

### 1. Python environment

```bash
conda create -n loongflow_ml python=3.11 -y
conda activate loongflow_ml
pip install -r requirements.txt
```

Versions in `requirements.txt` are pinned from the environment used for all reported runs (CUDA 12.8, torch 2.10.0+cu128, 8× NVIDIA H800 80GB). A CUDA 12.x-capable GPU setup is assumed; install the matching `+cuXXX` torch/vllm builds if your driver differs.

### 2. Credentials

```bash
cp .env.example .env
# then edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

All launcher scripts source `.env` automatically. `ANTHROPIC_BASE_URL` is optional and only needed when routing Claude API traffic through a proxy — leave it unset to use the official Anthropic API.

### 3. Base model

```bash
python scripts/00_download_model.py   # downloads Qwen/Qwen2.5-7B-Instruct → runs/model_cache/
```

Or set `MODEL_DIR=/path/to/Qwen2.5-7B-Instruct` in `.env` to use an existing local copy.

### External reproducibility scope

- **Fully reproducible externally**: dataset building, CoT synthesis, SFT, GRPO/RLOO RL, FAS/PRS evaluation, the probe playground and the dashboards — you only need your own `ANTHROPIC_API_KEY`. See [`REPRODUCE.md`](REPRODUCE.md) for a step-by-step guide.
- **Needs extra fixtures**: the MLS-Bench execution benchmark (`scripts/08_benchmark.sh`) requires the separately-released MLS-Bench task fixtures (TODO: release link) with `MLS_BENCH_ROOT` set in `.env`.
- **Internal-only**: the large-scale arXiv TeX collection used to seed the raw metadata store. Not required — start from the released dataset instead (see `REPRODUCE.md`).

---

## Quickstart

### 1. Environment

Set up the conda env, `.env`, and base model as described in [Setup](#setup) above.

### 2. Build dataset

```bash
bash scripts/01_fetch_refs.sh        # fetch reference metadata via Semantic Scholar
bash scripts/02_build_dataset.sh     # build train/val/test JSONL splits
bash scripts/03_synthesize_cot.sh    # synthesize CoT proposals with Claude
bash scripts/04_build_index.sh       # build val-set embedding index for FAS eval
```

Data splits use arXiv papers from cs.LG / cs.AI / cs.CL / cs.CV / cs.IR / cs.NE / stat.ML, divided **temporally** (strictly no future leakage):

| Split | Months | Papers | Role |
|-------|--------|--------|------|
| Train | 2025-04 → 2025-10 | ~7 k | SFT and RL training |
| Val   | 2025-11 → 2025-12 | ~2 k | FAS retrieval corpus during RL; intermediate eval |
| Test  | 2026-01 → 2026-03 | ~3 k | Final held-out evaluation only |

**How each split is used across the pipeline:**

| Stage | Dataset file | Index file | Notes |
|-------|-------------|------------|-------|
| SFT | `train_cot.jsonl` | — | CoT proposals synthesized from train papers |
| RL (PRS reward) | `train.jsonl` | — | PRS = cosine sim vs. the paper's own abstract; no index needed |
| RL (FAS reward) | `train.jsonl` | `val_index.npz` | Val abstracts form the retrieval corpus; train papers are never in the index |
| Offline eval | `test.jsonl` | `test_index.npz` | Fully held-out; run once per checkpoint |
| Checkpoint selection | `val.jsonl` | `val_index.npz` | Optional; use `--split val` in `eval/evaluate.py` |

> **Note for FAS-trained models (exp07/08):** the val split is used as the *retrieval target* during training, so the model is implicitly optimised toward val-paper directions. Val-split eval scores for these models are therefore optimistic — use test-split scores for fair comparison.

### 3. SFT

```bash
bash scripts/05_sft.sh
# checkpoint → runs/sft/<strategy>/final/
```

### 4. RL fine-tuning

```bash
bash scripts/06_grpo.sh
# checkpoint → runs/rl/final/
```

### 5. Evaluate

```bash
CHECKPOINT=runs/rl/final SPLIT=test bash scripts/07_evaluate.sh
# results → <checkpoint>/eval_results/summary.json
```

---

## Reward Signals

| Name | Key | Description |
|------|-----|-------------|
| **PRS** (Paper Recovery Score) | `reward_type: prs` | Cosine similarity between generated proposal and source abstract using a sentence encoder. Measures whether the model correctly identifies the paper's core contribution. |
| **FAS** (Future Alignment Score) | `reward_type: fas` | Similarity to a held-out future corpus index (val set). Measures whether the proposal anticipates directions that actually materialized in the literature. |
| **Format** | always on | Binary reward for correct `<proposal>…</proposal>` tag structure. |
| **Anti-leakage** | FAS mode | Penalizes proposals that directly quote the abstract (prevents shortcut). |

---

## Prompt Builder Strategies

Controlled by `prompt_builder.strategy` in `configs/base.yaml`:

| Strategy | Description |
|----------|-------------|
| `full_refs` | All references included verbatim (up to `max_refs`, truncated to 400 chars each) |
| `top_k_refs` | LLM selects the K most relevant references, feeds those as a numbered list |
| `related_work` | LLM synthesises a related-work paragraph from all references |
| `top_k_related_work` | Two-stage: LLM selects top-K refs, then synthesises a related-work paragraph from those |
| `with_research_question` | `top_k_refs` + LLM-generated 1–3 sentence research question appended |

LLM-based strategies cache their outputs under `runs/dataset/prompt_cache/` to avoid redundant API calls across training runs.

---

## Ablation Experiments

### Exp 01–08: RL-only (RL from shared full_refs SFT init)

Eight experiments isolate the effect of each design choice at the RL level. All start from the same shared `full_refs` SFT checkpoint. Each script runs a 2×2 hparam search (LR ∈ {2e-6, 5e-6} × KL ∈ {0.02, 0.05}) before full training.

| Script | Prompt strategy | Finetune | Reward | Ablates |
|--------|----------------|----------|--------|---------|
| `exp01_baseline.sh` | `top_k_refs` | full | PRS | — baseline |
| `exp02_full_refs.sh` | `full_refs` | full | PRS | top-K selection vs. full list |
| `exp03_related_work.sh` | `related_work` | full | PRS | narrative vs. list conditioning |
| `exp04_topk_related_work.sh` | `top_k_related_work` | full | PRS | two-stage LLM conditioning |
| `exp05_topk_research_question.sh` | `with_research_question` | full | PRS | explicit RQ vs. none |
| `exp06_lora.sh` | `top_k_refs` | LoRA | PRS | full-FT vs. LoRA |
| `exp07_fas.sh` | `top_k_refs` | full | FAS | PRS vs. FAS reward |
| `exp08_llm_prs.sh` | `top_k_refs` | full | LLM-judge | embedding vs. LLM-judge reward |

### Exp 09–16: Combined SFT+RL (per-strategy SFT init)

Eight experiments repeat key ablations but with a freshly synthesised, per-strategy CoT SFT stage before RL. This eliminates the full_refs SFT bias present in exp01–08. Each script runs a 3×3 hparam search before both SFT (LR ∈ {5e-5, 2e-4, 5e-4} × warmup ∈ {0.03, 0.05, 0.10}) and RL (LR ∈ {1e-6, 2e-6, 5e-6} × KL ∈ {0.01, 0.02, 0.05}).

| Script | Prompt strategy | Finetune | Reward | Ablates |
|--------|----------------|----------|--------|---------|
| `exp09_top_k_refs_sft_rl.sh` | `top_k_refs` | full | PRS | SFT format alignment (mirrors exp01) |
| `exp10_related_work_sft_rl.sh` | `related_work` | full | PRS | SFT format alignment (mirrors exp03) |
| `exp11_topk_rw_sft_rl.sh` | `top_k_related_work` | full | PRS | SFT format alignment (mirrors exp04) |
| `exp12_research_q_sft_rl.sh` | `with_research_question` | full | PRS | SFT format alignment (mirrors exp05) |
| `exp13_full_refs_sft_rl.sh` | `full_refs` | full | PRS | SFT format alignment (mirrors exp02) |
| `exp14_full_refs_lora_sft_rl.sh` | `full_refs` | LoRA | PRS | LoRA SFT+RL (mirrors exp06) |
| `exp15_fas_from_exp09_sft.sh` | `top_k_refs` | full | FAS | FAS reward from aligned SFT init (mirrors exp07) |
| `exp16_full_refs_20x800_sft_rl.sh` | `full_refs` (20×800) | full | PRS | abstract depth: 20 refs × 800 chars vs. 40×400 |

> **exp15 prerequisite**: exp09 must complete before exp15 is launched.  
> exp15 auto-detects the latest `runs/exps/exp09_top_k_refs_sft_rl_*/sft/final` checkpoint.  
> You can also override it: `SFT_CKPT_OVERRIDE=/path/to/sft/final bash exp15_fas_from_exp09_sft.sh`

Run an experiment:

```bash
# Single experiment (foreground)
bash scripts/ablations/exp01_baseline.sh 2>&1 | tee /tmp/exp01.log

# Override GPU count or dashboard port
NGPU=4 DASHBOARD_PORT=8081 bash scripts/ablations/exp01_baseline.sh

# Combined SFT+RL experiment
bash scripts/ablations/exp09_top_k_refs_sft_rl.sh 2>&1 | tee /tmp/exp09.log
```

See [`scripts/README.md`](scripts/README.md) for the full monitoring and multi-machine deployment guide.

---

## Playground (`scripts/probe.py`)

Inspect any checkpoint's output for a single paper, with optional side-by-side comparison against Claude baselines and per-example FAS scoring.

```bash
# Print the constructed prompt for a paper (no model needed)
python scripts/probe.py --paper 2501.12345 --prompt-only

# Run a checkpoint on a paper looked up by arxiv_id
python scripts/probe.py --checkpoint runs/rl/final --paper 2501.12345

# Load from a pre-built dataset JSONL (fastest — no API call)
python scripts/probe.py --checkpoint runs/rl/final --record runs/dataset/test.jsonl --index 0

# Compare checkpoint output side-by-side with Claude CoT synthesis
python scripts/probe.py --checkpoint runs/rl/final --cot --paper 2501.12345

# Run Claude as a zero-shot baseline on the inference prompt
python scripts/probe.py --baseline --paper 2501.12345

# Override the prompt strategy (rebuilds prompt on the fly)
python scripts/probe.py --checkpoint runs/rl/final --paper 2501.12345 --strategy full_refs
```

**Key flags:**

| Flag | Description |
|------|-------------|
| `--checkpoint PATH` | Local checkpoint (LoRA adapter or full HF model) |
| `--cot` | Synthesize a CoT proposal via Claude (mirrors SFT training data synthesis) |
| `--baseline` | Run `claude-opus-4-6` on the inference prompt as a zero-shot baseline |
| `--strategy STRATEGY` | Override prompt builder strategy (`full_refs`, `top_k_refs`, `related_work`, `top_k_related_work`, `with_research_question`) |
| `--index-split val\|test` | Which FAS index to score against (default: `test`) |
| `--no-fas` | Skip FAS evaluation (faster) |
| `--prompt-only` | Print prompt and exit, no generation |
| `--max-new-tokens N` | Generation length (default: 2048) |

All three generation modes (`--checkpoint`, `--cot`, `--baseline`) can be combined in one call; each output is scored independently with FAS.

---

## Training Dashboard

```bash
conda run -n loongflow_ml python dashboard/server.py --port 8080
# Open http://localhost:8080
```

Each ablation script self-registers as a tab when it starts. The dashboard shows live training curves, hparam search results, checkpoint history, rollout examples, and failure alerts.

---

## Configuration

All hyperparameters live in `configs/base.yaml`. Key sections:

```yaml
prompt_builder:
  strategy: top_k_refs   # prompt strategy
  top_k: 5               # refs to select (LLM-based strategies)

rl:
  algo: grpo             # grpo | rloo
  finetune_mode: lora    # lora | full
  reward_type: prs       # prs | fas
  num_generations: 8     # GRPO rollout group size
  kl_coeff: 0.05
  learning_rate: 5.0e-6
```

Override specific values without editing the file:

```bash
python scripts/make_config.py \
  --base configs/base.yaml \
  --out  /tmp/my_config.yaml \
  --set  rl.learning_rate=2e-6 rl.kl_coeff=0.02
```

---

## Citation

```bibtex
@misc{proposalrl2026,
  title  = {Learning to Propose: RL-Trained Research Proposal Generation from Reference Lists},
  author = {XinghanLi66},
  year   = {2026},
}
```
