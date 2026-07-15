# Reproducing proposal_rl externally

This guide walks through reproducing the SFT + RL training and evaluation
pipeline outside the original internal infrastructure. Everything below runs
on a single node with 8 GPUs (all reported numbers: 8× NVIDIA H800 80GB,
CUDA 12.8) and your own Anthropic API key.

> **Internal-only step you can skip:** the original runs seeded the dataset
> from a large-scale internal arXiv metadata + TeX collection
> (`arxiv_root` in `configs/base.yaml`, plus `data/synthesize_tex_targets.py`).
> This collection step is **not required** — the processed dataset is released
> (step 2 below).

## 1. Environment

```bash
git clone https://github.com/XinghanLi66/proposal_rl.git
cd proposal_rl

conda create -n loongflow_ml python=3.11 -y
conda activate loongflow_ml
pip install -r requirements.txt
# NOTE (verified on an independent 4-GPU cluster, 2026-07-15): the training path needs
# peft>=0.15 and accelerate>=1.10 (1.14.0 verified) with transformers 5.5 + verl 0.7.1,
# and torchao removed if present (pip uninstall -y torchao) — see requirements.txt notes.

cp .env.example .env        # then set ANTHROPIC_API_KEY=sk-ant-...
```

Notes:

- `ANTHROPIC_BASE_URL` stays unset unless you route through a proxy.
- The base model is `Qwen/Qwen2.5-7B-Instruct`; either run
  `python scripts/00_download_model.py` or set `MODEL_DIR` in `.env` to an
  existing local copy.

## 2. Download the released dataset

Download the released dataset from HuggingFace (placeholder:
`https://huggingface.co/datasets/<HF_NAMESPACE>/arxiv-research-proposals-v1`) and place the files under `runs/dataset/`:

```
runs/dataset/
├── train.jsonl        # RL training records (prompt, abstract, refs)
├── train_cot.jsonl    # SFT targets: CoT proposals synthesized with Claude
├── val.jsonl          # validation split (2025-11 → 2025-12)
├── test.jsonl         # held-out test split (2026-01 → 2026-03)
├── val_index.npz      # FAS retrieval index over val abstracts
└── test_index.npz     # FAS retrieval index over test abstracts
```

Alternatively, rebuild the dataset from scratch (needs a Semantic Scholar
key for reasonable speed and an Anthropic key for CoT synthesis):

```bash
bash scripts/01_fetch_refs.sh
bash scripts/02_build_dataset.sh
bash scripts/03_synthesize_cot.sh
bash scripts/04_build_index.sh    # requires a local arXiv metadata store (arxiv_root)
```

## 3. SFT

```bash
NGPU=8 bash scripts/05_sft.sh
```

- Config: `sft:` section of `configs/base.yaml`
  (default `finetune_mode: lora`; set `full` to match the main ablations).
- Input: `runs/dataset/train_cot.jsonl`
- Output checkpoint: `runs/sft/<strategy>/final/` (default strategy
  `full_refs` → `runs/sft/full_refs/final/`).
- Wall clock: a few hours on 8× H800 for the released dataset size (~6k
  examples, 2 epochs).

## 4. RL (GRPO)

```bash
NGPU=8 bash scripts/06_grpo.sh
```

- Config: `rl:` section of `configs/base.yaml`
  (`algo: grpo`, `reward_type: prs` by default). Point `rl.sft_checkpoint`
  at your SFT output (e.g. `runs/sft/full_refs/final`); if left empty it
  looks for `runs/sft/final`.
- The reported ablations used full fine-tuning with LR ∈ {2e-6, 5e-6} and
  KL ∈ {0.02, 0.05}; ablation scripts under `scripts/ablations/` run this
  hparam search automatically.
- Output checkpoint: `runs/rl/final/`

To reproduce a specific ablation end-to-end (hparam search + full training):

```bash
bash scripts/ablations/exp01_baseline.sh 2>&1 | tee /tmp/exp01.log
```

## 5. Evaluate

```bash
CHECKPOINT=runs/rl/final SPLIT=test LIMIT=500 bash scripts/07_evaluate.sh
```

Results land in `<CHECKPOINT>/eval_results/`:

- `summary.json` — aggregate FAS, PRS, recall@50, format score, leakage stats
- `per_example.jsonl` — per-paper scores and generated proposals

## 6. Expected results

Test-split reference numbers from the original exp01–exp08 runs
(`eval/evaluate.py`, 170 test examples, embedding FAS, topk=50). Sampling
and CUDA nondeterminism mean your numbers will vary by roughly ±0.01–0.02:

| Experiment | Reward | FAS | PRS | recall@50 | format |
|------------|--------|------|------|-----------|--------|
| exp01 baseline (`top_k_refs`) | PRS | 0.643 | 0.604 | 0.700 | 0.912 |
| exp02 `full_refs` | PRS | 0.677 | 0.622 | 0.753 | 0.952 |
| exp03 `related_work` | PRS | 0.662 | 0.609 | 0.735 | 0.942 |
| exp04 `top_k_related_work` | PRS | 0.640 | 0.601 | 0.700 | 0.934 |
| exp05 `with_research_question` | PRS | 0.657 | 0.596 | 0.735 | 0.938 |
| exp06 LoRA (`top_k_refs`) | PRS | 0.650 | 0.609 | 0.712 | 0.938 |
| exp07 FAS reward (`top_k_refs`) | FAS | 0.365 | 0.414 | 0.088 | 0.945 |

Sanity ranges: a healthy PRS-reward RL run should land at **FAS ≈ 0.64–0.68,
PRS ≈ 0.60–0.62, recall@50 ≈ 0.70–0.75, format ≥ 0.91** on the test split.
The FAS-reward configuration (exp07) is known to collapse retrieval quality —
low FAS/recall there reproduces the original finding rather than indicating a
setup error.

## 7. Optional: MLS-Bench execution benchmark

`scripts/08_benchmark.sh` executes generated proposals against MLS-Bench
tasks. It requires the separately-released MLS-Bench fixtures
(TODO: release link):

```bash
# in .env
MLS_BENCH_ROOT=/path/to/MLS-Bench
```

Without `MLS_BENCH_ROOT`, MLS-Bench tasks fail fast with a clear error; all
other pipeline stages are unaffected.

## Replication receipts (independent cluster, 2026-07-15)

This branch was replicated end-to-end on an independent 4-GPU (aarch64 GB200) cluster the authors'
training never used, cloning THIS branch over HTTPS:

| Step | Result | Evidence |
|---|---|---|
| Clone + `py_compile` on fresh image | PASS | trial 1697055 |
| SFT (7B LoRA r64, 1,024-row slice, 1 epoch, 4 GPUs) | PASS — loss 1.701 → 1.25 over 16 steps, checkpoint saved | trial 1699771 |
| PPL-RL (GRPO, vLLM rollout) | Partially verified — verl+vLLM+Ray install/import on aarch64, RL parquet + PPL reward wiring OK, rollout starts; blocked by an image-level issue (Ray workers can't resolve `libcudart.so.12`) | trials 1699836→1700268 |

Environment notes confirmed by the replication (already reflected in requirements.txt):
`peft>=0.15`, `accelerate>=1.10` (1.14.0 verified) with `transformers==5.5.0` + `verl==0.7.1`;
remove `torchao` if the base image ships an old one. For RL, ensure the CUDA runtime libs are on the
default linker path for Ray-spawned workers (or set a Ray `runtime_env`); `sentence-transformers`
is required by the reward module. Known cosmetic issue: verl's post-training FSDP→HF merge step can
fail with a backend-enum `AttributeError` — the sharded checkpoint is intact and can be merged
offline via `python -m verl.model_merger`.

The multi-rank parquet race fixed in this branch (`train/sft.py`, atomic rename + poll) was
discovered by this replication (trial 1699708).
