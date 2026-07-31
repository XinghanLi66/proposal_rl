#!/usr/bin/env python3
"""Generate proposal + worker_prompt previews for MLE tasks without running workers.

This is a lightweight dashboard-population path: it writes the same run layout as
BenchmarkPipeline, registers the runs, and stops at PipelineStep.GENERATED.
For local checkpoints, each process loads a model once and reuses it across all
selected task/strategy prompts.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO / "scripts"))

from benchmark.checkpoints import CHECKPOINT_REGISTRY
from benchmark.pipeline import BenchmarkConfig, BenchmarkPipeline, PipelineStep
from benchmark.prompt_cache import ALL_STRATEGIES, get_or_build
from benchmark.registry import register_run
from benchmark.sweep import _checkpoint_usable, _latest_usable_per_exp
from benchmark.tasks import get_task
from benchmark.tasks.mle_bench import MLE_REGISTRY
from probe import generate, generate_baseline, load_model_and_tokenizer


DEFAULT_MLE_TASKS = [
    "jigsaw-unintended-bias-in-toxicity-classification",
    "smartphone-decimeter-2022",
    "petfinder-pawpularity-score",
    "cassava-leaf-disease-classification",
    "mle_spooky_author",
]


@dataclass(frozen=True)
class ModelSpec:
    label: str
    checkpoint: str | None
    is_api: bool = False
    api_model: str = ""


def _slug(text: str, max_len: int = 72) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip()).strip("_")
    return (text or "run")[:max_len]


def _resolve_tasks(spec: str) -> list[str]:
    if spec == "all":
        return list(DEFAULT_MLE_TASKS)
    out = [x.strip() for x in spec.split(",") if x.strip()]
    unknown = [x for x in out if x not in MLE_REGISTRY]
    if unknown:
        raise SystemExit(f"Unknown MLE tasks: {unknown}. Available: {list(MLE_REGISTRY)}")
    return out


def _resolve_strategies(spec: str) -> list[str]:
    if spec == "all":
        return list(ALL_STRATEGIES)
    out = [x.strip() for x in spec.split(",") if x.strip()]
    unknown = [x for x in out if x not in ALL_STRATEGIES]
    if unknown:
        raise SystemExit(f"Unknown strategies: {unknown}. Available: {ALL_STRATEGIES}")
    return out


def _entry_to_model(entry: tuple[str, str, str], exps_root: Path) -> ModelSpec:
    label, rel_path, _ = entry
    return ModelSpec(label=label, checkpoint=str(exps_root / rel_path))


def _resolve_models(spec: str, runs_dir: Path, api_model: str) -> list[ModelSpec]:
    exps_root = runs_dir / "exps"
    tokens = [x.strip() for x in spec.split(",") if x.strip()]
    if not tokens:
        tokens = ["latest", "base", "api"]

    out: list[ModelSpec] = []
    seen: set[tuple[str, str | None, bool]] = set()

    def add(model: ModelSpec) -> None:
        key = (model.label, model.checkpoint, model.is_api)
        if key not in seen:
            seen.add(key)
            out.append(model)

    for token in tokens:
        if token in {"all", "latest"}:
            exp_entries = [
                e for e in CHECKPOINT_REGISTRY
                if re.search(r"exp(09|1[0-7])", e[1])
            ]
            for entry in _latest_usable_per_exp(exp_entries, exps_root):
                add(_entry_to_model(entry, exps_root))
            if token == "latest":
                continue
            for entry in [e for e in CHECKPOINT_REGISTRY if "base" in e[0].lower()][:1]:
                ckpt = exps_root / entry[1]
                if _checkpoint_usable(ckpt):
                    add(_entry_to_model(entry, exps_root))
            add(ModelSpec(label=api_model.replace("-", "_"), checkpoint=None,
                          is_api=True, api_model=api_model))
            continue

        if token == "base":
            matches = [e for e in CHECKPOINT_REGISTRY if "base" in e[0].lower()]
            if not matches:
                raise SystemExit("No base checkpoint entry found in CHECKPOINT_REGISTRY")
            for entry in matches[:1]:
                ckpt = exps_root / entry[1]
                if not _checkpoint_usable(ckpt):
                    raise SystemExit(f"Base checkpoint is not usable: {ckpt}")
                add(_entry_to_model(entry, exps_root))
            continue

        if token == "api":
            add(ModelSpec(label=api_model.replace("-", "_"), checkpoint=None,
                          is_api=True, api_model=api_model))
            continue

        if re.fullmatch(r"exp\d{2}", token):
            entries = [
                e for e in CHECKPOINT_REGISTRY
                if re.search(rf"{re.escape(token)}", e[1])
            ]
            latest = _latest_usable_per_exp(entries, exps_root)
            if not latest:
                raise SystemExit(f"No usable latest checkpoint found for {token}")
            add(_entry_to_model(latest[0], exps_root))
            continue

        matches = [
            e for e in CHECKPOINT_REGISTRY
            if e[0].startswith(token) or e[1].startswith(token) or token in e[1]
        ]
        if not matches:
            raise SystemExit(f"Unknown model token {token!r}")
        for entry in matches:
            ckpt = exps_root / entry[1]
            if _checkpoint_usable(ckpt):
                add(_entry_to_model(entry, exps_root))

    return out


def _prompt_record(task_name: str, strategy: str, runs_dir: Path) -> dict:
    entry = get_or_build(task_name, strategy, runs_dir)
    return {
        "system": entry["system"],
        "prompt": entry["prompt"],
        "strategy": strategy,
        "n_refs": entry.get("n_refs", 0),
        "frontline_ids": entry.get("frontline_ids", []),
    }


def _make_run(
    runs_dir: Path,
    model: ModelSpec,
    task_name: str,
    strategy: str,
    temperature: float,
) -> tuple[BenchmarkPipeline, Path]:
    run_id = uuid.uuid4().hex[:8]
    run_name = f"{_slug(task_name)}_{_slug(strategy)}_{_slug(model.label)}_{run_id}"
    run_dir = runs_dir / "benchmark" / run_name
    task = get_task(task_name)
    cfg = BenchmarkConfig(
        task_name=task_name,
        checkpoint=model.checkpoint,
        strategy=strategy,
        n_samples=1,
        run_id=run_id,
        is_api=model.is_api,
        api_model=model.api_model or "claude-opus-4-6",
        run_dir=str(run_dir),
        subtask="",
        temperature=temperature,
        generate_only=True,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir)
    register_run(runs_dir, cfg)
    return BenchmarkPipeline(cfg, task, run_dir), run_dir


def _write_preview(
    pipe: BenchmarkPipeline,
    run_dir: Path,
    record: dict,
    proposal: str,
    elapsed_s: float,
) -> None:
    sample_dir = run_dir / "sample_00"
    sample_dir.mkdir(parents=True, exist_ok=True)
    (sample_dir / "prompt_record.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False)
    )
    (sample_dir / "proposal.txt").write_text(proposal)
    pipe._write_worker_prompt(0, proposal)
    pipe._update(0, step=PipelineStep.GENERATED, elapsed_s=elapsed_s)


def _mark_error(pipe: BenchmarkPipeline, error: str, elapsed_s: float) -> None:
    pipe._update(0, step=PipelineStep.ERROR, error=error, elapsed_s=elapsed_s)


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _generate_for_model(
    model_spec: ModelSpec,
    tasks: list[str],
    strategies: list[str],
    runs_dir: Path,
    cfg_yaml: dict,
    base_model: str | None,
    max_new_tokens: int,
    temperature: float,
) -> None:
    model = tokenizer = device = None
    if not model_spec.is_api:
        assert model_spec.checkpoint
        print(f"[load] {model_spec.label}: {model_spec.checkpoint}", flush=True)
        model, tokenizer, device = load_model_and_tokenizer(
            Path(model_spec.checkpoint), base_model, cfg_yaml
        )

    try:
        for task_name in tasks:
            for strategy in strategies:
                pipe, run_dir = _make_run(
                    runs_dir, model_spec, task_name, strategy, temperature
                )
                t0 = time.time()
                label = f"{model_spec.label} | {task_name} | {strategy}"
                print(f"[generate] {label}", flush=True)
                try:
                    pipe._update(0, step=PipelineStep.BUILDING_PROMPT)
                    record = _prompt_record(task_name, strategy, runs_dir)
                    sample_dir = run_dir / "sample_00"
                    sample_dir.mkdir(parents=True, exist_ok=True)
                    (sample_dir / "prompt_record.json").write_text(
                        json.dumps(record, indent=2, ensure_ascii=False)
                    )
                    pipe._update(0, step=PipelineStep.GENERATING)
                    if model_spec.is_api:
                        proposal, _ = generate_baseline(
                            record,
                            model=model_spec.api_model,
                            max_tokens=max_new_tokens,
                        )
                    else:
                        proposal = generate(
                            model,
                            tokenizer,
                            record,
                            max_new_tokens=max_new_tokens,
                            device=device,
                            temperature=temperature,
                        )
                    if not proposal:
                        raise RuntimeError("empty proposal")
                    _write_preview(pipe, run_dir, record, proposal, time.time() - t0)
                except Exception as exc:
                    _mark_error(pipe, str(exc), time.time() - t0)
                    print(f"[error] {label}: {exc}", flush=True)
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="latest,base,api",
                        help="Comma-separated: latest, all, base, api, expNN, or registry prefix")
    parser.add_argument("--tasks", default="all",
                        help="Comma-separated MLE task names, or all")
    parser.add_argument("--strategies", default="all",
                        help="Comma-separated strategies, or all")
    parser.add_argument("--api-model", default="claude-opus-4-6")
    parser.add_argument("--runs-dir", default=str(_REPO / "runs"))
    parser.add_argument("--config", default=str(_REPO / "configs" / "base.yaml"))
    parser.add_argument("--base-model", default=None,
                        help="Optional base model path for LoRA checkpoints")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    tasks = _resolve_tasks(args.tasks)
    strategies = _resolve_strategies(args.strategies)
    models = _resolve_models(args.models, runs_dir, args.api_model)

    total = len(models) * len(tasks) * len(strategies)
    print(
        f"Preview generation: {len(models)} models × {len(tasks)} MLE tasks × "
        f"{len(strategies)} strategies = {total} runs"
    )
    for model in models:
        print(f"  - {model.label}")
    if args.dry_run:
        return

    cfg_yaml = _load_yaml(Path(args.config))
    for model_spec in models:
        _generate_for_model(
            model_spec,
            tasks,
            strategies,
            runs_dir,
            cfg_yaml,
            args.base_model,
            args.max_new_tokens,
            args.temperature,
        )


if __name__ == "__main__":
    main()
