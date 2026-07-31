"""Rewrite state.json passed fields using current task thresholds.

The pass_threshold changed when we set worker-only ceilings. Old state.json files
used the old thresholds. This script re-evaluates passed = (val_metric >= task_threshold)
for all completed MLS samples and rewrites state.json.
"""
import json
import sys
from pathlib import Path

RUNS_DIR = Path("/newcpfs/lxh/agentic-training/proposal_rl/runs/benchmark")

# New thresholds: baseline + pass_threshold property value
TASK_THRESHOLDS = {
    "dl_lr_schedule":        92.71 + 0.48,   # 93.19
    "dl_activation_function": 92.97 + 0.38,  # 93.35
    "cv_data_augmentation":  93.67 + 0.09,   # 93.76
}

TASK_PREFIXES = list(TASK_THRESHOLDS.keys())


def regrade_run(run_dir: Path, threshold: float, dry_run: bool = False):
    changed = 0
    total = 0
    for sample_dir in sorted(run_dir.glob("sample_*")):
        state_path = sample_dir / "state.json"
        result_path = sample_dir / "result.json"
        if not state_path.exists() or not result_path.exists():
            continue
        try:
            state = json.loads(state_path.read_text())
            result = json.loads(result_path.read_text())
        except Exception:
            continue

        vm = result.get("val_metric")
        if vm is None:
            continue

        total += 1
        old_passed = state.get("passed")
        new_passed = float(vm) >= threshold

        if old_passed != new_passed:
            changed += 1
            print(f"  {sample_dir.name}: passed {old_passed} -> {new_passed}  "
                  f"(val_metric={vm:.2f}, threshold={threshold:.2f})")
            if not dry_run:
                state["passed"] = new_passed
                state_path.write_text(json.dumps(state, indent=2))

    return total, changed


def main(dry_run: bool = False):
    if dry_run:
        print("=== DRY RUN — no files written ===\n")

    grand_total = 0
    grand_changed = 0

    for task_prefix in TASK_PREFIXES:
        threshold = TASK_THRESHOLDS[task_prefix]
        print(f"=== {task_prefix} (threshold={threshold:.2f}%) ===")

        task_runs = sorted(
            d for d in RUNS_DIR.iterdir()
            if d.name.startswith(task_prefix) and "__" not in d.name
        )
        task_total = 0
        task_changed = 0
        for run_dir in task_runs:
            t, c = regrade_run(run_dir, threshold, dry_run=dry_run)
            task_total += t
            task_changed += c

        print(f"  Runs: {len(task_runs)}, Samples: {task_total}, Changed: {task_changed}")
        grand_total += task_total
        grand_changed += task_changed
        print()

    print(f"=== TOTAL: {grand_total} samples, {grand_changed} changed ===")
    if dry_run:
        print("Re-run without --dry-run to apply changes.")


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    main(dry_run=dry_run)
