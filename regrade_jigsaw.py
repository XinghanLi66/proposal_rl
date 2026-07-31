"""Re-grade old Jigsaw runs with the fixed grader (correct percentile formula).

Old runs stored norm_score as val_metric instead of true leaderboard percentile rank.
This script:
  1. Loads the Jigsaw leaderboard via mlebench
  2. Iterates sample result.json files in each run directory
  3. Extracts raw_score from the note field
  4. Computes correct percentile = mean(leaderboard_scores <= raw_score)
  5. Reports per-sample and summary results
"""
import json
import re
import sys
from pathlib import Path

RUNS_DIR = Path("/newcpfs/lxh/agentic-training/proposal_rl/runs/benchmark")

# Runs to re-grade
REGRADE_RUNS = {
    "6b19c320": "claude-opus-4-6 / with_research_question",
    "dbfc3e7e": "exp13_full_refs / with_research_question",
    "f62e35c7": "exp16_full_refs_20x800 / with_research_question",
    "3cf9ac85": "worker_only (reference)",
}

JIGSAW_PREFIX = "jigsaw-unintended-bias-in-toxicity-classification__"


def load_leaderboard():
    """Load Jigsaw leaderboard scores from CSV."""
    import numpy as np
    import pandas as pd
    lb_path = Path("/newcpfs/lxh/LoongFlow/mle-bench/mlebench/competitions/"
                   "jigsaw-unintended-bias-in-toxicity-classification/leaderboard.csv")
    lb = pd.read_csv(lb_path)
    scores = lb["score"].dropna().values
    print(f"Leaderboard loaded: n={len(scores)}, min={scores.min():.4f}, "
          f"median={np.median(scores):.4f}, max={scores.max():.4f}", flush=True)
    return scores


def extract_raw_score(result_json_path: Path) -> float | None:
    """Extract raw_score from a result.json file."""
    try:
        data = json.loads(result_json_path.read_text())
        # Try direct raw_score field first
        if "raw_score" in data:
            return float(data["raw_score"])
        # Try extracting from note field
        note = data.get("note", "")
        m = re.search(r"raw_score=([0-9.]+)", note)
        if m:
            return float(m.group(1))
        # Try val_metric if it looks like a raw AUC (< 0.5 means something wrong, but store it)
        vm = data.get("val_metric")
        if vm is not None and 0 < float(vm) < 1:
            # Could be the old norm_score — we can't trust it, but note it
            return None
    except Exception:
        pass
    return None


def regrade_run(run_id: str, label: str, leaderboard_scores) -> list[dict]:
    """Re-grade all samples in a run. Returns list of per-sample dicts."""
    import numpy as np

    run_dir_name = JIGSAW_PREFIX + run_id
    run_dir = RUNS_DIR / run_dir_name
    if not run_dir.exists():
        print(f"  MISSING: {run_dir}", file=sys.stderr)
        return []

    results = []
    # Check both direct result.json and workspace/sample_NN/result.json
    for result_path in sorted(run_dir.glob("result_*.json")) + sorted(run_dir.glob("*/result.json")):
        # Determine sample index
        m = re.search(r"result_(\d+)\.json$", result_path.name)
        if m:
            sample_idx = int(m.group(1))
        else:
            # workspace path: sample_NN/result.json
            m2 = re.search(r"sample_(\d+)", str(result_path))
            sample_idx = int(m2.group(1)) if m2 else -1

        raw = extract_raw_score(result_path)
        if raw is None:
            # Try reading val_metric as fallback label
            try:
                data = json.loads(result_path.read_text())
                old_vm = data.get("val_metric", None)
                results.append({
                    "sample": sample_idx,
                    "raw_score": None,
                    "old_val_metric": old_vm,
                    "correct_percentile": None,
                    "note": "no raw_score found",
                })
            except Exception:
                pass
            continue

        correct_pct = float(np.mean(leaderboard_scores <= raw))
        try:
            data = json.loads(result_path.read_text())
            old_vm = data.get("val_metric", None)
        except Exception:
            old_vm = None

        results.append({
            "sample": sample_idx,
            "raw_score": raw,
            "old_val_metric": old_vm,
            "correct_percentile": correct_pct,
        })

    # Deduplicate by sample index (prefer workspace path if duplicate)
    seen = {}
    for r in results:
        idx = r["sample"]
        if idx not in seen or r["raw_score"] is not None:
            seen[idx] = r
    deduped = sorted(seen.values(), key=lambda x: x["sample"])
    return deduped


def main():
    import numpy as np
    scores = load_leaderboard()
    print()

    for run_id, label in REGRADE_RUNS.items():
        print(f"=== {label} ({run_id}) ===")
        samples = regrade_run(run_id, label, scores)
        valid = [s for s in samples if s["correct_percentile"] is not None]
        print(f"  Samples found: {len(samples)}, valid (has raw_score): {len(valid)}")

        if valid:
            pcts = [s["correct_percentile"] for s in valid]
            # Also show raw scores
            raws = [s["raw_score"] for s in valid if s["raw_score"] is not None]
            print(f"  Raw AUC range: {min(raws):.4f} – {max(raws):.4f}")
            print(f"  Correct percentile: mean={np.mean(pcts):.4f}, "
                  f"min={min(pcts):.4f}, max={max(pcts):.4f}")
            print()
            print(f"  {'Sample':>8}  {'Raw AUC':>9}  {'Old val_metric':>15}  {'Correct pct':>12}")
            print(f"  {'-------':>8}  {'---------':>9}  {'---------------':>15}  {'------------':>12}")
            for s in valid:
                old = f"{s['old_val_metric']:.4f}" if s['old_val_metric'] is not None else "   N/A"
                print(f"  {s['sample']:>8}  {s['raw_score']:>9.4f}  {old:>15}  {s['correct_percentile']:>12.4f}")
        print()

    # Also show pass threshold context
    print("=== Jigsaw pass threshold ===")
    # Worker-only best (3cf9ac85): need to check
    worker_samples = regrade_run("3cf9ac85", "worker_only", scores)
    worker_valid = [s for s in worker_samples if s["correct_percentile"] is not None]
    if worker_valid:
        worker_pcts = [s["correct_percentile"] for s in worker_valid]
        worker_ceiling = max(worker_pcts)
        print(f"  Worker-only ceiling: {worker_ceiling:.4f} ({worker_ceiling*100:.2f}%)")
        print(f"  Pass threshold = ceiling + 0.01pp = {worker_ceiling + 0.0001:.4f}")


if __name__ == "__main__":
    main()
