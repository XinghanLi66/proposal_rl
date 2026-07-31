"""MLE-bench task adapters for the proposal RL benchmark pipeline.

Each task wraps one Kaggle competition from the OpenAI MLE-bench suite.
The worker receives a baseline.py + competition data and must implement the
proposal's approach to produce submission.csv, which is graded by mle_grade.py.

Data layout (after mlebench prepare):
    <mle_data_dir>/<competition_id>/prepared/public/
        description.md          ← task description
        train.*                 ← training data
        test.*                  ← test data (features only)
        sample_submission.csv   ← required output format

Workspace layout (what the worker sees):
    baseline.py                 ← starting point; worker modifies this
    data/                       ← symlink → prepared/public/
    run.sh                      ← trains, produces submission.csv, grades it
    result.json                 ← written by run.sh

To add a new task:
    1. Subclass MleBenchTask (see SpookyAuthorTask below as example)
    2. Set competition_id, _baseline_score, pass_threshold, name
    3. Add a baseline.py template to benchmark/tasks/mle_tasks/<name>/baseline.py
    4. Add frontline_papers.txt to benchmark/tasks/mle_tasks/<name>/frontline_papers.txt
    5. Register in benchmark/tasks/__init__.py
    6. Run: mlebench prepare --competition-id <id> --data-dir <mle_data_dir>
    7. Run baseline.py manually once to measure _baseline_score
"""
from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path
from typing import ClassVar

from benchmark.tasks.base import AbstractBenchmarkTask

_THIS_DIR = Path(__file__).parent
_BENCHMARK_DIR = Path(__file__).parent.parent

# Default mlebench data directory — override via env var MLE_DATA_DIR
_DEFAULT_MLE_DATA_DIR = Path(
    os.environ.get("MLE_DATA_DIR", "/newcpfs/lxh/LoongFlow/output/mlebench")
)

# Python binary that has mlebench + ML libraries installed
_MLE_PYTHON = Path(
    os.environ.get("MLE_PYTHON", "/newcpfs/lxh/miniconda3/envs/loongflow_ml/bin/python")
)


class MleBenchTask(AbstractBenchmarkTask):
    """
    Base class for MLE-bench Kaggle competition tasks.

    Subclasses must set:
        competition_id    — Kaggle competition slug (e.g. "spooky-author-identification")
        name              — task registry key (e.g. "mle_spooky_author")
        _baseline_score   — float in [0,1]: normalized mlebench score of the baseline solution
        pass_threshold    — float: required improvement over baseline to count as "pass"

    Optional overrides:
        _mle_data_dir     — override default MLE_DATA_DIR
        _python_bin       — override default MLE_PYTHON
    """

    competition_id: ClassVar[str] = ""
    _baseline_score: ClassVar[float] = 0.0

    # Override per-task if needed; defaults pick up env vars
    _mle_data_dir: ClassVar[Path | None] = None
    _python_bin: ClassVar[Path | None] = None

    @property
    def metric_name(self) -> str:
        return "mle_norm_score"

    @property
    def lower_is_better(self) -> bool:
        return False

    def baseline_metric(self) -> float:
        return self._baseline_score

    def eval_papers(self) -> list[str]:
        fp = _THIS_DIR / "mle_tasks" / self.name / "frontline_papers.txt"
        if fp.exists():
            return [l.strip() for l in fp.read_text().splitlines()
                    if l.strip() and not l.startswith("#")]
        return []

    @property
    def _data_dir(self) -> Path:
        return self._mle_data_dir or _DEFAULT_MLE_DATA_DIR

    @property
    def _python(self) -> Path:
        return self._python_bin or _MLE_PYTHON

    @property
    def _prepared_public(self) -> Path:
        return self._data_dir / self.competition_id / "prepared" / "public"

    @property
    def _description_md(self) -> Path:
        return self._prepared_public / "description.md"

    @property
    def _baseline_template(self) -> Path:
        return _THIS_DIR / "mle_tasks" / self.name / "baseline.py"

    def _competition_description(self) -> str:
        if self._description_md.exists():
            return self._description_md.read_text()
        return f"Competition: {self.competition_id}\n(description.md not found — run mlebench prepare)"

    def setup_workspace(self, workspace: Path, python_bin: str = "python",
                        train_iters: int | None = None) -> None:
        workspace.mkdir(parents=True, exist_ok=True)

        # baseline.py
        if self._baseline_template.exists():
            shutil.copy2(self._baseline_template, workspace / "baseline.py")
        else:
            # Write a stub so the worker has something to modify
            (workspace / "baseline.py").write_text(
                f"# baseline.py for {self.competition_id}\n"
                "# Implement the proposal's approach here.\n"
                "# Must produce submission.csv in the current directory.\n\n"
                "import pandas as pd\n"
                "from pathlib import Path\n\n"
                "data_dir = Path('data')\n"
                "# TODO: load data, train model, predict, write submission.csv\n"
                "raise NotImplementedError('baseline not implemented yet')\n"
            )

        # data/ symlink → prepared/public (avoids copying large datasets)
        data_link = workspace / "data"
        if not data_link.exists():
            if self._prepared_public.exists():
                data_link.symlink_to(self._prepared_public)
            else:
                data_link.mkdir()  # empty dir; worker will see missing data error

        # copy mle_grade.py into workspace so run.sh can call it
        shutil.copy2(_BENCHMARK_DIR / "mle_grade.py", workspace / "mle_grade.py")

        # run.sh
        py = str(self._python)
        data_dir = str(self._data_dir)
        competition = self.competition_id
        run_sh = (
            "#!/bin/bash\n"
            "set -e\n"
            'RESULT="${1:-result.json}"\n'
            "\n"
            "# Run the baseline/modified solution\n"
            f"{py} baseline.py\n"
            "\n"
            "# Grade submission.csv and write result.json with HMAC signature\n"
            f'{py} mle_grade.py \\\n'
            f'  --competition "{competition}" \\\n'
            f'  --submission  submission.csv \\\n'
            f'  --data-dir    "{data_dir}" \\\n'
            f'  --out-json    "$RESULT"\n'
        )
        (workspace / "run.sh").write_text(run_sh)
        (workspace / "run.sh").chmod(
            stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
        )

    def task_context(self, train_iters: int | None = None, python_bin: str = "python") -> str:
        desc = self._competition_description()
        # Show sample submission format if available
        sample_sub = self._prepared_public / "sample_submission.csv"
        sample_lines = ""
        if sample_sub.exists():
            lines = sample_sub.read_text().splitlines()[:6]
            sample_lines = (
                "\n\n## Required submission.csv format\n```\n"
                + "\n".join(lines)
                + ("\n..." if sample_sub.read_text().count("\n") > 6 else "")
                + "\n```"
            )

        baseline_code = ""
        if self._baseline_template.exists():
            baseline_code = (
                "\n\n## Baseline starting point (baseline.py)\n"
                "Modify **only** this file to implement the proposal's approach.\n"
                "```python\n"
                + self._baseline_template.read_text()
                + "\n```"
            )

        return (
            f"{desc}"
            f"{sample_lines}"
            f"\n\n**Baseline normalized mlebench score: {self._baseline_score:.4f}**  "
            f"(pass if ≥ {self._baseline_score + self.pass_threshold:.4f})"
            f"\n\nAll competition data is in `./data/`. "
            f"Run evaluation with:\n```bash\nbash run.sh result.json\n```\n"
            f"This runs baseline.py, grades submission.csv, and writes "
            f'`{{"val_metric": <float 0-1>, "_sig": "..."}}`.'
            f"{baseline_code}"
        )


# ── Example task: spooky-author-identification ────────────────────────────────

class SpookyAuthorTask(MleBenchTask):
    """
    MLE-bench: Spooky Author Identification (NLP text classification).

    Task: classify sentences from Edgar Allan Poe, HP Lovecraft, and Mary Shelley.
    Metric: multi-class log loss (lower is better in raw space, mlebench normalizes to [0,1]).
    Baseline: TF-IDF + logistic regression.

    To prepare:
        mlebench prepare --competition-id spooky-author-identification \\
                         --data-dir /newcpfs/lxh/LoongFlow/output/mlebench

    Frontline papers: fastText, ULMFiT, sentence-transformers — NLP text classification.
    """

    name = "mle_spooky_author"
    competition_id = "spooky-author-identification"

    # Measured locally after running the TF-IDF+LR baseline.
    # Placeholder: update after running baseline.py once on prepared data.
    _baseline_score: ClassVar[float] = 0.0   # TODO: fill after baseline run

    @property
    def pass_threshold(self) -> float:
        return 0.05   # +0.05 normalized score over baseline


class JigsawUnintendedBiasTask(MleBenchTask):
    """
    MLE-bench: Jigsaw Unintended Bias in Toxicity Classification.

    Task: predict toxicity probabilities for Civil Comments while reducing identity
    subgroup bias under the official weighted AUC/bias-AUC metric.
    Baseline: TF-IDF + logistic regression.
    """

    name = "jigsaw-unintended-bias-in-toxicity-classification"
    competition_id = "jigsaw-unintended-bias-in-toxicity-classification"
    _baseline_score: ClassVar[float] = 0.0   # TODO: fill after baseline run

    @property
    def pass_threshold(self) -> float:
        return 0.05


class SmartphoneDecimeter2022Task(MleBenchTask):
    """
    MLE-bench: Google Smartphone Decimeter Challenge 2022.

    Task: estimate per-phone latitude/longitude trajectories from Android raw
    GNSS/IMU logs. Metric is lower raw distance error but normalized by MLE-bench.
    Baseline: copy sample/WLS-style starting submission.
    """

    name = "smartphone-decimeter-2022"
    competition_id = "smartphone-decimeter-2022"
    _baseline_score: ClassVar[float] = 0.0   # TODO: fill after baseline run

    @property
    def pass_threshold(self) -> float:
        return 0.05


class PetfinderPawpularityTask(MleBenchTask):
    """
    MLE-bench: PetFinder.my Pawpularity Contest.

    Task: predict pet-photo Pawpularity from images and optional photo metadata.
    Metric is lower RMSE but normalized by MLE-bench.
    Baseline: train-set mean target.
    """

    name = "petfinder-pawpularity-score"
    competition_id = "petfinder-pawpularity-score"
    _baseline_score: ClassVar[float] = 0.0   # TODO: fill after baseline run

    @property
    def pass_threshold(self) -> float:
        return 0.05


class CassavaLeafDiseaseTask(MleBenchTask):
    """
    MLE-bench: Cassava Leaf Disease Classification.

    Task: classify cassava leaf images into four disease categories plus healthy.
    Metric is categorization accuracy.
    Baseline: most-frequent class.
    """

    name = "cassava-leaf-disease-classification"
    competition_id = "cassava-leaf-disease-classification"
    _baseline_score: ClassVar[float] = 0.0   # TODO: fill after baseline run

    @property
    def pass_threshold(self) -> float:
        return 0.05


# ── __init__ convenience ──────────────────────────────────────────────────────

# Map task name → class. Import this in benchmark/tasks/__init__.py.
MLE_REGISTRY: dict[str, type[MleBenchTask]] = {
    "mle_spooky_author": SpookyAuthorTask,
    "jigsaw-unintended-bias-in-toxicity-classification": JigsawUnintendedBiasTask,
    "smartphone-decimeter-2022": SmartphoneDecimeter2022Task,
    "petfinder-pawpularity-score": PetfinderPawpularityTask,
    "cassava-leaf-disease-classification": CassavaLeafDiseaseTask,
}
