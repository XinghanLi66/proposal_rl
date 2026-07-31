#!/usr/bin/env python3
"""
Classify arXiv papers with local TeX into training routes.

This script creates a durable classification layer before target synthesis.
It does not generate training targets.  It filters no-TeX papers out of the
main dataset, preserves skip reasons, and records the routing logic needed for
later dataset assembly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from data.synthesize_tex_targets import _tex_files, extract_tex_sections, select_tex_sections


PAPER_TYPES = (
    "method_algorithm",
    "system_tooling",
    "dataset_benchmark",
    "empirical_analysis",
    "survey_position",
    "theory_math",
    "application_domain",
    "low_signal_or_no_tex",
)

CATEGORY_FAMILIES = {
    "cs.CV": "vision",
    "cs.CL": "nlp",
    "cs.IR": "retrieval",
    "cs.LG": "ml",
    "stat.ML": "ml",
    "cs.AI": "ai",
    "cs.NE": "neuro_evolution",
}

KEYWORDS = {
    "survey_position": (
        "survey", "review", "taxonomy", "tutorial", "position paper",
        "roadmap", "perspective", "overview of",
    ),
    "dataset_benchmark": (
        "dataset", "benchmark", "corpus", "challenge", "leaderboard",
        "evaluation suite", "testbed", "data set", "benchmarking",
    ),
    "theory_math": (
        "theorem", "proof", "convergence", "regret", "sample complexity",
        "generalization bound", "upper bound", "lower bound", "rate of",
    ),
    "system_tooling": (
        "system", "framework", "toolkit", "platform", "simulator",
        "pipeline", "compiler", "serving", "deployment", "infrastructure",
    ),
    "empirical_analysis": (
        "empirical study", "analysis of", "investigation", "case study",
        "we analyze", "we study", "understanding", "evaluation of",
    ),
    "method_algorithm": (
        "method", "algorithm", "model", "architecture", "loss",
        "training", "optimization", "inference", "approach", "learning",
    ),
}

ROUTING_RULES = {
    "method_algorithm": {
        "rich_or_good": ("topk_refs_plus_ref_tex", "implementation_ready_proposal", "tex_target_with_ref_detail"),
        "light": ("topk_refs_plus_tex_excerpt", "implementation_ready_proposal", "tex_target_light"),
    },
    "system_tooling": {
        "rich_or_good": ("related_work_plus_system_ref_tex", "system_design_proposal", "tex_target_with_ref_detail"),
        "light": ("related_work_plus_tex_excerpt", "system_design_proposal", "tex_target_light"),
    },
    "dataset_benchmark": {
        "default": ("task_refs_plus_dataset_context", "dataset_or_benchmark_plan", "dataset_benchmark_target"),
    },
    "empirical_analysis": {
        "default": ("related_work_plus_experiment_context", "experiment_plan_and_findings", "experiment_target"),
    },
    "theory_math": {
        "default": ("related_work_plus_theory_context", "theory_or_analysis_plan", "separate_theory_target"),
    },
    "survey_position": {
        "default": ("related_work_only", "survey_synthesis_target", "exclude_from_impl_sft"),
    },
    "application_domain": {
        "default": ("topk_refs_plus_domain_context", "domain_application_plan", "domain_target_review"),
    },
    "low_signal_or_no_tex": {
        "default": ("none", "none", "exclude_from_impl_sft"),
    },
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_config(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"


def month_from_arxiv_id(arxiv_id: str) -> str | None:
    m = re.match(r"^(\d{2})(\d{2})\.", arxiv_id)
    if not m:
        return None
    return f"20{m.group(1)}-{m.group(2)}"


def build_paper_dir_index(arxiv_root: Path) -> dict[str, Path]:
    """Map arxiv_id -> paper dir by scanning directory names once."""
    index: dict[str, Path] = {}
    if not arxiv_root.exists():
        return index
    for year_entry in os.scandir(arxiv_root):
        if not year_entry.is_dir():
            continue
        for month_entry in os.scandir(year_entry.path):
            if not month_entry.is_dir():
                continue
            for paper_entry in os.scandir(month_entry.path):
                if not paper_entry.is_dir():
                    continue
                aid = paper_entry.name.replace("__", "/")
                index.setdefault(aid, Path(paper_entry.path))
    return index


def keyword_score(text: str, words: tuple[str, ...]) -> int:
    lower = text.lower()
    score = 0
    for word in words:
        if " " in word:
            score += lower.count(word)
        else:
            score += len(re.findall(rf"\b{re.escape(word)}s?\b", lower))
    return score


def category_family(categories: list[str]) -> str:
    for cat in categories:
        if cat in CATEGORY_FAMILIES:
            return CATEGORY_FAMILIES[cat]
    if categories:
        first = categories[0]
        if first.startswith("cs."):
            return "cs_other"
        if first.startswith("stat."):
            return "statistics"
        return first.split(".", 1)[0]
    return "unknown"


def in_target_scope(categories: list[str], target_categories: set[str]) -> bool:
    if not target_categories:
        return True
    return any(cat in target_categories for cat in categories)


def tex_status_and_features(paper_dir: Path | None, max_tex_chars: int) -> tuple[str, dict[str, Any]]:
    if paper_dir is None:
        return "missing_paper_dir", {}
    tex_dir = paper_dir / "tex"
    if not tex_dir.exists():
        return "missing_tex_dir", {"paper_dir": str(paper_dir), "tex_dir": str(tex_dir)}
    files = _tex_files(tex_dir)
    if not files:
        return "missing_tex_files", {"paper_dir": str(paper_dir), "tex_dir": str(tex_dir)}
    try:
        sections = extract_tex_sections(files, paper_dir)
    except Exception as exc:
        return "tex_parse_error", {
            "paper_dir": str(paper_dir),
            "tex_dir": str(tex_dir),
            "tex_file_count": len(files),
            "parse_error": str(exc)[:500],
        }
    selected = select_tex_sections(sections, max_tex_chars)
    if not selected:
        return "empty_tex_after_parse", {
            "paper_dir": str(paper_dir),
            "tex_dir": str(tex_dir),
            "tex_file_count": len(files),
            "tex_section_count": len(sections),
        }

    kind_counts = Counter(s.get("kind", "other") for s in sections)
    kind_chars: dict[str, int] = defaultdict(int)
    for section in sections:
        kind_chars[section.get("kind", "other")] += len(section.get("text", ""))
    selected_chars = sum(len(s.get("text", "")) for s in selected)
    headings = [s.get("heading", "") for s in sections[:80]]
    selected_headings = [s.get("heading", "") for s in selected[:20]]
    return "ok", {
        "paper_dir": str(paper_dir),
        "tex_dir": str(tex_dir),
        "tex_file_count": len(files),
        "tex_section_count": len(sections),
        "selected_tex_chars": selected_chars,
        "section_kind_counts": dict(kind_counts),
        "section_kind_chars": dict(kind_chars),
        "headings_sample": headings,
        "selected_headings": selected_headings,
        "has_method": kind_chars.get("method", 0) > 0,
        "has_implementation": kind_chars.get("implementation", 0) > 0,
        "has_evaluation": kind_chars.get("evaluation", 0) > 0,
        "has_results": kind_chars.get("results", 0) > 0,
    }


def classify_detail_support(features: dict[str, Any]) -> str:
    chars = features.get("section_kind_chars", {})
    method_impl = int(chars.get("method", 0)) + int(chars.get("implementation", 0))
    eval_result = int(chars.get("evaluation", 0)) + int(chars.get("results", 0))
    selected = int(features.get("selected_tex_chars", 0))
    n_sections = int(features.get("tex_section_count", 0))
    if selected < 2500 or n_sections < 3:
        return "tex_weak"
    if method_impl >= 5000 and eval_result >= 2500:
        return "tex_rich"
    if method_impl >= 2000 and eval_result >= 1000:
        return "tex_good"
    if method_impl >= 1000 or eval_result >= 1000:
        return "tex_light"
    return "tex_weak"


def classify_paper_type(record: dict[str, Any], features: dict[str, Any]) -> tuple[str, dict[str, int]]:
    title = record.get("title", "")
    abstract = record.get("abstract", "")
    headings = " ".join(features.get("headings_sample", []))
    title_abstract = f"{title}\n{abstract}"
    heading_scores = {name: keyword_score(headings, words) for name, words in KEYWORDS.items()}
    ta_scores = {name: keyword_score(title_abstract, words) for name, words in KEYWORDS.items()}
    scores = {name: ta_scores[name] * 3 + heading_scores[name] for name in KEYWORDS}
    chars = features.get("section_kind_chars", {})
    method_impl = int(chars.get("method", 0)) + int(chars.get("implementation", 0))
    eval_result = int(chars.get("evaluation", 0)) + int(chars.get("results", 0))
    categories = record.get("categories") or []
    primary = categories[0] if categories else ""

    lower_ta = title_abstract.lower()
    lower_title = title.lower()
    dataset_release = bool(re.search(
        r"\b(introduce|present|release|construct|create|curate|collect|build)\w*\b"
        r".{0,100}\b(dataset|corpus|challenge|leaderboard|evaluation suite|testbed)\b",
        lower_ta,
        flags=re.DOTALL,
    ))
    benchmark_release = bool(re.search(
        r"\b(introduce|present|release|construct|create|build)\w*\b"
        r".{0,100}\bbenchmark\b",
        lower_ta,
        flags=re.DOTALL,
    ))
    dataset_in_title = (
        keyword_score(title, ("dataset", "corpus", "challenge", "leaderboard", "testbed")) > 0
        and "dataset shift" not in lower_title
    )
    benchmark_in_title = "benchmark" in lower_title and "benchmarking" not in lower_title
    survey_in_title = keyword_score(
        title,
        ("survey", "review", "taxonomy", "tutorial", "position paper", "roadmap", "perspective"),
    ) > 0
    system_in_title = keyword_score(title, KEYWORDS["system_tooling"]) > 0

    if survey_in_title or ta_scores["survey_position"] >= 2:
        return "survey_position", scores
    if dataset_release or benchmark_release or dataset_in_title or benchmark_in_title:
        return "dataset_benchmark", scores
    if ta_scores["theory_math"] >= 1 and (primary.startswith(("math.", "stat.")) or eval_result < 2000):
        return "theory_math", scores
    if primary.startswith(("math.", "hep-", "cond-mat", "physics.")) and scores["method_algorithm"] <= 1:
        return "application_domain", scores
    if (
        method_impl >= 800
        and (
            system_in_title
            or (
                ta_scores["system_tooling"] >= 2
                and scores["system_tooling"] >= 0.6 * max(1, scores["method_algorithm"])
            )
        )
    ):
        return "system_tooling", scores
    if ta_scores["empirical_analysis"] >= 1 and eval_result >= method_impl:
        return "empirical_analysis", scores
    if method_impl >= 1200 or scores["method_algorithm"] >= 2:
        return "method_algorithm", scores
    if eval_result >= 2000:
        return "empirical_analysis", scores
    if primary.startswith(("cs.", "stat.")):
        return "method_algorithm", scores
    return "application_domain", scores


def route_for(paper_type: str, detail_support: str) -> tuple[str, str, str, str]:
    if paper_type in {"method_algorithm", "system_tooling"}:
        if detail_support in {"tex_rich", "tex_good"}:
            condition, schema, route = ROUTING_RULES[paper_type]["rich_or_good"]
            return "high", condition, schema, route
        condition, schema, route = ROUTING_RULES[paper_type]["light"]
        need = "medium" if detail_support == "tex_light" else "low"
        route = route if detail_support != "tex_weak" else "exclude_from_impl_sft"
        return need, condition, schema, route
    condition, schema, route = ROUTING_RULES.get(paper_type, ROUTING_RULES["low_signal_or_no_tex"])["default"]
    if paper_type in {"dataset_benchmark", "empirical_analysis", "theory_math", "application_domain"}:
        need = "medium"
    else:
        need = "low"
    if detail_support == "tex_weak" and paper_type not in {"survey_position", "theory_math"}:
        route = "exclude_from_impl_sft"
    return need, condition, schema, route


def base_row(record: dict[str, Any], split: str) -> dict[str, Any]:
    categories = record.get("categories") or []
    return {
        "arxiv_id": record.get("arxiv_id"),
        "split": split,
        "title": record.get("title"),
        "abstract": record.get("abstract"),
        "categories": categories,
        "primary_category": categories[0] if categories else None,
        "category_family": category_family(categories),
        "created": record.get("created"),
        "arxiv_month": month_from_arxiv_id(record.get("arxiv_id", "") or ""),
        "ref_count": len(record.get("refs") or []),
    }


def classify_one(
    item: tuple[str, dict[str, Any]],
    paper_index: dict[str, Path],
    target_categories: set[str],
    max_tex_chars: int,
) -> tuple[bool, dict[str, Any]]:
    split, record = item
    row = base_row(record, split)
    categories = row["categories"]
    aid = row.get("arxiv_id") or ""
    if not in_target_scope(categories, target_categories):
        row.update({
            "tex_status": "not_checked",
            "paper_type": "low_signal_or_no_tex",
            "detail_support_level": "no_tex",
            "reference_evidence_need": "none",
            "recommended_condition": "none",
            "recommended_target_schema": "none",
            "training_route": "exclude_from_impl_sft",
            "skip_reason": "out_of_scope_category",
        })
        return False, row

    status, features = tex_status_and_features(paper_index.get(aid), max_tex_chars)
    row.update({"tex_status": status, "tex_features": features})
    if status != "ok":
        row.update({
            "paper_type": "low_signal_or_no_tex",
            "detail_support_level": "no_tex",
            "reference_evidence_need": "none",
            "recommended_condition": "none",
            "recommended_target_schema": "none",
            "training_route": "exclude_from_impl_sft",
            "skip_reason": status,
        })
        return False, row

    detail = classify_detail_support(features)
    paper_type, signals = classify_paper_type(record, features)
    ref_need, condition, schema, route = route_for(paper_type, detail)
    row.update({
        "paper_type": paper_type,
        "detail_support_level": detail,
        "reference_evidence_need": ref_need,
        "recommended_condition": condition,
        "recommended_target_schema": schema,
        "training_route": route,
        "classification_signals": signals,
        "skip_reason": None,
    })
    return True, row


def summarize(accepted: list[dict[str, Any]], skipped: list[dict[str, Any]]) -> dict[str, Any]:
    def count(key: str, rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(Counter(str(r.get(key)) for r in rows))

    needs_ref_tex = [
        r for r in accepted
        if r.get("recommended_condition") in {
            "topk_refs_plus_ref_tex",
            "related_work_plus_system_ref_tex",
        }
    ]
    trainable_impl = [
        r for r in accepted
        if r.get("training_route") in {"tex_target_with_ref_detail", "tex_target_light"}
    ]
    return {
        "total_records": len(accepted) + len(skipped),
        "accepted_tex_ok": len(accepted),
        "skipped": len(skipped),
        "needs_ref_tex": len(needs_ref_tex),
        "trainable_impl_candidates": len(trainable_impl),
        "by_split": count("split", accepted),
        "skipped_by_reason": count("skip_reason", skipped),
        "by_primary_category": count("primary_category", accepted),
        "by_category_family": count("category_family", accepted),
        "by_paper_type": count("paper_type", accepted),
        "by_detail_support_level": count("detail_support_level", accepted),
        "by_reference_evidence_need": count("reference_evidence_need", accepted),
        "by_recommended_condition": count("recommended_condition", accepted),
        "by_training_route": count("training_route", accepted),
    }


def write_summary_md(path: Path, summary: dict[str, Any], output_dir: Path) -> None:
    lines = [
        "# TeX Paper Classification Summary",
        "",
        f"Output directory: `{output_dir}`",
        "",
        "## Headline",
        "",
        f"- Total input records: {summary['total_records']}",
        f"- Accepted TeX-ok records: {summary['accepted_tex_ok']}",
        f"- Skipped records: {summary['skipped']}",
        f"- Implementation-candidate records: {summary['trainable_impl_candidates']}",
        f"- Records that should use reference TeX details: {summary['needs_ref_tex']}",
        "",
    ]
    for section, key in [
        ("Paper Type", "by_paper_type"),
        ("Detail Support", "by_detail_support_level"),
        ("Training Route", "by_training_route"),
        ("Recommended Condition", "by_recommended_condition"),
        ("Skipped Reasons", "skipped_by_reason"),
        ("Category Family", "by_category_family"),
    ]:
        lines.extend([f"## {section}", ""])
        for name, value in sorted(summary.get(key, {}).items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"- `{name}`: {value}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def write_redoc_md(path: Path, summary: dict[str, Any], output_dir: Path) -> None:
    lines = [
        "# arXiv TeX Paper Classification v1",
        "",
        "## 背景",
        "",
        "Abstract target 太抽象，直接训练会让模型学到泛泛而谈的 proposal。现在我们已经收集 full TeX source，因此先建立一个 paper classification layer，再决定每类 paper 应该使用什么 conditioning 和 target schema。",
        "",
        "核心原则是：如果 target 需要具体 implementation detail，那么 condition 侧也必须提供足够 detail，例如 top-k reference TeX snippets。否则模型只能记住 target 风格，无法学习如何从 evidence 推出细节。",
        "",
        "## 本轮产物",
        "",
        f"- 本地输出目录：`{output_dir}`",
        f"- 总输入 records：{summary['total_records']}",
        f"- TeX-ok accepted records：{summary['accepted_tex_ok']}",
        f"- skipped records：{summary['skipped']}",
        f"- implementation-candidate records：{summary['trainable_impl_candidates']}",
        f"- 需要 reference TeX detail 的 records：{summary['needs_ref_tex']}",
        "",
        "## 分类逻辑",
        "",
        "第一层使用 arXiv `categories` 做 scope filter 和 domain prior。主训练范围继续对齐 `base.yaml` 里的 ML/AI categories，例如 `cs.LG`、`cs.AI`、`cs.CL`、`cs.CV`、`cs.IR`、`cs.NE`、`stat.ML`。category 不直接决定 paper type，但会进入 stratification 和后续 prompt assembly。",
        "",
        "第二层解析 TeX section，统计 method、implementation、evaluation、results 等 section 的数量和字符量。没有 TeX、没有 `.tex` 文件、或 TeX parse 后为空的 paper 不进入主分类表，只进入 skipped audit。",
        "",
        "第三层根据 title、abstract、section heading 和 section statistics 做 paper type routing：",
        "",
        "- `method_algorithm`：新 model、algorithm、loss、training recipe，适合 implementation-ready target。",
        "- `system_tooling`：system、framework、toolkit、pipeline，适合 system design target。",
        "- `dataset_benchmark`：dataset、benchmark、leaderboard、evaluation suite，适合 dataset/resource/eval plan。",
        "- `empirical_analysis`：empirical study、analysis、ablation-heavy paper，适合 experiment plan and findings。",
        "- `survey_position`：survey、review、taxonomy、position，默认不进 implementation SFT。",
        "- `theory_math`：theorem、proof、bound、convergence-heavy paper，走 separate theory target。",
        "- `application_domain`：领域应用主导，先进入 domain review route。",
        "",
        "## Routing",
        "",
        "`method_algorithm` 和 `system_tooling` 如果是 `tex_rich` 或 `tex_good`，默认使用 `topk_refs_plus_ref_tex` 或 `related_work_plus_system_ref_tex`，训练路线是 `tex_target_with_ref_detail`。这是因为这类 target 的细节不能只从 abstract/ref abstract 中合理推出。",
        "",
        "`dataset_benchmark`、`empirical_analysis`、`theory_math` 不强行套 implementation schema，而是分别走 dataset benchmark、experiment、theory 的 target schema。`survey_position` 和 `tex_weak` 默认排除出 implementation SFT。",
        "",
        "## 当前分布",
        "",
    ]
    for section, key in [
        ("Paper type", "by_paper_type"),
        ("Detail support", "by_detail_support_level"),
        ("Training route", "by_training_route"),
        ("Recommended condition", "by_recommended_condition"),
        ("Skipped reason", "skipped_by_reason"),
    ]:
        lines.extend([f"### {section}", ""])
        for name, value in sorted(summary.get(key, {}).items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"- `{name}`: {value}")
        lines.append("")
    lines.extend([
        "## 后续使用方式",
        "",
        "后续 synthesis 不应该直接遍历所有 TeX-ok paper，而应该按 `training_route` 和 `recommended_condition` 取样：",
        "",
        "- 主实现训练：优先使用 `tex_target_with_ref_detail`。",
        "- 轻量实现训练：谨慎使用 `tex_target_light`，需要人工抽查。",
        "- benchmark/dataset/theory/survey：单独设计 target schema，不混入 implementation proposal SFT。",
        "- sampling 时按 `category_family` 和 `paper_type` 做 stratification，避免 `cs.CL` 或 `cs.CV` 过度主导。",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def write_manifest(path: Path, args: argparse.Namespace, summary: dict[str, Any], target_categories: set[str]) -> None:
    manifest = {
        "version": "v1",
        "created_at": int(time.time()),
        "command_args": vars(args),
        "target_categories": sorted(target_categories),
        "paper_types": PAPER_TYPES,
        "routing_rules": ROUTING_RULES,
        "summary": summary,
    }
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--output", default="/newcpfs/lxh/agentic-training/data/arxiv_tex_classified/v1")
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--max-tex-chars", type=int, default=24000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    runs_dir = Path(args.runs_dir or cfg["runs_dir"])
    arxiv_root = Path(cfg["arxiv_root"])
    output_dir = Path(args.output)
    target_categories = set(cfg.get("target_categories") or [])
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    items: list[tuple[str, dict[str, Any]]] = []
    for split in splits:
        path = runs_dir / "dataset" / f"{split}.jsonl"
        rows = read_jsonl(path)
        if args.limit is not None:
            remaining = max(args.limit - len(items), 0)
            rows = rows[:remaining]
        items.extend((split, row) for row in rows)
        if args.limit is not None and len(items) >= args.limit:
            break

    print(f"Loaded {len(items)} records from {runs_dir / 'dataset'}")
    print(f"Indexing paper dirs under {arxiv_root} ...")
    paper_index = build_paper_dir_index(arxiv_root)
    print(f"Indexed {len(paper_index)} paper dirs")

    if args.dry_run:
        print("Dry run: not writing outputs")
        return

    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        iterator = pool.map(
            lambda item: classify_one(item, paper_index, target_categories, args.max_tex_chars),
            items,
            chunksize=32,
        )
        for i, (ok, row) in enumerate(iterator, start=1):
            if ok:
                accepted.append(row)
            else:
                skipped.append(row)
            if i % 1000 == 0:
                print(f"Processed {i}/{len(items)} records: accepted={len(accepted)} skipped={len(skipped)}")

    summary = summarize(accepted, skipped)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "papers.jsonl", accepted)
    write_jsonl(output_dir / "indices" / "skipped.jsonl", skipped)

    for split in splits:
        write_jsonl(output_dir / "splits" / f"{split}.jsonl", [r for r in accepted if r.get("split") == split])

    for key, directory in [
        ("paper_type", output_dir / "indices" / "by_paper_type"),
        ("training_route", output_dir / "indices" / "by_training_route"),
    ]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in accepted:
            grouped[str(row.get(key, "unknown"))].append(row)
        for name, rows in grouped.items():
            write_jsonl(directory / f"{safe_name(name)}.jsonl", rows)

    needs_ref_tex = [
        r for r in accepted
        if r.get("recommended_condition") in {
            "topk_refs_plus_ref_tex",
            "related_work_plus_system_ref_tex",
        }
    ]
    write_jsonl(output_dir / "indices" / "needs_ref_tex.jsonl", needs_ref_tex)
    (output_dir / "reports").mkdir(parents=True, exist_ok=True)
    (output_dir / "reports" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    write_summary_md(output_dir / "reports" / "summary.md", summary, output_dir)
    write_redoc_md(output_dir / "reports" / "redoc_tex_classification_v1.md", summary, output_dir)
    write_manifest(output_dir / "manifest.json", args, summary, target_categories)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
