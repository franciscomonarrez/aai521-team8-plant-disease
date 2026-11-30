"""Collect the scores of every run into results tables (mean +/- std over seeds).

Usage (from the repository root)::

    python -m src.aggregate --runs-dir outputs/runs --out results

Reads ``<run>/summary.json`` and ``<run>/predictions/metrics.json`` from each
run folder and writes:

- ``results/runs.csv``: one row per run and evaluation split.
- ``results/summary.csv``: mean and standard deviation per experiment and split.
- ``results/summary.md``: the same table in Markdown, for the README and report.

These files are small, so they are committed; checkpoints and per-image
predictions stay out of git (see ``.gitignore``).

AI assistance disclosure: this file was drafted with help from Claude
(Anthropic) and reviewed by the team.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.paths import PROJECT_ROOT
from src.train import experiment_name

METRICS = ["accuracy", "macro_f1", "balanced_accuracy", "top5_accuracy", "crop_accuracy"]
SPLIT_ORDER = ["val", "test", "plantdoc", "plantdoc_27"]


def collect_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for summary_path in sorted(Path(runs_dir).glob("*/summary.json")):
        metrics_path = summary_path.parent / "predictions" / "metrics.json"
        if not metrics_path.is_file():
            print(f"Skipping {summary_path.parent.name}: no predictions/metrics.json yet")
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        experiment = experiment_name(summary["model"], summary["linear_probe"], summary["split"])
        for split in SPLIT_ORDER:
            if split not in metrics:
                continue
            rows.append(
                {
                    "experiment": experiment,
                    "run_name": summary["run_name"],
                    "seed": summary["seed"],
                    "split": split,
                    "parameters": summary["parameters"],
                    "best_epoch": summary["best_epoch"],
                    "train_minutes": summary["train_minutes"],
                    **{name: metrics[split][name] for name in METRICS},
                }
            )
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby(["experiment", "split"], sort=False)
    table = grouped[METRICS].agg(["mean", "std"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table.insert(0, "n_seeds", grouped.size())
    table = table.reset_index()
    table["split"] = pd.Categorical(table["split"], SPLIT_ORDER, ordered=True)
    return table.sort_values(["experiment", "split"]).reset_index(drop=True)


def to_markdown(table: pd.DataFrame) -> str:
    """Markdown table with ``mean ± std`` cells (std is blank for a single seed)."""

    def cell(row: pd.Series, metric: str) -> str:
        mean, std = row[f"{metric}_mean"], row[f"{metric}_std"]
        return f"{mean:.4f}" if pd.isna(std) else f"{mean:.4f} ± {std:.4f}"

    header = "| Experiment | Split | Seeds | " + " | ".join(METRICS) + " |"
    lines = [header, "|" + " --- |" * (3 + len(METRICS))]
    for _, row in table.iterrows():
        cells = [row["experiment"], str(row["split"]), str(row["n_seeds"])]
        cells += [cell(row, metric) for metric in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default=str(PROJECT_ROOT / "outputs" / "runs"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "results"))
    args = parser.parse_args(argv)

    runs = collect_runs(Path(args.runs_dir))
    if runs.empty:
        raise SystemExit(f"No finished runs found in {args.runs_dir}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False, float_format="%.4f")
    table = summarize(runs)
    table.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    markdown = to_markdown(table)
    (out / "summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
