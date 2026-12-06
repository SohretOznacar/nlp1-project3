"""Plots from results/results.jsonl.

Makes:
  figs/f1_by_run.png        macro-F1 with 95% CIs for every prompting / fine-tuning run
  figs/f1_vs_resources.png  macro-F1 against time and peak GPU memory (the cost trade-off)
  figs/robustness.png       flip rate per noise type and rate

To put Projects 1 and 2 on the same plots, add lines to results.jsonl by hand, e.g.
  {"exp": "baseline", "name": "P1 logistic regression", "macro_f1": 0.71, "macro_f1_ci": [0.69, 0.73], "seconds": 2, "peak_gpu_mem_gb": 0}

Example:
  uv run python plot_results.py --results results/results.jsonl
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/results.jsonl")
    p.add_argument("--figs", default="results/figs")
    args = p.parse_args()
    df = pd.read_json(args.results, lines=True)
    figs = Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)

    perf = df[df.exp.isin(["prompting", "finetune", "baseline"])].copy()
    if len(perf):
        perf = perf.sort_values("macro_f1")
        lo = perf.macro_f1 - perf.macro_f1_ci.str[0]
        hi = perf.macro_f1_ci.str[1] - perf.macro_f1
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(perf) + 1.5))
        colors = perf.exp.map({"prompting": "C0", "finetune": "C1", "baseline": "C2"})
        ax.barh(perf.name, perf.macro_f1, xerr=[lo, hi], color=colors, capsize=2)
        ax.set_xlabel("macro-F1 (95% bootstrap CI)")
        ax.set_xlim(0, 1)
        fig.tight_layout()
        fig.savefig(figs / "f1_by_run.png", dpi=150)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, col, label in [(axes[0], "seconds", "inference time on eval set (s)"),
                               (axes[1], "peak_gpu_mem_gb", "peak GPU memory (GB)")]:
            if col not in perf:
                continue
            for exp, sub in perf.groupby("exp"):
                ax.scatter(sub[col], sub.macro_f1, label=exp)
            ax.set_xlabel(label)
            ax.set_ylabel("macro-F1")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(figs / "f1_vs_resources.png", dpi=150)

    rob = df[(df.exp == "robustness") & (df.get("test") == "noise")] if "test" in df else []
    if len(rob):
        piv = rob.pivot_table(index="noise", columns="rate", values="flip_rate")
        ax = piv.plot.bar(figsize=(6, 4), rot=0)
        ax.set_ylabel("flip rate (label changed)")
        ax.figure.tight_layout()
        ax.figure.savefig(figs / "robustness.png", dpi=150)

    print(f"figures saved to {figs}/")


if __name__ == "__main__":
    main()