"""Figures for the report and README, drawn only from files in results/phase3/ (nothing typed in by hand).

    ablation_metrics.png      Base vs LoRA on the metrics where higher is better and where lower is better (two panels, one axis scale)
    confusion_matrices.png    gold vs predicted verdict, Base and LoRA side by side

Colours: a colour-blind-safe blue/orange pair for the two conditions (Okabe-Ito); counts in the matrices use one hue, light to dark.
Run:  python -m phase3_peft.figures [--run r16_a32]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.logging import get_logger
from common.paths import results_dir
from phase2_rag.schema import ELIGIBILITY

log = get_logger("figures")
BASE, LORA = "#0072B2", "#E69F00"
INK, MUTED, GRID = "#1f2328", "#57606a", "#e5e7eb"
HIGHER = [("schema_compliance", "Schema compliance"), ("eligibility_accuracy", "Eligibility accuracy"), ("citation_precision", "Citation precision"),
          ("citation_recall", "Citation recall"), ("correct_refusal_rate", "Correct-refusal rate")]
LOWER = [("invented_id_rate", "Invented-id rate"), ("false_refusal_rate", "False-refusal rate")]
LABELS = ELIGIBILITY + ["Invalid"]
SHORT = {"InsufficientEvidence": "Insuff.", "NotApplicable": "N/A", "Conditional": "Cond."}


def load_metrics(run: str) -> dict[str, dict]:
    out = {}
    for cond in ("base", "peft"):
        path = results_dir("phase3") / f"{run}_{cond}_test_metrics.json"
        out[cond] = json.loads(path.read_text(encoding="utf-8"))["result"]["metrics"]
    return out


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)


def metrics_figure(m: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [5, 2.4]}, sharex=True)
    for ax, rows, title in ((axes[0], HIGHER, "Higher is better"), (axes[1], LOWER, "Lower is better")):
        y = np.arange(len(rows))[::-1]
        h = 0.34
        for off, cond, col, name in ((h / 2, "base", BASE, "Base + RAG"), (-h / 2, "peft", LORA, "LoRA + RAG")):
            vals = [m[cond][k] or 0.0 for k, _ in rows]
            ax.barh(y + off, vals, height=h - 0.04, color=col, label=name)
            for yy, v in zip(y + off, vals):
                ax.text(v + 0.012, yy, f"{v:.2f}", va="center", ha="left", fontsize=8.5, color=INK)
        ax.set_yticks(y, [lab for _, lab in rows], color=INK, fontsize=9.5)
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("rate (45 test questions)", color=MUTED, fontsize=9)
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("Base vs LoRA on the hand-verified test set (same retrieval, prompt, decoding and threshold)", x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def confusion_figure(m: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True, constrained_layout=True)
    for ax, cond, title in ((axes[0], "base", "Base + RAG"), (axes[1], "peft", "LoRA + RAG")):
        cm = m[cond]["confusion_matrix"]
        mat = np.array([[cm[g][p] for p in LABELS] for g in ELIGIBILITY])
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(1, mat.max()))
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=10, color="white" if mat[i, j] > mat.max() * 0.55 else INK)
        correct = int(sum(mat[i, i] for i in range(len(ELIGIBILITY))))
        ax.set_xticks(range(len(LABELS)), [SHORT.get(l, l) for l in LABELS], rotation=35, ha="right", fontsize=9)
        ax.set_yticks(range(len(ELIGIBILITY)), [SHORT.get(l, l) for l in ELIGIBILITY], fontsize=9)
        ax.set_xlabel("predicted verdict", color=MUTED, fontsize=9)
        ax.set_title(f"{title}: {correct} of {int(mat.sum())} correct", loc="left", fontsize=11, color=INK, fontweight="bold")
        _style(ax)
    axes[0].set_ylabel("gold verdict", color=MUTED, fontsize=9)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="r16_a32")
    args = ap.parse_args()
    out = results_dir("phase3", "figures")
    m = load_metrics(args.run)
    metrics_figure(m, out / "ablation_metrics.png")
    confusion_figure(m, out / "confusion_matrices.png")
    log.info("wrote figures to %s", out)


if __name__ == "__main__":
    main()
