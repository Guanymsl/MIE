import argparse
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from matplotlib.patches import Patch
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

DATASETS = ("guitarset", "idmt", "egdb")
LABELS = ("GuitarSet", "IDMT", "EGDB")
METRICS = (("tablature", "Tablature"), ("multi_pitch", "Multi-pitch"))
LARGE_GAP = 5
PAPER_TABLE_3 = (
    ((80.1, 57.9, 55.2), (15.3, 63.1, 28.8), (37.1, 23.5, 70.5)),
    ((84.5, 72.5, 67.2), (27.7, 66.8, 43.4), (48.2, 45.1, 74.0)),
)
PAPER_TABLE_4 = ((64.2, 43.1, 13.8, 57.0), (77.4, 70.2, 74.2, 74.4))
FIGURE_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))
PAPER_FIGURE_1 = (
    ((79.6, 61.5, 70.7, 61.8, 54.9, 16.9, 27.9, 34.9, 26.7),
     (81.9, 70.9, 72.7, 73.6, 63.4, 30.4, 45.1, 44.5, 37.8)),
    ((84.1, 65.5, 74.1, 72.3, 68.1, 27.4, 41.8, 47.4, 49.0),
     (86.1, 78.6, 76.1, 80.3, 73.8, 44.5, 54.8, 55.5, 54.0)),
)
COMPARISON_KEY = "Each cell: This run / Paper (gray).  Red cells: absolute gap ≥ 5 pp."

def scores(results, exp, source, metric, *, preview_from=None):
    values = []
    for target in DATASETS:
        relative = Path(exp) / source / target / "summary.json"
        current = results / relative

        if current.is_file():
            summary = json.loads(current.read_text())

        elif (exp, source, target) in {
            ("exp2", "synthtab", "idmt"),
            ("exp3a", "guitarset", "idmt"),
            ("exp3b", "guitarset", "idmt"),
        } and preview_from is not None:
            summary = json.loads((preview_from / relative).read_text())
            splits = json.loads((results / "splits.json").read_text())["datasets"]
            reference = json.loads((results / exp / source / "egdb" / "summary.json").read_text())

            if (
                summary["test_tracks"] != splits[target]["test"]
                or summary["checkpoint_sha256"] != reference["checkpoint_sha256"]
            ):
                raise ValueError(f"Preview result does not match this run: {relative}")

        elif preview_from is not None or (exp in {"exp3a", "exp3b"} and source != "guitarset"):
            values.append(np.nan)
            continue

        else:
            raise FileNotFoundError(current)

        values.append(100 * summary["metrics"][metric]["f1-score"])

    return values

def score_text(value):
    return "—" if np.isnan(value) else f"{value:.2f}"

def draw_table(ax, rows, headers, row_labels, title):
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=8)
    table = ax.table(
        cellText=rows, colLabels=headers, rowLabels=row_labels,
        cellLoc="center", rowLoc="right", bbox=(.16, .06, .84, .86),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d2d9e0")
        if row == 0 or col == -1:
            cell.set_facecolor("#e9eff5")
            cell.set_text_props(weight="bold", color="#163049")

    return table

def draw_comparison(ax, actual, reference, headers, row_labels, title):
    table = draw_table(ax, [[""] * len(headers) for _ in actual], headers, row_labels, title)

    for i, (row, ref) in enumerate(zip(actual, reference), start=1):
        for j, (a, b) in enumerate(zip(row, ref)):
            cell = table[i, j]
            gap = abs(a - b) >= LARGE_GAP

            if gap:
                cell.set_facecolor("#fde0df")

            local = TextArea(score_text(a), textprops={
                "fontsize": 10, "color": "#a31d2a" if gap else "#172b43", "weight": "bold",
            })
            slash = TextArea("/", textprops={"fontsize": 10, "color": "#88919a"})
            paper = TextArea(f"{b:.1f}", textprops={"fontsize": 10, "color": "#626c76"})
            text = HPacker(children=[local, slash, paper], align="baseline", pad=0, sep=3)
            ax.add_artist(AnnotationBbox(text, (.5, .5), xycoords=cell, frameon=False, pad=0))

def save(fig, results, name):
    fig.savefig(results / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def plot_results(results, *, preview_from=None):
    output = results
    exp1 = [
        [scores(results, "exp1", source, metric, preview_from=preview_from) for source in DATASETS]
        for metric, _ in METRICS
    ]
    exp2 = [
        scores(results, "exp2", "synthtab", metric, preview_from=preview_from)
        for metric, _ in METRICS
    ]
    exp3 = [
        [
            [scores(results, exp, source, metric, preview_from=preview_from) for source in DATASETS]
            for exp in ("exp3a", "exp3b")
        ]
        for metric, _ in METRICS
    ]
    suffix = " (interim)" if preview_from is not None else ""

    fig, axes = plt.subplots(2, 1, figsize=(7.6, 5.3))
    fig.suptitle("Table 3  |  Exp. 1 cross-dataset evaluation" + suffix, fontweight="bold")
    fig.subplots_adjust(top=.85, bottom=.13, hspace=.30)

    for ax, actual, reference, (_, label) in zip(axes, exp1, PAPER_TABLE_3, METRICS):
        draw_comparison(
            ax, actual, reference, LABELS,
            LABELS, f"{label} F1 (%)  |  Train rows, test columns",
        )

    fig.text(.5, .064, COMPARISON_KEY, ha="center", fontsize=9)

    if suffix:
        fig.text(.5, .026, "—  This run is awaiting evaluation.", ha="center", fontsize=9)

    save(fig, output, "table-3-exp1.png")

    fig, ax = plt.subplots(figsize=(8.5, 2.7))
    fig.suptitle("Table 4  |  Exp. 2 SynthTab pretraining without fine-tuning", fontweight="bold")
    fig.subplots_adjust(top=.74, bottom=.24)
    draw_comparison(
        ax, [[np.nan, *row] for row in exp2], PAPER_TABLE_4, ("SynthTab\nvalidation", *LABELS),
        [label for _, label in METRICS], "F1 (%)",
    )
    fig.text(.5, .112, COMPARISON_KEY, ha="center", fontsize=9)
    fig.text(.5, .051, "—  SynthTab validation was not run locally.", ha="center", fontsize=9)
    save(fig, output, "table-4-exp2.png")

    figure_pending = np.isnan(exp3).any()
    figure_suffix = " (interim)" if figure_pending else ""
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.2), sharex=True)
    fig.suptitle("Figure 1  |  Exp. 3 TabCNN×4, this run vs. paper" + figure_suffix, fontweight="bold")
    colors = ("#24558a", "#527d32")
    x = np.arange(len(FIGURE_PAIRS))

    for ax, metrics, references, (_, label) in zip(axes, exp3, PAPER_FIGURE_1, METRICS):
        for offset, values, reference, color in zip((-.23, .23), metrics, references, colors):
            heights = [values[source][target] for source, target in FIGURE_PAIRS]
            paper_bars = ax.bar(
                x + offset + .103, reference, width=.195, facecolor="white",
                edgecolor=color, hatch="///", linewidth=1,
            )
            run_bars = ax.bar(x + offset - .103, heights, width=.195, color=color)
            ax.bar_label(paper_bars, fmt="%.1f", fontsize=7, padding=2)

            for bar, actual, expected in zip(run_bars, heights, reference):
                if np.isnan(actual):
                    continue

                gap = abs(actual - expected) >= LARGE_GAP
                ax.annotate(
                    f"{actual:.2f}" + ("*" if gap else ""), (bar.get_x() + bar.get_width() / 2, actual),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7, color="#a31d2a" if gap else "#202933",
                    fontweight="bold" if gap else "normal",
                )

        ax.set_ylabel(f"{label} F1 (%)")
        ax.set_ylim(0, 107)
        ax.set_yticks(range(0, 101, 20))
        ax.axvline(2.5, color="#5a6874", ls="--", lw=.8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.3, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)

    legend = [
        Patch(facecolor=color, label=name)
        for color, name in zip(colors, ("Exp. 3a (no pretraining)", "Exp. 3b (pretrained)"))
    ]
    legend += [
        Patch(facecolor="#637889", label="This run (solid)"),
        Patch(facecolor="white", edgecolor="#637889", hatch="///", label="Paper (striped)"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .936), ncols=4, frameon=False)
    fig.text(.229, .853, "Same-dataset", ha="center", fontweight="bold")
    fig.text(.695, .853, "Cross-dataset", ha="center", fontweight="bold")
    axes[1].set_xticks(x, [f"{LABELS[source]}\n{LABELS[target]}" for source, target in FIGURE_PAIRS])
    fig.text(.5, .106, "Training or fine-tuning dataset above test dataset", ha="center", fontsize=9)

    gap_note = "*  Absolute gap ≥ 5 percentage points."

    if figure_pending:
        gap_note += " Missing solid bars indicate pending local evaluation."

    fig.text(.5, .072, gap_note, ha="center", fontsize=9)
    fig.text(.5, .038, "The original holdouts of the released checkpoints are unverified.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.08, right=.98, bottom=.20, top=.82, hspace=.16)
    save(fig, output, "figure1.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the two SynthTab comparison tables and figure1.png.")
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--preview-from", type=Path)
    args = parser.parse_args()
    results = args.results
    preview_from = args.preview_from

    if results is None:
        root = Path(__file__).resolve().parent / "results"
        results = root / "aligned-idmt-demo"
        status = results / "exit-status"

        if preview_from is None and (not status.exists() or status.read_text().strip() != "0"):
            preview_from = root

    plot_results(results, preview_from=preview_from)
