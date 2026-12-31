"""Summary of the fresh confirmation split. No model or dataset loading."""

import csv

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


def save_chart(out):
    with (out / "summary.csv").open(encoding="utf-8") as f:
        rows = {r["arm"]: r for r in csv.DictReader(f) if r["split"] == "fresh"}
    teal, purple, gold, navy, gray = "#00736e", "#6d44a1", "#aa531e", "#152d3f", "#496478"
    paper, line = "#f7fafb", "#d5e1e7"
    fig = Figure(figsize=(13, 9.5), dpi=120, facecolor=paper)
    FigureCanvasAgg(fig)

    def label(x, y, text, size=11, color=navy, bold=False, ha="left"):
        fig.text(x, y, text, fontsize=size, color=color, weight="bold" if bold else "normal",
                 ha=ha, va="center")

    label(.045, .94, "Familiar   /   Does the tracker need history?", 21, navy, True)
    label(.955, .94, "007-D     /     SIMULATION", 12, teal, True, "right")
    label(.045, .893, "64 new clips     ·     Every condition retains the frame-zero reference"
          "     ·     Lower position error is better", 12, gray)
    entries = [("full", "Full C", teal), ("agent_only", "Carry Agent Token only", navy),
               ("slots_only", "Carry eight slots only", navy), ("first", "Restore first-frame state", navy),
               ("reset", "Restore initial tokens", navy), ("retrained", "Retrained without recurrence", purple)]
    columns = [.045, .42, .53, .63, .735, .835, .95]
    headers = ["Condition", "Mean px", "P95 px", "Visible", "Occluded", "Outside", "Clean returns"]
    for i, title in enumerate(headers):
        label(columns[i], .824, title, 11, gray, True, "right" if i else "left")
    for j, (key, name, color) in enumerate(entries):
        r = rows[key]
        y = .77 - j * .045
        fig.add_artist(Line2D([.045, .955], [y+.024]*2, color=line, lw=.9))
        values = [name, *[f"{float(r[k]):.2f}" for k in ("mean_px640", "p95_px640")],
                  *[f"{float(r[k]):.1%}" for k in ("visible_recall", "occlusion_recall", "exit_recall")],
                  f"{r['clean']} / {r['returns']}"]
        for i, value in enumerate(values):
            label(columns[i], y, value, 11.5, color, key in ("full", "retrained"), "right" if i else "left")
    label(.045, .493, "Visible, occluded and outside are per-class recalls. A clean return requires correct hiding throughout the gap", 10.5, gray)
    label(.045, .471, "and display within 2.5 px of the target in at most 0.5 s. All distances refer to 640 × 360 images.", 10.5, gray)
    label(.045, .406, "What changes as we add updates?", 15, navy, True)
    label(.955, .406, "Solid   Real frames      /      Dashed   Repeat current frame", 11, gray, False, "right")
    keys = ["first", "last1", "last2", "last4", "last8", "last16", "full"]
    for j, series in enumerate([[("mean_px640", "Position error in pixels", teal)],
                                [("occlusion_recall", "Occluded", purple), ("exit_recall", "Outside", gold),
                                 ("visible_recall", "Visible", teal)]]):
        ax = fig.add_axes([.088 + .484*j, .118, .37, .19], facecolor=paper)
        ax.set_xticks(range(7), ["0", "1", "2", "4", "8", "16", "All"])
        for k, (metric, title, color) in enumerate(series):
            values = [float(rows[key][metric]) for key in keys]
            ax.plot(range(7), values, color=color, lw=2, marker="o", ms=4)
            copies = [float(rows[key.replace("last", "copy")][metric]) for key in keys[:-1]]
            ax.plot(range(6), copies, color=color, lw=1.4, ls=(0, (3, 2)), marker="s", ms=4,
                    markerfacecolor=paper, markeredgecolor=color)
            label(.088+.484*j+.123*k, .34, title, 11, color, True)
        if j:
            ax.set_ylim(-.03, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set_ylim(0., max(values)*1.21)
            for col in (0, len(keys)-1):
                ax.annotate(f"{values[col]:.2f}", (col, values[col]), xytext=(0, 9),
                            textcoords="offset points", ha="center", color=teal, fontsize=10)
        ax.tick_params(length=0, pad=7, labelcolor=gray)
        ax.grid(axis="y", color=line)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
    label(.5, .044, "Extra updates between frame zero and the current image   /   15 Hz   /   'All' uses the complete video history", 11, gray, False, "center")
    fig.savefig(out / "ablation.png")
