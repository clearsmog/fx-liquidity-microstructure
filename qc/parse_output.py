"""Split the QuantConnect run's printed output (outputs/6e/qc_output.txt, copied from the
notebook) into one CSV per table and draw the 6E charts.

uv run python qc/parse_output.py
"""

from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "outputs/6e"
# Categorical slots 1-4 of the validated palette; every line is labelled at its end.
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def split(text: str) -> dict[str, pd.DataFrame]:
    tables, name, buf = {}, None, []
    for line in text.splitlines() + ["### end"]:
        if line.startswith("### "):
            if name:
                tables[name] = pd.read_csv(StringIO("\n".join(buf)))
            name, buf = line[4:].strip(), []
        elif name and line.strip():
            buf.append(line)
    return tables


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def main() -> None:
    tables = split((OUT / "qc_output.txt").read_text())
    for name, df in tables.items():
        df.to_csv(OUT / name, index=False)

    size = tables["6e_by_size.csv"]
    horizons = ["0.1s", "1s", "5s", "30s", "60s"]
    x = [0.1, 1, 5, 30, 60]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    ax = axes[0]
    for colour, (_, row) in zip(COLOURS, size.iterrows()):
        y = [row[f"realised_{h}"] for h in horizons]
        ax.plot(x, y, color=colour, linewidth=2, marker="o", markersize=4)
        ax.annotate("1 lot" if row["bucket"] == "1" else f"{row['bucket']} lots", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=8, color=INK, va="center")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(x, ["0.1", "1", "5", "30", "60"])
    ax.set_xlabel("seconds after the trade", fontsize=8, color=MUTED)
    style(ax, "Realised half-spread kept by the passive side (bps)")

    lam = tables["6e_kyle_lambda.csv"]
    ax = axes[1]
    ax.bar(lam["ldn_hour"], lam["lambda_bps_per_100"], color=COLOURS[0], width=0.7)
    ax.set_xlabel("London hour", fontsize=8, color=MUTED)
    style(ax, "Price impact: bps per 100 contracts net bought (5-min)")
    fig.tight_layout()
    fig.savefig(OUT / "6e_markouts_impact.png", dpi=160)
    plt.close(fig)
    print("tables:", ", ".join(tables))


if __name__ == "__main__":
    main()
