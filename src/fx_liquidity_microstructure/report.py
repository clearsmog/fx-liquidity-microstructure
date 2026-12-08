"""Run the Dukascopy liquidity study and write tables and charts to outputs/.

uv run python -m fx_liquidity_microstructure.report --ticks data/ticks --out outputs
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import liquidity as lq

# Categorical slots 1-4 (validated: CVD and normal-vision separation pass on white).
# Every panel is titled with its pair, so colour never carries identity alone.
COLOURS = {"EURUSD": "#257de0", "GBPUSD": "#f47230", "USDJPY": "#00b894", "XAUUSD": "#f2a600"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def weekdays(start: date, end: date) -> list[date]:
    return [d for d in (start + timedelta(n) for n in range((end - start).days + 1)) if d.weekday() < 5]


def run(ticks: Path, out: Path, start: date, end: date) -> dict[str, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    con = lq.connect(ticks)
    h = lq.hourly(con)
    pairs = sorted(h["pair"].unique())

    profile = lq.hour_profile(h)
    fit = lq.vol_spread_fit(h)
    index = lq.liquidity_index(h)
    days = weekdays(start, end)
    events = {
        "wmr_fix": lq.event_times("wmr_fix", days),
        "ny_rollover": lq.event_times("ny_rollover", days),
        "nfp": lq.event_times("nfp", [d for d in lq.NFP_DATES if start <= d <= end]),
    }
    studies = pd.concat(
        [lq.event_study(con, p, t).assign(pair=p, event=k) for k, t in events.items() for p in pairs]
    )

    h.to_csv(out / "hourly.csv", index=False)
    profile.to_csv(out / "hour_profile.csv", index=False)
    fit.to_csv(out / "vol_spread_fit.csv", index=False)
    index.to_csv(out / "liquidity_index.csv", index=False)
    studies.to_csv(out / "event_studies.csv", index=False)

    # 1. Spread by London hour, one panel per pair (scales differ by pair)
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.2 * len(pairs), 2.8), sharex=True, squeeze=False)
    axes = axes[0]
    for ax, p in zip(axes, pairs):
        g = profile[profile.pair == p]
        core = g[g.ldn_hour <= 20]
        ax.plot(core.ldn_hour, core.tw_spread_bps, color=COLOURS[p], linewidth=2)
        peak = g[g.ldn_hour == 22].tw_spread_bps.iloc[0]
        ax.text(0.98, 0.95, f"22:00 rollover: {peak:.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=MUTED)
        _style(ax, f"{p}: median spread (bps)")
        ax.set_xticks([0, 4, 8, 12, 16, 20])
        ax.set_xlabel("London hour", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(out / "spread_by_hour.png", dpi=160)
    plt.close(fig)

    # 2. Event windows: spread relative to its level 30-20 minutes before the event
    names = {"wmr_fix": "WM/R 4pm fix", "ny_rollover": "NY 5pm rollover", "nfp": "US payrolls"}
    fig, axes = plt.subplots(len(events), len(pairs), figsize=(3.2 * len(pairs), 2.3 * len(events)), sharex=True, squeeze=False)
    for i, k in enumerate(events):
        for j, p in enumerate(pairs):
            ax = axes[i, j]
            g = studies[(studies.event == k) & (studies.pair == p)]
            base = g[g.minute.between(-30, -20)].tw_spread_bps.median()
            ax.plot(g.minute, g.tw_spread_bps / base, color=COLOURS[p], linewidth=2)
            ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=":")
            note = " (shut 17-18 NY)" if (p == "XAUUSD" and k == "ny_rollover") else ""
            _style(ax, f"{p} · {names[k]}{note}")
            if i == len(events) - 1:
                ax.set_xlabel("minutes from event", fontsize=8, color=MUTED)
            if j == 0:
                ax.set_ylabel("spread / pre-event", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(out / "event_windows.png", dpi=160)
    plt.close(fig)

    # 3. Composite liquidity index, daily median of hourly values
    # London trading days: grouping by UTC date would leave Monday's 00:00 London open
    # (Sunday 23:00 UTC in summer) as a one-hour "day" of its own
    ldn_day = pd.to_datetime(index["hour"], utc=True).dt.tz_convert(lq.LONDON).dt.tz_localize(None).dt.normalize()
    daily = index.groupby(ldn_day)["composite"].median()
    daily.to_csv(out / "liquidity_index_daily.csv")
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.plot(daily.index, daily.values, color=COLOURS["EURUSD"], linewidth=2, marker="o", markersize=3)
    ax.axhline(100, color=MUTED, linewidth=0.8, linestyle=":")
    _style(ax, "Composite spread index, daily median (100 = typical for the hour; higher = wider)")
    fig.tight_layout()
    fig.savefig(out / "liquidity_index.png", dpi=160)
    plt.close(fig)

    return {"hourly": h, "profile": profile, "fit": fit, "index": index, "studies": studies}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", default="data/ticks")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--start", default="2026-09-01")
    ap.add_argument("--end", default="2026-11-30")
    a = ap.parse_args()
    res = run(Path(a.ticks), Path(a.out), date.fromisoformat(a.start), date.fromisoformat(a.end))
    print(res["fit"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
