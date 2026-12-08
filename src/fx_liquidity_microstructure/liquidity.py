"""Liquidity measures on Dukascopy top-of-book quotes, computed in DuckDB SQL.

Spread is in basis points of mid. A time-weighted spread weights each quote by how
long it stood (capped at MAX_GAP_S so weekend and overnight gaps don't dominate).
Realised volatility is the root sum of squared one-minute log mid returns, in bps.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

MAX_GAP_S = 60
LONDON = ZoneInfo("Europe/London")
NEW_YORK = ZoneInfo("America/New_York")

# BLS Employment Situation releases, 08:30 New York (bls.gov/schedule/news_release/empsit.htm)
NFP_DATES = [date(2026, 9, 4), date(2026, 10, 2), date(2026, 11, 6)]


VIEW_SQL = f"""
CREATE VIEW quotes AS
SELECT pair, ts, bid, ask, bid_size, ask_size,
       (bid + ask) / 2 AS mid,
       (ask - bid) / ((bid + ask) / 2) * 1e4 AS spread_bps,
       LEAST(COALESCE(epoch(LEAD(ts) OVER w) - epoch(ts), 0), {MAX_GAP_S}) AS dur_s
FROM {{source}} WHERE ask > bid
WINDOW w AS (PARTITION BY pair ORDER BY ts)
"""


def connect(ticks: Path | str) -> duckdb.DuckDBPyConnection:
    """Open DuckDB with a `quotes` view over every parquet file in `ticks`."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute(VIEW_SQL.format(source=f"read_parquet('{Path(ticks)}/*.parquet')"))
    return con


def from_frame(df: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    """Same `quotes` view over an in-memory frame (used by tests)."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.register("raw", df)
    con.execute(VIEW_SQL.format(source="raw"))
    return con


def hourly(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per pair and UTC hour: spread, quote activity, size at touch, realised vol."""
    return con.execute(
        """
        WITH minute AS (
            SELECT pair, date_trunc('minute', ts) AS m, last(mid ORDER BY ts) AS mid
            FROM quotes GROUP BY ALL
        ),
        rets AS (
            SELECT pair, date_trunc('hour', m) AS hour,
                   ln(mid / LAG(mid) OVER (PARTITION BY pair ORDER BY m)) AS r,
                   epoch(m) - epoch(LAG(m) OVER (PARTITION BY pair ORDER BY m)) AS gap
            FROM minute
        ),
        rv AS (
            SELECT pair, hour, sqrt(sum(r * r)) * 1e4 AS rv_bps
            FROM rets WHERE gap = 60 GROUP BY ALL
        ),
        q AS (
            SELECT pair, date_trunc('hour', ts) AS hour,
                   sum(spread_bps * dur_s) / NULLIF(sum(dur_s), 0) AS tw_spread_bps,
                   median(spread_bps) AS med_spread_bps,
                   count(*) AS updates,
                   avg((bid_size + ask_size) / 2) AS touch_size_m
            FROM quotes GROUP BY ALL
        )
        SELECT q.*, rv.rv_bps FROM q LEFT JOIN rv USING (pair, hour)
        ORDER BY pair, hour
        """
    ).df()


def add_clock(h: pd.DataFrame) -> pd.DataFrame:
    """London clock hour and weekday; drop weekends and the thin Sunday-evening open."""
    h = h.copy()
    ldn = pd.to_datetime(h["hour"], utc=True).dt.tz_convert(LONDON)
    h["ldn_hour"] = ldn.dt.hour
    h["weekday"] = ldn.dt.day_of_week
    return h[(h["weekday"] < 5) & (h["updates"] > 0)]


def hour_profile(h: pd.DataFrame) -> pd.DataFrame:
    """Median of each hourly measure by London clock hour, per pair."""
    h = add_clock(h)
    return (
        h.groupby(["pair", "ldn_hour"])[["tw_spread_bps", "updates", "touch_size_m", "rv_bps"]]
        .median()
        .reset_index()
    )


def event_times(kind: str, days: list[date]) -> list[datetime]:
    """UTC timestamps of a scheduled event on each day, honouring DST in its home city."""
    local = {
        "wmr_fix": (16, 0, LONDON),
        "ny_rollover": (17, 0, NEW_YORK),
        "nfp": (8, 30, NEW_YORK),
    }[kind]
    hh, mm, tz = local
    return [
        datetime(d.year, d.month, d.day, hh, mm, tzinfo=tz).astimezone(ZoneInfo("UTC")) for d in days
    ]


def event_study(
    con: duckdb.DuckDBPyConnection, pair: str, events: list[datetime], window_min: int = 30
) -> pd.DataFrame:
    """Median one-minute time-weighted spread and update count around each event,
    relative to minutes -window..+window. Medians across events."""
    ev = pd.DataFrame({"t0": pd.to_datetime(events, utc=True)})
    con.register("ev", ev)
    out = con.execute(
        f"""
        WITH m AS (
            SELECT date_trunc('minute', q.ts) AS m,
                   sum(spread_bps * dur_s) / NULLIF(sum(dur_s), 0) AS tw_spread_bps,
                   count(*) AS updates
            FROM quotes q WHERE pair = ? GROUP BY ALL
        )
        SELECT CAST((epoch(m.m) - epoch(ev.t0)) / 60 AS INTEGER) AS minute,
               median(tw_spread_bps) AS tw_spread_bps,
               median(updates) AS updates,
               count(*) AS n_events
        FROM ev JOIN m
          ON m.m >= ev.t0 - INTERVAL {window_min} MINUTE
         AND m.m <= ev.t0 + INTERVAL {window_min} MINUTE
        GROUP BY 1 ORDER BY 1
        """,
        [pair],
    ).df()
    con.unregister("ev")
    return out


def vol_spread_fit(h: pd.DataFrame, hours: tuple[int, int] | None = (7, 20)) -> pd.DataFrame:
    """Per pair: log time-weighted spread on log realised vol with London-hour fixed
    effects, over London hours `hours` (default 07-20, which leaves out the 22:00
    rollover so it doesn't dominate the fit). Returns the elasticity, R² with and
    without vol, the correlation of log quote updates with log vol, and n."""
    rows = []
    c = add_clock(h).dropna(subset=["rv_bps", "tw_spread_bps"])
    if hours is not None:
        c = c[c["ldn_hour"].between(*hours)]
    for pair, g in c.groupby("pair"):
        g = g[(g["rv_bps"] > 0) & (g["tw_spread_bps"] > 0)]
        y = np.log(g["tw_spread_bps"].to_numpy())
        fe = pd.get_dummies(g["ldn_hour"], drop_first=False).to_numpy(dtype=float)
        x = np.column_stack([np.log(g["rv_bps"].to_numpy()), fe])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        base, *_ = np.linalg.lstsq(fe, y, rcond=None)
        r2 = 1 - np.sum((y - x @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
        r2_fe = 1 - np.sum((y - fe @ base) ** 2) / np.sum((y - y.mean()) ** 2)
        corr_updates = np.corrcoef(np.log(g["updates"]), np.log(g["rv_bps"]))[0, 1]
        rows.append(
            {"pair": pair, "elasticity": beta[0], "r2": r2, "r2_hour_only": r2_fe,
             "corr_updates_rv": corr_updates, "n": len(g)}
        )
    return pd.DataFrame(rows)


def liquidity_index(h: pd.DataFrame) -> pd.DataFrame:
    """Hourly index: time-weighted spread over that pair's median for the same London
    hour, x100. 100 = a typical hour at that time of day; 150 = 50% wider. The
    composite is the equal-weight geometric mean across pairs."""
    h = add_clock(h)
    norm = h.groupby(["pair", "ldn_hour"])["tw_spread_bps"].transform("median")
    h = h.assign(index=100 * h["tw_spread_bps"] / norm)
    wide = h.pivot_table(index="hour", columns="pair", values="index")
    wide["composite"] = np.exp(np.log(wide).mean(axis=1))
    return wide.reset_index()
