# Built by qc/build.py from src/fx_liquidity_microstructure/futures.py and qc/driver.py. Do not edit.
import numpy as np
import pandas as pd
from datetime import timedelta

HORIZONS_S = (0.1, 1.0, 5.0, 30.0, 60.0)


def lee_ready(trades: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """Sign trades that carry no aggressor flag (QuantConnect/AlgoSeek ticks).

    trades: ts, price, size. quotes: ts, bid, ask. Each trade takes the last quote
    strictly before it; above the mid is a buy, below a sell, at the mid the tick
    test (sign of the last price change). Returns the prepare_trades layout.
    """
    q = quotes.sort_values("ts")
    q = q[q["ask"] > q["bid"]].assign(mid=lambda d: (d["bid"] + d["ask"]) / 2)[["ts", "mid"]]
    t = trades.sort_values("ts", ignore_index=True)
    t = pd.merge_asof(t, q, on="ts", direction="backward", allow_exact_matches=False).dropna(subset=["mid"])
    tick = np.sign(t["price"].diff()).replace(0, np.nan).ffill().fillna(0)
    diff = t["price"] - t["mid"]
    at_mid = np.isclose(diff, 0, rtol=0, atol=1e-9)  # mids of two ticks land between them in float
    sign = np.where(at_mid, tick, np.sign(diff))
    out = t.assign(sign=sign.astype(int))[["ts", "price", "size", "sign", "mid"]]
    return out[out["sign"] != 0].reset_index(drop=True)


def split_qc_ticks(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a QuantConnect tick history frame (reset_index) into trades and a BBO series.

    Checked on 6E in November 2026: timestamps are exchange time (America/Chicago; the
    daily maintenance halt shows as 16:00-17:00); trade rows have quantity > 0; quote
    rows carry one side only (the other price is 0), so each side is carried forward.
    """
    h = h.sort_values("time", kind="stable")
    ts = pd.to_datetime(h["time"]).dt.tz_localize("America/Chicago").dt.tz_convert("UTC")
    if "suspicious" in h:
        keep = ~h["suspicious"].astype(bool)
        h, ts = h[keep], ts[keep]
    is_trade = h["quantity"] > 0
    trades = pd.DataFrame({"ts": ts[is_trade], "price": h.loc[is_trade, "lastprice"], "size": h.loc[is_trade, "quantity"]})
    q = h[~is_trade]
    quotes = pd.DataFrame(
        {
            "ts": ts[~is_trade],
            "bid": q["bidprice"].where(q["bidprice"] > 0).ffill(),
            "ask": q["askprice"].where(q["askprice"] > 0).ffill(),
        }
    ).dropna()
    quotes = quotes[quotes["ask"] > quotes["bid"]].drop_duplicates("ts", keep="last")
    return trades.reset_index(drop=True), quotes.reset_index(drop=True)


def markouts(trades: pd.DataFrame, quotes: pd.DataFrame, horizons=HORIZONS_S) -> pd.DataFrame:
    """Add effective half-spread, markout_h and realised_h (bps) for each horizon."""
    q = quotes.sort_values("ts")[["ts", "mid"]].rename(columns={"mid": "mid_h"})
    out = trades.copy()
    out["effective_bps"] = out["sign"] * (out["price"] - out["mid"]) / out["mid"] * 1e4
    for h in horizons:
        probe = pd.DataFrame({"ts": out["ts"] + pd.to_timedelta(h, unit="s")})
        fut = pd.merge_asof(probe, q, on="ts", direction="backward")["mid_h"].to_numpy()
        tag = f"{h:g}s"
        out[f"markout_{tag}"] = out["sign"] * (fut - out["mid"]) / out["mid"] * 1e4
        out[f"realised_{tag}"] = out["effective_bps"] - out[f"markout_{tag}"]
    return out


def size_bucket(size: pd.Series) -> pd.Series:
    return pd.cut(size, [0, 1, 5, 20, np.inf], labels=["1", "2-5", "6-20", ">20"])


def decomposition(m: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Size-weighted means of effective, markout and realised spreads per group."""
    cols = [c for c in m.columns if c.startswith(("effective", "markout", "realised"))]
    g = m.groupby(by, observed=True)
    res = g.apply(lambda x: pd.Series(np.average(x[cols], axis=0, weights=x["size"]), index=cols), include_groups=False)
    res["trades"] = g.size()
    res["contracts"] = g["size"].sum()
    return res.reset_index()


def kyle_lambda(trades: pd.DataFrame, quotes: pd.DataFrame, freq: str = "5min") -> pd.DataFrame:
    """Per interval: signed volume (contracts) and mid return (bps); fit
    return = lambda * signed volume by London hour. Lambda is bps per 100 contracts."""
    sv = (trades.set_index("ts")["sign"] * trades.set_index("ts")["size"]).resample(freq).sum()
    mid = quotes.set_index("ts")["mid"].resample(freq).last()
    df = pd.DataFrame({"sv": sv, "ret_bps": np.log(mid).diff() * 1e4}).dropna()
    df = df[df["sv"] != 0]
    df["ldn_hour"] = df.index.tz_convert("Europe/London").hour
    rows = []
    for hour, g in df.groupby("ldn_hour"):
        if len(g) < 20:
            continue
        x, y = g["sv"].to_numpy(float), g["ret_bps"].to_numpy()
        lam = (x @ y) / (x @ x)
        r2 = 1 - np.sum((y - lam * x) ** 2) / np.sum((y - y.mean()) ** 2)
        rows.append({"ldn_hour": hour, "lambda_bps_per_100": lam * 100, "r2": r2, "n": len(g)})
    return pd.DataFrame(rows)


# QuantConnect research notebook driver for CME 6E ticks (AlgoSeek, free cloud tier).
# Save qc/6e_notebook.py (built from this file and futures.py) as fx6e.py in a QuantConnect
# project, then in its research notebook:
#     %run fx6e.py
#     probe(datetime(2026, 11, 16))        # columns and one day's counts
#     tables = run(datetime(2026, 11, 2), datetime(2026, 11, 28))
# Raw ticks stay on QuantConnect; only summary tables are printed and written to
# 6e_results.txt in the project folder. The free tier serves about one month of tick history.

from datetime import datetime, timedelta

import pandas as pd
from AlgorithmImports import *  # noqa: F403  QuantBook, Futures, Resolution, ... (QuantConnect only)

qb = QuantBook()
fut = qb.add_future(
    Futures.Currencies.EUR,
    Resolution.TICK,
    extended_market_hours=True,
    data_mapping_mode=DataMappingMode.OPEN_INTEREST,
    data_normalization_mode=DataNormalizationMode.RAW,
    contract_depth_offset=0,
)


def day_ticks(day):
    h = qb.history(fut.symbol, day, day + timedelta(days=1), Resolution.TICK)
    if h is None or len(h) == 0:
        return None, None
    return split_qc_ticks(h.reset_index())


def probe(day):
    raw = qb.history(fut.symbol, day, day + timedelta(hours=2), Resolution.TICK)
    print("columns:", raw.columns.tolist(), "index:", raw.index.names, "rows:", len(raw))
    print(raw.head(3).to_string())
    trades, quotes = day_ticks(day)
    print(day.date(), "trades", len(trades), "quotes", len(quotes))
    return raw


def run(start, end):
    """start/end in New York notebook time; Saturdays skipped."""
    parts, lam_parts, n_quotes = [], [], 0
    day = start
    while day < end:
        if day.weekday() != 5:
            trades, quotes = day_ticks(day)
            if trades is not None and len(trades) and len(quotes):
                q = quotes.assign(mid=(quotes["bid"] + quotes["ask"]) / 2)
                signed = lee_ready(trades, quotes)
                m = markouts(signed, q[["ts", "mid"]])
                m["bucket"] = size_bucket(m["size"])
                m["ldn_hour"] = m["ts"].dt.tz_convert("Europe/London").dt.hour
                parts.append(m)
                lam_parts.append(signed)
                n_quotes += len(quotes)
                print(day.date(), f"trades {len(trades):,} quotes {len(quotes):,}")
        day += timedelta(days=1)

    m = pd.concat(parts, ignore_index=True)
    signed_all = pd.concat(lam_parts, ignore_index=True)
    tables = {
        "6e_by_size.csv": decomposition(m, "bucket"),
        "6e_by_hour.csv": decomposition(m, "ldn_hour"),
        "6e_markout_curve.csv": decomposition(m.assign(all="all"), "all"),
        "6e_kyle_lambda.csv": kyle_lambda(signed_all, m[["ts", "mid"]]),
        "6e_meta.csv": pd.DataFrame(
            [{"start": start.date(), "end": end.date(), "trades": len(m), "contracts": int(m["size"].sum()),
              "quotes": n_quotes, "signing": "Lee-Ready (quote rule, tick test at mid)"}]
        ),
    }
    # The free tier can't write to the Object Store; a file in the project folder syncs
    # to the editor, where it can be copied out.
    text = "".join(f"### {name}\n{df.to_csv(index=False)}\n" for name, df in tables.items())
    with open("6e_results.txt", "w") as f:
        f.write(text)
    print(text)
    return tables
