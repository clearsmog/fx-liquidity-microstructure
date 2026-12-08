"""CME euro FX futures (6E) trades: markouts, spread decomposition, price impact, and
lead-lag against Dukascopy spot.

Data: Databento GLBX.MDP3, schema `tbbo` (every trade with the best bid/offer just
before it; `side` is the aggressor: B = buyer, A = seller, N = unknown). Quotes for
markouts come from a separate quote frame (`mbp-1` when fetched) or, failing that,
from the pre-trade BBOs in the TBBO file itself, which go stale when no one trades.

Sign convention: sign = +1 for a buyer-initiated trade, -1 for seller-initiated. All
spread measures are in bps of the pre-trade mid and are from the taker's side:
    effective half-spread = sign * (price - mid_t) / mid_t
    markout(h)            = sign * (mid_{t+h} - mid_t) / mid_t   (price impact)
    realised half-spread  = effective - markout(h)                (what the maker kept)
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = "GLBX.MDP3"
SYMBOL = "6E.v.0"  # front contract by previous day's volume
HORIZONS_S = (0.1, 1.0, 5.0, 30.0, 60.0)


def fetch(schema: str, start: str, end: str, out: Path, max_usd: float) -> Path | None:
    """Download one schema for 6E to parquet, refusing if the quoted cost exceeds max_usd."""
    import databento as db

    client = db.Historical(os.environ["DATABENTO_API_KEY"])
    args = dict(dataset=DATASET, symbols=SYMBOL, stype_in="continuous", schema=schema, start=start, end=end)
    cost = client.metadata.get_cost(**args)
    print(f"{schema} {start}→{end}: quoted cost ${cost:,.2f}")
    if cost > max_usd:
        print(f"over the ${max_usd:,.2f} limit; not downloading")
        return None
    df = client.timeseries.get_range(**args).to_df()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"saved {len(df):,} rows → {out}")
    return out


def prepare_trades(tbbo: pd.DataFrame) -> pd.DataFrame:
    """Signed trades with the pre-trade mid; drops trades with no aggressor or a crossed book."""
    t = tbbo.reset_index()
    t = t[t["side"].isin(["A", "B"]) & (t["ask_px_00"] > t["bid_px_00"])]
    return pd.DataFrame(
        {
            "ts": pd.to_datetime(t["ts_recv"] if "ts_recv" in t else t["ts_event"], utc=True),
            "price": t["price"].astype(float),
            "size": t["size"].astype(int),
            "sign": np.where(t["side"] == "B", 1, -1),
            "mid": (t["bid_px_00"] + t["ask_px_00"]) / 2,
        }
    ).sort_values("ts", ignore_index=True)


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


def quotes_from_tbbo(trades: pd.DataFrame) -> pd.DataFrame:
    return trades[["ts", "mid"]].drop_duplicates("ts", keep="last")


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


def lead_lag(a: pd.Series, b: pd.Series, freq: str = "1s", max_lag: int = 5) -> pd.DataFrame:
    """Correlation of a's returns with b's returns shifted by lag. A peak at a positive
    lag means a moves first (b follows `lag` steps later). Inputs are mid series
    indexed by UTC timestamp."""
    ra = np.log(a.resample(freq).last().ffill()).diff()
    rb = np.log(b.resample(freq).last().ffill()).diff()
    df = pd.concat({"a": ra, "b": rb}, axis=1).dropna()
    df = df[(df["a"] != 0) | (df["b"] != 0)]
    return pd.DataFrame(
        {"lag": lag, "corr": df["a"].corr(df["b"].shift(-lag))} for lag in range(-max_lag, max_lag + 1)
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Fetch 6E data from Databento (cost-checked)")
    ap.add_argument("--schema", default="tbbo")
    ap.add_argument("--start", default="2026-09-01")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--max-usd", type=float, default=60.0)
    ap.add_argument("--data", default="data/futures")
    a = ap.parse_args()
    fetch(a.schema, a.start, a.end, Path(a.data) / f"6E_{a.schema}.parquet", a.max_usd)


if __name__ == "__main__":
    main()
