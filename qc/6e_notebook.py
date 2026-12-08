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
# Paste the whole of qc/6e_notebook.py (built from this file and futures.py) into one
# cell of a QuantConnect research notebook and run it. Raw ticks stay on QuantConnect;
# only the summary tables are printed and saved to the Object Store.
#
# Edit START/END to the last month the free tier serves (tick history: about 1 month).

from datetime import datetime, timedelta

import pandas as pd
from AlgorithmImports import *  # noqa: F403  QuantBook, Futures, Resolution, ... (QuantConnect only)

START, END = datetime(2026, 11, 2), datetime(2026, 11, 28)  # New York notebook time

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
    h = h.reset_index()
    tcol = "time" if "time" in h else h.columns[h.columns.str.contains("time")][0]
    h["ts"] = pd.to_datetime(h[tcol]).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    if "suspicious" in h:
        h = h[~h["suspicious"].astype(bool)]
    trades = h[(h.get("quantity", 0) > 0) & (h.get("lastprice", 0) > 0)]
    quotes = h[(h.get("bidprice", 0) > 0) & (h.get("askprice", 0) > 0)]
    trades = trades.rename(columns={"lastprice": "price", "quantity": "size"})[["ts", "price", "size"]]
    quotes = quotes.rename(columns={"bidprice": "bid", "askprice": "ask"})[["ts", "bid", "ask"]]
    return trades, quotes


print("tick columns check:", qb.history(fut.symbol, START, START + timedelta(hours=2), Resolution.TICK).columns.tolist())

parts, lam_parts, n_quotes = [], [], 0
day = START
while day < END:
    if day.weekday() != 5:  # no Saturday session
        trades, quotes = day_ticks(day)
        if trades is not None and len(trades) and len(quotes):
            q = quotes.assign(mid=(quotes["bid"] + quotes["ask"]) / 2)
            signed = lee_ready(trades, quotes)
            m = markouts(signed, q[q["ask"] > q["bid"]][["ts", "mid"]])
            m["bucket"] = size_bucket(m["size"])
            m["ldn_hour"] = m["ts"].dt.tz_convert("Europe/London").dt.hour
            parts.append(m)
            lam_parts.append(signed.assign(day=day))
            n_quotes += len(quotes)
            print(day.date(), f"trades {len(trades):,} quotes {len(quotes):,}")
    day += timedelta(days=1)

m = pd.concat(parts, ignore_index=True)
signed_all = pd.concat(lam_parts, ignore_index=True)
quotes_mid = m[["ts", "mid"]]

tables = {
    "6e_by_size.csv": decomposition(m, "bucket"),
    "6e_by_hour.csv": decomposition(m, "ldn_hour"),
    "6e_markout_curve.csv": decomposition(m.assign(all="all"), "all"),
    "6e_kyle_lambda.csv": kyle_lambda(signed_all, quotes_mid),
    "6e_meta.csv": pd.DataFrame(
        [{"start": START.date(), "end": END.date(), "trades": len(m), "contracts": int(m["size"].sum()),
          "quotes": n_quotes, "signing": "Lee-Ready (quote rule, tick test at mid)"}]
    ),
}
for name, df in tables.items():
    text = df.to_csv(index=False)
    qb.object_store.save(name, text)
    print(f"\n### {name}\n{text}")
