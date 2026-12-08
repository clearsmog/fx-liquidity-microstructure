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
