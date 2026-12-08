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
