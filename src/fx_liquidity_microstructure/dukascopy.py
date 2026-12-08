"""Download and decode Dukascopy SWFX tick quotes (best bid/ask, one file per hour).

Feed layout: /datafeed/{PAIR}/{YYYY}/{MM-1:02}/{DD:02}/{HH:02}h_ticks.bi5, where the
month is zero-based. Each file is LZMA-compressed, 20-byte big-endian records:
ms since the hour (u32), ask (u32), bid (u32), ask size (f32), bid size (f32).
Sizes are millions of base currency resting at the best price, not traded volume.

The HTTPS endpoint resets connections from this machine; plain HTTP serves the same
files, so the feed is read over HTTP. Raw files stay under data/raw and out of git.
"""

from __future__ import annotations

import lzma
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "http://datafeed.dukascopy.com/datafeed"
POINT = {"EURUSD": 1e5, "GBPUSD": 1e5, "USDJPY": 1e3, "XAUUSD": 1e3}
RECORD = np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("ask_size", ">f4"), ("bid_size", ">f4")])


def hour_url(pair: str, hour: datetime) -> str:
    return f"{BASE}/{pair}/{hour.year}/{hour.month - 1:02d}/{hour.day:02d}/{hour.hour:02d}h_ticks.bi5"


def decode(raw: bytes, pair: str, hour: datetime) -> pd.DataFrame:
    """Turn one hour file into a frame of UTC timestamps, bid, ask and sizes."""
    if not raw:
        return pd.DataFrame(columns=["ts", "bid", "ask", "bid_size", "ask_size"])
    rec = np.frombuffer(lzma.decompress(raw), dtype=RECORD)
    start = pd.Timestamp(hour).tz_convert("UTC") if hour.tzinfo else pd.Timestamp(hour, tz="UTC")
    return pd.DataFrame(
        {
            "ts": start + pd.to_timedelta(rec["ms"].astype("int64"), unit="ms"),
            "bid": rec["bid"] / POINT[pair],
            "ask": rec["ask"] / POINT[pair],
            "bid_size": rec["bid_size"].astype("float64"),
            "ask_size": rec["ask_size"].astype("float64"),
        }
    )


def _fetch(pair: str, hour: datetime, raw_dir: Path, session: requests.Session) -> bytes:
    path = raw_dir / pair / hour.strftime("%Y%m%d_%H.bi5")
    if path.exists():
        return path.read_bytes()
    for attempt in range(8):
        resp = session.get(hour_url(pair, hour), timeout=60)
        if resp.status_code != 429:
            break
        time.sleep(min(2**attempt, 60))  # the feed rate-limits bursts
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(resp.content)
    tmp.replace(path)
    return resp.content


def download(pair: str, start: date, end: date, raw_dir: Path, workers: int = 8) -> pd.DataFrame:
    """All ticks for pair from start to end inclusive (UTC days)."""
    hours = [
        datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc)
        for d in (start + timedelta(n) for n in range((end - start).days + 1))
        for h in range(24)
        if d.weekday() != 5  # FX is shut all Saturday; the feed returns empty files
    ]
    with requests.Session() as s, ThreadPoolExecutor(workers) as pool:
        s.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
        raws = list(pool.map(lambda h: _fetch(pair, h, raw_dir, s), hours))
    frames = [decode(r, pair, h) for r, h in zip(raws, hours) if r]
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "pair", pair)
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Download Dukascopy ticks to parquet")
    ap.add_argument("--pairs", nargs="+", default=list(POINT))
    ap.add_argument("--start", default="2026-09-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=8, help="the feed takes ~10s a file and returns 429 above ~8 parallel")
    a = ap.parse_args()
    data = Path(a.data)
    for pair in a.pairs:
        df = download(pair, date.fromisoformat(a.start), date.fromisoformat(a.end), data / "raw", a.workers)
        out = data / "ticks" / f"{pair}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        print(f"{pair}: {len(df):,} ticks {df.ts.min()} → {df.ts.max()} → {out}")


if __name__ == "__main__":
    main()
