import lzma
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from fx_liquidity_microstructure import dukascopy as dk
from fx_liquidity_microstructure import liquidity as lq


def test_url_month_is_zero_based():
    url = dk.hour_url("EURUSD", datetime(2026, 9, 15, 13, tzinfo=timezone.utc))
    assert url.endswith("/EURUSD/2026/08/15/13h_ticks.bi5")


def test_decode_round_trip():
    rec = np.array(
        [(500, 115465, 115463, 2.5, 1.0), (1500, 115470, 115466, 1.0, 3.0)], dtype=dk.RECORD
    )
    hour = datetime(2026, 9, 15, 13, tzinfo=timezone.utc)
    df = dk.decode(lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE), "EURUSD", hour)
    assert df["ts"].iloc[1] == pd.Timestamp("2026-09-15 13:00:01.5", tz="UTC")
    assert df["bid"].iloc[0] == pytest.approx(1.15463)
    assert df["ask_size"].iloc[0] == pytest.approx(2.5)


def test_decode_jpy_scale():
    rec = np.array([(0, 147123, 147120, 1.0, 1.0)], dtype=dk.RECORD)
    df = dk.decode(lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE), "USDJPY", datetime(2026, 9, 1, tzinfo=timezone.utc))
    assert df["bid"].iloc[0] == pytest.approx(147.120)


def _frame(rows):
    return pd.DataFrame(rows, columns=["pair", "ts", "bid", "ask", "bid_size", "ask_size"]).assign(
        ts=lambda d: pd.to_datetime(d["ts"], utc=True)
    )


def test_time_weighted_spread_weights_by_duration():
    # 1bp spread for 50s, then 3bp for 10s, then a closing quote
    df = _frame(
        [
            ("EURUSD", "2026-09-15 13:00:00", 0.99995, 1.00005, 1, 1),
            ("EURUSD", "2026-09-15 13:00:50", 0.99985, 1.00015, 1, 1),
            ("EURUSD", "2026-09-15 13:01:00", 0.99995, 1.00005, 1, 1),
        ]
    )
    h = lq.hourly(lq.from_frame(df))
    assert h["tw_spread_bps"].iloc[0] == pytest.approx((1 * 50 + 3 * 10) / 60, rel=1e-3)
    assert h["updates"].iloc[0] == 3


def test_gap_is_capped():
    df = _frame(
        [
            ("EURUSD", "2026-09-15 13:00:00", 0.99995, 1.00005, 1, 1),
            ("EURUSD", "2026-09-15 13:30:00", 0.99985, 1.00015, 1, 1),
            ("EURUSD", "2026-09-15 13:31:00", 0.99995, 1.00005, 1, 1),
        ]
    )
    h = lq.hourly(lq.from_frame(df))
    # each of the first two quotes counts at most MAX_GAP_S seconds
    assert h["tw_spread_bps"].iloc[0] == pytest.approx((1 + 3) / 2, rel=1e-3)


def test_event_times_follow_dst():
    fix_sep, fix_nov = lq.event_times("wmr_fix", [date(2026, 9, 15), date(2026, 11, 16)])
    assert (fix_sep.hour, fix_nov.hour) == (15, 16)  # BST until 25 Oct
    nfp = lq.event_times("nfp", [date(2026, 10, 2), date(2026, 11, 6)])
    assert [t.strftime("%H:%M") for t in nfp] == ["12:30", "13:30"]  # US DST ends 1 Nov


def test_vol_spread_fit_recovers_elasticity():
    rng = np.random.default_rng(0)
    hours = pd.date_range("2026-09-14", periods=24 * 20, freq="h", tz="UTC")
    rv = np.exp(rng.normal(1.5, 0.5, len(hours)))
    hour_effect = 0.3 * np.sin(hours.hour / 24 * 2 * np.pi)
    spread = np.exp(0.1 + 0.4 * np.log(rv) + hour_effect + rng.normal(0, 0.05, len(hours)))
    h = pd.DataFrame(
        {"pair": "EURUSD", "hour": hours, "tw_spread_bps": spread, "rv_bps": rv, "updates": 100}
    )
    fit = lq.vol_spread_fit(h, hours=None)
    assert fit["elasticity"].iloc[0] == pytest.approx(0.4, abs=0.02)
    assert fit["r2"].iloc[0] > fit["r2_hour_only"].iloc[0]


def test_liquidity_index_is_100_at_typical_hour():
    hours = pd.date_range("2026-09-14", periods=24 * 5, freq="h", tz="UTC")
    h = pd.DataFrame({"pair": "EURUSD", "hour": hours, "tw_spread_bps": 1.0, "updates": 10, "rv_bps": 1.0})
    idx = lq.liquidity_index(h)
    assert np.allclose(idx["composite"], 100)
