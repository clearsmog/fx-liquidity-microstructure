import numpy as np
import pandas as pd
import pytest

from fx_liquidity_microstructure import futures as fu


def _tbbo(rows):
    """rows: (seconds, side, price, size, bid, ask)"""
    t0 = pd.Timestamp("2026-10-14 13:00", tz="UTC")
    return pd.DataFrame(
        {
            "ts_recv": [t0 + pd.Timedelta(seconds=s) for s, *_ in rows],
            "side": [r[1] for r in rows],
            "price": [r[2] for r in rows],
            "size": [r[3] for r in rows],
            "bid_px_00": [r[4] for r in rows],
            "ask_px_00": [r[5] for r in rows],
        }
    ).set_index("ts_recv")


def test_prepare_drops_unknown_side_and_crossed_book():
    t = fu.prepare_trades(
        _tbbo(
            [
                (0, "B", 1.16005, 1, 1.16000, 1.16005),
                (1, "N", 1.16005, 1, 1.16000, 1.16005),
                (2, "A", 1.16000, 1, 1.16005, 1.16000),
            ]
        )
    )
    assert len(t) == 1 and t["sign"].iloc[0] == 1


def test_decomposition_identity_and_signs():
    # buyer lifts the offer; mid then rises by one tick and stays
    t = fu.prepare_trades(
        _tbbo(
            [
                (0, "B", 1.16005, 2, 1.16000, 1.16005),
                (2, "A", 1.16005, 1, 1.16005, 1.16010),
                (10, "A", 1.16005, 1, 1.16005, 1.16010),
            ]
        )
    )
    m = fu.markouts(t, fu.quotes_from_tbbo(t), horizons=(1.0, 5.0))
    first = m.iloc[0]
    half = 0.000025 / 1.160025 * 1e4
    assert first["effective_bps"] == pytest.approx(half)
    assert first["markout_1s"] == pytest.approx(0)  # no new quote within 1s
    assert first["markout_5s"] == pytest.approx(0.00005 / 1.160025 * 1e4)
    assert first["realised_5s"] == pytest.approx(first["effective_bps"] - first["markout_5s"])
    # the seller at t=2 hits the bid: positive effective half-spread from its side
    assert m.iloc[1]["effective_bps"] == pytest.approx(0.000025 / 1.160075 * 1e4)


def test_kyle_lambda_recovers_slope():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2026-10-12 07:00", periods=3000, freq="5min", tz="UTC")
    idx = idx[idx.tz_convert("Europe/London").hour.isin([9])]
    sv = rng.integers(-200, 200, len(idx))
    lam = 0.01  # bps per contract
    ret = lam * sv + rng.normal(0, 0.2, len(idx))
    mid = 1.16 * np.exp(np.cumsum(ret) / 1e4)
    trades = pd.DataFrame({"ts": idx - pd.Timedelta(seconds=1), "sign": np.sign(sv), "size": np.abs(sv)})
    quotes = pd.DataFrame({"ts": idx - pd.Timedelta(milliseconds=1), "mid": mid})
    k = fu.kyle_lambda(trades, quotes)
    assert k["lambda_bps_per_100"].iloc[0] == pytest.approx(lam * 100, rel=0.05)


def test_lead_lag_finds_known_lag():
    rng = np.random.default_rng(2)
    idx = pd.date_range("2026-10-12 08:00", periods=5000, freq="1s", tz="UTC")
    steps = rng.normal(0, 1e-5, len(idx))
    a = pd.Series(1.16 * np.exp(np.cumsum(steps)), index=idx)
    b = a.shift(2).bfill()  # b copies a two seconds later
    ll = fu.lead_lag(a, b)
    assert ll.loc[ll["corr"].idxmax(), "lag"] == 2


def test_lee_ready_quote_rule_then_tick_test():
    t0 = pd.Timestamp("2026-11-16 14:00", tz="UTC")
    s = lambda x: t0 + pd.Timedelta(seconds=x)
    quotes = pd.DataFrame({"ts": [s(0), s(2)], "bid": [1.1600, 1.1601], "ask": [1.1602, 1.1603]})
    trades = pd.DataFrame(
        {"ts": [s(1), s(1.5), s(3), s(4)], "price": [1.1602, 1.1601, 1.1601, 1.1602], "size": [1, 2, 1, 3]}
    )
    t = fu.lee_ready(trades, quotes)
    # above mid -> buy; at mid after a down-tick -> sell; below new mid -> sell; at new mid after up-tick -> buy
    assert t["sign"].tolist() == [1, -1, -1, 1]


def test_split_qc_ticks_one_sided_quotes_and_chicago_time():
    h = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-11-16 08:00:00.0", "2026-11-16 08:00:00.1", "2026-11-16 08:00:00.2", "2026-11-16 08:00:00.3"]),
            "bidprice": [1.1031, 0.0, 0.0, 1.1032],
            "askprice": [0.0, 1.10325, 0.0, 0.0],
            "lastprice": [1.1031, 1.10325, 1.10325, 1.1032],
            "quantity": [0.0, 0.0, 3.0, 0.0],
        }
    )
    trades, quotes = fu.split_qc_ticks(h)
    assert trades["ts"].iloc[0] == pd.Timestamp("2026-11-16 14:00:00.2", tz="UTC")  # CST = UTC-6
    assert trades["size"].iloc[0] == 3
    # first row has no ask yet; then bid carried forward with the new ask, then the bid updates
    assert quotes[["bid", "ask"]].values.tolist() == [[1.1031, 1.10325], [1.1032, 1.10325]]
