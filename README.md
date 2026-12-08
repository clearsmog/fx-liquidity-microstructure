# FX liquidity microstructure

How liquidity on an FX ECN moves through the trading day and around scheduled events, measured on real
top-of-book quotes. Personal build, built with AI coding agents.

**Data.** CME euro FX futures trades (below) and Dukascopy SWFX, an FX ECN that aggregates bank liquidity: every best bid/offer update for
EURUSD, GBPUSD, USDJPY and XAUUSD from 1 September to 30 November 2026, 46.0 million quotes. The sizes in
the feed are resting size at the touch, not traded volume. Raw files are downloaded by script and are not
in this repository.

**Method.** DuckDB SQL over the tick files. Spread is in basis points of mid and time-weighted: each quote
counts for as long as it stood, capped at 60 seconds. Realised volatility is the root sum of squared
one-minute mid returns. Clock hours are London time, weekdays only.

## Findings

| | EURUSD | GBPUSD | USDJPY | XAUUSD |
|---|---|---|---|---|
| Median spread, London 13:00-16:00 (bps) | 0.235 | 0.410 | 0.235 | 1.301 |
| Tighter than the Asian session (01:00-06:00) | 12% | 6% | 14% | 14% |
| Quote updates, overlap vs Asia | 3.6x | 3.2x | 2.2x | 2.1x |
| Spread in the WM/R 4pm fix minute vs 20-30 min before | 0.92x | 0.90x | 0.89x | 0.98x |
| Spread at the 5pm New York rollover, peak in the first 5 min | 18.6x | 17.8x | 19.7x | market shut 17:00-18:00 NY |
| Spread in the US payrolls minute (3 releases) | 2.3x | 1.7x | 3.0x | 2.6x |
| Quote updates in the payrolls minute | 7.0x | 6.8x | 5.3x | 3.0x |
| Spread elasticity to realised vol, 07:00-20:00, hour fixed effects | 0.01 | -0.04 | 0.07 | 0.05 |
| Correlation of log quote updates with log realised vol, same hours | 0.89 | 0.87 | 0.84 | 0.66 |

1. **Liquidity follows the clock.** Spreads are widest in the Asian session and narrowest in the
   London-New York overlap, where quote activity is two to three and a half times higher.
2. **The fix draws liquidity in.** In the WM/R 4pm fix minute the three currency pairs quote 8-11%
   tighter than half an hour earlier, with 15-41% more quote updates. Gold (XAUUSD) barely moves.
3. **The rollover is the thinnest point of the day.** At 5pm New York spreads peak at 18-20 times their
   pre-rollover level and quote updates fall by half to three quarters; 30 minutes later spreads are
   still 7.5-10.7 times wider.
4. **Scheduled news widens spreads for minutes.** Around the three payrolls releases spreads widen 1.7 to
   3 times in the release minute while quote updates rise five to seven times. EURUSD, GBPUSD and USDJPY
   are back within 10% of normal in 2 to 14 minutes. Three events is a small sample.
5. **Ordinary volatility moves activity, not the spread.** Within trading hours, once the hour of day is
   controlled for, realised volatility explains almost none of the spread (elasticity between -0.04 and
   0.07) while quote updates track it closely (correlation 0.66-0.89). On this venue liquidity
   providers absorb normal volatility by re-quoting faster rather than by quoting wider.

![Spread by London hour](outputs/spread_by_hour.png)
![Spread around events, relative to 20-30 minutes before](outputs/event_windows.png)

### A liquidity index

`liquidity_index.csv` is a prototype data product: each hour's spread divided by that pair's median for
the same London hour, times 100, and a composite across the four pairs (geometric mean). 100 is a typical
hour for its time of day. The widest day in the sample is US Thanksgiving (26 November, 115), followed by
the next day's shortened session.

![Composite liquidity index](outputs/liquidity_index.png)

## CME euro FX futures (6E): who pays the spread

Quotes show the price of liquidity; trades show who pays it. `futures.py` signs each trade by the
Lee-Ready rule (quote rule, tick test at the mid), measures markouts from 0.1 to 60 seconds, splits the
effective half-spread into price impact and the realised spread the passive side keeps, and estimates
Kyle's lambda by London hour. It ran on CME 6E front-contract ticks in the QuantConnect research
environment (`qc/6e_notebook.py`; raw ticks stay there): 9 November to 4 December 2026, 733,555 trades,
3.51 million contracts, 35.7 million quote updates.

| | Value |
|---|---|
| Effective half-spread, size-weighted | 0.26 bps (one tick is about 0.45 bps) |
| Markout after 1 s / 60 s | 0.25 / 0.24 bps |
| Realised half-spread kept by the passive side after 60 s | 0.02 bps |
| Same, single-lot trades | 0.07 bps |
| Same, trades of 2 lots or more | -0.002 to 0.027 bps |
| Price impact, London 14:00-21:00 | 0.25-0.37 bps per 100 contracts |
| Price impact, London 00:00-07:00 | 0.59-1.09 bps per 100 contracts |

6. **On the futures book, price impact takes almost the whole spread.** The mid moves half a tick in the
   trade's direction within 100 milliseconds and stays there, so the passive side keeps about 0.02 of
   the 0.26 bps it charges. Only single-lot trades leave a margin, about 0.07 bps; from two lots up,
   the passive side keeps close to nothing.
7. **Depth follows the same clock as spot.** Net buying of 100 contracts moves the price two to three
   times as much in Asian hours as in the London afternoon, and the 13:00 hour, when US data are
   released, has the highest impact of the London day (0.87 bps, R² 0.38).

![6E realised spread by trade size and price impact by hour](outputs/6e/6e_markouts_impact.png)

## Limitations

- SWFX spreads are not interbank spreads, and neither data set shows which liquidity provider quoted,
  which orders were rejected, or who traded.
- 6E trades are signed by inference (Lee-Ready), not by the exchange's aggressor flag, and the 6E
  window is four weeks.
- Sizes are resting liquidity at the best price, not volume.
- Payrolls results rest on three releases.
- The volatility regression is descriptive: spread and volatility are measured on the same hour.

## Run

```
uv sync
uv run python -m fx_liquidity_microstructure.dukascopy            # ~1 h: the feed allows about 8 parallel requests
uv run python -m fx_liquidity_microstructure.report               # tables and charts in outputs/
uv run pytest                                                     # 14 tests
uv run python qc/build.py                                         # rebuild the QuantConnect notebook cell
uv run python qc/parse_output.py                                  # tables and chart from the notebook's output
```

## References

- Evans, M. D. D. and Lyons, R. K. (1999). Order flow and exchange rate dynamics. NBER Working Paper 7317.
  doi:10.3386/w7317
- Oomen, R. (2017). Last look. *Quantitative Finance* 17(7), 1057-1070. doi:10.1080/14697688.2016.1262545
- Oomen, R. (2017). Execution in an aggregator. *Quantitative Finance* 17(3), 383-404. doi:10.1080/14697688.2016.1201589
- Cartea, Á., Jaimungal, S. and Walton, J. (2019). Foreign exchange markets with Last Look.
  *Mathematics and Financial Economics* 13(1), 1-30. doi:10.1007/s11579-018-0218-3
