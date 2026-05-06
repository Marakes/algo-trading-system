# Algorithmic Trading System — Z-Score Mean Reversion

A crypto trading system built around an intraday mean reversion strategy.
It fetches OHLCV data, runs Walk-Forward Optimization to find robust parameters,
and trades the validated setup in paper trading mode on Bybit (5m timeframe).

## Strategy

The core idea: when price moves far from the 24h rolling VWAP (Z-Score ≥ 3.0)
with a volume spike (RVOL ≥ 2.5), there is a statistically elevated probability
of a reversion back toward VWAP.

**Entry:** Z-Score crosses back inside the ±3.0 band on the previous bar,
confirmed by RVOL on that same bar. Execution on next bar open.

**Exit:**
- TP1 at VWAP − 1σ (50% of position), stop moves to breakeven
- TP2 at VWAP (remaining 50%)
- Stop loss at VWAP ± (Z + buffer) × σ
- Time stop after N hours if neither TP nor SL is hit

**Risk:** 3x leverage, 0.04% commission, ~0.03% slippage, daily loss cap −3%.

## How It Works

```
loader.py  →  wfo.py  →  paper_trading.py
```

**`loader.py`** — downloads OHLCV candles from Bybit via CCXT and calculates
VWAP features (weekly/monthly/quarterly VWAP, rolling 24h VWAP with bands,
ATR, ADX, RVOL, CVD). Supports incremental updates and parallel downloads
across multiple coins and timeframes.

**`wfo.py`** — runs Walk-Forward Optimization across 5 non-overlapping
train/test windows (2023–2026). For each window it searches the parameter
grid in parallel, selects the best set by a composite score (PnL × log(N) × Sharpe),
then tests it out-of-sample. A coin is approved for paper trading only if it
passes the two most recent windows (W4 and W5).

**`paper_trading.py`** — runs a live paper trading loop, polling Bybit every
5 minutes. Manages up to 3 simultaneous positions with scale-out at TP1,
breakeven stop, cooldown between trades, and a daily loss guard.
State persists across restarts via `paper_state.json`.

## WFO Results

Tested on 5m data, 8 coins, 5 walk-forward windows (Jan 2023 – Jun 2026).
Table shows out-of-sample results for the two most recent windows.

| Coin | Windows passed | W4 PnL | W4 WR | W5 PnL | W5 WR | Verdict |
|------|---------------|--------|-------|--------|-------|---------|
| TON  | 3 / 5 | +4.2% | 47% | +19.2% | 54% | APPROVED |
| LTC  | 2 / 5 | +12.9% | 31% | +11.6% | 64% | APPROVED |
| SUI  | 4 / 5 | +291.9% | 68% | −4.6% | 50% | FAIL: W5 negative |
| DOGE | 3 / 5 | +143.7% | 48% | −9.7% | 38% | FAIL: W5 negative |
| CRV  | 3 / 5 | +43.1% | 50% | −20.9% | 28% | FAIL: W5 negative |
| AAVE | 3 / 5 | −0.9% | 57% | −35.2% | 52% | FAIL: both windows |

> PnL is cumulative out-of-sample return per coin slot with 3x leverage.
> Approval requires both W4 and W5 to be profitable with at least 5 trades.

Despite strong W4 results, only TON and LTC passed both recent windows.
SUI, DOGE, and CRV showed degradation in W5 (Jan 2026 – Jun 2026),
suggesting the market regime shifted. This is the expected output of a
strict WFO process — it is designed to filter out overfitted setups.

In paper trading, all 6 coins were included (including W5 failures) to
observe the strategy behavior across different market conditions in real time.

## Paper Trading Results

**Period:** Mar 7 – Apr 5, 2026 (~30 days) | **Capital:** $10,000 | **Leverage:** 3x

| Metric | Value |
|--------|-------|
| Total trades | 23 final + 8 partial (TP1) |
| Win rate | 30.4% (7 / 23) |
| Avg win | +2.17% |
| Avg loss | −2.62% |
| Total PnL | −2.04% (−$204) |
| Max drawdown | −2.72% |
| Final equity | $9,796 |

**Per coin:**

| Coin | N | WR | PnL (USDT) | Note |
|------|---|----|------------|------|
| CRV  | 7 | 43% | +8 | only profitable coin |
| LTC  | 5 | 40% | −6 | nearly flat |
| AAVE | 4 | 50% | −14 | — |
| DOGE | 4 | 0% | −26 | all stopped out |
| SUI  | 3 | 0% | −167 | main drawdown driver |

> **Market context:** the test period includes the sell-off
> triggered by US tariff announcements, during which BTC dropped ~15% and
> altcoins fell 20–30% in under 48 hours. SUI and DOGE took the hardest hits.
> The daily loss guard (−3% cap) worked correctly and limited further exposure.

The paper trading period is ongoing. Results will be updated as more data accumulates.

## Stack

- **Python 3.12**
- **CCXT** — exchange connectivity (Bybit)
- **Pandas / NumPy** — data processing and indicator calculation
- **Joblib** — parallel WFO optimization across CPU cores
- **uv** — dependency management

## Project Structure

```
algo-trading-system/
├── src/
│   ├── loader.py          # OHLCV download and indicator calculation
│   ├── wfo.py             # Walk-Forward Optimization
│   └── paper_trading.py   # Live paper trading loop
├── data/                  # CSV files with OHLCV + indicators (not tracked)
│   └── 5m/
├── results/               # Example output files
│   ├── paper_state.example.json
│   ├── paper_trades.example.csv
│   └── equity_curve.example.csv
├── pyproject.toml
└── README.md
```

## How to Run

**1. Install dependencies**
```bash
uv venv --python 3.12
source .venv/bin/activate
uv sync
```

**2. Download data**
```bash
python src/loader.py
```
Edit `SYMBOLS`, `TIMEFRAMES`, and `SINCE_DATE` in `loader.py` before running.
Data is saved to `data/5m/<coin>_vwap_multi.csv`.

**3. Run WFO**
```bash
python src/wfo.py
```
Results are printed to stdout. Edit `COINS` and `TIMEFRAME_CONFIG` to change scope.

**4. Start paper trading**
```bash
python src/paper_trading.py
```
Edit `PORTFOLIO` with coins and parameters from WFO output.
State persists in `paper_state.json` — the bot resumes correctly after restart.

For background execution on Linux:
```bash
screen -S paperbot
python src/paper_trading.py
# Ctrl+A D to detach
```