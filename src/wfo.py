import os
import itertools

import pandas as pd
import numpy as np
from joblib import Parallel, delayed

# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# SETTINGS
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

# COINS = [
#     'BTC', 'ETH', 'SOL', 'ADA', 'AVAX', 'BNB',
#     'APT', 'BCH', 'DOGE', 'DOT', 'LINK', 'NEAR', 'LTC', 'XRP',
#     'ARB', 'OP', 'RENDER', 'TON', 'SUI', 'FET',
#     '1000SHIB', '1000FLOKI', 'INJ',
#     'STX', 'RUNE', 'CRV', 'GALA',
#     'SAND', 'DYDX', 'FIL', 'AAVE',
#     'ENA', 'W', 'JUP'
# ]
COINS = [
    'DOGE', 'LTC', 'RENDER', 'TON', 'SUI', 'CRV', 'AAVE', 'FET',
]

TIMEFRAME_CONFIG = {
    # '1m': {'dir': '../data/1m', 'bars_per_hour': 60},
    '5m': {'dir': '../data/5m', 'bars_per_hour': 12},
    # '15m': {'dir': '../data/15m', 'bars_per_hour': 4},
    # '1h':  {'dir': '../data/1h', 'bars_per_hour': 1},
}

# Direction filter: use 'LONG', 'SHORT', or both
ALLOWED_DIRECTIONS = ['LONG', 'SHORT']

# If True, close half the position at TP1 and move stop to breakeven
MODE_SCALE_OUT = True

# Minimum win rate on training period to accept a parameter set
MIN_WIN_RATE_TRAIN = 40.0

# Parameter grid for optimization
Z_THRESHOLDS = [3.0]
RVOL_THRESHOLDS = [2.5]
TIME_STOP_HOURS = [2, 4, 8, 12]
STOP_BUFFERS = [0.5, 1.0, 1.5]

COMMISSION = 0.0004
LEVERAGE = 3

# Walk-forward windows: (train_start, train_end, test_end)
WINDOWS = [
    ('2023-01-01', '2024-01-01', '2024-07-01'),
    ('2023-07-01', '2024-07-01', '2025-01-01'),
    ('2024-01-01', '2025-01-01', '2025-07-01'),
    ('2024-07-01', '2025-07-01', '2026-01-01'),
    ('2025-01-01', '2026-01-01', '2026-06-01'),
]

MIN_TRADES_TRAIN = 5
MIN_TRADES_TEST = 5

REQUIRED_COLS = ['Rolling_VWAP_24h', 'Rolling_SD_24h', 'RVOL_24h']

N_JOBS = 4


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# DATA LOADING
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def load_df(coin: str, timeframe: str) -> pd.DataFrame | None:
    """
    Load OHLCV + indicator data for a coin from CSV.

    Adds Z_Score (how far price is from 24h VWAP in standard deviations)
    and Z_Score_Prev (previous bar value) needed for the strategy signal.

    Returns None if the file is missing, unreadable, or required columns
    are not present.
    """
    path = os.path.join(
        TIMEFRAME_CONFIG[timeframe]['dir'],
        f"{coin.lower()}_vwap_multi.csv",
    )
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, index_col='timestamp', parse_dates=True).dropna()
        if any(col not in df.columns for col in REQUIRED_COLS):
            return None
        df['Z_Score'] = (df['Close'] - df['Rolling_VWAP_24h']) / df['Rolling_SD_24h']
        df['Z_Score_Prev'] = df['Z_Score'].shift(1)
        df.dropna(inplace=True)
        return df
    except Exception:
        return None


def df_to_arrays(df: pd.DataFrame) -> tuple:
    """
    Extract NumPy arrays from the DataFrame for fast bar-by-bar iteration.

    Returns a tuple in the exact order expected by the backtest function.
    Using arrays instead of DataFrame indexing speeds up the backtest loop.
    """
    return (
        df['Close'].values,
        df['Open'].values,
        df['High'].values,
        df['Low'].values,
        df['Rolling_VWAP_24h'].values,
        df['Rolling_SD_24h'].values,
        df['Z_Score'].values,
        df['Z_Score_Prev'].values,
        df['RVOL_24h'].values,
    )


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# METRICS AND SCORING
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def calc_metrics(trades: list) -> tuple:
    """
    Calculate performance metrics from a list of trade returns.

    Each value in trades is a fractional return already including
    leverage and commission (e.g. 0.05 means +5%).

    Returns: (trade_count, win_rate, total_pnl, sharpe, max_drawdown)
    Win rate, PnL, and max_drawdown are in percent (e.g. 12.5 = 12.5%).
    """
    if not trades:
        return 0, 0.0, 0.0, 0.0, 0.0

    trade_count = len(trades)
    returns_arr = np.array(trades)
    win_rate = float(np.sum(returns_arr > 0)) / trade_count * 100

    # Equity curve and total PnL
    equity = np.cumprod(1.0 + returns_arr)
    total_pnl = (equity[-1] - 1.0) * 100

    # Max drawdown from peak equity
    peaks = np.maximum.accumulate(equity)
    drawdowns = (equity - peaks) / peaks
    max_drawdown = abs(np.min(drawdowns)) * 100

    sharpe = (
        float((returns_arr.mean() / returns_arr.std()) * np.sqrt(trade_count))
        if returns_arr.std() > 0 else 0.0
    )

    return (
        trade_count,
        round(win_rate, 1),
        round(total_pnl, 1),
        round(sharpe, 2),
        round(max_drawdown, 1),
    )


def calc_score(trade_count: int, pnl: float, sharpe: float, win_rate: float) -> float:
    """
    Score a parameter set for ranking during training optimization.

    Returns -9999 if any filter is not met: too few trades, negative PnL,
    negative Sharpe, or win rate below the minimum threshold.
    Higher score = better parameter set.
    """
    if (
        trade_count < MIN_TRADES_TRAIN
        or pnl <= 0
        or sharpe <= 0
        or win_rate < MIN_WIN_RATE_TRAIN
    ):
        return -9999.0
    return pnl * np.log1p(trade_count) * sharpe


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# BACKTEST ENGINE
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def run_backtest(
    close_arr, open_arr, high_arr, low_arr,
    vwap_24h_arr, std_arr, z_arr, z_prev_arr, rvol_arr,
    z_thresh, rvol_thresh, time_stop_bars, stop_buf,
) -> list:
    """
    Run a bar-by-bar backtest of the Z-Score mean reversion strategy.

    Entry logic:
    - Signal is generated when Z-Score crosses back inside the threshold band.
    - LONG: Z-Score crosses back above -z_thresh (price was oversold, now recovering).
    - SHORT: Z-Score crosses back below +z_thresh (price was overbought, now dropping).
    - Entry requires RVOL of the previous bar to be above rvol_thresh.
    - Actual entry happens at the next bar open (pending_signal mechanism).

    Exit logic (in priority order):
    - TP1 (half position if MODE_SCALE_OUT): 1 std from VWAP toward center.
      Stop is moved to breakeven after TP1 hit.
    - Stop loss: VWAP +/- (z_thresh + stop_buf) * std.
    - TP2 (full exit): price reaches VWAP.
    - Time stop: close at market after time_stop_bars bars.

    Returns a list of trade returns as fractions (leverage and commission included).
    """
    trades = []
    in_position = 0    # 0 = flat, 1 = long, -1 = short
    pending_signal = 0  # signal confirmed, waiting for next bar open to enter

    entry_price = sl_price = tp1_price = tp2_price = 0.0
    saved_vwap = saved_std = 0.0
    bars_held = 0
    qty = 1.0
    half_done = False

    n = len(close_arr)

    for i in range(n):
        std = std_arr[i]

        if std == 0 or np.isnan(std):
            pending_signal = 0
            continue

        close = close_arr[i]
        open_p = open_arr[i]
        high = high_arr[i]
        low = low_arr[i]
        vwap_curr = vwap_24h_arr[i]
        z_curr = z_arr[i]
        z_prev = z_prev_arr[i]

        prev_rvol = rvol_arr[i - 1] if i > 0 else 0.0

        # Entry and signal generation
        if in_position == 0:
            if pending_signal == 1:
                in_position = 1
                entry_price = open_p

                sl_price = saved_vwap - (z_thresh + stop_buf) * saved_std
                tp1_price = saved_vwap - 1.0 * saved_std
                tp2_price = saved_vwap

                # Safety check: TP levels must be above entry price
                if tp1_price <= entry_price:
                    tp1_price = entry_price + 0.5 * saved_std
                if tp2_price <= tp1_price:
                    tp2_price = tp1_price + 0.5 * saved_std

                bars_held, qty, half_done, pending_signal = 0, 1.0, False, 0

            elif pending_signal == -1:
                in_position = -1
                entry_price = open_p

                sl_price = saved_vwap + (z_thresh + stop_buf) * saved_std
                tp1_price = saved_vwap + 1.0 * saved_std
                tp2_price = saved_vwap

                # Safety check: TP levels must be below entry price
                if tp1_price >= entry_price:
                    tp1_price = entry_price - 0.5 * saved_std
                if tp2_price >= tp1_price:
                    tp2_price = tp1_price - 0.5 * saved_std

                bars_held, qty, half_done, pending_signal = 0, 1.0, False, 0

            else:
                if prev_rvol >= rvol_thresh:
                    if 'LONG' in ALLOWED_DIRECTIONS and z_prev < -z_thresh and z_curr >= -z_thresh:
                        pending_signal = 1
                        saved_vwap, saved_std = vwap_curr, std
                    elif 'SHORT' in ALLOWED_DIRECTIONS and z_prev > z_thresh and z_curr <= z_thresh:
                        pending_signal = -1
                        saved_vwap, saved_std = vwap_curr, std

        # Long position management
        elif in_position == 1:
            bars_held += 1
            closed = False

            if MODE_SCALE_OUT and not half_done and high >= tp1_price:
                raw = (tp1_price - entry_price) / entry_price
                trades.append((raw * LEVERAGE - COMMISSION * 2 * LEVERAGE) * 0.5)
                qty = 0.5
                half_done = True
                sl_price = entry_price  # move stop to breakeven

            if low <= sl_price:
                raw = (sl_price - entry_price) / entry_price
                trades.append((raw * LEVERAGE - COMMISSION * 2 * LEVERAGE) * qty)
                closed = True
            elif high >= tp2_price:
                raw = (tp2_price - entry_price) / entry_price
                trades.append((raw * LEVERAGE - COMMISSION * 2 * LEVERAGE) * qty)
                closed = True
            elif bars_held >= time_stop_bars:
                raw = (close - entry_price) / entry_price
                trades.append((raw * LEVERAGE - COMMISSION * 2 * LEVERAGE) * qty)
                closed = True

            if closed:
                in_position = 0

        # Short position management
        elif in_position == -1:
            bars_held += 1
            closed = False

            if MODE_SCALE_OUT and not half_done and low <= tp1_price:
                raw = (entry_price - tp1_price) / entry_price
                trades.append((raw * LEVERAGE - COMMISSION * 2 * LEVERAGE) * 0.5)
                qty = 0.5
                half_done = True
                sl_price = entry_price  # move stop to breakeven

            if high >= sl_price:
                raw = (entry_price - sl_price) / entry_price
                trades.append((raw * LEVERAGE - COMMISSION * 2 * LEVERAGE) * qty)
                closed = True
            elif low <= tp2_price:
                raw = (entry_price - tp2_price) / entry_price
                trades.append((raw * LEVERAGE - COMMISSION * 2 * LEVERAGE) * qty)
                closed = True
            elif bars_held >= time_stop_bars:
                raw = (entry_price - close) / entry_price
                trades.append((raw * LEVERAGE - COMMISSION * 2 * LEVERAGE) * qty)
                closed = True

            if closed:
                in_position = 0

    return trades


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# PARALLEL WORKER AND WFO RUNNER
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def _eval_chunk(combos_chunk: list, arrays_train: tuple) -> tuple:
    """
    Evaluate a chunk of parameter combinations on training data.

    Returns the best (score, params, metrics) found in this chunk.
    Used internally by joblib.Parallel to distribute work across CPU cores.
    """
    best_score = -9999.0
    best_params = None
    best_metrics = None

    for combo in combos_chunk:
        z, rvol, time_stop, stop_buf = combo

        trades = run_backtest(*arrays_train, z, rvol, time_stop, stop_buf)
        trade_count, win_rate, pnl, sharpe, mdd = calc_metrics(trades)
        sc = calc_score(trade_count, pnl, sharpe, win_rate)

        if sc > best_score:
            best_score = sc
            best_params = combo
            best_metrics = (trade_count, win_rate, pnl, sharpe, mdd)

    return best_score, best_params, best_metrics


def run_wfo_for_timeframe(timeframe: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run Walk-Forward Optimization for all coins on the given timeframe.

    For each coin and each time window:
    1. Search for the best parameters on the training period (in-sample).
    2. Test those parameters on the following test period (out-of-sample).
    3. Log and print a per-window result.

    Returns two DataFrames:
    - summary: one row per coin with overall pass count and PnL sum.
    - detail: one row per coin per window with full metrics.
    """
    bars_per_hour = TIMEFRAME_CONFIG[timeframe]['bars_per_hour']

    time_stop_bars_list = [h * bars_per_hour for h in TIME_STOP_HOURS]
    all_combos = list(itertools.product(
        Z_THRESHOLDS, RVOL_THRESHOLDS, time_stop_bars_list, STOP_BUFFERS,
    ))

    chunk_size = max(1, len(all_combos) // N_JOBS)
    chunks = [all_combos[i:i + chunk_size] for i in range(0, len(all_combos), chunk_size)]

    print(f"\n{'–' * 85}")
    print(f"  WFO | {timeframe.upper()} | {len(all_combos)} combinations")
    print(f"{'–' * 85}")

    coin_results = []
    detail_log = []

    for coin in COINS:
        df = load_df(coin, timeframe)
        if df is None:
            continue

        print(f"\n  {coin} | scanning windows...")
        windows_passed = 0
        total_test_pnl = 0.0
        windows_run = 0
        window_logs = []

        for i, (train_start, train_end, test_end) in enumerate(WINDOWS):
            train_mask = (df.index >= train_start) & (df.index < train_end)
            test_mask = (df.index >= train_end) & (df.index < test_end)

            df_train = df[train_mask]
            df_test = df[test_mask]

            if len(df_train) < 500 or len(df_test) < 200:
                window_logs.append(
                    f"    W{i + 1} ({train_start[:7]} -> {test_end[:7]}): [skip] not enough data"
                )
                continue

            windows_run += 1
            arrays_train = df_to_arrays(df_train)
            arrays_test = df_to_arrays(df_test)

            results = Parallel(n_jobs=N_JOBS)(
                delayed(_eval_chunk)(chunk, arrays_train) for chunk in chunks
            )
            best_score, best_params, best_metrics = max(results, key=lambda x: x[0])

            if best_score == -9999.0:
                window_logs.append(
                    f"    W{i + 1} ({train_start[:7]} -> {test_end[:7]}): "
                    f"[fail] filter not met "
                    f"(WR < {MIN_WIN_RATE_TRAIN}% or N < {MIN_TRADES_TRAIN})"
                )
                continue

            z, rvol, time_stop, stop_buf = best_params

            test_trades = run_backtest(*arrays_test, z, rvol, time_stop, stop_buf)
            test_count, test_wr, test_pnl, test_sharpe, test_mdd = calc_metrics(test_trades)

            has_enough_trades = test_count >= MIN_TRADES_TEST
            is_profitable = test_pnl > 0

            if has_enough_trades and is_profitable:
                status = '[OK]'
                windows_passed += 1
            elif not has_enough_trades and is_profitable:
                status = '[OK, few trades]'
            elif not has_enough_trades:
                status = '[fail, few trades]'
            else:
                status = '[fail]'

            total_test_pnl += test_pnl

            train_count, train_wr, train_pnl, _, _ = best_metrics
            window_logs.append(
                f"    W{i + 1} ({train_start[:7]} -> {test_end[:7]}): "
                f"TRN={train_pnl:>5.1f}% (N={train_count:>3} WR={train_wr:.0f}%) | "
                f"TST={test_pnl:>6.1f}% (N={test_count:>3} WR={test_wr:.0f}%) "
                f"Sh={test_sharpe:>4.1f} {status} "
                f"[Z={z} RVOL={rvol} TStop={time_stop // bars_per_hour}h Buf={stop_buf}]"
            )

            detail_log.append({
                'Coin': coin,
                'TF': timeframe,
                'Window': f"W{i + 1}",
                'Pass': status,
                'TST_PnL': test_pnl,
                'TST_N': test_count,
                'TST_WR': test_wr,
                'TST_Sh': test_sharpe,
                'Z': z,
                'RVOL': rvol,
                'TStop_h': time_stop // bars_per_hour,
                'StopBuf': stop_buf,
                'MDD': test_mdd,
            })

        print('\n'.join(window_logs))

        if windows_passed >= 3:
            grade = '[strong]'
        elif windows_passed == 2:
            grade = '[partial]'
        else:
            grade = '[rejected]'

        print(
            f"  {grade} {coin}: {windows_passed}/{windows_run} windows passed"
            f" | PnL sum: {total_test_pnl:+.1f}%"
        )

        coin_results.append({
            'Coin': coin,
            'TF': timeframe,
            'Windows': windows_run,
            'Passed': windows_passed,
            'PnL_Sum': round(total_test_pnl, 1),
        })

    return pd.DataFrame(coin_results), pd.DataFrame(detail_log)


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# RESULTS SUMMARY
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def print_results_summary(detail_full: pd.DataFrame) -> None:
    """
    Print a formatted ranking table focused on W4 and W5 windows.

    W4 and W5 are the two most recent windows and carry the most weight
    for deciding which coins to include in paper trading.

    Also prints per-coin window detail with parameter drift analysis
    and a consensus recommendation for coins that passed W4 or W5.
    """
    def get_val(data: pd.DataFrame, col: str, default: float = 0.0) -> float:
        return data[col].values[0] if not data.empty else default

    def get_pass(data: pd.DataFrame) -> bool:
        """Return True only if the window result is a clean pass (enough trades + profitable)."""
        return not data.empty and data['Pass'].values[0] == '[OK]'

    for timeframe in TIMEFRAME_CONFIG:
        df_tf = detail_full[detail_full['TF'] == timeframe]
        if df_tf.empty:
            continue

        print(f"\n{'–' * 115}")
        print(f"  RANKING: {timeframe.upper()} | {ALLOWED_DIRECTIONS} | focus on W4 and W5")
        print(f"{'–' * 115}")
        print(
            f" {'Coin':<9} | W4+W5 | {'W4 PnL':>8} | {'W5 PnL':>8}"
            f" | W4_MDD | W5_MDD | W4_N | W5_N | W4_WR | W5_WR | Verdict"
        )
        print(f"{'–' * 115}")

        tf_results = []
        target_coins = []

        for coin in COINS:
            df_coin = df_tf[df_tf['Coin'] == coin]
            if df_coin.empty:
                continue

            w4_data = df_coin[df_coin['Window'] == 'W4']
            w5_data = df_coin[df_coin['Window'] == 'W5']

            w4_pnl = get_val(w4_data, 'TST_PnL')
            w4_n = int(get_val(w4_data, 'TST_N', 0))
            w4_wr = get_val(w4_data, 'TST_WR')
            w4_mdd = get_val(w4_data, 'MDD')
            w4_pass = get_pass(w4_data)

            w5_pnl = get_val(w5_data, 'TST_PnL')
            w5_n = int(get_val(w5_data, 'TST_N', 0))
            w5_wr = get_val(w5_data, 'TST_WR')
            w5_mdd = get_val(w5_data, 'MDD')
            w5_pass = get_pass(w5_data)

            passed_count = sum([w4_pass, w5_pass])
            if w4_pass or w5_pass:
                target_coins.append(coin)

            # Verdict: both recent windows must be profitable for a full approval
            if w4_pass and w5_pass and w4_pnl > 0 and w5_pnl > 0 and w5_n >= 5:
                verdict = 'APPROVED'
                rank_score = 5
            elif w4_pass and w5_pass and w4_pnl > 0 and w5_pnl > 0 and w5_n < 5:
                verdict = 'APPROVED (W5 few trades)'
                rank_score = 4
            elif w4_pass and not w5_pass:
                verdict = 'FAIL: W5 negative'
                rank_score = 2
            elif not w4_pass and w5_pass:
                verdict = 'PARTIAL: W4 failed, W5 ok'
                rank_score = 3
            else:
                verdict = 'FAIL: both windows'
                rank_score = 0

            tf_results.append({
                'Coin': coin,
                'Pass_Str': f"{passed_count}/2",
                'W4_PnL': w4_pnl, 'W5_PnL': w5_pnl,
                'W4_MDD': w4_mdd, 'W5_MDD': w5_mdd,
                'W4_N': w4_n, 'W5_N': w5_n,
                'W4_WR': w4_wr, 'W5_WR': w5_wr,
                'Verdict': verdict,
                'Score': rank_score,
            })

        tf_results.sort(key=lambda x: (x['Score'], x['W5_PnL']), reverse=True)

        for r in tf_results:
            w4_pnl_s = f"{r['W4_PnL']:+7.1f}%" if r['W4_N'] > 0 else "    ---"
            w5_pnl_s = f"{r['W5_PnL']:+7.1f}%" if r['W5_N'] > 0 else "    ---"
            w4_mdd_s = f"-{r['W4_MDD']:4.1f}%" if r['W4_N'] > 0 else "  ---"
            w5_mdd_s = f"-{r['W5_MDD']:4.1f}%" if r['W5_N'] > 0 else "  ---"
            w4_wr_s = f"{r['W4_WR']:3.0f}%" if r['W4_N'] > 0 else "---"
            w5_wr_s = f"{r['W5_WR']:3.0f}%" if r['W5_N'] > 0 else "---"

            print(
                f" {r['Coin']:<9} |  {r['Pass_Str']:^4}  | {w4_pnl_s:>8} | {w5_pnl_s:>8}"
                f" | {w4_mdd_s:>6} | {w5_mdd_s:>6} | {r['W4_N']:^4} | {r['W5_N']:^4}"
                f" | {w4_wr_s:>5} | {w5_wr_s:>5} | {r['Verdict']}"
            )

        # Per-coin window detail with parameter drift and consensus recommendation
        if target_coins:
            print(f"\n  [DETAIL AND PARAMETER CONSENSUS | passed W4 or W5 on {timeframe.upper()}]")
            print(f"  {'–' * 115}")

            for coin in target_coins:
                print(f"   {coin}:")
                df_coin = df_tf[df_tf['Coin'] == coin].sort_values('Window')

                params_history = {'Z': [], 'RVOL': [], 'TStop_h': [], 'StopBuf': []}
                w4_params: dict = {}
                w5_params: dict = {}

                for _, row in df_coin.iterrows():
                    window = row['Window']
                    pass_val = str(row['Pass'])

                    if 'not enough data' in pass_val:
                        print(f"     {window}: [skip] not enough data")
                        continue

                    if pass_val == '[OK]':
                        status = '[OK]  '
                    elif pass_val == '[OK, few trades]':
                        status = '[!]   '
                    else:
                        status = '[fail]'

                    pnl_val = row['TST_PnL'] if pd.notna(row['TST_PnL']) else 0.0
                    mdd_val = row['MDD'] if pd.notna(row['MDD']) else 0.0
                    n_val = int(row['TST_N']) if pd.notna(row['TST_N']) else 0

                    z = row['Z']
                    rvol = row['RVOL']
                    tstop = int(row['TStop_h']) if pd.notna(row['TStop_h']) else '-'
                    buf = row['StopBuf']

                    print(
                        f"     {window}: {status} | PnL: {pnl_val:>+7.1f}%"
                        f" | DD: -{mdd_val:.1f}% | N={n_val:<3}"
                        f" | Z={z:<3} RVOL={rvol:<3} TStop={tstop:<2}h Buf={buf:<3}"
                    )

                    params_history['Z'].append(z)
                    params_history['RVOL'].append(rvol)
                    params_history['TStop_h'].append(tstop)
                    params_history['StopBuf'].append(buf)

                    if window == 'W4':
                        w4_params = {'Z': z, 'RVOL': rvol, 'TStop': tstop, 'Buf': buf}
                    if window == 'W5':
                        w5_params = {'Z': z, 'RVOL': rvol, 'TStop': tstop, 'Buf': buf}

                # Drift warning: flag parameters that changed across windows
                drifts = [
                    f"{name} [{' -> '.join(map(str, vals))}]"
                    for name, vals in params_history.items()
                    if len(set(vals)) > 1
                ]
                if drifts:
                    print(f"     [!] drift: {', '.join(drifts)}")

                # Consensus recommendation from W4 and W5
                if w4_params and w5_params:
                    rec_parts = []
                    match_flags = []
                    for k in ['Z', 'RVOL', 'TStop', 'Buf']:
                        v4, v5 = w4_params[k], w5_params[k]
                        if v4 == v5:
                            rec_parts.append(f"{k}={v4}")
                            match_flags.append(f"{k} [match]")
                        else:
                            rec_parts.append(f"{k}={v4}-{v5}")
                            match_flags.append(f"{k} [drift]")
                    print(f"     -> recommendation: {' | '.join(rec_parts)}")
                    print(f"        W4+W5 match: {' '.join(match_flags)}")

                elif w5_params:
                    print(
                        f"     -> recommendation (W5 only): "
                        f"Z={w5_params['Z']} | RVOL={w5_params['RVOL']}"
                        f" | TStop={w5_params['TStop']}h | Buf={w5_params['Buf']}"
                    )

                print()


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# MAIN
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

if __name__ == '__main__':
    total_combos = (
        len(Z_THRESHOLDS) * len(RVOL_THRESHOLDS)
        * len(TIME_STOP_HOURS) * len(STOP_BUFFERS)
    )

    print("Walk-Forward Optimization | Z-Score mean reversion strategy")
    print(f"Coins: {len(COINS)}  |  Timeframe: 5m  |  Windows: {len(WINDOWS)}")
    print(f"Combinations per window: {total_combos}  |  Leverage: {LEVERAGE}x")
    print(f"Directions: {ALLOWED_DIRECTIONS}")

    all_summary = []
    all_detail = []

    for tf in TIMEFRAME_CONFIG:
        summary_df, detail_df = run_wfo_for_timeframe(tf)
        if not summary_df.empty:
            all_summary.append(summary_df)
        if not detail_df.empty:
            all_detail.append(detail_df)

    if all_detail:
        detail_full = pd.concat(all_detail)

        # Safety check: ensure metric columns exist before printing
        if 'TST_Sh' not in detail_full.columns:
            detail_full['TST_Sh'] = 0.0
        if 'MDD' not in detail_full.columns:
            detail_full['MDD'] = 0.0

        print_results_summary(detail_full)
