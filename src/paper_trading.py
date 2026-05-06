"""
Paper trading engine for the Z-Score mean reversion strategy.

Runs in a loop, polling the exchange every 5 minutes (aligned to bar close).
Manages positions for a portfolio of coins using the same signal logic
as WFO: Z-Score crossback with RVOL filter, scale-out at TP1.

Usage:
    python3 paper_trading.py

Background process (Linux):
    screen -S paperbot
    python3 paper_trading.py
    Ctrl+A D  (detach)

Output files:
    paper_state.json  -- current open positions (persisted across restarts)
    paper_trades.csv  -- log of all closed trades
    equity_curve.csv  -- equity snapshot every 5 minutes
"""

import csv
import json
import os
import time
from datetime import datetime, timezone

import ccxt
import numpy as np
import pandas as pd

# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# SETTINGS
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

INITIAL_CAPITAL = 10_000
LEVERAGE = 3
COMMISSION = 0.0004   # Bybit taker fee: 0.04%
SLIPPAGE = 0.0003     # estimated market impact: ~0.03%
TIMEFRAME = '5m'
BARS_NEEDED = 500
BARS_24H = 288        # 5m x 288 = 24 hours
MAX_OPEN_POSITIONS = 3
COOLDOWN_BARS = 12    # ~1 hour on 5m timeframe
MAX_DAILY_LOSS_PCT = -3.0  # block new entries if daily PnL drops below this

# Demo trading via Bybit Testnet.
# Set SEND_ORDERS = True only when ready for demo execution.
# Keys must be from https://testnet.bybit.com
SEND_ORDERS = False
DEMO_API_KEY = ''
DEMO_SECRET = ''
DEMO_QTY = 1.0  # contract quantity for demo orders

# Time-of-day filter (optional).
# True  = skip signals during low-liquidity hours (2-4 UTC).
# False = trade 24/7 (recommended for paper trading).
USE_TIME_FILTER = False
SKIP_HOURS_UTC = {2, 3, 4}

# Portfolio: each coin has its own parameters from WFO results.
# size = fraction of per-coin capital allocation (0.0 to 1.0).
PORTFOLIO = {
    'DOGE/USDT': {'mode': 'LONG', 'size': 0.8,  'Z': 3.0, 'RVOL': 2.0, 'TStop': 2,  'Buf': 0.5},
    'LTC/USDT':  {'mode': 'LONG', 'size': 0.8,  'Z': 3.0, 'RVOL': 2.5, 'TStop': 8,  'Buf': 1.5},
    'SUI/USDT':  {'mode': 'LONG', 'size': 0.8,  'Z': 3.0, 'RVOL': 2.5, 'TStop': 12, 'Buf': 1.0},
    'TON/USDT':  {'mode': 'LONG', 'size': 0.8,  'Z': 3.0, 'RVOL': 2.5, 'TStop': 4,  'Buf': 1.5},
    'AAVE/USDT': {'mode': 'LONG', 'size': 0.2,  'Z': 3.0, 'RVOL': 2.5, 'TStop': 4,  'Buf': 1.5},
    'CRV/USDT':  {'mode': 'BOTH', 'size': 0.2,  'Z': 3.0, 'RVOL': 2.5, 'TStop': 8,  'Buf': 0.5},
}

STATE_FILE = 'paper_state.json'
TRADES_FILE = 'paper_trades.csv'
EQUITY_FILE = 'equity_curve.csv'

EXCHANGE = ccxt.bybit({'enableRateLimit': True})

# Demo exchange instance (Bybit Testnet). Initialized only if SEND_ORDERS=True.
DEMO_EXCHANGE = None


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# DEMO EXCHANGE
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def init_demo_exchange() -> None:
    """
    Initialize the Bybit Testnet connection for demo order execution.
    Does nothing if SEND_ORDERS is False or DEMO_API_KEY is not set.
    """
    global DEMO_EXCHANGE
    if not SEND_ORDERS or not DEMO_API_KEY:
        return
    try:
        DEMO_EXCHANGE = ccxt.bybit({
            'enableRateLimit': True,
            'apiKey': DEMO_API_KEY,
            'secret': DEMO_SECRET,
            'options': {'defaultType': 'swap'},
        })
        DEMO_EXCHANGE.set_sandbox_mode(True)
        print("  [demo] Bybit Testnet connected")
    except Exception as e:
        print(f"  [!] Demo exchange init error: {e}")


def send_demo_order(symbol: str, side: str, qty: float) -> None:
    """
    Send a market order to Bybit Testnet.

    Called only when SEND_ORDERS=True and DEMO_EXCHANGE is initialized.
    side: 'buy' or 'sell'.
    """
    if not SEND_ORDERS or DEMO_EXCHANGE is None:
        return
    try:
        order = DEMO_EXCHANGE.create_order(
            symbol=symbol, type='market', side=side, amount=qty,
        )
        print(f"  [demo] {side.upper()} {symbol} | orderId: {order.get('id', '?')}")
    except Exception as e:
        print(f"  [!] Demo order error [{symbol}]: {e}")


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# TIME HELPERS
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def utcnow_str() -> str:
    """Return current UTC time as 'YYYY-MM-DD HH:MM' string."""
    return datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')


def local_now_str() -> str:
    """Return current local time as 'YYYY-MM-DD HH:MM:SS' string."""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# STATE
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def empty_pos() -> dict:
    """Return a default (flat) position state for one coin."""
    return {
        'in_position': 0,
        'entry_price': 0.0,
        'sl_price': 0.0,
        'tp1_price': 0.0,
        'tp2_price': 0.0,
        'bars_held': 0,
        'cooldown': 0,
        'qty_frac': 1.0,
        'half_done': False,
        'entry_time': '',
        'entry_vwap': 0.0,
        'z_at_entry': 0.0,
        'rvol_at_entry': 0.0,
        'std_at_entry': 0.0,
    }


def load_state() -> dict:
    """
    Load position state from JSON file.

    If the file exists, merges it with defaults so new fields added
    to empty_pos() don't cause KeyErrors on restarts.
    Returns fresh state for all coins if the file is missing.
    """
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            data = json.load(f)
        for sym in PORTFOLIO:
            if sym not in data:
                data[sym] = empty_pos()
            for key, default_val in empty_pos().items():
                if key not in data[sym]:
                    data[sym][key] = default_val
        return data
    return {sym: empty_pos() for sym in PORTFOLIO}


def save_state(state: dict) -> None:
    """Write current position state to JSON file."""
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=2)


def count_open(state: dict) -> int:
    """Return the number of currently open positions."""
    return sum(1 for pos in state.values() if pos['in_position'] != 0)


def capital_used(state: dict) -> float:
    """Return total size of all open positions (sum of size config values)."""
    return sum(
        PORTFOLIO[sym]['size']
        for sym, pos in state.items()
        if pos['in_position'] != 0
    )


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# TRADE LOG AND EQUITY FILES
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

TRADE_COLS = [
    'time_open', 'time_close', 'symbol', 'direction', 'entry', 'exit',
    'sl', 'tp1', 'tp2', 'bars_held', 'reason', 'close_type',
    'pnl_pct', 'pnl_usdt', 'vwap_at_entry', 'z_at_entry',
    'rvol_at_entry', 'std_at_entry',
]
# close_type values:
#   'partial' -- TP1 hit, 50% of position closed, trade remains open
#   'final'   -- TP2 / SL / TSTOP, position fully closed
# For win rate and avg win/loss calculations use only 'final' rows.

EQUITY_COLS = ['timestamp', 'equity', 'drawdown_pct', 'open_positions']


def init_files() -> None:
    """Create CSV files with headers if they do not exist yet."""
    if not os.path.exists(TRADES_FILE):
        with open(TRADES_FILE, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=TRADE_COLS).writeheader()
    if not os.path.exists(EQUITY_FILE):
        with open(EQUITY_FILE, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=EQUITY_COLS).writeheader()


def log_trade(record: dict) -> None:
    """Append one trade record to the trades CSV file."""
    with open(TRADES_FILE, 'a', newline='') as f:
        csv.DictWriter(f, fieldnames=TRADE_COLS).writerow(record)


def log_equity(equity: float, drawdown: float, open_positions: int) -> None:
    """Append one equity snapshot to the equity curve CSV file."""
    with open(EQUITY_FILE, 'a', newline='') as f:
        csv.DictWriter(f, fieldnames=EQUITY_COLS).writerow({
            'timestamp': utcnow_str(),
            'equity': round(equity, 2),
            'drawdown_pct': round(drawdown, 3),
            'open_positions': open_positions,
        })


def load_trades(final_only: bool = False) -> pd.DataFrame:
    """
    Load trades from CSV.

    final_only=True  -- only fully closed trades (TP2/SL/TSTOP). Use for WR and avg win/loss.
    final_only=False -- all records including partial TP1 closes. Use for total PnL.
    """
    if not os.path.exists(TRADES_FILE):
        return pd.DataFrame(columns=TRADE_COLS)
    df = pd.read_csv(TRADES_FILE)
    if df.empty:
        return df
    df['pnl_pct'] = pd.to_numeric(df['pnl_pct'], errors='coerce')
    df['pnl_usdt'] = pd.to_numeric(df['pnl_usdt'], errors='coerce')
    if final_only and 'close_type' in df.columns:
        df = df[df['close_type'] == 'final']
    return df


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# INDICATORS
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate rolling 24h VWAP, standard deviation, Z-Score, and RVOL.

    This is an exact match of the indicator logic used in WFO to ensure
    live signals are consistent with backtested ones.
    """
    df = df.copy()
    df['tp'] = (df['high'] + df['low'] + df['close']) / 3
    df['tp_vol'] = df['tp'] * df['volume']
    df['tp_sq'] = (df['tp'] ** 2) * df['volume']

    roll_vol = df['volume'].rolling(BARS_24H, min_periods=1).sum()
    roll_tp_vol = df['tp_vol'].rolling(BARS_24H, min_periods=1).sum()
    roll_tp_sq = df['tp_sq'].rolling(BARS_24H, min_periods=1).sum()

    vwap = roll_tp_vol / roll_vol
    std = np.sqrt(((roll_tp_sq / roll_vol) - vwap ** 2).clip(lower=0))

    df['vwap'] = vwap
    df['std'] = std
    df['z'] = (df['close'] - vwap) / std.replace(0, np.nan)
    df['rvol'] = df['volume'] / df['volume'].rolling(BARS_24H, min_periods=1).mean()

    return df


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# PnL CALCULATION
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def calc_pnl(
    entry: float,
    exit_price: float,
    direction: int,
    qty_frac: float,
    position_size: float = 1.0,
) -> tuple:
    """
    Calculate PnL for a trade close.

    qty_frac      -- fraction of the position being closed (1.0 or 0.5 after TP1).
    position_size -- 'size' from coin config (0.2-1.0), scales the USDT result.

    pnl_pct  is calculated from the full slot (independent of size, for cross-coin comparison).
    pnl_usdt accounts for size, reflecting the actual dollar impact on the portfolio.
    """
    if direction == 1:
        raw = (exit_price - entry) / entry
    else:
        raw = (entry - exit_price) / entry

    pnl_pct = (raw * LEVERAGE - COMMISSION * 2 * LEVERAGE) * 100 * qty_frac
    base_alloc = INITIAL_CAPITAL / len(PORTFOLIO)
    pnl_usdt = pnl_pct / 100 * base_alloc * position_size

    return round(pnl_pct, 3), round(pnl_usdt, 2)


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# DASHBOARD
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def print_header() -> None:
    """Print the top bar with current timestamp."""
    print(f"\n{'─' * 74}")
    print(f"  Z-SCORE PAPER BOT  |  {local_now_str()}  |  Bybit {TIMEFRAME}")
    print(f"{'─' * 74}")


def print_positions(state: dict) -> None:
    """Print a table of currently open positions and coins on cooldown."""
    print(f"\n  OPEN POSITIONS  [{count_open(state)}/{MAX_OPEN_POSITIONS}]")
    print(f"  {'─' * 70}")
    shown = False
    for sym, pos in state.items():
        if pos['in_position'] != 0:
            shown = True
            direction_label = '[LONG] ' if pos['in_position'] == 1 else '[SHORT]'
            half_note = ' [TP1->BE]' if pos['half_done'] else ''
            print(
                f"  {sym:<14} {direction_label}  "
                f"Entry:{pos['entry_price']:.5g}  "
                f"SL:{pos['sl_price']:.5g}  "
                f"Bars:{pos['bars_held']}{half_note}"
            )
        elif pos['cooldown'] > 0:
            print(f"  {sym:<14} [cooldown] {pos['cooldown']} bars")
    if not shown:
        print("  -- no open positions --")


def print_stats(trades_df: pd.DataFrame) -> None:
    """
    Print session performance statistics.

    Total PnL uses all records (partial + final).
    Win rate and avg win/loss use only 'final' records to avoid
    inflating WR by counting TP1 partial closes separately.
    """
    print("\n  SESSION STATS")
    print("  {'─' * 70}")
    if trades_df.empty:
        print("  -- no trades yet --")
        return

    # Final trades only for WR / avg win / avg loss
    if 'close_type' in trades_df.columns:
        final = trades_df[trades_df['close_type'] == 'final']
    else:
        final = trades_df

    total_trades = len(final)
    win_count = (final['pnl_pct'] > 0).sum()
    loss_count = total_trades - win_count
    win_rate = win_count / total_trades * 100 if total_trades > 0 else 0

    # Total PnL as % of full capital (using pnl_usdt to avoid slot-size distortion)
    total_pnl_usdt = trades_df['pnl_usdt'].sum()
    total_pnl_pct = total_pnl_usdt / INITIAL_CAPITAL * 100

    avg_win = final.loc[final['pnl_pct'] > 0, 'pnl_pct'].mean() if win_count > 0 else 0
    avg_loss = final.loc[final['pnl_pct'] <= 0, 'pnl_pct'].mean() if loss_count > 0 else 0
    rr_str = f"{abs(avg_win / avg_loss):.2f}" if avg_loss != 0 else "n/a"

    equity_curve = INITIAL_CAPITAL + trades_df['pnl_usdt'].cumsum()
    max_drawdown = ((equity_curve - equity_curve.cummax()) / equity_curve.cummax() * 100).min()

    pnl_sign = '[+]' if total_pnl_pct > 0 else '[-]'
    print(f"  Trades:{total_trades}  Wins:{win_count}  Losses:{loss_count}  WR:{win_rate:.1f}%")
    print(f"  Avg W:{avg_win:+.2f}%  Avg L:{avg_loss:+.2f}%  R:R={rr_str}")
    print(f"  Total: {pnl_sign} {total_pnl_pct:+.2f}%  /  {total_pnl_usdt:+.2f} USDT")
    print(f"  MDD:   {max_drawdown:.2f}%   Equity: {INITIAL_CAPITAL + total_pnl_usdt:.2f} USDT")

    print(f"\n  {'Coin':<10} {'N':>3} {'WR':>6} {'PnL%':>8} {'USDT':>9}  Exits")
    print(f"  {'─' * 70}")

    for sym in PORTFOLIO:
        coin_label = sym.split('/')[0]
        coin_df = trades_df[trades_df['symbol'] == coin_label]
        if coin_df.empty:
            print(f"  {coin_label:<10}  --")
            continue
        n = len(coin_df)
        wins = (coin_df['pnl_pct'] > 0).sum()
        exit_reasons = ' '.join(
            f"{k}:{v}" for k, v in coin_df['reason'].value_counts().items()
        )
        sign = '[+]' if coin_df['pnl_pct'].sum() > 0 else '[-]'
        print(
            f"  {coin_label:<10} {n:>3} {wins / n * 100:>5.0f}% "
            f"{coin_df['pnl_pct'].sum():>+7.2f}% "
            f"{coin_df['pnl_usdt'].sum():>+8.2f}  {sign} {exit_reasons}"
        )


def print_last_trades(trades_df: pd.DataFrame, n: int = 5) -> None:
    """Print the last n trades from the trade log."""
    if trades_df.empty:
        return
    print(f"\n  LAST {n} TRADES")
    print(f"  {'─' * 70}")
    for _, row in trades_df.tail(n).iterrows():
        sign = '[+]' if row['pnl_pct'] > 0 else '[-]'
        print(
            f"  {sign} {row['symbol']:<8} {row['direction']:<6} {row['reason']:<8} "
            f"PnL:{row['pnl_pct']:>+7.2f}% ({row['pnl_usdt']:>+7.2f} USDT) "
            f"Bars:{int(row['bars_held']):<4} {str(row['time_close'])[:16]}"
        )


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# RISK GUARDS
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def daily_pnl_pct(trades_df: pd.DataFrame) -> float:
    """
    Calculate today's PnL as % of INITIAL_CAPITAL (UTC day).

    Uses pnl_usdt instead of summing pnl_pct values to get the real
    equity impact. Summing pnl_pct would understate losses since each
    pnl_pct is relative to one coin slot, not the whole portfolio.
    """
    if trades_df.empty:
        return 0.0
    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    date_mask = trades_df['time_close'].astype(str).str.startswith(today)
    if 'close_type' in trades_df.columns:
        date_mask = date_mask & (trades_df['close_type'] == 'final')
    pnl_usdt = float(trades_df.loc[date_mask, 'pnl_usdt'].sum())
    return pnl_usdt / INITIAL_CAPITAL * 100


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# TRADE CLOSE LOGGER
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def _log_close(
    pos: dict,
    ts_str: str,
    sym_short: str,
    direction: str,
    exit_price: float,
    reason: str,
    pnl_pct: float,
    pnl_usdt: float,
    bars: int,
    close_type: str = 'final',
) -> None:
    """
    Write one trade record to the CSV log.

    close_type='partial' for TP1 (half close), 'final' for full close.
    """
    log_trade({
        'time_open': pos['entry_time'],
        'time_close': ts_str,
        'symbol': sym_short,
        'direction': direction,
        'entry': pos['entry_price'],
        'exit': exit_price,
        'sl': pos['sl_price'],
        'tp1': pos['tp1_price'],
        'tp2': pos['tp2_price'],
        'bars_held': bars,
        'reason': reason,
        'close_type': close_type,
        'pnl_pct': pnl_pct,
        'pnl_usdt': pnl_usdt,
        'vwap_at_entry': pos['entry_vwap'],
        'z_at_entry': pos['z_at_entry'],
        'rvol_at_entry': pos.get('rvol_at_entry', 0.0),
        'std_at_entry': pos.get('std_at_entry', 0.0),
    })


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# MAIN CYCLE
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def run_cycle(state: dict) -> dict:
    """
    Run one full cycle: check daily loss guard, then process each coin.

    For each coin:
    1. Fetch the latest bars and calculate indicators.
    2. Manage the open position if one exists (TP1, TP2, SL, time stop).
    3. Look for a new entry signal if the coin is flat and not on cooldown.

    Signal uses prev and prev2 candles (no lookahead).
    Execution price is the open of the last (most recent closed) candle.
    """
    trades_today = load_trades()
    dpnl = daily_pnl_pct(trades_today)
    if dpnl < MAX_DAILY_LOSS_PCT:
        print(
            f"  [STOP] Daily loss limit: {dpnl:.2f}% < {MAX_DAILY_LOSS_PCT}% "
            f"-- new entries blocked until UTC 00:00"
        )
        daily_blocked = True
    else:
        daily_blocked = False

    max_capital = MAX_OPEN_POSITIONS  # total size slots allowed at once

    for symbol, cfg in PORTFOLIO.items():
        sym_short = symbol.split('/')[0]
        try:
            raw = EXCHANGE.fetch_ohlcv(symbol, TIMEFRAME, limit=BARS_NEEDED)
            df = pd.DataFrame(raw, columns=['ts', 'open', 'high', 'low', 'close', 'volume'])
            df = df.iloc[:-1].copy()  # drop the unclosed current candle
            df = calc_indicators(df)

            # Three most recent closed candles:
            # last  = bar N   (execution: entry/exit at open of this bar)
            # prev  = bar N-1 (signal bar: Z and RVOL values used for signal)
            # prev2 = bar N-2 (previous Z for crossover detection)
            last = df.iloc[-1]
            prev = df.iloc[-2]
            prev2 = df.iloc[-3]

            # All signal data comes from prev/prev2 only (no lookahead)
            z_signal = prev['z']
            z_prev2 = prev2['z']
            rvol = prev['rvol']
            vwap = prev['vwap']
            std = prev['std']

            # Execution prices from the last bar open/high/low/close
            open_price = last['open']
            high_price = last['high']
            low_price = last['low']
            close_price = last['close']
            ts_str = datetime.fromtimestamp(
                last['ts'] / 1000, tz=timezone.utc,
            ).strftime('%Y-%m-%d %H:%M')

            # Time-of-day filter
            if USE_TIME_FILTER:
                current_hour = datetime.now(timezone.utc).hour
                if current_hour in SKIP_HOURS_UTC:
                    continue

            pos = state[symbol]
            z_thresh = cfg['Z']
            rvol_thresh = cfg['RVOL']
            stop_buf = cfg['Buf']
            time_stop_bars = cfg['TStop'] * 12
            mode = cfg['mode']
            size = cfg['size']

            # Cooldown countdown
            if pos['cooldown'] > 0:
                pos['cooldown'] -= 1

            # Position management
            if pos['in_position'] != 0:
                pos['bars_held'] += 1
                direction = pos['in_position']
                is_closed = False
                exit_reason = ''
                exit_price = 0.0

                # TP1: partial close (50%), move stop to breakeven
                if direction == 1 and not pos['half_done'] and high_price >= pos['tp1_price']:
                    fill = pos['tp1_price'] * (1 - SLIPPAGE)
                    pct, usd = calc_pnl(pos['entry_price'], fill, 1, 0.5, size)
                    _log_close(pos, ts_str, sym_short, 'LONG', fill, 'TP1', pct, usd, pos['bars_held'], close_type='partial')
                    print(f"  [TP1] [{sym_short}] LONG @ {fill:.5g} | PnL:{pct:+.2f}% | SL->BE")
                    send_demo_order(symbol, 'sell', DEMO_QTY * cfg['size'] * 0.5)
                    pos['sl_price'] = pos['entry_price']
                    pos['qty_frac'] = 0.5
                    pos['half_done'] = True

                elif direction == -1 and not pos['half_done'] and low_price <= pos['tp1_price']:
                    fill = pos['tp1_price'] * (1 + SLIPPAGE)
                    pct, usd = calc_pnl(pos['entry_price'], fill, -1, 0.5, size)
                    _log_close(pos, ts_str, sym_short, 'SHORT', fill, 'TP1', pct, usd, pos['bars_held'], close_type='partial')
                    print(f"  [TP1] [{sym_short}] SHORT @ {fill:.5g} | PnL:{pct:+.2f}% | SL->BE")
                    send_demo_order(symbol, 'buy', DEMO_QTY * cfg['size'] * 0.5)
                    pos['sl_price'] = pos['entry_price']
                    pos['qty_frac'] = 0.5
                    pos['half_done'] = True

                # Full close: SL, TP2, or time stop
                if direction == 1:
                    if low_price <= pos['sl_price']:
                        exit_reason = 'SL/BE' if pos['half_done'] else 'SL'
                        exit_price = pos['sl_price'] * (1 - SLIPPAGE)
                        is_closed = True
                    elif high_price >= pos['tp2_price']:
                        exit_reason = 'TP2'
                        exit_price = pos['tp2_price'] * (1 - SLIPPAGE)
                        is_closed = True
                    elif pos['bars_held'] >= time_stop_bars:
                        exit_reason = 'TSTOP'
                        exit_price = close_price
                        is_closed = True
                else:
                    if high_price >= pos['sl_price']:
                        exit_reason = 'SL/BE' if pos['half_done'] else 'SL'
                        exit_price = pos['sl_price'] * (1 + SLIPPAGE)
                        is_closed = True
                    elif low_price <= pos['tp2_price']:
                        exit_reason = 'TP2'
                        exit_price = pos['tp2_price'] * (1 + SLIPPAGE)
                        is_closed = True
                    elif pos['bars_held'] >= time_stop_bars:
                        exit_reason = 'TSTOP'
                        exit_price = close_price
                        is_closed = True

                if is_closed:
                    dir_label = 'LONG' if direction == 1 else 'SHORT'
                    pct, usd = calc_pnl(pos['entry_price'], exit_price, direction, pos['qty_frac'], size)
                    _log_close(pos, ts_str, sym_short, dir_label, exit_price, exit_reason, pct, usd, pos['bars_held'])
                    sign = '[+]' if pct > 0 else '[-]'
                    print(
                        f"  {sign} [{sym_short}] CLOSE {dir_label} | {exit_reason} @ {exit_price:.5g} | "
                        f"PnL:{pct:+.2f}% ({usd:+.2f} USDT) | Bars:{pos['bars_held']}"
                    )
                    close_side = 'sell' if direction == 1 else 'buy'
                    send_demo_order(symbol, close_side, DEMO_QTY * cfg['size'] * pos['qty_frac'])
                    state[symbol] = empty_pos()
                    state[symbol]['cooldown'] = COOLDOWN_BARS

            # Entry search
            elif pos['cooldown'] == 0 and not daily_blocked:
                if rvol < rvol_thresh or std == 0 or std != std:
                    continue
                if capital_used(state) + cfg['size'] > max_capital:
                    continue

                # LONG: Z-Score crossed back above -threshold on prev bar
                if mode in ('LONG', 'BOTH') and z_prev2 < -z_thresh and z_signal >= -z_thresh:
                    entry = open_price * (1 + SLIPPAGE)
                    tp1 = vwap - 1.0 * std
                    tp2 = vwap
                    sl = vwap - (z_thresh + stop_buf) * std
                    if tp1 <= entry:
                        tp1 = entry + 0.3 * std
                    if tp2 <= tp1:
                        tp2 = tp1 + 0.5 * std
                    if sl >= entry:
                        sl = entry - 0.3 * std
                    state[symbol].update({
                        'in_position': 1,
                        'entry_price': round(entry, 8),
                        'sl_price': round(sl, 8),
                        'tp1_price': round(tp1, 8),
                        'tp2_price': round(tp2, 8),
                        'bars_held': 0,
                        'qty_frac': 1.0,
                        'half_done': False,
                        'cooldown': 0,
                        'entry_time': ts_str,
                        'entry_vwap': round(vwap, 8),
                        'z_at_entry': round(z_signal, 3),
                        'rvol_at_entry': round(rvol, 3),
                        'std_at_entry': round(std, 8),
                    })
                    print(
                        f"  [LONG]  [{sym_short}] OPEN @ {entry:.5g} | "
                        f"Z={z_signal:.2f} RVOL={rvol:.1f} | "
                        f"SL={sl:.5g} TP1={tp1:.5g} TP2={tp2:.5g}"
                    )
                    send_demo_order(symbol, 'buy', DEMO_QTY * cfg['size'])

                # SHORT: Z-Score crossed back below +threshold on prev bar
                elif mode in ('SHORT', 'BOTH') and z_prev2 > z_thresh and z_signal <= z_thresh:
                    entry = open_price * (1 - SLIPPAGE)
                    tp1 = vwap + 1.0 * std
                    tp2 = vwap
                    sl = vwap + (z_thresh + stop_buf) * std
                    if tp1 >= entry:
                        tp1 = entry - 0.3 * std
                    if tp2 >= tp1:
                        tp2 = tp1 - 0.5 * std
                    if sl <= entry:
                        sl = entry + 0.3 * std
                    state[symbol].update({
                        'in_position': -1,
                        'entry_price': round(entry, 8),
                        'sl_price': round(sl, 8),
                        'tp1_price': round(tp1, 8),
                        'tp2_price': round(tp2, 8),
                        'bars_held': 0,
                        'qty_frac': 1.0,
                        'half_done': False,
                        'cooldown': 0,
                        'entry_time': ts_str,
                        'entry_vwap': round(vwap, 8),
                        'z_at_entry': round(z_signal, 3),
                        'rvol_at_entry': round(rvol, 3),
                        'std_at_entry': round(std, 8),
                    })
                    print(
                        f"  [SHORT] [{sym_short}] OPEN @ {entry:.5g} | "
                        f"Z={z_signal:.2f} RVOL={rvol:.1f} | "
                        f"SL={sl:.5g} TP1={tp1:.5g} TP2={tp2:.5g}"
                    )
                    send_demo_order(symbol, 'sell', DEMO_QTY * cfg['size'])

        except ccxt.NetworkError as e:
            print(f"  [!] [{sym_short}] Network error: {e}")
        except ccxt.ExchangeError as e:
            print(f"  [!] [{sym_short}] Exchange error: {e}")
        except Exception as e:
            print(f"  [!] [{sym_short}] Error: {e}")

    return state


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# MAIN LOOP
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def main() -> None:
    """
    Initialize files and state, then run the main loop.

    Waits until the next 5-minute bar close, then runs one cycle.
    Adds 5 seconds buffer after bar close to account for API latency.
    Saves state and logs equity after every cycle.
    """
    init_files()
    init_demo_exchange()
    state = load_state()
    peak_equity = INITIAL_CAPITAL

    print_header()
    print(f"\n  Capital    : {INITIAL_CAPITAL:,} USDT  |  Leverage: {LEVERAGE}x")
    print(f"  Commission : {COMMISSION * 100:.2f}%  |  Slippage: {SLIPPAGE * 100:.2f}%")
    print(f"  Max pos.   : {MAX_OPEN_POSITIONS}  |  Cooldown: {COOLDOWN_BARS} bars (~{COOLDOWN_BARS * 5 // 60}h)")
    print("\n  Portfolio:")
    for sym, cfg in PORTFOLIO.items():
        coin_label = sym.split('/')[0]
        print(
            f"    {coin_label:<8} {cfg['mode']:<5} size={cfg['size']:.0%}  "
            f"Z={cfg['Z']} RVOL={cfg['RVOL']} TStop={cfg['TStop']}h Buf={cfg['Buf']}"
        )
    print("\n  Waiting for the next 5-minute bar close...\n")

    while True:
        now = datetime.now()
        secs_in_period = (now.minute * 60 + now.second) % 300
        sleep_secs = 300 - secs_in_period
        print(f"  Next cycle in {sleep_secs}s...", end='\r')
        time.sleep(sleep_secs + 5)  # +5s buffer for bar formation and API latency

        print_header()
        state = run_cycle(state)
        save_state(state)

        trades_df = load_trades()
        cur_equity = INITIAL_CAPITAL + (trades_df['pnl_usdt'].sum() if not trades_df.empty else 0)
        peak_equity = max(peak_equity, cur_equity)
        drawdown = (cur_equity - peak_equity) / peak_equity * 100
        log_equity(cur_equity, drawdown, count_open(state))

        print_positions(state)
        print_stats(trades_df)
        print_last_trades(trades_df)
        print(f"\n{'─' * 74}\n")


if __name__ == '__main__':
    main()
