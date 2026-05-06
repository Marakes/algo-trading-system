import os
import time

import pandas as pd
import numpy as np
import ccxt
from joblib import Parallel, delayed

# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# SETTINGS
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

# TIMEFRAMES = ['1m', '5m', '15m', '1h']
TIMEFRAMES = ['5m']
SINCE_DATE = '2023-01-01T00:00:00Z'

SYMBOLS = [
    'CRV/USDT', 'AAVE/USDT', 'DOGE/USDT',
    'LTC/USDT', 'TON/USDT', 'SUI/USDT',
]

DIR_MAP = {
    '1m': '../data/1m',
    '5m': '../data/5m',
    '15m': '../data/15m',
    '1h': '../data/1h',
}

N_JOBS = 4

# Days of history needed to calculate indicators without NaN at the start.
# 90 days for flat detection + 92 days for quarterly VWAP + 5 days buffer.
HISTORY_CONTEXT_DAYS = 187


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# INDICATORS
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    """
    Apply Wilder's smoothing to a series.

    It's like EMA but uses alpha = 1 / period.
    Used inside ATR and ADX calculations.
    """
    return series.ewm(alpha=1 / period, adjust=False).mean()


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Average True Range (ATR).

    True Range is the biggest of three values:
    - current High minus current Low
    - current High minus previous Close (absolute)
    - current Low minus previous Close (absolute)

    ATR is a smoothed average of True Range over the given period.
    """
    true_range = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift()).abs(),
        (df['Low'] - df['Close'].shift()).abs(),
    ], axis=1).max(axis=1)

    return wilder_smooth(true_range, period)


def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Average Directional Index (ADX).

    ADX measures trend strength (not direction).
    Values above 25 usually mean a strong trend is present.
    """
    up_move = df['High'] - df['High'].shift(1)
    down_move = df['Low'].shift(1) - df['Low']

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    atr = calc_atr(df, period)
    plus_di = 100 * wilder_smooth(plus_dm, period) / atr
    minus_di = 100 * wilder_smooth(minus_dm, period) / atr

    di_sum = plus_di + minus_di
    dx = 100 * (plus_di - minus_di).abs() / di_sum.where(di_sum > 1e-10, np.nan)

    return wilder_smooth(dx.fillna(0), period)


def calc_rolling_cvd(df: pd.DataFrame, window: int) -> pd.Series:
    """
    Calculate rolling Cumulative Volume Delta (CVD).

    CVD estimates buying vs selling pressure from candle data.
    If close is near the candle high -> most volume was buying.
    If close is near the candle low -> most volume was selling.
    The result is a rolling sum of signed volume over the given window.
    """
    hl_range = (df['High'] - df['Low']).replace(0, np.nan)
    bull_ratio = ((df['Close'] - df['Low']) / hl_range).fillna(0.5)
    delta = df['Volume'] * (2 * bull_ratio - 1)

    return delta.rolling(window=window, min_periods=1).sum()


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# DOWNLOAD OHLCV
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def fetch_ohlcv(exchange, symbol: str, timeframe: str, since_ms: int) -> pd.DataFrame:
    """
    Download all OHLCV candles from the exchange for a given symbol.

    Fetches candles in batches of 1000 starting from since_ms
    (Unix timestamp in milliseconds). Stops when we reach current time.

    Retries up to 3 times per request on API errors.
    Stops completely if there are more than 10 total errors.

    Returns empty DataFrame if no data was received.
    """
    tf_ms = {'1m': 60_000, '5m': 300_000, '15m': 900_000, '1h': 3_600_000}[timeframe]
    all_candles = []
    since = since_ms
    retries = 0
    total_errors = 0

    while True:
        try:
            candles = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
            retries = 0
        except Exception as e:
            retries += 1
            total_errors += 1
            if retries > 3 or total_errors > 10:
                print(f"\n [{symbol}] Fatal API error: {e}. Skipping coin.")
                break
            time.sleep(2)
            continue

        if not candles:
            break

        all_candles += candles
        last_ts = candles[-1][0]
        since = last_ts + 1

        # Stop when the last candle is close to the current time
        if exchange.milliseconds() - last_ts < tf_ms * 2:
            break

        time.sleep(0.3)

    if not all_candles:
        return pd.DataFrame()

    df = pd.DataFrame(all_candles, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)

    # keep='last' updates the last unclosed candle from the previous run
    df = df[~df.index.duplicated(keep='last')]

    return df


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# CALCULATE ALL INDICATORS
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def enrich_df(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """
    Add all indicators and VWAP-based features to the OHLCV DataFrame.

    Calculated features:
    - Weekly, Monthly, Quarterly VWAP
    - Weekly VWAP standard deviation bands (±3σ)
    - Rolling 24h VWAP with Value Area High/Low (VAH/VAL)
    - Flat market detector based on VWAP channel width
    - ATR (14), ADX (14)
    - Relative Volume (RVOL) and rolling CVD for 24h window

    Intermediate calculation columns are dropped before returning.
    """
    tf_minutes = {'1m': 1, '5m': 5, '15m': 15, '1h': 60}[timeframe]
    bars_per_day = (24 * 60) // tf_minutes

    # Intermediate columns for VWAP calculation
    df['Typical_Price'] = (df['High'] + df['Low'] + df['Close']) / 3
    df['TP_Volume'] = df['Typical_Price'] * df['Volume']
    df['TP_Sq_Volume'] = (df['Typical_Price'] ** 2) * df['Volume']

    # Weekly VWAP and standard deviation bands
    weekly_group = df.groupby(pd.Grouper(freq='W-MON'))
    df['Cum_TP_Vol_W'] = weekly_group['TP_Volume'].cumsum()
    df['Cum_Vol_W'] = weekly_group['Volume'].cumsum()
    df['VWAP_Weekly'] = df['Cum_TP_Vol_W'] / df['Cum_Vol_W']

    df['Sq_Dist_W'] = df['Volume'] * (df['Typical_Price'] - df['VWAP_Weekly']) ** 2
    df['VWAP_StDev_W'] = np.sqrt(
        (df.groupby(pd.Grouper(freq='W-MON'))['Sq_Dist_W'].cumsum() / df['Cum_Vol_W']).clip(lower=0)
    )
    df['VWAP_Upper_3'] = df['VWAP_Weekly'] + 3 * df['VWAP_StDev_W']
    df['VWAP_Lower_3'] = df['VWAP_Weekly'] - 3 * df['VWAP_StDev_W']

    # Monthly and Quarterly VWAP
    monthly_group = df.groupby(pd.Grouper(freq='MS'))
    df['VWAP_Monthly'] = monthly_group['TP_Volume'].cumsum() / monthly_group['Volume'].cumsum()

    quarterly_group = df.groupby(pd.Grouper(freq='QS'))
    df['VWAP_Quarterly'] = quarterly_group['TP_Volume'].cumsum() / quarterly_group['Volume'].cumsum()

    # Rolling 24h VWAP with Value Area
    roll_volume = df['Volume'].rolling(bars_per_day, min_periods=1).sum()
    roll_tp_vol = df['TP_Volume'].rolling(bars_per_day, min_periods=1).sum()
    roll_tp_sq = df['TP_Sq_Volume'].rolling(bars_per_day, min_periods=1).sum()

    df['Rolling_VWAP_24h'] = roll_tp_vol / roll_volume
    variance = (roll_tp_sq / roll_volume) - df['Rolling_VWAP_24h'] ** 2
    df['Rolling_SD_24h'] = np.sqrt(variance.clip(lower=0))

    df['VAL'] = df['Rolling_VWAP_24h'] - 1.2 * df['Rolling_SD_24h']
    df['VAH'] = df['Rolling_VWAP_24h'] + 1.2 * df['Rolling_SD_24h']

    # Flat market detection
    # Channel width in % shows how wide the VWAP bands are relative to price.
    # If it's below the 90-day median -> market is likely in a low-volatility flat range.
    df['Channel_Width_pct'] = (df['VWAP_Upper_3'] - df['VWAP_Lower_3']) / df['Close'] * 100

    bars_90d = (90 * 24 * 60) // tf_minutes
    df['Flat_Threshold'] = df['Channel_Width_pct'].rolling(bars_90d, min_periods=bars_per_day).median()
    df['Is_Flat'] = df['Channel_Width_pct'] < df['Flat_Threshold']

    # Trend and volume indicators
    df['ATR_14'] = calc_atr(df, 14)
    df['ADX_14'] = calc_adx(df, 14)
    df['RVOL_24h'] = df['Volume'] / df['Volume'].rolling(bars_per_day, min_periods=1).mean()
    df['CVD_24h'] = calc_rolling_cvd(df, bars_per_day)

    # Drop intermediate columns we no longer need
    df.drop(columns=[
        'Typical_Price', 'TP_Volume', 'TP_Sq_Volume',
        'Cum_TP_Vol_W', 'Cum_Vol_W', 'Sq_Dist_W',
    ], inplace=True, errors='ignore')

    return df


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# WORKER FOR PARALLEL DOWNLOAD
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

def process_symbol(symbol: str, timeframe: str, global_since_ms: int, data_dir: str) -> str:
    """
    Download and update OHLCV data with indicators for one symbol.

    If a CSV already exists, only new candles are fetched from the exchange.
    Indicators are then recalculated for the tail (new data + enough history context).
    The result is saved back to the same CSV file.

    Returns a status string with the result.
    """
    exchange = ccxt.bybit({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
    coin = symbol.split('/')[0].lower()
    csv_path = os.path.join(data_dir, f"{coin}_vwap_multi.csv")

    since_ms = global_since_ms
    existing_df = None

    # Try to load existing data and continue from the last saved candle
    if os.path.exists(csv_path):
        try:
            existing_df = pd.read_csv(csv_path, index_col='timestamp', parse_dates=True)
            if not existing_df.empty:
                last_saved_dt = existing_df.index[-1]
                since_ms = int(last_saved_dt.timestamp() * 1000) + 1
                print(f"[{coin.upper()}] Found existing data. Fetching from {last_saved_dt}...", flush=True)
        except Exception as e:
            print(f"[{coin.upper()}] Failed to read CSV ({e}). Downloading from scratch...", flush=True)
            existing_df = None

    if existing_df is None:
        print(f"[{coin.upper()}] Downloading from scratch...", flush=True)

    new_df = fetch_ohlcv(exchange, symbol, timeframe, since_ms)

    if new_df.empty and existing_df is not None:
        return f"[{coin.upper()}] Already up to date."
    elif new_df.empty:
        return f"[{coin.upper()}] No OHLCV data from exchange."

    raw_cols = ['Open', 'High', 'Low', 'Close', 'Volume']

    if existing_df is not None:
        # Merge old and new raw candles
        full_raw_df = pd.concat([existing_df[raw_cols], new_df[raw_cols]])
        full_raw_df = full_raw_df[~full_raw_df.index.duplicated(keep='last')]

        tf_minutes = {'1m': 1, '5m': 5, '15m': 15, '1h': 60}[timeframe]
        bars_per_hour = 60 // tf_minutes
        history_bars = HISTORY_CONTEXT_DAYS * 24 * bars_per_hour

        # Recalculate indicators only for the tail: new candles + enough history context
        lookback = len(new_df) + history_bars

        if len(full_raw_df) > lookback:
            tail_df = full_raw_df.iloc[-lookback:].copy()
            tail_enriched = enrich_df(tail_df, timeframe).dropna()

            # Start from the full dataset (existing + new raw candles)
            full_df = pd.concat([existing_df, new_df[raw_cols]])
            full_df = full_df[~full_df.index.duplicated(keep='last')]

            # Make sure all indicator columns exist before writing
            for col in tail_enriched.columns:
                if col not in full_df.columns:
                    full_df[col] = np.nan

            # Update only the recalculated rows, leave the rest untouched
            update_idx = tail_enriched.index
            full_df.loc[update_idx, tail_enriched.columns] = tail_enriched.loc[update_idx]

        else:
            # Not enough history yet — recalculate everything from scratch
            full_df = enrich_df(full_raw_df, timeframe).dropna()
    else:
        full_df = enrich_df(new_df, timeframe).dropna()

    full_df.to_csv(csv_path)
    return f"[{coin.upper()}] Done! Total rows: {len(full_df)} (+{len(new_df)} new)"


# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# MAIN
# –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

if __name__ == '__main__':
    master_exchange = ccxt.bybit()
    global_since_ms = master_exchange.parse8601(SINCE_DATE)

    print(f"   Coins: {len(SYMBOLS)} | timeframes: {TIMEFRAMES}")
    print(f"   Start date: {SINCE_DATE}\n")

    for tf in TIMEFRAMES:
        data_dir = DIR_MAP[tf]
        os.makedirs(data_dir, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"  Timeframe: {tf} | Workers: {N_JOBS}")
        print(f"{'=' * 60}\n")

        results = Parallel(n_jobs=N_JOBS, backend='threading')(
            delayed(process_symbol)(sym, tf, global_since_ms, data_dir) for sym in SYMBOLS
        )

        for result in results:
            print(result)

    print("\n LOADER COMPLETE")
