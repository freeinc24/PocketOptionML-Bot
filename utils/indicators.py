"""
Technical indicators calculation utilities
"""
import pandas as pd
import numpy as np
import talib.abstract as ta
from typing import Dict, List, Optional, Tuple
from config import (
    SMA_PERIODS,
    MACD_FAST,
    MACD_SLOW,
    MACD_SIGNAL,
    RSI_PERIOD
)


def calculate_indicators(
    df: pd.DataFrame,
    sma_periods: List[int] = None,
    macd_fast: int = None,
    macd_slow: int = None,
    macd_signal: int = None,
    rsi_period: int = None
) -> pd.DataFrame:
    """
    Calculate all technical indicators for the DataFrame
    
    Args:
        df: DataFrame with OHLC data
        sma_periods: List of SMA periods to calculate
        macd_fast: MACD fast period
        macd_slow: MACD slow period
        macd_signal: MACD signal period
        rsi_period: RSI period
    
    Returns:
        DataFrame with all indicators added
    """
    if df.empty or len(df) < 50:
        return df
    
    # Use defaults from config if not provided
    sma_periods = sma_periods or SMA_PERIODS
    macd_fast = macd_fast or MACD_FAST
    macd_slow = macd_slow or MACD_SLOW
    macd_signal = macd_signal or MACD_SIGNAL
    rsi_period = rsi_period or RSI_PERIOD
    
    try:
        # Calculate SMAs
        for period in sma_periods:
            df[f'sma{period}'] = ta.SMA(df['close'], timeperiod=period)
        
        # Calculate MACD
        macd, macdsignal, macdhist = ta.MACD(
            df['close'],
            fastperiod=macd_fast,
            slowperiod=macd_slow,
            signalperiod=macd_signal
        )
        df['macd'] = macd
        df['macdsignal'] = macdsignal
        df['macdhist'] = macdhist
        
        # Calculate RSI
        df['rsi'] = ta.RSI(df['close'], timeperiod=rsi_period)
        
        # Calculate additional derived indicators
        if len(SMA_PERIODS) >= 2:
            df['sma_diff'] = df[f'sma{sma_periods[0]}'] - df[f'sma{sma_periods[1]}']
        
        df['macd_hist'] = df['macd'] - df['macdsignal']
        
        # Calculate price change
        df['price_change'] = df['close'].pct_change() * 100
        
        # Calculate volatility (ATR-like)
        df['high_low_range'] = df['high'] - df['low']
        df['volatility'] = df['high_low_range'].rolling(window=20).std()
        
        # Calculate momentum
        df['momentum'] = df['close'] - df['close'].shift(4)
        
        # Drop rows with NaN values in indicators
        indicator_cols = [
            col for col in df.columns 
            if col.startswith(('sma', 'macd', 'rsi', 'price_change', 'volatility', 'momentum'))
        ]
        df = df.dropna(subset=indicator_cols, how='any')
        
        return df
        
    except Exception as e:
        print(f"Error calculating indicators: {e}")
        return df


def calculate_features_for_ml(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Calculate features and target for ML model
    
    Args:
        df: DataFrame with OHLC and indicators
    
    Returns:
        Tuple of (features DataFrame, target Series)
    """
    if df.empty or len(df) < 50:
        return pd.DataFrame(), pd.Series()
    
    # Define features
    features = [
        'sma_diff',
        'macd_hist',
        'rsi',
        'macd',
        'macdsignal',
        'sma12',
        'sma26',
        'price_change',
        'volatility',
        'momentum'
    ]
    
    # Filter to only include available features
    available_features = [f for f in features if f in df.columns]
    
    if not available_features:
        return pd.DataFrame(), pd.Series()
    
    # Get features
    X = df[available_features].copy()
    
    # Calculate target: 1 if next close > current close, 0 otherwise
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
    y = df['target']
    
    # Drop rows with NaN
    X = X.dropna()
    y = y.loc[X.index]
    
    return X, y


def get_feature_importance_names() -> List[str]:
    """Get list of feature names for ML model"""
    return [
        'sma_diff',
        'macd_hist',
        'rsi',
        'macd',
        'macdsignal',
        'sma12',
        'sma26',
        'price_change',
        'volatility',
        'momentum'
    ]


def calculate_signal_strength(
    df: pd.DataFrame,
    pair: str,
    sma_periods: List[int] = None
) -> Dict[str, float]:
    """
    Calculate signal strength for each indicator
    
    Args:
        df: DataFrame with indicators
        pair: Trading pair name
        sma_periods: SMA periods used
    
    Returns:
        Dictionary with signal strengths
    """
    sma_periods = sma_periods or SMA_PERIODS
    
    if df.empty:
        return {}
    
    last = df.iloc[-1]
    
    signals = {}
    
    # SMA signal strength
    if len(sma_periods) >= 2:
        sma_fast = sma_periods[0]
        sma_slow = sma_periods[1]
        if f'sma{sma_fast}' in df.columns and f'sma{sma_slow}' in df.columns:
            sma_diff = last[f'sma{sma_fast}'] - last[f'sma{sma_slow}']
            sma_range = last[f'sma{sma_slow}'] * 0.01  # 1% of slow SMA
            signals['sma_strength'] = min(max(sma_diff / sma_range, -1), 1)
    
    # MACD signal strength
    if 'macd' in df.columns and 'macdsignal' in df.columns:
        macd_diff = last['macd'] - last['macdsignal']
        macd_range = last['macdsignal'] * 0.1  # 10% of signal line
        signals['macd_strength'] = min(max(macd_diff / macd_range, -1), 1)
    
    # RSI signal strength (0-100 -> -1 to 1)
    if 'rsi' in df.columns:
        signals['rsi_strength'] = (last['rsi'] - 50) / 50
    
    # Combined signal strength
    if signals:
        signals['combined_strength'] = np.mean(list(signals.values()))
    
    return signals


def generate_trade_signal(
    df: pd.DataFrame,
    ml_prediction: int = None,
    sma_periods: List[int] = None
) -> Optional[str]:
    """
    Generate trade signal based on technical indicators and ML prediction
    
    Args:
        df: DataFrame with indicators
        ml_prediction: ML model prediction (0 or 1)
        sma_periods: SMA periods used
    
    Returns:
        Trade signal ('call', 'put', or None)
    """
    sma_periods = sma_periods or SMA_PERIODS
    
    if df.empty:
        return None
    
    last = df.iloc[-1]
    
    # Check if we have required indicators
    required = [f'sma{sma_periods[0]}', f'sma{sma_periods[1]}', 'macd', 'macdsignal', 'rsi']
    if not all(col in df.columns for col in required):
        return None
    
    # Technical analysis signal
    ta_signal = None
    
    # SMA crossover
    sma_fast = sma_periods[0]
    sma_slow = sma_periods[1]
    sma_cross = last[f'sma{sma_fast}'] > last[f'sma{sma_slow}']
    
    # MACD crossover
    macd_cross = last['macd'] > last['macdsignal']
    
    # RSI in neutral zone
    rsi_neutral = 40 < last['rsi'] < 60
    
    # Bullish signal: SMA crossover up + MACD crossover up + RSI neutral
    if sma_cross and macd_cross and rsi_neutral:
        ta_signal = 'call'
    # Bearish signal: SMA crossover down + MACD crossover down + RSI neutral
    elif not sma_cross and not macd_cross and rsi_neutral:
        ta_signal = 'put'
    
    # If ML prediction is provided, combine with TA signal
    if ml_prediction is not None:
        if ta_signal == 'call' and ml_prediction == 1:
            return 'call'
        elif ta_signal == 'put' and ml_prediction == 0:
            return 'put'
        elif ml_prediction == 1 and rsi_neutral:
            return 'call'
        elif ml_prediction == 0 and rsi_neutral:
            return 'put'
    else:
        return ta_signal
    
    return None
