"""
Data validation utilities for candle data and dataframes
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
from datetime import datetime


def validate_candle(candle: Dict) -> bool:
    """
    Validate a single candle data dictionary
    
    Args:
        candle: Dictionary containing candle data
    
    Returns:
        True if candle is valid, False otherwise
    """
    if not isinstance(candle, dict):
        return False
    
    # Check required keys
    required_keys = ['time', 'open', 'high', 'low', 'close']
    if not all(key in candle for key in required_keys):
        return False
    
    # Check for None values
    if any(candle[key] is None for key in required_keys):
        return False
    
    # Check numeric values
    try:
        time_val = candle['time']
        open_val = float(candle['open'])
        high_val = float(candle['high'])
        low_val = float(candle['low'])
        close_val = float(candle['close'])
    except (ValueError, TypeError):
        return False
    
    # Check for valid prices
    if open_val <= 0 or high_val <= 0 or low_val <= 0 or close_val <= 0:
        return False
    
    # Check OHLC consistency
    if high_val < low_val:
        return False
    if open_val > high_val or open_val < low_val:
        return False
    if close_val > high_val or close_val < low_val:
        return False
    
    # Check timestamp is valid
    if isinstance(time_val, (int, float)):
        if time_val <= 0:
            return False
    elif isinstance(time_val, str):
        try:
            datetime.fromisoformat(time_val.replace('Z', '+00:00'))
        except ValueError:
            return False
    
    return True


def validate_candles(candles: List[Dict]) -> List[Dict]:
    """
    Validate a list of candles and filter out invalid ones
    
    Args:
        candles: List of candle dictionaries
    
    Returns:
        List of valid candles
    """
    if not isinstance(candles, list):
        return []
    
    return [c for c in candles if validate_candle(c)]


def validate_df(df: pd.DataFrame, required_columns: List[str] = None) -> bool:
    """
    Validate a pandas DataFrame for trading
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
    
    Returns:
        True if DataFrame is valid, False otherwise
    """
    if df is None or df.empty:
        return False
    
    if not isinstance(df, pd.DataFrame):
        return False
    
    # Check required columns
    if required_columns:
        if not all(col in df.columns for col in required_columns):
            return False
    
    # Check for NaN values in critical columns
    critical_cols = ['time', 'open', 'high', 'low', 'close']
    for col in critical_cols:
        if col in df.columns:
            if df[col].isna().any():
                return False
    
    # Check for valid prices
    for col in ['open', 'high', 'low', 'close']:
        if col in df.columns:
            if (df[col] <= 0).any():
                return False
    
    # Check for valid timestamps
    if 'time' in df.columns:
        try:
            pd.to_datetime(df['time'])
        except (ValueError, TypeError):
            return False
    
    # Check for sufficient data
    if len(df) < 10:
        return False
    
    return True


def clean_candle_data(candles: List[Dict]) -> pd.DataFrame:
    """
    Clean and convert candle data to a validated DataFrame
    
    Args:
        candles: List of candle dictionaries
    
    Returns:
        Cleaned DataFrame or empty DataFrame if invalid
    """
    # Validate and filter candles
    valid_candles = validate_candles(candles)
    
    if not valid_candles:
        return pd.DataFrame()
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame(valid_candles)
        
        # Ensure numeric columns
        numeric_cols = ['open', 'high', 'low', 'close']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col])
        
        # Convert timestamp
        if 'time' in df.columns:
            # Try to convert timestamp
            try:
                df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
            except (ValueError, TypeError):
                try:
                    df['time'] = pd.to_datetime(df['time'], utc=True)
                except (ValueError, TypeError):
                    df['time'] = pd.to_datetime(df['time'].astype(float), unit='s', utc=True)
        
        # Sort by time
        if 'time' in df.columns:
            df = df.sort_values('time').reset_index(drop=True)
        
        # Remove duplicates
        if 'time' in df.columns:
            df = df.drop_duplicates(subset=['time'], keep='last')
        
        # Remove future data
        if 'time' in df.columns:
            now = pd.Timestamp.now(tz='UTC')
            df = df[df['time'] < now]
        
        return df
        
    except Exception as e:
        print(f"Error cleaning candle data: {e}")
        return pd.DataFrame()


def ensure_ohlc(df: pd.DataFrame, time_col: str = 'time') -> pd.DataFrame:
    """
    Ensure DataFrame has proper OHLC structure
    
    Args:
        df: Input DataFrame
        time_col: Name of the time column
    
    Returns:
        DataFrame with proper OHLC structure
    """
    if df.empty:
        return df
    
    if time_col not in df.columns:
        return df
    
    # Set time as index
    df = df.set_index(time_col).sort_index()
    
    # Resample to ensure proper OHLC
    if 'close' in df.columns:
        ohlc_df = df['close'].resample(f'{PERIOD}s').ohlc()
        ohlc_df.columns = ['open', 'high', 'low', 'close']
        
        # Merge with original data
        df = ohlc_df.join(df.drop(columns=['open', 'high', 'low', 'close'], errors='ignore'))
        df = df.dropna(subset=['open', 'high', 'low', 'close'])
        df = df.reset_index()
        
        return df
    
    return df


# Import PERIOD from config for use in ensure_ohlc
from config import PERIOD
