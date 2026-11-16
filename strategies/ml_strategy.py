"""
ML-based trading strategy for PocketOption
Uses LogisticRegression with technical indicators
"""
import asyncio
import time
import joblib
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from collections import deque
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from config import (
    PERIOD, EXPIRATION, TRADE_AMOUNT, MIN_PAYOUT,
    CYCLE_TIME, MIN_HISTORY_LENGTH, MIN_DF_LENGTH,
    MODEL_FILE, MODEL_TRAIN_INTERVAL, MIN_TRAINING_SAMPLES,
    USE_SCALING, WATCHLIST_SIZE, MAX_TRADES_PER_CYCLE,
    SMA_PERIODS, MACD_FAST, MACD_SLOW, MACD_SIGNAL, RSI_PERIOD
)
from base_bot import BaseBot
from utils.logger import TradeLogger
from utils.data_validator import clean_candle_data, ensure_ohlc
from utils.indicators import (
    calculate_indicators,
    calculate_features_for_ml,
    generate_trade_signal,
    calculate_signal_strength,
    get_feature_importance_names
)


class MLStrategy(BaseBot):
    """
    ML-based trading strategy
    Uses LogisticRegression with SMA, MACD, RSI indicators
    """
    
    def __init__(self, ssid: str = None, demo: bool = None):
        """
        Initialize ML strategy
        
        Args:
            ssid: PocketOption session ID
            demo: Run in demo mode
        """
        super().__init__(ssid, demo)
        
        # ML Model
        self.clf = None
        self.scaler = None
        self.last_model_train_time = None
        self.model_accuracy = 0.0
        
        # Features
        self.feature_names = get_feature_importance_names()
        self.selected_features = [
            'sma_diff', 'macd_hist', 'rsi',
            'macd', 'macdsignal', 'sma12', 'sma26'
        ]
        
        # Load or initialize model
        self._load_or_init_model()
        
        self.logger.info("ML Strategy initialized")
    
    def _load_or_init_model(self):
        """Load saved model or initialize new one"""
        try:
            model_path = Path(MODEL_FILE)
            if model_path.exists():
                model_data = joblib.load(model_path)
                
                if isinstance(model_data, dict):
                    self.clf = model_data.get('model')
                    self.scaler = model_data.get('scaler')
                else:
                    # Legacy format (just model)
                    self.clf = model_data
                    self.scaler = None
                
                self.logger.info("Loaded saved ML model")
                
                # Try to load accuracy from metadata
                if hasattr(self.clf, 'accuracy_'):
                    self.model_accuracy = self.clf.accuracy_
            else:
                self.clf = LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                    solver='lbfgs'
                )
                self.scaler = StandardScaler() if USE_SCALING else None
                self.logger.warning("New ML model created (will train before use)")
                
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            self.clf = LogisticRegression(max_iter=1000, random_state=42)
            self.scaler = StandardScaler() if USE_SCALING else None
    
    def _save_model(self):
        """Save model to file"""
        try:
            Path(MODEL_FILE).parent.mkdir(parents=True, exist_ok=True)
            
            model_data = {'model': self.clf}
            if self.scaler:
                model_data['scaler'] = self.scaler
            
            joblib.dump(model_data, MODEL_FILE)
            self.logger.info(f"Model saved to {MODEL_FILE}")
            
        except Exception as e:
            self.logger.error(f"Error saving model: {e}")
    
    def make_df(self, history: deque) -> pd.DataFrame:
        """
        Convert history deque to DataFrame with proper OHLC structure
        
        Args:
            history: Deque of candle data
        
        Returns:
            DataFrame with OHLC data
        """
        if not history or len(history) < MIN_HISTORY_LENGTH:
            return pd.DataFrame()
        
        try:
            # Convert to DataFrame
            df = pd.DataFrame(list(history))
            
            # Clean and validate
            df = clean_candle_data(df)
            
            if df.empty:
                return df
            
            # Ensure OHLC structure
            df = ensure_ohlc(df)
            
            # Remove future data
            now = pd.Timestamp.now(tz='UTC')
            df = df[df['time'] < now]
            
            # Sort by time
            df = df.sort_values('time').reset_index(drop=True)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error creating DataFrame: {e}")
            return pd.DataFrame()
    
    def train_model(self, X: pd.DataFrame, y: pd.Series) -> float:
        """
        Train the ML model
        
        Args:
            X: Features DataFrame
            y: Target Series
        
        Returns:
            Model accuracy
        """
        if len(X) < MIN_TRAINING_SAMPLES:
            self.logger.warning(
                f"Not enough samples ({len(X)}) for training. "
                f"Minimum: {MIN_TRAINING_SAMPLES}"
            )
            return 0.0
        
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, shuffle=False
            )
            
            # Scale features if enabled
            if USE_SCALING and self.scaler:
                X_train_scaled = self.scaler.fit_transform(X_train)
                X_test_scaled = self.scaler.transform(X_test)
            else:
                X_train_scaled = X_train
                X_test_scaled = X_test
            
            # Train model
            self.clf.fit(X_train_scaled, y_train)
            
            # Evaluate
            if USE_SCALING and self.scaler:
                predictions = self.clf.predict(X_test_scaled)
            else:
                predictions = self.clf.predict(X_test)
            
            accuracy = accuracy_score(y_test, predictions)
            self.model_accuracy = accuracy
            
            self.logger.info(
                f"Model trained - Accuracy: {accuracy:.2%} | "
                f"Samples: {len(X)} | Features: {len(X.columns)}"
            )
            
            # Save model
            self._save_model()
            
            return accuracy
            
        except Exception as e:
            self.logger.error(f"Error training model: {e}")
            return 0.0
    
    def predict(self, X: pd.DataFrame) -> int:
        """
        Make a prediction using the ML model
        
        Args:
            X: Features DataFrame (single row)
        
        Returns:
            Prediction (0 or 1)
        """
        if self.clf is None:
            return 0  # Default to put
        
        try:
            # Scale features if enabled
            if USE_SCALING and self.scaler:
                X_scaled = self.scaler.transform(X)
            else:
                X_scaled = X
            
            prediction = self.clf.predict(X_scaled)[0]
            return int(prediction)
            
        except Exception as e:
            self.logger.error(f"Error making prediction: {e}")
            return 0
    
    async def process_pair(self, pair: str) -> Optional[Dict]:
        """
        Process a single pair and execute trades if signals match
        
        Args:
            pair: Trading pair to process
        
        Returns:
            Trade result or None
        """
        if pair not in self.pairs:
            return None
        
        # Get history
        history = self.pairs[pair].get('history')
        if not history or len(history) < MIN_HISTORY_LENGTH:
            return None
        
        # Create DataFrame
        df = self.make_df(history)
        if df.empty or len(df) < MIN_DF_LENGTH:
            return None
        
        # Calculate indicators
        df = calculate_indicators(df)
        
        if df.empty or len(df) < MIN_DF_LENGTH:
            return None
        
        # Get features and target
        X, y = calculate_features_for_ml(df)
        
        if X.empty or len(X) < MIN_DF_LENGTH:
            return None
        
        # Train model if needed
        now = time.time()
        if (self.last_model_train_time is None or 
            now - self.last_model_train_time > MODEL_TRAIN_INTERVAL):
            
            accuracy = self.train_model(X, y)
            if accuracy > 0:
                self.last_model_train_time = now
                self.alert_manager.send_strategy_update(
                    f"Model retrained - Accuracy: {accuracy:.2%}"
                )
        
        # Get last row
        last = df.iloc[-1]
        last_dict = last.to_dict()
        
        # Log indicators
        self._log_indicators(pair, last_dict)
        
        # Get ML prediction
        X_pred = X.iloc[[-1]]
        ml_prediction = self.predict(X_pred)
        
        # Generate signal
        signal = generate_trade_signal(
            df, 
            ml_prediction=ml_prediction,
            sma_periods=SMA_PERIODS
        )
        
        # Execute trade if signal matches
        if signal:
            self.logger.info(
                f"Signal detected: {pair} | {signal.upper()} | "
                f"ML Prediction: {ml_prediction} | "
                f"Model Accuracy: {self.model_accuracy:.2%}"
            )
            
            # Execute trade
            result = await self.execute_trade(
                pair=pair,
                action=signal,
                amount=TRADE_AMOUNT,
                expiration=EXPIRATION,
                last=last_dict
            )
            
            return result
        
        return None
    
    def _log_indicators(self, pair: str, indicators: Dict):
        """
        Log indicator values
        
        Args:
            pair: Trading pair
            indicators: Dictionary of indicator values
        """
        # Extract key indicators
        indicator_values = {}
        for key in ['sma12', 'sma26', 'macd', 'macdsignal', 'rsi', 'close']:
            if key in indicators:
                indicator_values[key] = round(indicators[key], 5)
        
        self.trade_logger.log_signal(pair, "ML_ANALYSIS", indicator_values)
    
    async def rotate_pairs_strategy(self):
        """
        Rotate through pairs and execute strategy
        """
        self.logger.info("Starting ML rotate pairs strategy")
        
        while self.running:
            try:
                # Check connection
                if not self.websocket_connected:
                    if not await self.reconnect():
                        await asyncio.sleep(10)
                        continue
                
                # Get all pairs
                all_pairs = list(self.pairs.keys())
                if len(all_pairs) < WATCHLIST_SIZE:
                    self.logger.warning(
                        f"Not enough pairs ({len(all_pairs)}) with payout >= {MIN_PAYOUT}%"
                    )
                    if not await self.reconnect():
                        await asyncio.sleep(10)
                        continue
                    continue
                
                # Select random watchlist
                import random
                random.shuffle(all_pairs)
                watchlist = all_pairs[:WATCHLIST_SIZE]
                
                self.logger.info(f"Watching pairs: {', '.join(watchlist)}")
                
                # Start cycle
                start_time = time.time()
                trade_count = 0
                
                # Reset cycle stats
                self.risk_manager.reset_cycle_stats()
                
                while (time.time() - start_time < CYCLE_TIME and 
                       self.running):
                    
                    # Check connection
                    if not self.websocket_connected:
                        raise Exception("WebSocket connection lost")
                    
                    # Process each pair
                    for pair in watchlist:
                        # Check trade limit
                        if trade_count >= MAX_TRADES_PER_CYCLE:
                            break
                        
                        # Process pair
                        result = await self.process_pair(pair)
                        
                        if result:
                            trade_count += 1
                    
                    # Wait for next candle
                    await self.wait(sleep=True)
                
                # Log cycle completion
                self.logger.info(
                    f"Cycle completed - Trades: {trade_count} | "
                    f"Balance: ${self.risk_manager.current_balance:.2f}"
                )
                
                # Update dashboard
                self.performance_tracker.update_dashboard()
                
            except Exception as e:
                self.logger.error(f"Strategy error: {e}")
                self.alert_manager.send_error_alert(str(e), "rotate_pairs_strategy")
                
                if not await self.reconnect():
                    await asyncio.sleep(10)
                    if not self.running:
                        break
                    continue
    
    async def prepare(self) -> bool:
        """
        Prepare the strategy for trading
        
        Returns:
            True if preparation successful
        """
        # Initialize API
        if not await self.init_api():
            return False
        
        # Load payout data
        if not await self.get_payout():
            return False
        
        # Load history
        if not await self.load_history():
            return False
        
        # Sync time
        await self.sync_time()
        
        # Get initial balance
        try:
            balance = await self.api.balance()
            self.risk_manager.update_balance(balance)
            self.logger.info(f"Initial balance: ${balance:.2f}")
        except Exception as e:
            self.logger.error(f"Error getting balance: {e}")
        
        return True
    
    async def start(self):
        """
        Start the ML strategy bot
        """
        self.running = True
        self.logger.info("Starting ML Strategy Bot")
        
        try:
            # Prepare
            if not await self.prepare():
                self.logger.error("Preparation failed")
                return
            
            # Start strategy
            await self.rotate_pairs_strategy()
            
        except KeyboardInterrupt:
            self.logger.info("Bot stopped by user")
        except Exception as e:
            self.logger.error(f"Bot error: {e}")
            self.alert_manager.send_error_alert(str(e), "main")
        finally:
            await self.stop()
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model
        
        Returns:
            Dictionary with model information
        """
        info = {
            'model_type': type(self.clf).__name__,
            'accuracy': self.model_accuracy,
            'last_trained': self.last_model_train_time,
            'uses_scaling': USE_SCALING,
            'features': self.selected_features,
            'min_training_samples': MIN_TRAINING_SAMPLES
        }
        
        if hasattr(self.clf, 'coef_'):
            info['coefficients'] = self.clf.coef_.tolist()
        
        if hasattr(self.clf, 'feature_importances_'):
            info['feature_importances'] = self.clf.feature_importances_.tolist()
        
        return info
