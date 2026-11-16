"""
Configuration file for PocketOption ML Trading Bot
All settings can be overridden via environment variables
"""
import os
from dotenv import load_dotenv
from typing import Optional

# Load environment variables from .env file
load_dotenv()


class Config:
    """Main configuration class with validation"""
    
    # === PocketOption API Settings ===
    SSID: str = os.getenv('POCKETOPTION_SSID', '')
    DEMO: bool = os.getenv('POCKETOPTION_DEMO', 'True').lower() == 'true'
    
    # === Trading Parameters ===
    MIN_PAYOUT: float = float(os.getenv('MIN_PAYOUT', '90'))  # Minimum payout percentage
    PERIOD: int = int(os.getenv('PERIOD', '60'))            # Candle period in seconds (60 or 300)
    EXPIRATION: int = int(os.getenv('EXPIRATION', '60'))    # Trade expiration in seconds
    TRADE_AMOUNT: float = float(os.getenv('TRADE_AMOUNT', '1.0'))  # USD per trade
    
    # === Risk Management ===
    MAX_CONSECUTIVE_LOSSES: int = int(os.getenv('MAX_CONSECUTIVE_LOSSES', '5'))
    MAX_DAILY_LOSS_PCT: float = float(os.getenv('MAX_DAILY_LOSS_PCT', '0.10'))  # 10%
    RISK_PER_TRADE_PCT: float = float(os.getenv('RISK_PER_TRADE_PCT', '0.01'))  # 1%
    MAX_TRADES_PER_MINUTE: int = int(os.getenv('MAX_TRADES_PER_MINUTE', '10'))
    MAX_TRADES_PER_CYCLE: int = int(os.getenv('MAX_TRADES_PER_CYCLE', '5'))
    
    # === ML Model Settings ===
    MODEL_TRAIN_INTERVAL: int = int(os.getenv('MODEL_TRAIN_INTERVAL', '600'))  # 10 minutes
    MIN_TRAINING_SAMPLES: int = int(os.getenv('MIN_TRAINING_SAMPLES', '100'))
    MODEL_FILE: str = os.getenv('MODEL_FILE', 'models/ml_model.pkl')
    USE_SCALING: bool = os.getenv('USE_SCALING', 'True').lower() == 'true'
    
    # === Strategy Settings ===
    CYCLE_TIME: int = int(os.getenv('CYCLE_TIME', '300'))  # 5 minutes
    MIN_HISTORY_LENGTH: int = int(os.getenv('MIN_HISTORY_LENGTH', '60'))
    MIN_DF_LENGTH: int = int(os.getenv('MIN_DF_LENGTH', '40'))
    WATCHLIST_SIZE: int = int(os.getenv('WATCHLIST_SIZE', '5'))
    
    # === Technical Indicators ===
    SMA_PERIODS: list = [12, 26]  # SMA periods for calculation
    MACD_FAST: int = 12
    MACD_SLOW: int = 26
    MACD_SIGNAL: int = 9
    RSI_PERIOD: int = 14
    
    # === Logging ===
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE: str = os.getenv('LOG_FILE', 'logs/bot.log')
    LOG_TRADES: str = os.getenv('LOG_TRADES', 'logs/trades_log.csv')
    LOG_INDICATORS: str = os.getenv('LOG_INDICATORS', 'logs/indicators_log.csv')
    
    # === Monitoring & Alerts ===
    TELEGRAM_BOT_TOKEN: Optional[str] = os.getenv('TELEGRAM_BOT_TOKEN')
    TELEGRAM_CHAT_ID: Optional[str] = os.getenv('TELEGRAM_CHAT_ID')
    ENABLE_ALERTS: bool = os.getenv('ENABLE_ALERTS', 'False').lower() == 'true'
    ALERT_WIN_RATE_THRESHOLD: float = float(os.getenv('ALERT_WIN_RATE_THRESHOLD', '0.50'))
    
    # === Performance Tracking ===
    TRACK_PERFORMANCE: bool = os.getenv('TRACK_PERFORMANCE', 'True').lower() == 'true'
    PERFORMANCE_DASHBOARD: str = os.getenv('PERFORMANCE_DASHBOARD', 'logs/dashboard.html')
    
    # === API Settings ===
    API_TIMEOUT: int = int(os.getenv('API_TIMEOUT', '10'))  # seconds
    API_RETRY_DELAY: float = float(os.getenv('API_RETRY_DELAY', '5.0'))  # seconds
    MAX_API_RETRIES: int = int(os.getenv('MAX_API_RETRIES', '3'))
    
    # === Validation ===
    def validate(self):
        """Validate configuration parameters"""
        errors = []
        
        # Validate SSID
        if not self.SSID:
            errors.append("POCKETOPTION_SSID is required")
        
        # Validate payout range
        if not (0 < self.MIN_PAYOUT <= 100):
            errors.append("MIN_PAYOUT must be between 0 and 100")
        
        # Validate period
        if self.PERIOD not in [5, 60, 300, 600]:
            errors.append("PERIOD must be one of: 5, 60, 300, 600")
        
        # Validate expiration
        if self.EXPIRATION <= 0:
            errors.append("EXPIRATION must be positive")
        
        # Validate trade amount
        if self.TRADE_AMOUNT <= 0:
            errors.append("TRADE_AMOUNT must be positive")
        
        # Validate risk parameters
        if not (0 < self.RISK_PER_TRADE_PCT <= 1):
            errors.append("RISK_PER_TRADE_PCT must be between 0 and 1")
        
        if not (0 < self.MAX_DAILY_LOSS_PCT <= 1):
            errors.append("MAX_DAILY_LOSS_PCT must be between 0 and 1")
        
        if errors:
            raise ValueError(f"Configuration errors: {', '.join(errors)}")
        
        return True


# Create config instance
config = Config()

# Validate on import
try:
    config.validate()
except ValueError as e:
    print(f"Configuration error: {e}")
    print("Please check your .env file or environment variables")


# Convenience: export all config values at module level
SSID = config.SSID
DEMO = config.DEMO
MIN_PAYOUT = config.MIN_PAYOUT
PERIOD = config.PERIOD
EXPIRATION = config.EXPIRATION
TRADE_AMOUNT = config.TRADE_AMOUNT
MAX_CONSECUTIVE_LOSSES = config.MAX_CONSECUTIVE_LOSSES
MAX_DAILY_LOSS_PCT = config.MAX_DAILY_LOSS_PCT
RISK_PER_TRADE_PCT = config.RISK_PER_TRADE_PCT
MAX_TRADES_PER_MINUTE = config.MAX_TRADES_PER_MINUTE
MAX_TRADES_PER_CYCLE = config.MAX_TRADES_PER_CYCLE
MODEL_TRAIN_INTERVAL = config.MODEL_TRAIN_INTERVAL
MIN_TRAINING_SAMPLES = config.MIN_TRAINING_SAMPLES
MODEL_FILE = config.MODEL_FILE
USE_SCALING = config.USE_SCALING
CYCLE_TIME = config.CYCLE_TIME
MIN_HISTORY_LENGTH = config.MIN_HISTORY_LENGTH
MIN_DF_LENGTH = config.MIN_DF_LENGTH
WATCHLIST_SIZE = config.WATCHLIST_SIZE
LOG_LEVEL = config.LOG_LEVEL
LOG_FILE = config.LOG_FILE
LOG_TRADES = config.LOG_TRADES
LOG_INDICATORS = config.LOG_INDICATORS
TELEGRAM_BOT_TOKEN = config.TELEGRAM_BOT_TOKEN
TELEGRAM_CHAT_ID = config.TELEGRAM_CHAT_ID
ENABLE_ALERTS = config.ENABLE_ALERTS
ALERT_WIN_RATE_THRESHOLD = config.ALERT_WIN_RATE_THRESHOLD
TRACK_PERFORMANCE = config.TRACK_PERFORMANCE
PERFORMANCE_DASHBOARD = config.PERFORMANCE_DASHBOARD
API_TIMEOUT = config.API_TIMEOUT
API_RETRY_DELAY = config.API_RETRY_DELAY
MAX_API_RETRIES = config.MAX_API_RETRIES
