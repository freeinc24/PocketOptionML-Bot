"""
Enhanced logging utilities for the trading bot
"""
import logging
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


class BotFormatter(logging.Formatter):
    """Custom log formatter with colors"""
    
    GREY = '\033[90m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'
    RESET = '\033[0m'
    
    FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    def __init__(self, use_colors: bool = True):
        super().__init__(self.FORMAT)
        self.use_colors = use_colors
    
    def format(self, record):
        levelname = record.levelname
        message = super().format(record)
        
        if not self.use_colors:
            return message
        
        if levelname == 'DEBUG':
            message = f"{self.CYAN}{message}{self.RESET}"
        elif levelname == 'INFO':
            message = f"{self.GREEN}{message}{self.RESET}"
        elif levelname == 'WARNING':
            message = f"{self.YELLOW}{message}{self.RESET}"
        elif levelname == 'ERROR':
            message = f"{self.RED}{message}{self.RESET}"
        elif levelname == 'CRITICAL':
            message = f"{self.BOLD}{self.RED}{message}{self.RESET}"
        
        return message


def setup_logger(
    name: str = 'pocketoption_bot',
    log_level: str = 'INFO',
    log_file: Optional[str] = None,
    use_colors: bool = True,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5
) -> logging.Logger:
    """
    Setup a logger with file and console handlers
    
    Args:
        name: Logger name
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file (optional)
        use_colors: Use ANSI colors in console output
        max_bytes: Max log file size before rotation
        backup_count: Number of backup log files to keep
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    console_formatter = BotFormatter(use_colors=use_colors)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)  # Always log DEBUG to file
        file_formatter = BotFormatter(use_colors=False)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    # Prevent propagation to root logger
    logger.propagate = False
    
    return logger


def get_logger(name: str = 'pocketoption_bot') -> logging.Logger:
    """
    Get an existing logger or create a new one
    
    Args:
        name: Logger name
    
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class TradeLogger:
    """Specialized logger for trade operations"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
    
    def log_trade(self, pair: str, direction: str, amount: float, 
                  expiration: int, price: float, result: str = None,
                  payout: float = None, profit: float = None):
        """Log a trade with all relevant details"""
        status = "OPEN" if result is None else result.upper()
        
        if result:
            if result == 'win':
                self.logger.info(
                    f"🎯 TRADE {status}: {pair} | {direction.upper()} | "
                    f"Amount: ${amount:.2f} | Expiry: {expiration}s | "
                    f"Price: {price:.5f} | Payout: {payout:.2f}% | "
                    f"Profit: ${profit:.2f}"
                )
            else:
                self.logger.warning(
                    f"❌ TRADE {status}: {pair} | {direction.upper()} | "
                    f"Amount: ${amount:.2f} | Expiry: {expiration}s | "
                    f"Price: {price:.5f} | Loss: ${amount:.2f}"
                )
        else:
            self.logger.info(
                f"🔄 TRADE {status}: {pair} | {direction.upper()} | "
                f"Amount: ${amount:.2f} | Expiry: {expiration}s | "
                f"Price: {price:.5f}"
            )
    
    def log_signal(self, pair: str, signal: str, indicators: dict):
        """Log a trading signal with indicators"""
        indicator_str = ", ".join(f"{k}: {v:.4f}" for k, v in indicators.items())
        self.logger.info(f"📡 SIGNAL: {pair} | {signal.upper()} | {indicator_str}")
    
    def log_model_update(self, accuracy: float, samples: int, features: list):
        """Log model training/update"""
        self.logger.info(
            f"🤖 MODEL UPDATED: Accuracy: {accuracy:.2%} | "
            f"Samples: {samples} | Features: {features}"
        )
    
    def log_error(self, message: str, exc_info: bool = False):
        """Log an error"""
        self.logger.error(message, exc_info=exc_info)
    
    def log_warning(self, message: str):
        """Log a warning"""
        self.logger.warning(message)
    
    def log_info(self, message: str):
        """Log information"""
        self.logger.info(message)
    
    def log_debug(self, message: str):
        """Log debug information"""
        self.logger.debug(message)
