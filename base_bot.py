"""
Base bot class with shared functionality for all trading strategies
"""
import asyncio
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from collections import deque

from BinaryOptionsToolsV2.pocketoption import PocketOptionAsync
from BinaryOptionsToolsV2.tracing import start_logs, Logger

from config import (
    SSID, DEMO, MIN_PAYOUT, PERIOD, EXPIRATION, TRADE_AMOUNT,
    API_TIMEOUT, API_RETRY_DELAY, MAX_API_RETRIES,
    CYCLE_TIME, MIN_HISTORY_LENGTH, WATCHLIST_SIZE,
    LOG_LEVEL, LOG_FILE
)
from utils.logger import setup_logger, TradeLogger
from utils.data_validator import validate_candle, validate_candles, clean_candle_data
from utils.risk_manager import RiskManager
from utils.performance_tracker import PerformanceTracker
from utils.alerts import AlertManager


class BaseBot:
    """
    Base class for PocketOption trading bots
    Provides common functionality for all strategies
    """
    
    def __init__(self, ssid: str = None, demo: bool = None):
        """
        Initialize the bot
        
        Args:
            ssid: PocketOption session ID (uses config.SSID if None)
            demo: Run in demo mode (uses config.DEMO if None)
        """
        # Configuration
        self.ssid = ssid or SSID
        self.demo = demo if demo is not None else DEMO
        
        # API
        self.api: Optional[PocketOptionAsync] = None
        self.websocket_connected = False
        
        # State
        self.pairs: Dict[str, Dict] = {}
        self.running = False
        
        # Logging
        self.logger = setup_logger(
            name='pocketoption_bot',
            log_level=LOG_LEVEL,
            log_file=LOG_FILE,
            use_colors=True
        )
        self.trade_logger = TradeLogger(self.logger)
        
        # Risk management
        self.risk_manager = RiskManager()
        
        # Performance tracking
        self.performance_tracker = PerformanceTracker()
        
        # Alerts
        self.alert_manager = AlertManager()
        
        # Initialize logging
        start_logs(".", LOG_LEVEL, terminal=True)
        
        self.logger.info(f"Bot initialized - Demo: {self.demo}")
    
    async def init_api(self) -> bool:
        """
        Initialize PocketOption API connection
        
        Returns:
            True if connection successful
        """
        try:
            self.api = PocketOptionAsync(self.ssid)
            await asyncio.sleep(5)  # Wait for WebSocket connection
            
            # Test connection
            balance = await self.api.balance()
            self.websocket_connected = True
            self.logger.info(f"API connected - Balance: ${balance:.2f}")
            
            # Update risk manager with balance
            self.risk_manager.update_balance(balance)
            
            return True
            
        except Exception as e:
            self.logger.error(f"API connection failed: {e}")
            self.websocket_connected = False
            return False
    
    async def reconnect(self, max_retries: int = None) -> bool:
        """
        Reconnect to PocketOption API
        
        Args:
            max_retries: Maximum number of retry attempts
        
        Returns:
            True if reconnection successful
        """
        max_retries = max_retries or MAX_API_RETRIES
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                self.logger.info(f"Reconnecting (attempt {retry_count + 1}/{max_retries})...")
                
                if self.api:
                    # Try to close existing connection
                    try:
                        await self.api.close()
                    except:
                        pass
                
                success = await self.init_api()
                
                if success:
                    self.websocket_connected = True
                    self.logger.info("Reconnected successfully")
                    return True
                else:
                    retry_count += 1
                    await asyncio.sleep(API_RETRY_DELAY)
                    
            except Exception as e:
                self.logger.error(f"Reconnection failed: {e}")
                self.websocket_connected = False
                retry_count += 1
                await asyncio.sleep(API_RETRY_DELAY)
        
        self.logger.error("Max reconnection attempts reached")
        self.websocket_connected = False
        return False
    
    async def get_payout(self) -> bool:
        """
        Get payout data for all pairs
        Filters pairs by minimum payout and OTC type
        
        Returns:
            True if payout data loaded successfully
        """
        try:
            payout_data = await asyncio.wait_for(
                self.api.payout(),
                timeout=API_TIMEOUT
            )
            
            self.pairs = {}
            for asset, payout in payout_data.items():
                if payout >= MIN_PAYOUT and "_otc" in asset:
                    self.pairs[asset] = {
                        'id': asset,
                        'payout': payout,
                        'type': 'binary',
                        'history': deque(maxlen=200)
                    }
            
            self.logger.info(f"Payout data loaded: {len(self.pairs)} pairs with payout >= {MIN_PAYOUT}%")
            return True
            
        except asyncio.TimeoutError:
            self.logger.error("Timeout while fetching payout data")
            return False
        except Exception as e:
            self.logger.error(f"Failed to load payout data: {e}")
            return False
    
    async def get_candles(self, pair: str, period: int = None, count: int = 3600) -> List[Dict]:
        """
        Get candle data for a pair
        
        Args:
            pair: Trading pair
            period: Candle period in seconds
            count: Number of candles to fetch
        
        Returns:
            List of candle dictionaries
        """
        period = period or PERIOD
        
        try:
            candles = await asyncio.wait_for(
                self.api.get_candles(pair, period, count),
                timeout=API_TIMEOUT
            )
            
            # Validate candles
            valid_candles = validate_candles(candles)
            
            if len(valid_candles) < len(candles):
                self.logger.warning(
                    f"Filtered {len(candles) - len(valid_candles)} invalid candles for {pair}"
                )
            
            return valid_candles
            
        except Exception as e:
            self.logger.error(f"Error fetching candles for {pair}: {e}")
            return []
    
    async def load_history(self) -> bool:
        """
        Load historical data for all pairs
        
        Returns:
            True if history loaded successfully
        """
        if not self.pairs:
            self.logger.warning("No pairs available to load history")
            return False
        
        try:
            tasks = []
            for pair in self.pairs:
                tasks.append(self._load_pair_history(pair))
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            success_count = sum(1 for r in results if r is True)
            self.logger.info(f"History loaded for {success_count}/{len(self.pairs)} pairs")
            
            return success_count > 0
            
        except Exception as e:
            self.logger.error(f"Error loading history: {e}")
            return False
    
    async def _load_pair_history(self, pair: str) -> bool:
        """
        Load history for a single pair
        
        Args:
            pair: Trading pair
        
        Returns:
            True if history loaded successfully
        """
        try:
            candles = await self.get_candles(pair, PERIOD, 3600)
            
            if candles:
                for candle in candles:
                    if 'history' in self.pairs[pair]:
                        self.pairs[pair]['history'].append({
                            'time': candle['time'],
                            'open': candle.get('open', candle.get('price')),
                            'high': candle.get('high', candle.get('price')),
                            'low': candle.get('low', candle.get('price')),
                            'close': candle['close']
                        })
                
                await asyncio.sleep(0.5)  # Rate limiting
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Error loading history for {pair}: {e}")
            return False
    
    async def buy(self, amount: float, pair: str, action: str, 
                  expiration: int = None) -> Tuple[Optional[str], Optional[Dict]]:
        """
        Execute a buy trade
        
        Args:
            amount: Trade amount in USD
            pair: Trading pair
            action: 'call' or 'put'
            expiration: Trade expiration in seconds
        
        Returns:
            Tuple of (trade_id, trade_data) or (None, None) on failure
        """
        expiration = expiration or EXPIRATION
        
        # Check risk management
        if not self.risk_manager.can_trade(amount):
            self.logger.warning("Trade blocked by risk management")
            return None, None
        
        try:
            # Get current balance
            balance = await self.api.balance()
            self.risk_manager.update_balance(balance)
            
            # Calculate actual trade amount based on risk
            actual_amount = min(amount, self.risk_manager.get_trade_amount())
            
            self.logger.info(
                f"Executing {action.upper()} on {pair} | "
                f"Amount: ${actual_amount:.2f} | Expiry: {expiration}s"
            )
            
            # Execute trade
            if action == "call":
                trade_id, trade_data = await self.api.buy(
                    asset=pair,
                    amount=actual_amount,
                    time=expiration,
                    check_win=False
                )
            else:
                trade_id, trade_data = await self.api.sell(
                    asset=pair,
                    amount=actual_amount,
                    time=expiration,
                    check_win=False
                )
            
            self.logger.info(f"Trade placed: {trade_id}")
            return trade_id, trade_data
            
        except Exception as e:
            self.logger.error(f"Trade execution failed: {e}")
            return None, None
    
    async def check_win(self, trade_id: str) -> Optional[Dict]:
        """
        Check the result of a trade
        
        Args:
            trade_id: Trade ID to check
        
        Returns:
            Dictionary with trade result or None on failure
        """
        try:
            result = await asyncio.wait_for(
                self.api.check_win(trade_id),
                timeout=API_TIMEOUT
            )
            return result
        except Exception as e:
            self.logger.error(f"Error checking trade result: {e}")
            return None
    
    async def wait_for_trade_completion(self, trade_id: str, expiration: int) -> Optional[Dict]:
        """
        Wait for a trade to complete and check result
        
        Args:
            trade_id: Trade ID
            expiration: Trade expiration in seconds
        
        Returns:
            Dictionary with trade result or None on failure
        """
        try:
            # Wait for trade to complete (expiration + buffer)
            await asyncio.sleep(expiration + 2)
            
            # Check result
            result = await self.check_win(trade_id)
            return result
            
        except Exception as e:
            self.logger.error(f"Error waiting for trade completion: {e}")
            return None
    
    async def execute_trade(self, pair: str, action: str, amount: float,
                           expiration: int = None, last: Dict = None) -> Optional[Dict]:
        """
        Execute a complete trade with result checking and logging
        
        Args:
            pair: Trading pair
            action: 'call' or 'put'
            amount: Trade amount
            expiration: Trade expiration
            last: Last candle data for logging
        
        Returns:
            Dictionary with trade result or None on failure
        """
        expiration = expiration or EXPIRATION
        
        # Execute trade
        trade_id, trade_data = await self.buy(amount, pair, action, expiration)
        
        if not trade_id:
            return None
        
        # Wait for completion
        result = await self.wait_for_trade_completion(trade_id, expiration)
        
        if not result:
            return None
        
        # Extract result data
        trade_result = result.get('result', 'unknown')
        payout = result.get('payout', 0)
        
        # Calculate profit
        if trade_result == 'win':
            profit = amount * (payout / 100)
        elif trade_result == 'loss':
            profit = -amount
        else:
            profit = 0
        
        # Log trade
        self._log_trade(
            pair=pair,
            direction=action,
            amount=amount,
            expiration=expiration,
            last=last,
            result=trade_result,
            payout=payout,
            profit=profit
        )
        
        # Update risk manager
        self.risk_manager.record_trade(
            trade_id=trade_id,
            pair=pair,
            direction=action,
            amount=amount,
            entry_price=last.get('close', 0) if last else 0,
            result=trade_result,
            payout=payout,
            profit=profit
        )
        
        # Update performance tracker
        self.performance_tracker.add_trade({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'pair': pair,
            'direction': action,
            'amount': amount,
            'expiration': expiration,
            'price': last.get('close', 0) if last else 0,
            'result': trade_result,
            'payout': payout,
            'profit': profit
        })
        
        # Send notification
        self.alert_manager.send_trade_notification(
            pair=pair,
            direction=action,
            amount=amount,
            result=trade_result,
            profit=profit
        )
        
        return result
    
    def _log_trade(self, pair: str, direction: str, amount: float, expiration: int,
                   last: Dict, result: str = None, payout: float = None, profit: float = None):
        """
        Log a trade
        
        Args:
            pair: Trading pair
            direction: Trade direction
            amount: Trade amount
            expiration: Trade expiration
            last: Last candle data
            result: Trade result
            payout: Payout percentage
            profit: Profit/loss
        """
        if last is None:
            last = {}
        
        self.trade_logger.log_trade(
            pair=pair,
            direction=direction,
            amount=amount,
            expiration=expiration,
            price=last.get('close', 0),
            result=result,
            payout=payout,
            profit=profit
        )
    
    async def sync_time(self) -> float:
        """
        Synchronize with PocketOption server time
        
        Returns:
            Time difference between server and local (server - local)
        """
        try:
            server_time = await self.api.time()
            local_time = datetime.now().timestamp()
            time_diff = server_time - local_time
            self.logger.info(f"Time sync: Server - Local = {time_diff:.2f}s")
            return time_diff
        except Exception as e:
            self.logger.error(f"Error syncing time: {e}")
            return 0.0
    
    async def wait(self, sleep: bool = True) -> int:
        """
        Wait until next candle period
        
        Args:
            sleep: Whether to sleep or just return target time
        
        Returns:
            Target timestamp
        """
        dt = int(datetime.now().timestamp()) - datetime.now().second
        dt += PERIOD
        
        if sleep:
            await asyncio.sleep(dt - int(datetime.now().timestamp()))
        
        return dt
    
    async def prepare(self) -> bool:
        """
        Prepare the bot for trading
        Loads payout data and history
        
        Returns:
            True if preparation successful
        """
        # Load payout data
        if not await self.get_payout():
            return False
        
        # Load history
        if not await self.load_history():
            return False
        
        # Sync time
        await self.sync_time()
        
        return True
    
    async def start(self):
        """
        Start the bot
        Should be overridden by subclasses
        """
        raise NotImplementedError("Subclasses must implement start()")
    
    async def stop(self):
        """
        Stop the bot
        """
        self.running = False
        self.logger.info("Bot stopped")
        
        # Close API connection
        if self.api:
            try:
                await self.api.close()
            except:
                pass
        
        # Generate final dashboard
        self.performance_tracker.generate_dashboard()
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Get current performance metrics
        
        Returns:
            Dictionary with performance metrics
        """
        return {
            **self.risk_manager.get_performance_metrics(),
            **self.performance_tracker.get_metrics()
        }
