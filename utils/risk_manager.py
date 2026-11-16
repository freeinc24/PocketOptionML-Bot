"""
Risk management utilities for the trading bot
"""
from typing import Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import pandas as pd
from config import (
    MAX_CONSECUTIVE_LOSSES,
    MAX_DAILY_LOSS_PCT,
    RISK_PER_TRADE_PCT,
    MAX_TRADES_PER_MINUTE,
    MAX_TRADES_PER_CYCLE,
    TRADE_AMOUNT
)


@dataclass
class TradeRecord:
    """Record of a single trade"""
    trade_id: str
    pair: str
    direction: str
    amount: float
    entry_price: float
    exit_price: Optional[float] = None
    result: Optional[str] = None
    payout: Optional[float] = None
    profit: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.now)
    
    def is_win(self) -> bool:
        return self.result == 'win'
    
    def is_loss(self) -> bool:
        return self.result == 'loss'


@dataclass
class RiskStats:
    """Current risk statistics"""
    balance: float
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    total_profit: float = 0.0
    current_daily_loss: float = 0.0
    trades_in_current_minute: int = 0
    trades_in_current_cycle: int = 0
    last_trade_time: Optional[datetime] = None
    last_cycle_start: Optional[datetime] = None
    
    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.wins / self.total_trades
    
    @property
    def profit_factor(self) -> float:
        if self.losses == 0:
            return float('inf')
        avg_win = self.total_profit / self.wins if self.wins > 0 else 0
        avg_loss = abs(self.current_daily_loss) / self.losses if self.losses > 0 else 0
        return avg_win / avg_loss if avg_loss > 0 else float('inf')


class RiskManager:
    """
    Manages risk and trade execution rules
    """
    
    def __init__(self, initial_balance: float = 1000.0):
        """
        Initialize risk manager
        
        Args:
            initial_balance: Starting balance in USD
        """
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.trades: Dict[str, TradeRecord] = {}
        self.stats = RiskStats(balance=initial_balance)
        self.trade_history: pd.DataFrame = pd.DataFrame()
    
    def update_balance(self, new_balance: float):
        """Update current balance"""
        self.current_balance = new_balance
        self.stats.balance = new_balance
    
    def record_trade(self, trade_id: str, pair: str, direction: str, amount: float,
                     entry_price: float, result: str = None, payout: float = None,
                     profit: float = None, exit_price: float = None) -> TradeRecord:
        """
        Record a trade
        
        Args:
            trade_id: Unique trade ID
            pair: Trading pair
            direction: 'call' or 'put'
            amount: Trade amount in USD
            entry_price: Entry price
            result: 'win', 'loss', or None if pending
            payout: Payout percentage
            profit: Profit/loss amount
            exit_price: Exit price (if available)
        
        Returns:
            TradeRecord instance
        """
        trade = TradeRecord(
            trade_id=trade_id,
            pair=pair,
            direction=direction,
            amount=amount,
            entry_price=entry_price,
            exit_price=exit_price,
            result=result,
            payout=payout,
            profit=profit,
            timestamp=datetime.now()
        )
        
        self.trades[trade_id] = trade
        self._update_stats(trade)
        self._update_trade_history(trade)
        
        return trade
    
    def _update_stats(self, trade: TradeRecord):
        """Update risk statistics based on a trade"""
        self.stats.total_trades += 1
        
        # Update consecutive counters
        if trade.is_win():
            self.stats.wins += 1
            self.stats.consecutive_wins += 1
            self.stats.consecutive_losses = 0
            if trade.profit:
                self.stats.total_profit += trade.profit
        elif trade.is_loss():
            self.stats.losses += 1
            self.stats.consecutive_losses += 1
            self.stats.consecutive_wins = 0
            if trade.profit:
                self.stats.current_daily_loss += abs(trade.profit)
        else:
            self.stats.consecutive_wins = 0
            self.stats.consecutive_losses = 0
        
        # Update time-based counters
        now = datetime.now()
        if self.stats.last_trade_time:
            time_diff = now - self.stats.last_trade_time
            if time_diff < timedelta(minutes=1):
                self.stats.trades_in_current_minute += 1
            else:
                self.stats.trades_in_current_minute = 1
        else:
            self.stats.trades_in_current_minute = 1
        
        self.stats.last_trade_time = now
        
        # Update cycle counter
        if self.stats.last_cycle_start:
            if now - self.stats.last_cycle_start < timedelta(seconds=MAX_TRADES_PER_CYCLE * 10):
                self.stats.trades_in_current_cycle += 1
            else:
                self.stats.trades_in_current_cycle = 1
                self.stats.last_cycle_start = now
        else:
            self.stats.trades_in_current_cycle = 1
            self.stats.last_cycle_start = now
    
    def _update_trade_history(self, trade: TradeRecord):
        """Update trade history DataFrame"""
        record = {
            'trade_id': trade.trade_id,
            'timestamp': trade.timestamp,
            'pair': trade.pair,
            'direction': trade.direction,
            'amount': trade.amount,
            'entry_price': trade.entry_price,
            'exit_price': trade.exit_price,
            'result': trade.result,
            'payout': trade.payout,
            'profit': trade.profit,
            'balance': self.current_balance
        }
        
        if self.trade_history.empty:
            self.trade_history = pd.DataFrame([record])
        else:
            self.trade_history = pd.concat([self.trade_history, pd.DataFrame([record])], ignore_index=True)
    
    def can_trade(self, amount: float = None) -> bool:
        """
        Check if a new trade can be placed
        
        Args:
            amount: Trade amount to check (uses TRADE_AMOUNT if None)
        
        Returns:
            True if trade can be placed, False otherwise
        """
        amount = amount or TRADE_AMOUNT
        
        # Check consecutive losses
        if self.stats.consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
            return False
        
        # Check daily loss limit
        max_daily_loss = self.initial_balance * MAX_DAILY_LOSS_PCT
        if self.stats.current_daily_loss >= max_daily_loss:
            return False
        
        # Check risk per trade
        max_risk_amount = self.current_balance * RISK_PER_TRADE_PCT
        if amount > max_risk_amount:
            return False
        
        # Check trades per minute
        if self.stats.trades_in_current_minute >= MAX_TRADES_PER_MINUTE:
            return False
        
        # Check trades per cycle
        if self.stats.trades_in_current_cycle >= MAX_TRADES_PER_CYCLE:
            return False
        
        # Check sufficient balance
        if amount > self.current_balance * 0.9:  # Don't risk more than 90%
            return False
        
        return True
    
    def get_trade_amount(self, risk_percent: float = None) -> float:
        """
        Calculate trade amount based on risk percentage
        
        Args:
            risk_percent: Percentage of balance to risk (uses RISK_PER_TRADE_PCT if None)
        
        Returns:
            Trade amount in USD
        """
        risk_percent = risk_percent or RISK_PER_TRADE_PCT
        return self.current_balance * risk_percent
    
    def get_current_risk_level(self) -> Dict[str, float]:
        """
        Get current risk level metrics
        
        Returns:
            Dictionary with risk metrics
        """
        max_daily_loss = self.initial_balance * MAX_DAILY_LOSS_PCT
        daily_loss_pct = (self.stats.current_daily_loss / max_daily_loss) * 100 if max_daily_loss > 0 else 0
        
        return {
            'balance': self.current_balance,
            'daily_loss_pct': daily_loss_pct,
            'consecutive_losses': self.stats.consecutive_losses,
            'max_consecutive_losses': MAX_CONSECUTIVE_LOSSES,
            'win_rate': self.stats.win_rate,
            'profit_factor': self.stats.profit_factor,
            'trades_today': self.stats.total_trades,
            'trades_this_minute': self.stats.trades_in_current_minute,
            'trades_this_cycle': self.stats.trades_in_current_cycle
        }
    
    def reset_daily_stats(self):
        """Reset daily statistics (call at start of each day)"""
        self.stats.current_daily_loss = 0.0
        self.stats.trades_in_current_minute = 0
        self.stats.trades_in_current_cycle = 0
    
    def reset_cycle_stats(self):
        """Reset cycle statistics"""
        self.stats.trades_in_current_cycle = 0
        self.stats.last_cycle_start = datetime.now()
    
    def get_performance_metrics(self) -> Dict[str, float]:
        """
        Get performance metrics
        
        Returns:
            Dictionary with performance metrics
        """
        if self.stats.total_trades == 0:
            return {
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'total_profit': 0.0,
                'avg_win': 0.0,
                'avg_loss': 0.0,
                'max_drawdown': 0.0
            }
        
        wins = self.stats.wins
        losses = self.stats.losses
        
        avg_win = self.stats.total_profit / wins if wins > 0 else 0
        avg_loss = self.stats.current_daily_loss / losses if losses > 0 else 0
        
        # Calculate max drawdown
        if not self.trade_history.empty:
            cumulative = self.trade_history['profit'].cumsum()
            running_max = cumulative.expanding().max()
            drawdown = cumulative - running_max
            max_drawdown = drawdown.min()
        else:
            max_drawdown = 0
        
        return {
            'win_rate': self.stats.win_rate,
            'profit_factor': self.stats.profit_factor,
            'total_profit': self.stats.total_profit,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': self._calculate_sharpe_ratio()
        }
    
    def _calculate_sharpe_ratio(self, risk_free_rate: float = 0.0) -> float:
        """Calculate Sharpe ratio"""
        if self.trade_history.empty or len(self.trade_history) < 2:
            return 0.0
        
        returns = self.trade_history['profit'].dropna()
        if len(returns) < 2:
            return 0.0
        
        mean_return = returns.mean()
        std_return = returns.std()
        
        if std_return == 0:
            return 0.0
        
        return (mean_return - risk_free_rate) / std_return
