"""
Alert management for the trading bot
"""
import requests
from typing import Optional, Dict, Any
from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, ENABLE_ALERTS, ALERT_WIN_RATE_THRESHOLD


class AlertManager:
    """
    Manages alerts and notifications
    """
    
    def __init__(self):
        """Initialize alert manager"""
        self.enabled = ENABLE_ALERTS
        self.bot_token = TELEGRAM_BOT_TOKEN
        self.chat_id = TELEGRAM_CHAT_ID
        self.alerts_sent = set()
    
    def send_alert(self, message: str, alert_type: str = 'info') -> bool:
        """
        Send an alert via configured channels
        
        Args:
            message: Alert message
            alert_type: Type of alert (info, warning, error, critical)
        
        Returns:
            True if alert was sent successfully
        """
        if not self.enabled:
            return False
        
        # Format message with emoji based on type
        emoji = {
            'info': 'ℹ️',
            'warning': '⚠️',
            'error': '❌',
            'critical': '🚨',
            'success': '✅'
        }.get(alert_type, 'ℹ️')
        
        formatted_message = f"{emoji} {message}"
        
        # Send via Telegram if configured
        if self.bot_token and self.chat_id:
            return self._send_telegram_alert(formatted_message)
        
        return False
    
    def _send_telegram_alert(self, message: str) -> bool:
        """
        Send alert via Telegram
        
        Args:
            message: Message to send
        
        Returns:
            True if message was sent successfully
        """
        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            data = {
                'chat_id': self.chat_id,
                'text': message,
                'parse_mode': 'HTML'
            }
            
            response = requests.post(url, data=data, timeout=10)
            return response.status_code == 200
            
        except Exception as e:
            print(f"Error sending Telegram alert: {e}")
            return False
    
    def check_win_rate_alert(self, current_win_rate: float, total_trades: int) -> bool:
        """
        Check if win rate alert should be sent
        
        Args:
            current_win_rate: Current win rate (0-1)
            total_trades: Total number of trades
        
        Returns:
            True if alert was sent
        """
        if not self.enabled or total_trades < 10:
            return False
        
        if current_win_rate < ALERT_WIN_RATE_THRESHOLD:
            alert_key = f"win_rate_{total_trades}"
            if alert_key not in self.alerts_sent:
                self.alerts_sent.add(alert_key)
                message = (
                    f"Win rate dropped to {current_win_rate:.1%} "
                    f"after {total_trades} trades"
                )
                return self.send_alert(message, 'warning')
        
        return False
    
    def check_consecutive_losses(self, consecutive_losses: int, max_allowed: int) -> bool:
        """
        Check if consecutive losses alert should be sent
        
        Args:
            consecutive_losses: Current consecutive losses count
            max_allowed: Maximum allowed consecutive losses
        
        Returns:
            True if alert was sent
        """
        if not self.enabled:
            return False
        
        if consecutive_losses >= max_allowed:
            alert_key = f"consecutive_losses_{consecutive_losses}"
            if alert_key not in self.alerts_sent:
                self.alerts_sent.add(alert_key)
                message = (
                    f"Max consecutive losses ({consecutive_losses}/{max_allowed}) reached! "
                    f"Stopping trading."
                )
                return self.send_alert(message, 'critical')
        
        return False
    
    def check_daily_loss(self, current_loss: float, max_loss: float) -> bool:
        """
        Check if daily loss alert should be sent
        
        Args:
            current_loss: Current daily loss
            max_loss: Maximum allowed daily loss
        
        Returns:
            True if alert was sent
        """
        if not self.enabled:
            return False
        
        if current_loss >= max_loss:
            alert_key = f"daily_loss_{current_loss:.2f}"
            if alert_key not in self.alerts_sent:
                self.alerts_sent.add(alert_key)
                message = (
                    f"Daily loss limit reached: ${current_loss:.2f}/{max_loss:.2f}"
                )
                return self.send_alert(message, 'critical')
        
        return False
    
    def send_trade_notification(self, pair: str, direction: str, amount: float,
                                result: str, profit: float) -> bool:
        """
        Send notification about a trade
        
        Args:
            pair: Trading pair
            direction: Trade direction
            amount: Trade amount
            result: Trade result
            profit: Profit/loss
        
        Returns:
            True if notification was sent
        """
        if not self.enabled:
            return False
        
        emoji = '✅' if result == 'win' else '❌'
        message = (
            f"{emoji} Trade: {pair} | {direction.upper()} | "
            f"${amount:.2f} | {result.upper()} | "
            f"Profit: ${profit:.2f}"
        )
        
        return self.send_alert(message, 'success' if result == 'win' else 'error')
    
    def send_strategy_update(self, message: str) -> bool:
        """
        Send notification about strategy update
        
        Args:
            message: Update message
        
        Returns:
            True if notification was sent
        """
        if not self.enabled:
            return False
        
        return self.send_alert(f"🔄 Strategy: {message}", 'info')
    
    def send_error_alert(self, error: str, context: str = "") -> bool:
        """
        Send error alert
        
        Args:
            error: Error message
            context: Additional context
        
        Returns:
            True if alert was sent
        """
        if not self.enabled:
            return False
        
        message = f"Error: {error}"
        if context:
            message += f"\nContext: {context}"
        
        return self.send_alert(message, 'error')
    
    def reset_alerts(self):
        """Reset all sent alerts"""
        self.alerts_sent = set()
