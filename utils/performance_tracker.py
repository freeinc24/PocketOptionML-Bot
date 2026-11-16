"""
Performance tracking and dashboard generation
"""
import pandas as pd
import os
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path
from config import LOG_TRADES, PERFORMANCE_DASHBOARD, TRACK_PERFORMANCE


class PerformanceTracker:
    """
    Tracks trading performance and generates reports
    """
    
    def __init__(self, log_file: str = LOG_TRADES):
        """
        Initialize performance tracker
        
        Args:
            log_file: Path to trade log CSV file
        """
        self.log_file = log_file
        self.trades_df = self._load_trades()
    
    def _load_trades(self) -> pd.DataFrame:
        """Load trades from CSV file"""
        if not os.path.exists(self.log_file):
            return pd.DataFrame()
        
        try:
            df = pd.read_csv(self.log_file)
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            return df
        except Exception as e:
            print(f"Error loading trades: {e}")
            return pd.DataFrame()
    
    def add_trade(self, trade_data: Dict) -> None:
        """
        Add a trade to the log
        
        Args:
            trade_data: Dictionary with trade data
        """
        if not TRACK_PERFORMANCE:
            return
        
        # Ensure directory exists
        Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
        
        # Convert DataFrame to CSV
        df = pd.DataFrame([trade_data])
        
        # Append to file
        header = not os.path.exists(self.log_file)
        df.to_csv(self.log_file, mode='a', header=header, index=False)
        
        # Update in-memory DataFrame
        self.trades_df = pd.concat([self.trades_df, df], ignore_index=True)
    
    def get_metrics(self) -> Dict[str, float]:
        """
        Calculate performance metrics
        
        Returns:
            Dictionary with performance metrics
        """
        if self.trades_df.empty:
            return {
                'total_trades': 0,
                'wins': 0,
                'losses': 0,
                'win_rate': 0.0,
                'total_profit': 0.0,
                'avg_win': 0.0,
                'avg_loss': 0.0,
                'profit_factor': 0.0,
                'max_winning_streak': 0,
                'max_losing_streak': 0,
                'sharpe_ratio': 0.0,
                'sortino_ratio': 0.0
            }
        
        # Calculate basic metrics
        total_trades = len(self.trades_df)
        wins = len(self.trades_df[self.trades_df['result'] == 'win'])
        losses = total_trades - wins
        win_rate = wins / total_trades if total_trades > 0 else 0
        
        # Calculate profit/loss
        if 'profit' in self.trades_df.columns:
            total_profit = self.trades_df['profit'].sum()
            winning_trades = self.trades_df[self.trades_df['result'] == 'win']
            losing_trades = self.trades_df[self.trades_df['result'] == 'loss']
            
            avg_win = winning_trades['profit'].mean() if len(winning_trades) > 0 else 0
            avg_loss = losing_trades['profit'].mean() if len(losing_trades) > 0 else 0
            profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        else:
            total_profit = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
        
        # Calculate streaks
        max_winning_streak = self._calculate_max_streak('win')
        max_losing_streak = self._calculate_max_streak('loss')
        
        # Calculate risk-adjusted returns
        sharpe_ratio = self._calculate_sharpe_ratio()
        sortino_ratio = self._calculate_sortino_ratio()
        
        return {
            'total_trades': total_trades,
            'wins': wins,
            'losses': losses,
            'win_rate': win_rate,
            'total_profit': total_profit,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_winning_streak': max_winning_streak,
            'max_losing_streak': max_losing_streak,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio
        }
    
    def _calculate_max_streak(self, result: str) -> int:
        """Calculate maximum winning or losing streak"""
        if self.trades_df.empty or result not in self.trades_df['result'].values:
            return 0
        
        streak = 0
        max_streak = 0
        
        for trade_result in self.trades_df['result']:
            if trade_result == result:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
        
        return max_streak
    
    def _calculate_sharpe_ratio(self, risk_free_rate: float = 0.0) -> float:
        """Calculate Sharpe ratio"""
        if 'profit' not in self.trades_df.columns:
            return 0.0
        
        returns = self.trades_df['profit'].dropna()
        if len(returns) < 2:
            return 0.0
        
        mean_return = returns.mean()
        std_return = returns.std()
        
        if std_return == 0:
            return 0.0
        
        return (mean_return - risk_free_rate) / std_return
    
    def _calculate_sortino_ratio(self, risk_free_rate: float = 0.0) -> float:
        """Calculate Sortino ratio (only downside deviation)"""
        if 'profit' not in self.trades_df.columns:
            return 0.0
        
        returns = self.trades_df['profit'].dropna()
        if len(returns) < 2:
            return 0.0
        
        mean_return = returns.mean()
        downside_returns = returns[returns < 0]
        
        if len(downside_returns) == 0:
            return 0.0
        
        downside_std = downside_returns.std()
        
        if downside_std == 0:
            return 0.0
        
        return (mean_return - risk_free_rate) / downside_std
    
    def get_recent_performance(self, days: int = 7) -> Dict[str, float]:
        """
        Get performance for recent period
        
        Args:
            days: Number of days to look back
        
        Returns:
            Dictionary with recent performance metrics
        """
        if self.trades_df.empty or 'timestamp' not in self.trades_df.columns:
            return {}
        
        cutoff = datetime.now() - pd.Timedelta(days=days)
        recent_trades = self.trades_df[self.trades_df['timestamp'] >= cutoff]
        
        if recent_trades.empty:
            return {}
        
        total_trades = len(recent_trades)
        wins = len(recent_trades[recent_trades['result'] == 'win'])
        losses = total_trades - wins
        win_rate = wins / total_trades if total_trades > 0 else 0
        
        if 'profit' in recent_trades.columns:
            total_profit = recent_trades['profit'].sum()
        else:
            total_profit = 0
        
        return {
            'total_trades': total_trades,
            'wins': wins,
            'losses': losses,
            'win_rate': win_rate,
            'total_profit': total_profit
        }
    
    def generate_dashboard(self, output_file: str = PERFORMANCE_DASHBOARD) -> str:
        """
        Generate HTML dashboard with performance metrics
        
        Args:
            output_file: Path to save dashboard HTML
        
        Returns:
            Path to generated dashboard
        """
        if not TRACK_PERFORMANCE:
            return ""
        
        metrics = self.get_metrics()
        recent_7d = self.get_recent_performance(7)
        recent_30d = self.get_recent_performance(30)
        
        # Ensure directory exists
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        # Generate HTML
        html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>PocketOption ML Bot - Performance Dashboard</title>
            <style>
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    margin: 0;
                    padding: 20px;
                    color: #333;
                }}
                .container {{
                    max-width: 1200px;
                    margin: 0 auto;
                }}
                .header {{
                    text-align: center;
                    color: white;
                    margin-bottom: 30px;
                }}
                .header h1 {{
                    margin: 0;
                    font-size: 2.5em;
                }}
                .header p {{
                    margin: 10px 0 0 0;
                    font-size: 1.1em;
                    opacity: 0.9;
                }}
                .cards {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 20px;
                    margin-bottom: 30px;
                }}
                .card {{
                    background: white;
                    border-radius: 10px;
                    padding: 20px;
                    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                }}
                .card h3 {{
                    margin: 0 0 10px 0;
                    color: #667eea;
                    font-size: 1.1em;
                }}
                .card .value {{
                    font-size: 2.5em;
                    font-weight: bold;
                    color: #333;
                }}
                .card .label {{
                    color: #666;
                    font-size: 0.9em;
                    margin-top: 5px;
                }}
                .positive {{
                    color: #28a745;
                }}
                .negative {{
                    color: #dc3545;
                }}
                .neutral {{
                    color: #6c757d;
                }}
                .section {{
                    background: white;
                    border-radius: 10px;
                    padding: 20px;
                    margin-bottom: 20px;
                    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                }}
                .section h2 {{
                    margin: 0 0 20px 0;
                    color: #667eea;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                }}
                th, td {{
                    padding: 12px;
                    text-align: left;
                    border-bottom: 1px solid #eee;
                }}
                th {{
                    background: #f8f9fa;
                    color: #667eea;
                    font-weight: 600;
                }}
                tr:hover {{
                    background: #f8f9fa;
                }}
                .progress-bar {{
                    width: 100%;
                    height: 20px;
                    background: #e9ecef;
                    border-radius: 10px;
                    overflow: hidden;
                    margin: 10px 0;
                }}
                .progress-fill {{
                    height: 100%;
                    border-radius: 10px;
                    transition: width 0.3s ease;
                }}
                .progress-fill.positive {{
                    background: linear-gradient(90deg, #28a745, #20c997);
                }}
                .progress-fill.negative {{
                    background: linear-gradient(90deg, #dc3545, #e74c3c);
                }}
                .last-updated {{
                    text-align: center;
                    color: white;
                    margin-top: 30px;
                    opacity: 0.8;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🤖 PocketOption ML Bot</h1>
                    <p>Performance Dashboard</p>
                    <p>Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>
                
                <div class="cards">
                    <div class="card">
                        <h3>Total Trades</h3>
                        <div class="value">{metrics['total_trades']}</div>
                        <div class="label">All-time trades executed</div>
                    </div>
                    <div class="card">
                        <h3>Win Rate</h3>
                        <div class="value {"positive" if metrics['win_rate'] >= 0.6 else "negative" if metrics['win_rate'] < 0.5 else "neutral"}">
                            {metrics['win_rate']:.1%}
                        </div>
                        <div class="label">{metrics['wins']} wins / {metrics['losses']} losses</div>
                        <div class="progress-bar">
                            <div class="progress-fill {"positive" if metrics['win_rate'] >= 0.6 else "negative" if metrics['win_rate'] < 0.5 else "neutral"}" 
                                 style="width: {metrics['win_rate'] * 100:.0f}%"></div>
                        </div>
                    </div>
                    <div class="card">
                        <h3>Total Profit</h3>
                        <div class="value {"positive" if metrics['total_profit'] >= 0 else "negative"}">
                            ${metrics['total_profit']:.2f}
                        </div>
                        <div class="label">Net profit/loss</div>
                    </div>
                    <div class="card">
                        <h3>Profit Factor</h3>
                        <div class="value {"positive" if metrics['profit_factor'] >= 1 else "negative"}">
                            {metrics['profit_factor']:.2f}
                        </div>
                        <div class="label">Avg Win / Avg Loss</div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>📊 Performance Metrics</h2>
                    <table>
                        <tr>
                            <th>Metric</th>
                            <th>Value</th>
                            <th>7 Days</th>
                            <th>30 Days</th>
                        </tr>
                        <tr>
                            <td><strong>Win Rate</strong></td>
                            <td>{metrics['win_rate']:.1%}</td>
                            <td>{recent_7d.get('win_rate', 0):.1%}</td>
                            <td>{recent_30d.get('win_rate', 0):.1%}</td>
                        </tr>
                        <tr>
                            <td><strong>Total Trades</strong></td>
                            <td>{metrics['total_trades']}</td>
                            <td>{recent_7d.get('total_trades', 0)}</td>
                            <td>{recent_30d.get('total_trades', 0)}</td>
                        </tr>
                        <tr>
                            <td><strong>Total Profit</strong></td>
                            <td>${metrics['total_profit']:.2f}</td>
                            <td>${recent_7d.get('total_profit', 0):.2f}</td>
                            <td>${recent_30d.get('total_profit', 0):.2f}</td>
                        </tr>
                        <tr>
                            <td><strong>Avg Win</strong></td>
                            <td>${metrics['avg_win']:.2f}</td>
                            <td>-</td>
                            <td>-</td>
                        </tr>
                        <tr>
                            <td><strong>Avg Loss</strong></td>
                            <td>${metrics['avg_loss']:.2f}</td>
                            <td>-</td>
                            <td>-</td>
                        </tr>
                        <tr>
                            <td><strong>Max Win Streak</strong></td>
                            <td>{metrics['max_winning_streak']}</td>
                            <td>-</td>
                            <td>-</td>
                        </tr>
                        <tr>
                            <td><strong>Max Loss Streak</strong></td>
                            <td>{metrics['max_losing_streak']}</td>
                            <td>-</td>
                            <td>-</td>
                        </tr>
                        <tr>
                            <td><strong>Sharpe Ratio</strong></td>
                            <td>{metrics['sharpe_ratio']:.2f}</td>
                            <td>-</td>
                            <td>-</td>
                        </tr>
                        <tr>
                            <td><strong>Sortino Ratio</strong></td>
                            <td>{metrics['sortino_ratio']:.2f}</td>
                            <td>-</td>
                            <td>-</td>
                        </tr>
                    </table>
                </div>
                
                <div class="last-updated">
                    <p>Dashboard generated by PocketOption ML Bot</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        with open(output_file, 'w') as f:
            f.write(html)
        
        return output_file
    
    def update_dashboard(self):
        """Update the performance dashboard"""
        if TRACK_PERFORMANCE:
            self.generate_dashboard()
