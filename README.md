# PocketOption ML Bot 🤖

An **improved and refactored** automated trading bot for PocketOption using Machine Learning and Technical Analysis.

## ✨ Features

### Core Features
- **Machine Learning Predictions** - Uses LogisticRegression with improved training
- **Technical Indicators** - SMA, MACD, RSI with proper validation
- **Automated Trade Execution** - Fully automated trading with risk management
- **Trade Logging** - Comprehensive logging of all trades and indicators
- **Connection Resilience** - Auto-reconnect with exponential backoff

### New Improvements
- ✅ **Risk Management** - Configurable stop-loss, max daily loss, position sizing
- ✅ **Performance Tracking** - Win rate, profit factor, Sharpe ratio, and more
- ✅ **Enhanced ML Model** - Better training, validation, and feature scaling
- ✅ **Data Validation** - Validates all candle data before processing
- ✅ **Configuration Management** - Easy configuration via .env file
- ✅ **Alert System** - Optional Telegram alerts for important events
- ✅ **Performance Dashboard** - HTML dashboard with metrics and charts
- ✅ **Error Handling** - Comprehensive error handling and recovery
- ✅ **Modular Architecture** - Easy to extend with new strategies

## 📁 Project Structure

```
PocketOptionML-Bot/
├── ai_po.py                    # Main entry point
├── config.py                   # Configuration settings
├── base_bot.py                 # Base bot class with shared functionality
├── requirements.txt            # Python dependencies
├── .env.example                # Example environment variables
├── .gitignore                  # Git ignore rules
├── README.md                   # This file
├── strategies/                 # Trading strategies
│   ├── __init__.py
│   └── ml_strategy.py          # ML-based strategy
└── utils/                      # Utility modules
    ├── __init__.py
    ├── logger.py               # Enhanced logging
    ├── data_validator.py       # Data validation
    ├── indicators.py           # Technical indicators
    ├── risk_manager.py         # Risk management
    ├── performance_tracker.py  # Performance tracking
    └── alerts.py               # Alert management
```

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/freeinc24/PocketOptionML-Bot.git
cd PocketOptionML-Bot
```

### 2. Create Virtual Environment (Recommended)

```bash
# Linux/Mac
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
# Install Python packages
pip install -r requirements.txt

# Install TA-Lib (required for technical indicators)
# Linux:
sudo apt-get install python3-ta-lib

# Windows:
pip install TA-Lib

# Install PocketOption API library
pip install git+https://github.com/freeinc24/BinaryOptionsToolsV2.git
```

### 4. Configure the Bot

```bash
# Copy example configuration
cp .env.example .env

# Edit .env file with your settings
nano .env  # or use any text editor
```

Required settings in `.env`:
- `POCKETOPTION_SSID` - Your PocketOption session ID (required)
- `POCKETOPTION_DEMO` - Set to `True` for demo mode, `False` for real trading

Optional settings:
- `MIN_PAYOUT` - Minimum payout percentage (default: 90)
- `PERIOD` - Candle period in seconds (default: 60)
- `EXPIRATION` - Trade expiration in seconds (default: 60)
- `TRADE_AMOUNT` - Amount to trade per position (default: 1.0)
- And many more... (see .env.example)

### 5. Run the Bot

```bash
# Start the ML bot
python ai_po.py

# Or with custom settings
POCKETOPTION_DEMO=True python ai_po.py
```

## 📊 Configuration Options

### Trading Settings
| Variable | Default | Description |
|----------|---------|-------------|
| `MIN_PAYOUT` | 90 | Minimum payout percentage to trade |
| `PERIOD` | 60 | Candle period in seconds (5, 60, 300, 600) |
| `EXPIRATION` | 60 | Trade expiration in seconds |
| `TRADE_AMOUNT` | 1.0 | Amount to trade per position (USD) |

### Risk Management
| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_CONSECUTIVE_LOSSES` | 5 | Stop after this many consecutive losses |
| `MAX_DAILY_LOSS_PCT` | 0.10 | Stop after losing this % of initial balance |
| `RISK_PER_TRADE_PCT` | 0.01 | Risk this % of balance per trade |
| `MAX_TRADES_PER_MINUTE` | 10 | Max trades per minute |
| `MAX_TRADES_PER_CYCLE` | 5 | Max trades per cycle |

### ML Model Settings
| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_TRAIN_INTERVAL` | 600 | Model retraining interval (seconds) |
| `MIN_TRAINING_SAMPLES` | 100 | Minimum samples for model training |
| `USE_SCALING` | True | Use feature scaling for ML model |

### Strategy Settings
| Variable | Default | Description |
|----------|---------|-------------|
| `CYCLE_TIME` | 300 | Strategy cycle time (seconds) |
| `MIN_HISTORY_LENGTH` | 60 | Minimum history length for analysis |
| `MIN_DF_LENGTH` | 40 | Minimum DataFrame length for trading |
| `WATCHLIST_SIZE` | 5 | Number of pairs to watch |

### Monitoring & Alerts
| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_ALERTS` | False | Enable Telegram alerts |
| `TELEGRAM_BOT_TOKEN` | - | Telegram bot token |
| `TELEGRAM_CHAT_ID` | - | Telegram chat ID |
| `ALERT_WIN_RATE_THRESHOLD` | 0.50 | Alert when win rate drops below this |
| `TRACK_PERFORMANCE` | True | Track performance metrics |

## 🤖 How It Works

### 1. Data Collection
- Fetches candle data from PocketOption API
- Validates and cleans all incoming data
- Maintains history for each trading pair

### 2. Technical Analysis
- Calculates SMA (12, 26 periods)
- Calculates MACD (12, 26, 9)
- Calculates RSI (14 periods)
- Generates trading signals based on indicator crossovers

### 3. Machine Learning
- Uses LogisticRegression model
- Features: SMA difference, MACD histogram, RSI, and more
- Retrains model periodically with new data
- Uses feature scaling for better performance

### 4. Risk Management
- Limits position size based on account balance
- Stops trading after max consecutive losses
- Stops trading after max daily loss
- Limits trades per minute and per cycle

### 5. Trade Execution
- Executes trades based on combined TA + ML signals
- Waits for trade completion and checks results
- Logs all trades with full details
- Updates performance metrics

## 📈 Performance Tracking

The bot automatically tracks and logs:

- **Win Rate** - Percentage of winning trades
- **Profit Factor** - Average win / average loss
- **Total Profit** - Net profit/loss
- **Max Win/Loss Streak** - Longest winning/losing streak
- **Sharpe Ratio** - Risk-adjusted return
- **Sortino Ratio** - Downside risk-adjusted return

### Performance Dashboard

The bot generates an HTML dashboard (`logs/dashboard.html`) with:
- Real-time performance metrics
- Win/loss statistics
- Profit/loss charts
- Trade history

## 🔔 Alerts & Notifications

Configure Telegram alerts for:
- Trade executions
- Strategy updates
- Error notifications
- Risk warnings (win rate drops, consecutive losses, etc.)

## 🛡️ Safety Features

- **Demo Mode** - Test without risking real money
- **Data Validation** - Ensures all data is valid before trading
- **Error Handling** - Comprehensive error handling with auto-recovery
- **Connection Resilience** - Auto-reconnects if connection is lost
- **Risk Limits** - Multiple layers of risk protection

## 📝 Trade Logs

All trades are logged to CSV files:
- `logs/trades_log.csv` - All trade details
- `logs/indicators_log.csv` - Indicator values at time of trade

## 🔧 Customization

### Adding New Strategies

1. Create a new file in `strategies/`:
```python
# strategies/my_strategy.py
from base_bot import BaseBot

class MyStrategy(BaseBot):
    async def start(self):
        # Your strategy implementation
        pass
```

2. Update `ai_po.py` to use your strategy:
```python
from strategies.my_strategy import MyStrategy

async def main():
    bot = MyStrategy()
    await bot.start()
```

### Customizing Indicators

Edit `utils/indicators.py` to add new technical indicators or modify existing ones.

### Modifying Risk Management

Edit `utils/risk_manager.py` to customize risk management rules.

## 🐛 Troubleshooting

### Common Issues

**1. "ModuleNotFoundError: No module named 'TA-Lib'"**

Install TA-Lib:
```bash
# Linux
sudo apt-get install python3-ta-lib

# Windows
pip install TA-Lib
```

**2. "ModuleNotFoundError: No module named 'BinaryOptionsToolsV2'"**

Install the PocketOption API library:
```bash
pip install git+https://github.com/freeinc24/BinaryOptionsToolsV2.git
```

**3. Connection errors**

- Check your `POCKETOPTION_SSID` is correct
- Ensure you're connected to the internet
- Try running in demo mode first

**4. No trades being executed**

- Check `MIN_PAYOUT` - try lowering it
- Check if there are enough pairs with sufficient payout
- Check your balance is sufficient
- Check risk management settings aren't too restrictive

### Debug Mode

Run with DEBUG logging:
```bash
LOG_LEVEL=DEBUG python ai_po.py
```

## 📜 License

This project is for **educational purposes only**. Trade at your own risk.

## 🙏 Contributing

Contributions are welcome! Please open an issue or pull request for any improvements.

## 📞 Support

For questions or issues, please open a GitHub issue.

---

**Disclaimer**: This bot is for educational purposes only. Trading binary options involves significant risk. You may lose all of your invested capital. Past performance is not indicative of future results. Never trade with money you cannot afford to lose.
