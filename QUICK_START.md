# Quick Start Guide 🚀

## 1. Install Dependencies

```bash
# Clone the repository
git clone https://github.com/freeinc24/PocketOptionML-Bot.git
cd PocketOptionML-Bot

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate     # Windows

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

## 2. Configure the Bot

```bash
# Copy example configuration
cp .env.example .env

# Edit .env file
nano .env  # or use any text editor
```

### Required Settings
```env
POCKETOPTION_SSID=your_ssid_here
POCKETOPTION_DEMO=True
```

### Recommended Settings for Testing
```env
# Trading
MIN_PAYOUT=80
PERIOD=60
EXPIRATION=60
TRADE_AMOUNT=1.0

# Risk Management
MAX_CONSECUTIVE_LOSSES=5
MAX_DAILY_LOSS_PCT=0.20
RISK_PER_TRADE_PCT=0.02
MAX_TRADES_PER_MINUTE=5

# ML Model
MODEL_TRAIN_INTERVAL=300
MIN_TRAINING_SAMPLES=50
USE_SCALING=True

# Strategy
CYCLE_TIME=300
WATCHLIST_SIZE=3

# Logging
LOG_LEVEL=INFO
```

## 3. Run the Bot

```bash
# Start the bot
python ai_po.py

# Or with custom SSID
POCKETOPTION_SSID=your_ssid python ai_po.py

# Run in demo mode explicitly
POCKETOPTION_DEMO=True python ai_po.py
```

## 4. Monitor Performance

The bot will create the following files:

- `logs/bot.log` - Detailed log of all bot activities
- `logs/trades_log.csv` - CSV file with all trade history
- `logs/indicators_log.csv` - CSV file with indicator values
- `logs/dashboard.html` - HTML dashboard with performance metrics
- `models/ml_model.pkl` - Saved ML model

## 5. Common Commands

### Run in Debug Mode
```bash
LOG_LEVEL=DEBUG python ai_po.py
```

### Run with Specific Configuration
```bash
POCKETOPTION_DEMO=True MIN_PAYOUT=85 TRADE_AMOUNT=0.5 python ai_po.py
```

### Check Dependencies
```bash
pip check
```

## 6. Troubleshooting

### "No module named 'TA-Lib'"
```bash
# Linux
sudo apt-get install python3-ta-lib

# Windows
pip install TA-Lib
```

### "No module named 'BinaryOptionsToolsV2'"
```bash
pip install git+https://github.com/freeinc24/BinaryOptionsToolsV2.git
```

### "POCKETOPTION_SSID is required"
Make sure you've set the SSID in your .env file or environment variable.

### No trades being executed
- Check MIN_PAYOUT - try lowering it
- Check if there are enough OTC pairs with sufficient payout
- Check your balance is sufficient
- Check risk management settings

## 7. View Performance Dashboard

After running the bot, open the dashboard in your browser:
```bash
# Linux
xdg-open logs/dashboard.html

# Mac
open logs/dashboard.html

# Windows
start logs/dashboard.html
```

## 8. Stop the Bot

Press `Ctrl+C` to stop the bot gracefully.

## 9. Next Steps

- Review the performance metrics in `logs/dashboard.html`
- Adjust configuration in `.env` based on performance
- Try different risk management settings
- Monitor logs for any errors or warnings
- Consider setting up Telegram alerts for notifications

---

**Need Help?** Check the full README.md for detailed documentation.
