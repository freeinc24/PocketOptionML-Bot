#!/usr/bin/env python3
"""
PocketOption ML Trading Bot - Main Entry Point

This is the refactored version of the original ai_po.py with:
- Better error handling
- Risk management
- Performance tracking
- Improved ML model
- Enhanced logging
- Configuration management

Usage:
    python ai_po.py

Configuration:
    Copy .env.example to .env and fill in your values
    Or set environment variables directly
"""
import asyncio
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import configuration first (to validate before other imports)
from config import config, SSID, DEMO

# Validate configuration
try:
    config.validate()
except ValueError as e:
    print(f"Configuration error: {e}")
    print("Please check your .env file or environment variables")
    sys.exit(1)

# Import bot components
from strategies.ml_strategy import MLStrategy
from utils.logger import setup_logger


def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = [
        'pandas',
        'numpy',
        'scikit-learn',
        'joblib',
        'TA-Lib',
        'python-dotenv',
        'requests'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print("Install them with: pip install " + " ".join(missing))
        return False
    
    return True


def check_api_library():
    """Check if BinaryOptionsToolsV2 is installed"""
    try:
        from BinaryOptionsToolsV2.pocketoption import PocketOptionAsync
        return True
    except ImportError:
        print("BinaryOptionsToolsV2 not found")
        print("Install it with: pip install git+https://github.com/freeinc24/BinaryOptionsToolsV2.git")
        return False


async def main():
    """Main entry point"""
    print("=" * 60)
    print("PocketOption ML Trading Bot")
    print("=" * 60)
    print(f"Demo Mode: {DEMO}")
    print(f"SSID: {'*' * len(SSID) if SSID else 'NOT SET'}")
    print("=" * 60)
    
    # Create and start bot
    bot = MLStrategy()
    
    try:
        await bot.start()
    except KeyboardInterrupt:
        print("\nBot stopped by user")
    except Exception as e:
        print(f"Bot error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Ensure proper cleanup
        try:
            await bot.stop()
        except:
            pass


if __name__ == "__main__":
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    if not check_api_library():
        sys.exit(1)
    
    # Run bot
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBot stopped")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
