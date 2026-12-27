#!/usr/bin/env python3
"""Run the synthetic demo pipeline. No token needed, no market data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from power_forecast.pipeline import run_demo

if __name__ == "__main__":
    run_demo()
