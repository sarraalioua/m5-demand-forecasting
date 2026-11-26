# shared settings for all the scripts
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports"

STORE = "CA_1"          # only one store, the full M5 is too heavy for my laptop
START_DAY = 1000        # keep ~2.6 years of history (d_1000 -> d_1941)
HORIZON = 28            # same horizon as the competition

# 3 backtest windows of 28 days, the last one is the "real" test
# each tuple = (first day of the forecast window)
FOLDS = [1858, 1886, 1914]

SEED = 42
