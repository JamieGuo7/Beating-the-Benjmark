# Everything that defines a Model Training Run.
# Why each value is what it is: docs/config.md
#
# Runs are written to runs/{FORECAST_NAME}_{VERSION_NAME}_{MODEL_NAME}/.
# Bump VERSION_NAME whenever anything else in this file changes.

FORECAST_NAME = "esgu_november_refresh"
VERSION_NAME = "v2"   # v1 baseline, v2 current, v3 reserved for pooled LSTM
MODEL_NAME = "lstm"


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------
FORECAST_HORIZON_DAYS = 21

# "total" (forward log return) or "residual" (minus the cross-sectional mean)
TARGET_MODE = "total"

TARGET_COL = (
    f"{FORECAST_HORIZON_DAYS} Day Forward Residual Return"
    if TARGET_MODE == "residual"
    else f"{FORECAST_HORIZON_DAYS} Day Forward Return"
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# Last bar the models may see. None = all data (live run); set a date to backtest.
DATA_CUTOFF = "2025-10-31"

# Price file to read, e.g. "2026-11-01". None = newest.
PRICE_VINTAGE = None


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
# Order matters since old Model Sets rely on it. Comments are cross-sectional IC.
FEATURE_COLS = [
    # Risk
    'beta_252',        # +0.041
    'realised_vol',    # +0.041
    
    # Lottery demand
    'max_ret_21d',     # +0.024
    
    # Liquidity and size
    'amihud',          # +0.020
    'dollar_vol',      # -0.012
    
    # Reversal
    'ret_5d',          # -0.011
    'ret_21d',         # -0.016
    'dist_high52w',    # -0.020
    
    # Trend quality
    'adx_slope',       # -0.006
    
    # News
    'ear_2d',
]


# ---------------------------------------------------------------------------
# Cross-section
# ---------------------------------------------------------------------------
# Rank each feature across that day's tickers instead of scaling per ticker.
CROSS_SECTIONAL_RANK = True

# Dates with fewer tickers than this are dropped.
MIN_CROSS_SECTION = 50


# ---------------------------------------------------------------------------
# Sequence and Split
# ---------------------------------------------------------------------------
WINDOW = 30
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.005


def run_name(forecast_name=None, version_name=None, model_name=None):
    """Directory name for a Model Training Run; defaults to the next run."""
    return "_".join([
        forecast_name or FORECAST_NAME,
        version_name or VERSION_NAME,
        model_name or MODEL_NAME,
    ])
