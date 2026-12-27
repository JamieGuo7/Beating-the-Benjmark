"""
Every value that defines the v3 design grid, in one place (see docs/v3-plan.md).

Frozen with the plan. Changing anything here after a design has been fitted
makes the earlier results incomparable: say so in docs/models_tried.md.
"""

from trader.config import DATA_CUTOFF, FEATURE_COLS, FORECAST_HORIZON_DAYS, MIN_CROSS_SECTION

FEATURES = list(FEATURE_COLS)
HORIZON = FORECAST_HORIZON_DAYS          # trading days in the forward-return target
CUTOFF = DATA_CUTOFF                     # walk-forward never scores a target ending after this
MIN_STOCKS = MIN_CROSS_SECTION           # dates with fewer valid stocks are skipped

# Features that may be missing on an otherwise valid row; ranked as 0.
MAY_BE_MISSING = ['ear_2d']

# Walk-forward
MIN_TRAIN_YEARS = 3                      # first test year needs this much training
REBALANCE_EVERY = 21                     # test dates, from each test year's first day
TRAIN_STRIDE = 5                         # train/val dates: every 5th trading day

# Neural models
WINDOW = 21                              # LSTM sequence length
MLP_HIDDEN = (32, 16)
LSTM_UNITS = 32
SECTOR_DIM = 2
DROPOUT = 0.1
LEARNING_RATE = 1e-3
MAX_EPOCHS = 100
PATIENCE = 10
SEEDS = (0, 1, 2)
LISTNET_K = 5.0

# Ridge and lambdarank
RIDGE_ALPHA = 1.0
LAMBDARANK = dict(n_estimators=500, learning_rate=0.05, num_leaves=15,
                  min_child_samples=200, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, verbose=-1)
LAMBDARANK_GRADES = 5                    # per-date quantile grades as relevance labels
LAMBDARANK_EARLY_STOP = 50

# Scoring
FEE_BPS = 15.0                           # trader.evaluation.performance.DEFAULT_FEE_BPS
DECILE = 0.10
ALPHA = 0.05                             # Holm family-wise level for "beats ridge"

# Grinold-Kahn views
IC_SHRINK = 0.5                          # validation IC is multiplied by this
BL_TAU = 0.025                           # PortfolioOptimiser's tau; also scales Omega (deviation, see views.py)
BL_RISK_AVERSION = 2.5                   # PortfolioOptimiser's default

# Fitted designs, in the order they were run. Naive signals are scored but never counted.
FITTED = ['ridge', 'LR', 'M-mse', 'M-list', 'L-mse', 'L-list']
NAIVE = ['reversal', 'momentum']
