import numpy as np
import pandas as pd
import pytest

from trader.data.features import TOTAL_TARGET_COL
from trader.v3 import metrics, models, spec
from trader.v3.panel import Panel, build_long, rank_to_unit
from trader.v3.views import grinold_kahn
from trader.v3.walkforward import Fold, heldout_fold, walk_forward

H = spec.HORIZON


# --- ranks ----------------------------------------------------------------

def test_ranks_only_look_at_their_own_date():
    df = pd.DataFrame({'Date': ['a'] * 4 + ['b'] * 4, 'v': [3.0, 1.0, np.nan, 2.0, 5, 6, 7, 8]})
    before = rank_to_unit(df['v'], df['Date'])
    shuffled = df.copy()
    shuffled.loc[df['Date'] == 'b', 'v'] = [-100.0, 40.0, 0.5, np.nan]
    after = rank_to_unit(shuffled['v'], shuffled['Date'])
    pd.testing.assert_series_equal(before[df['Date'] == 'a'], after[df['Date'] == 'a'])
    assert before[df['Date'] == 'a'].tolist()[:2] == [1.0, -1.0]   # ends of [-1, 1]
    assert np.isnan(before.iloc[2])


# --- splits ---------------------------------------------------------------

@pytest.fixture
def calendar():
    return pd.bdate_range("2014-01-01", "2026-12-10")


def test_purge_keeps_every_target_window_inside_its_split(calendar):
    folds = walk_forward(calendar, first_valid=260)
    assert folds, "no folds"
    for f in folds:
        assert f.train.max() + H < f.val.min(), f.year
        assert f.val.max() + H < f.test.min(), f.year
        assert f.test.min() >= f.val.max()
        # The test target ends inside its own year.
        assert all(calendar[f.test + H].year == f.year)


def test_walk_forward_cannot_reach_a_target_after_the_cutoff(calendar):
    cutoff = pd.Timestamp(spec.CUTOFF)
    for f in walk_forward(calendar, first_valid=260):
        for idx in (f.train, f.val, f.test):
            assert calendar[idx + H].max() <= cutoff


def test_first_test_year_has_three_years_of_training(calendar):
    folds = walk_forward(calendar, first_valid=260)
    assert (calendar[folds[0].val[0]] - calendar[260]).days >= 3 * 365


def test_heldout_matches_the_backtest_dates():
    days = pd.bdate_range("2014-01-01", "2026-12-10")
    f = heldout_fold(days, first_valid=260, cutoff="2025-10-31")
    assert days[f.test[0]] == pd.Timestamp("2025-11-03")
    assert days[f.test + H].max() <= pd.Timestamp("2026-10-31")
    assert days[f.val + H].max() <= pd.Timestamp("2025-10-31")


def test_panel_blanks_every_target_ending_after_the_cutoff():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=320)
    tickers = [f"T{i:02d}" for i in range(55)]
    frames = []
    for t in tickers:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
        frames.append(pd.DataFrame({'Date': days, 'Ticker': t, 'Open': close, 'High': close * 1.01,
                                    'Low': close * 0.99, 'Close': close,
                                    'Volume': rng.integers(1e5, 1e6, len(days))}))
    cutoff = days[300]
    long = build_long(pd.concat(frames), {t: 'S' for t in tickers}, cutoff=cutoff)
    known = long[long[TOTAL_TARGET_COL].notna()]
    assert len(known) and (known['target_end'] <= cutoff).all()
    assert long.loc[long['target_end'] > cutoff, 'y'].isna().all()
    assert long.loc[long['valid'], spec.FEATURES].abs().max().max() <= 1.0


# --- losses, tests, views -------------------------------------------------

def test_listnet_matches_a_hand_computed_value():
    tf = pytest.importorskip("tensorflow")
    pred = tf.constant([[1.0, 0.0, -1.0, 50.0]])
    y = tf.constant([[1.0, 0.0, -1.0, 0.0]])
    mask = tf.constant([[True, True, True, False]])   # the 4th is not in the list
    # k = 1 and pred = y, so the loss is the entropy of softmax([1, 0, -1]):
    # p = (0.66524, 0.24473, 0.09003), -sum p ln p = 0.83241.
    assert float(models.listnet(pred, y, mask, k=1.0)) == pytest.approx(0.83241, abs=1e-4)


def test_holm_with_one_design_is_the_raw_p():
    assert metrics.holm({'a': 0.03}) == {'a': 0.03}
    assert metrics.holm({'a': 0.01, 'b': 0.04, 'c': 0.03}) == pytest.approx(
        {'a': 0.03, 'b': 0.06, 'c': 0.06})


def test_grinold_kahn_views_on_a_toy_example():
    q, omega = grinold_kahn([1.0, 2.0, 3.0], [0.1, 0.2, 0.1], ic_val=0.1, shrink=0.5, tau=0.5)
    z = np.sqrt(1.5)                     # (3 - 2) / population sd of (1, 2, 3)
    assert q == pytest.approx([-0.05 * 0.1 * z, 0.0, 0.05 * 0.1 * z])
    assert np.diag(omega) == pytest.approx(0.5 * np.array([0.01, 0.04, 0.01]) * (1 - 0.05 ** 2))
    assert omega[0, 1] == 0


def test_ic_and_spread_on_a_perfect_score():
    outcome = np.tile(np.arange(60, dtype=float), (3, 1))
    assert metrics.ic_by_date(outcome, outcome) == pytest.approx([1, 1, 1])
    book = metrics.decile_book(outcome, outcome)
    assert (book['gross'] > 0).all() and book['turnover'].iloc[1:].eq(0).all()


# --- every design fits and predicts on a toy panel ------------------------

@pytest.fixture
def toy():
    rng = np.random.default_rng(1)
    D, N, F = 260, 60, len(spec.FEATURES)
    X = rng.uniform(-1, 1, (D, N, F)).astype(np.float32)
    y = np.clip(X[..., 0] + rng.normal(0, 0.5, (D, N)), -1, 1).astype(np.float32)
    panel = Panel(dates=pd.bdate_range("2020-01-01", periods=D), tickers=[f"T{i}" for i in range(N)],
                  X=X, y=y, resid=y.copy(), valid=np.ones((D, N), bool),
                  sector=np.arange(N) % 3, sector_names=['a', 'b', 'c'],
                  naive={k: y.copy() for k in spec.NAIVE})
    fold = Fold(2020, np.arange(30, 160, 5), np.arange(180, 220, 5), np.arange(230, 260, 21))
    return panel, fold


@pytest.mark.parametrize("name", spec.FITTED)
def test_every_design_learns_a_planted_signal(toy, name, monkeypatch):
    if name != 'ridge' and name != 'LR':
        pytest.importorskip("tensorflow")
    monkeypatch.setattr(spec, 'SEEDS', (0,))
    monkeypatch.setattr(spec, 'MAX_EPOCHS', 3)
    panel, fold = toy
    scores = models.make(name).fit(panel, fold).predict(panel, fold.test)
    assert scores.shape == (len(fold.test), len(panel.tickers))
    assert np.nanmean(metrics.ic_by_date(scores, panel.y[fold.test])) > 0.2
