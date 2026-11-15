from types import SimpleNamespace

import pandas as pd
import pytest

from trader.data import features


@pytest.fixture(autouse=True, scope="session")
def no_earnings_files():
    """Feature tests don't read data/raw/earnings/ - it's gitignored, so a fresh clone won't have it."""
    empty = pd.DataFrame({"Ticker": pd.Series(dtype=str), "ann_date": pd.Series(dtype="datetime64[ns]")})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(features, "earnings", SimpleNamespace(load=lambda *a, **k: empty))
        yield
