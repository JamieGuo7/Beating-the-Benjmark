import numpy as np
import pandas as pd
import yfinance as yf
from pypfopt import black_litterman, BlackLittermanModel, EfficientFrontier

from trader.config import TARGET_MODE


def _solve(ef, method, risk_aversion):
    ef.add_constraint(lambda w: w >= 0)
    objectives = {
        'max_sharpe': ef.max_sharpe,
        'min_volatility': ef.min_volatility,
        'max_quadratic_utility': lambda: ef.max_quadratic_utility(risk_aversion=risk_aversion),
    }
    if method not in objectives:
        raise ValueError(f"Unknown method: {method}")
    objectives[method]()
    return ef.clean_weights(), ef.portfolio_performance(verbose=False)


class PortfolioOptimiser:
    def __init__(self, cov_df, risk_aversion=2.5, tau=0.025, view_mode=None):
        """
        view_mode: which return to feed the optimiser, two options:
            "total"    - the stock's own return, e.g. +2%. Used directly as a view.
            "residual" - how much it beats the average stock, e.g. +2% = "2% better
                         than the market". The market's expected return is added
                         back before these become views.

        Defaults to config.TARGET_MODE. When loading an older run, pass the
        "target_mode" from its manifest.json, since config may have changed since.
        """
        
        self.cov_df = cov_df.loc[~cov_df.index.duplicated(), ~cov_df.columns.duplicated()]
        self.risk_aversion = risk_aversion
        self.tau = tau
        self.view_mode = view_mode or TARGET_MODE
        if self.view_mode not in ('total', 'residual'):
            raise ValueError(f"view_mode must be 'total' or 'residual', got {self.view_mode!r}")

        self.last_weights = None

    @staticmethod
    def get_market_caps(tickers):
        print(f"[*] Fetching market caps for {len(tickers)} tickers...")
        info = yf.Tickers(" ".join(tickers)).tickers
        return pd.Series({t: info[t].info.get('marketCap', 1e9) for t in tickers})

    def align_data(self, forecast_df):
        if 'ticker' in forecast_df.columns:
            forecast_df = forecast_df.set_index('ticker')
        tickers = forecast_df.index.intersection(self.cov_df.index).tolist()
        if not tickers:
            raise ValueError("No common tickers between forecasts and covariance matrix")
        print(f"[ok] Aligned {len(tickers)} tickers")
        return forecast_df.loc[tickers], self.cov_df.loc[tickers, tickers], tickers

    def calculate_omega(self, S, rmses):
        return np.diag(self.tau * np.diag(S) * (rmses / rmses.mean()) ** 2)

    def optimise_black_litterman(self, tickers_raw, forecast_df, mcaps=None,
                                 method='max_sharpe', verbose=True):
        forecast_df = (forecast_df.drop_duplicates(subset='ticker')
                                  .loc[lambda d: d['ticker'].isin(tickers_raw)]
                                  .dropna(subset=['forecast_return', 'test_rmse']))
        df, S, tickers = self.align_data(forecast_df)

        views = df['forecast_return'] / 100
        rmses = df['test_rmse'].values
        mcaps = (pd.Series(mcaps).reindex(tickers).fillna(1e9) if mcaps is not None
                 else self.get_market_caps(tickers))

        pi = black_litterman.market_implied_prior_returns(
            mcaps, risk_aversion=self.risk_aversion, cov_matrix=S
        )

        if self.view_mode == 'residual':
            market_level = float(pi @ (mcaps / mcaps.sum()))
            views = views + market_level
            if verbose:
                print(f"[i] Residual views: added market level {market_level:+.4%} from the prior.")

        omega = self.calculate_omega(S, rmses)
        bl = BlackLittermanModel(S, pi=pi, absolute_views=views.to_dict(), omega=omega, tau=self.tau)
        ret_bl = bl.bl_returns()

        weights, performance = _solve(EfficientFrontier(ret_bl, bl.bl_cov()), method, self.risk_aversion)
        self.last_weights = weights

        diagnostics = self.generate_diagnostics(df, S, rmses, omega, ret_bl)
        if verbose:
            self.print_report(weights, performance, diagnostics, df)

        return {'weights': weights, 'performance': performance,
                'bl_returns': ret_bl, 'diagnostics': diagnostics}

    def optimise_markowitz(self, forecast_df, method='max_sharpe'):
        df, S, _ = self.align_data(forecast_df)
        weights, performance = _solve(EfficientFrontier(df['forecast_return'] / 100, S),
                                      method, self.risk_aversion)
        self.last_weights = weights
        return {'weights': weights, 'performance': performance}

    def generate_diagnostics(self, df, S, rmses, omega, ret_bl):
        omega_diag = np.diag(omega)
        vols = np.sqrt(np.diag(S))
        cols = ['forecast_return', 'test_rmse']
        return {
            'tau': self.tau,
            'omega_min': omega_diag.min(),
            'omega_max': omega_diag.max(),
            'omega_mean': omega_diag.mean(),
            'uncertainty_ratio': omega_diag.mean() / np.diag(self.tau * S).mean(),
            'rmse_min': rmses.min(),
            'rmse_max': rmses.max(),
            'rmse_mean': rmses.mean(),
            'vol_min': vols.min(),
            'vol_max': vols.max(),
            'vol_mean': vols.mean(),
            'rmse_vol_ratio_mean': (rmses / vols).mean(),
            'posterior_return_mean': ret_bl.mean(),
            'posterior_return_min': ret_bl.min(),
            'posterior_return_max': ret_bl.max(),
            'top_confident': df.nsmallest(3, 'test_rmse')[cols].to_dict('index'),
            'least_confident': df.nlargest(3, 'test_rmse')[cols].to_dict('index'),
        }

    def print_report(self, weights, performance, d, forecast_df):
        print("\n--- BLACK-LITTERMAN DIAGNOSTICS ---")
        print(f"Tau: {d['tau']}")
        print(f"Omega: min {d['omega_min']:.6f}, max {d['omega_max']:.6f}, mean {d['omega_mean']:.6f}")
        print(f"Uncertainty ratio (view/prior): {d['uncertainty_ratio']:.2f}  (balanced: 0.1 to 10)")
        print(f"Mean RMSE/vol ratio: {d['rmse_vol_ratio_mean']:.2f}  (< 1 beats random)")

        for title, key in (("Most confident (lowest RMSE)", 'top_confident'),
                           ("Least confident (highest RMSE)", 'least_confident')):
            print(f"\n{title}:")
            for ticker, m in d[key].items():
                print(f"  {ticker:6}: forecast {m['forecast_return']:6.2f}% | RMSE {m['test_rmse']:.4f}")

        print(f"\nPosterior returns: mean {d['posterior_return_mean']:.4f}, "
              f"min {d['posterior_return_min']:.4f}, max {d['posterior_return_max']:.4f}")

        print("\n--- WEIGHTS ---")
        for ticker, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
            if w > 0.0001:
                print(f"  {ticker:6}: {w:7.2%}  (forecast {forecast_df.loc[ticker, 'forecast_return']:6.2f}%)")

        ret, vol, sharpe = performance
        print(f"\nExpected monthly return {ret:.2%}, volatility {vol:.2%}, Sharpe {sharpe:.3f}\n")

    def save_weights(self, filepath):
        if self.last_weights is None:
            raise ValueError("No weights to save. Run an optimisation first.")
        weights = pd.Series(self.last_weights, name='weight')
        weights[weights > 0.0001].sort_values(ascending=False).to_frame().to_csv(filepath)
        print(f"[*] Weights saved to {filepath}")