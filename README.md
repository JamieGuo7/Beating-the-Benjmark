# 🐟 Beating the Benjmark

Beating the Benjmark is a Warwick AI Society project by [Jamie Guo](https://github.com/JamieGuo7) and [Aaron Moorby](https://github.com/Aaronm3103). The aim is to use machine learning to build the best portfolio to hold for one month. 

## Meet Benji

Benji is the Warwick AI Society's pet fish, and our rival trader:

- Swims to the **left** of the tank: sell.
- Swims to the **right**: buy.

Benji was inspired by [Michael Reeves' video](https://www.youtube.com/watch?v=USKD3vPD6ZA).

We won this competition. Over the one-month competition we made **6.57%**, against Benji's **0.45%**.

## What we found

### One LSTM per stock

This is the approach we used in the competition. Afterwards we improved the features and retrained the models. Then we tested them on a year of unseen data.

- The forecasts were no better than guessing.
- The portfolio lost 3.2% while the index gained 16%.
- Each model only learned from one stock which isn't much data.

### One model for all stocks

Next we trained a single model on every stock together. 

This was for two reasons:
- One model can learn patterns that are shared across stocks.
- It also has more data to learn from.

We compared six types on 2019 to 2025 using walk-forward validation.

| Model | IC |
|---|---|
| Ridge regression | 0.060 |
| LightGBM (lambdarank) | 0.052 |
| MLP, ranking loss | 0.049 |
| MLP, squared error | 0.047 |
| LSTM, ranking loss | 0.046 |
| LSTM, squared error | 0.041 |
| Simple momentum or reversal rule | 0.007 |

- IC is how closely the predicted ranking matches the real one. It ranges from -1 to 1 where 0 is guessing and 1 is perfect.
- Ridge came out on top even though it is the simplest of the six.
- The gaps are small enough to be down to chance.

### Where ridge's score comes from

A lot of it is beta. Beta measures how much a stock moves with the market.

- Ranking stocks by beta alone gives an IC of 0.056.
- Ridge drops to about 0.033 once beta is taken out.
- So there is something left but not a lot.

### Did it beat the market?

No. We ran the portfolios from November 2025 to October 2026 with trading costs included.

| Portfolio | Return | Sharpe |
|---|---|---|
| Equal weight in every stock | +19.6% | 1.37 |
| ESGU (the index) | +16.0% | 1.02 |
| Ridge + Black-Litterman | +13.5% | 1.02 |
| One LSTM per stock + Black-Litterman | −3.2% | −0.56 |

- We beat the fish but not the market.
- One year is too short to say for certain.
- Companies that left ESGU before we started collecting data are missing, which makes the results look slightly better.

## How it works

### 1. Collect data

- 12 years of daily prices for about 350 US stocks from the ESGU index.
- Earnings dates for each company.

### 2. Build features

- 10 signals covering risk, liquidity, recent returns, trend and earnings news.
- We chose them to cover different things but some overlap.
- Each one is ranked against the other stocks that day. This stops one extreme value from dominating.

### 3. Forecast

- The model predicts how each stock will rank over the next 21 trading days (one month).

### 4. Build a portfolio

- Black-Litterman blends our forecasts with the market's own view.
- We then pick the weights with the best return for the risk.

### 5. Test it

- Models only train on the past. There is a 21-day gap before each test period.
- We decide using today's closing prices and trade at tomorrow's close. This ensures we never trade at a price we couldn't have got.
- Transaction costs are included.
- Everything is compared with ESGU.

## Running it

Python 3.13, from the repo root:

```bash
pip install tensorflow scikit-learn lightgbm pandas numpy yfinance ta pyportfolioopt joblib matplotlib pytest

python -m trader.data.collector         # download the data
python -m trader.v3.run ridge           # train and score a model
python -m trader.v3.run --report        # compare every saved model with ridge
pytest tests/
```

## Read more
- [The plan for the six-model test](docs/v3-plan.md)
- [Every model we've tried](docs/models_tried.md)
- [Overview of the original competition version](docs/overview.md)
