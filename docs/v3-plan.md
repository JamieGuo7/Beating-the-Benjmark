# Plan: one model for all stocks

This is the plan for the six-model test in the [README](../README.md). Our first approach trained a separate LSTM for each stock and whilst that allowed us to process each forecast carefully, it also resulted in overfitting since we had more parameters than data. 

## The question

We tried much simpler models such as ridge regression which performed better on the same held out period. It was trained on all the stocks together. So we wanted to know:

- Is it better to train one model on every stock?
- If so, does a neural network beat ridge?

## The models

| Name | What it is | What it learns from |
|---|---|---|
| ridge | Ridge regression. This is the one to beat. | Squared error |
| LR | Decision trees (LightGBM) | Ranking |
| M-mse | Small neural network (MLP) | Squared error |
| M-list | Small neural network (MLP) | Ranking |
| L-mse | LSTM that sees the last 21 days | Squared error |
| L-list | LSTM that sees the last 21 days | Ranking |

We also score two simple rules that involve no training:

- **Reversal:** last month's losers bounce back.
- **Momentum:** the past year's winners keep winning.

## What goes in and what comes out

- **In:**
  - 10 features for each stock. Each one is ranked against the other stocks that day.
  - The stock's sector. Only the neural networks get this.
- **Out:**
  - How the stock will rank against the others over the next 21 trading days.

## How we test it

We use walk-forward validation. For instance, to predict 2019 we do this:

1. Train on the years up to 2017.
2. Validation on 2018. Take the model with the best performance on 2018.
3. Predict 2019.

Then we move forward a year and start again. This continues up to 2025.

**We don't have much history.** 

This is a weak spot of the test:

- Our prices only start in 2014, and some features need a year of prices first.
- So the first model trains on just three years (2015 to 2017).
  - Each later model gets one more year. The last one trains on 2015 to 2023.
- This may hold back the neural networks, because they usually need more data than ridge.
- Going further back is also a problem
  - Our stock list is recent, so older data would mostly cover companies we already know survived.

## How we decide who wins

- **Main score:**
  - IC. It measures how closely the predicted ranking matches the real one.
- **Beating ridge:**
  - The gap has to be statistically significant (p < 0.05).
  - We are comparing five models with ridge.
  - More models means more chances to get lucky.
  - So we raise the bar using a Holm correction.
- **We also report:**
  - The IC for each year.
  - How much trading is needed.
  - The gap between the top and bottom 10% of stocks.

## The final test

The best model gets one run on a held-out year from November 2025.

- We turn its scores into a portfolio using Black-Litterman.
- We compare that portfolio with:
  - ESGU
  - Holding every stock equally
- The model is confirmed if its IC is at least as good as ridge's.

We had already tested earlier models on this year, including a similar ridge model that did well. So this is not a perfectly clean test, because we had some idea of what to expect.

## Testing rules

- The held-out year isn't scored until the last step.
- Every model we train goes in [`models_tried.md`](models_tried.md).
- We use every stock we have ever seen in ESGU. Companies that left before we started collecting data are missing, so every result has to say so.

## What we changed

We made one change to the method. It came after we saw the held-out IC but before we ran the portfolio.

- The formula required for Black Litterman for forecast confidence was missing a scaling term called τ.
- Without it each forecast only got about 2% of the weight.
- We added it back with τ = 0.025.

## What happened

Ridge came out on top. The results are in the [README](../README.md#what-we-found).

<details>
<summary><b>Technical settings</b> (click to open)</summary>

These are the exact settings. They live in `trader/v3/spec.py`.

**Data**

- **Stocks:**
  - 349 stocks and 11 sectors.
  - Prices come from `esgu_ohlcv_2026-12-11.csv`.
  - A stock counts on a day if it has every feature except `ear_2d`.
- **Features:**
  - Fixed to `config.FEATURE_COLS`.
  - Ranked within the day from -1 to 1.
  - Missing values become 0.
  - No per-stock scaling or PCA.
  - No economic data.
- **Target:**
  - The 21-day forward return.
  - Ranked within the day from -1 to 1.
  - Blanked if it ends after `DATA_CUTOFF` (2025-10-31).

**Splits**

- **Testing:**
  - 76 dates from 2019 to 2025.
  - These are every 21st trading day from 1 January.
- **Training and validation:**
  - Every 5th trading day.
  - The first model trains on 2015 to 2017 and the last on 2015 to 2023.

**Models**

- **Ridge:**
  - Alpha = 1.0.
- **Neural networks:**
  - MLP: hidden layers of 32 and 16 units with ReLU.
  - LSTM: one layer of 32 units with a sequence length of 21 days.
  - Sector: 2-dimensional embedding, concatenated before the output layer.
  - Dropout: 0.1
  - Optimiser: Adam with a learning rate of 0.001.
  - Batch: all the stocks on one day.
  - Max epochs: 100
  - Early stopping: patience = 10 on validation loss. The best weights are restored.
  - Loss: MSE or ListNet (k = 5).
- **LightGBM:**
  - Objective: lambdarank with the target cut into 5 relevance grades.
  - Trees: up to 500 with 15 leaves each and a learning rate of 0.05.
  - Early stopping: patience = 50 rounds on the validation year.
- **All models:**
  - Seeds: 3 per model, with z-scored predictions averaged. Ridge needs only one fit.
  - No hyperparameter search.
  - v2's `directional_loss` is not used.

**Scoring**

- **IC:**
  - We work out the IC on each test date and take the average.
  - We use a Newey-West t-stat to check. It allows for nearby dates having similar results.
- **Beating ridge:**
  - We look at how much a model's IC improves on ridge's at each date.
  - We compare five models with ridge, so we use a Holm correction.
  - Ridge's IC moves around a lot, so we also say how big a gap we could actually spot.
- **Top 10% minus bottom 10%:**
  - We buy the top stocks, bet against the bottom ones and see what is left after 15 bps fees.
- **Finalist:**
  - The model with the best IC goes through.
  - If multiple models have a higher IC than ridge, they go through.

**Held-out year**

- **Dates:**
  - We test on 11 dates from 2025-11-03 to 2026-09-04.
  - We picked the same dates as the v2 backtest so that we can compare them.
- **Models:**
  - We retrain the finalist and ridge in the same way to keep it fair.
- **What we already knew:**
  - On these dates v2 had an IC of −0.004 and the earlier ridge had +0.041.
- **Portfolio Optimisation:**
  - Black-Litterman needs a return for each stock and how unsure we are about it.
  - We get both from the Grinold-Kahn formulas, which replace v2's `calculate_omega`.
  - Expected return:
    - Q = IC × σ × z
    - A stock gets a bigger forecast if it scores well (z), if it moves a lot (σ) or if the model has been accurate (IC).
    - We halve the validation IC to be cautious.
  - Uncertainty:
    - Ω = τσ²(1 − IC²)
    - We are less sure about stocks that move a lot and more sure when the model has been accurate.
- **Report:**
  - Net return, drawdown, beta, Sharpe and its t-stat.
  - We also report the deflated Sharpe, which asks if a good Sharpe could just come from trying lots of models.
  - It uses the total in [`models_tried.md`](models_tried.md), which was 1,714 before v3.

</details>
