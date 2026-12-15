# Learn the project: a beginner's guide

Read this top to bottom once. Every idea is explained in plain words, then linked to the
file that implements it. You should be able to explain each section to a judge.

---

## 1. The problem in one paragraph

An **order book** is the list of everyone waiting to buy (bids) and sell (asks) a
coin or stock, with prices and sizes. From it we predict whether the **mid price**
(halfway between the best bid and best ask) goes **down, stays flat, or goes up** in the
next second. Markets change their behaviour suddenly (news, crashes, thin books). A
model trained last hour can silently break. Our system **notices when it breaks,
tells you how sure it is, and only retrains when retraining actually helps.**

## 2. Words you must know

| Word | Meaning |
|---|---|
| tick | the smallest price step (BTCUSDT: $0.01). We measure spreads and moves in ticks. |
| spread | best ask minus best bid. |
| horizon h | how far ahead we predict: 10 snapshots x 100 ms = 1 second. |
| dead-band theta | a move smaller than theta counts as "flat". |
| feature | a number computed from the book, given to the model (e.g. imbalance). |
| label | the true answer (down / flat / up), known only h steps later. |
| covariate shift | the *inputs* change (book gets thinner) but the rule "inputs -> price" stays. Often harmless. |
| concept shift | the *rule itself* changes (imbalance now predicts the opposite). Harmful. |
| coverage | how often our prediction set contains the true answer. Target: 90%. |
| abstain | we say "not sure" instead of a single forecast. |

## 3. The pipeline, step by step

```
order book snapshots
   -> features            (src/suretick/features.py, online.py)
   -> LightGBM model      (src/suretick/models.py)          probabilities of down/flat/up
   -> conformal set       (src/suretick/conformal.py)       e.g. {up} or {flat, up}
   -> forecast or abstain (singleton set = forecast, otherwise abstain)

matured labels (h steps later)  (MaturityGate in src/suretick/stream.py)
   -> ACI update, performance monitor (CUSUM)
features
   -> feature monitors (KS, domain classifier)            (src/suretick/monitors.py)
alarms
   -> reaction router: reweight, recalibrate or refit      (src/suretick/stream.py)
```

### 3.1 Features (`features.py`)
* **OFI (order-flow imbalance)**, Cont, Kukanov & Stoikov 2014: compares two consecutive
  snapshots. More buying interest at the bid adds, more selling at the ask subtracts. We
  sum it over the last second and divide by the usual queue size, so a thinner book alone
  does not change it. One OFI per level (1 to 5).
* **Queue imbalance** `(bid size - ask size) / (bid size + ask size)` at level 1 and over
  all levels: which side is heavier right now.
* **Spread, depth, last move, volatility**: context about the market's state.
* All features use **only the past** (a test tampers with future rows and checks the past
  features do not change: `tests/test_features.py`).
* `online.py` computes the same numbers one snapshot at a time in microseconds, for live
  use (test: `tests/test_online.py`).

### 3.2 Labels and leakage (`features.py`, `experiment.py`)
* Label = class of the mid-price move from t to t + h, with dead-band theta.
* Theta is fixed from the training window: half the median spread (synthetic data), or
  the size that splits training moves into three equal groups (real BTC, whose spread is
  almost always 1 tick).
* **Purged split with embargo**: between training and calibration we skip `embargo >= h`
  rows. The last training label looks h rows ahead; skipping keeps that future out of
  the calibration data.

### 3.3 The model (`models.py`)
* **LightGBM** (gradient-boosted decision trees) gives probabilities for down/flat/up.
* Baselines: **majority class** (always the most common answer), **persistence** (the next
  move repeats the last one), **logistic regression**. `python scripts/run_mvp.py` compares them on the
  simulated market (seed 0, calm stretch): majority 0.385, persistence 0.594, logistic 0.674, LightGBM 0.659.
  So LightGBM clearly beats the simple baselines but not logistic regression there (the simulator's price rule is
  nearly linear in imbalance). The product is the safety layer around the model, which works with any of them.

### 3.4 Conformal prediction (`conformal.py`), the core idea
A model's "70% sure" is often not really 70%. Conformal prediction fixes that without
trusting the model:
1. On a **calibration** window the model never trained on, compute a "surprise" score per
   row: `1 - probability the model gave to what actually happened`.
2. Take the 90th percentile of those scores (with a small correction), call it `q_hat`.
3. For a new row, include every class whose surprise would be `<= q_hat`.
Result: the set contains the truth about 90% of the time, **if the future looks like the
calibration data**. A set with one class = confident forecast; two or three = abstain.

When the future does *not* look like the past, we use two tools:
* **ACI (adaptive conformal inference)**, Gibbs & Candes 2021: after each matured label,
  `alpha_t <- alpha_t + gamma * (0.10 - miss)`. Missed? alpha shrinks -> bigger sets.
  Long-run coverage returns to 90% even under shift (test: `test_aci_restores...`).
* **Weighted conformal**, Tibshirani et al. 2019: if only the inputs shifted, give
  calibration rows that look like "now" more weight. The weight is a **density ratio**,
  estimated by a classifier that tries to tell "calibration" rows from "recent" rows.
  If too few calibration rows look like now (effective sample size < 100), we abstain
  and refill the calibration set with fresh data.

### 3.5 Monitors (`monitors.py`)
* **KS test**: for each feature, the largest gap between two cumulative distributions
  (reference vs. last 30 s). Alarm if the biggest gap is unusually large.
* **Domain-classifier AUC**: can a classifier tell the last 30 s from the reference?
  0.5 = no; near 1 = clearly different. Catches changes in combinations of features.
* **CUSUM** on conformal surprise scores: adds up how much worse than normal each matured
  prediction was; alarm when the running total crosses a threshold. Watches *harm*, not
  inputs.
* **Page-Hinkley** on 0/1 errors: a classic baseline detector.

**Why thresholds are the hard part.** Order book data are *autocorrelated* (each second
looks like the previous one). Textbook tests assume independent rows, and on a perfectly
calm market our measurement shows the textbook KS test alarming on **97% of checks** (34 false alarms per hour; ours: 4.4)
(`scripts/check_calibration.py`). So every threshold here is learned from our own
reference data:
* KS / AUC: compare whole 30-second windows from one half of the reference period with
  the other half, many times, and take a high percentile (a permutation null that keeps
  the autocorrelation).
* CUSUM / Page-Hinkley: replay the out-of-sample error history (bootstrap in blocks, so
  autocorrelation survives) and pick the threshold whose *average run length to a false
  alarm* (ARL0) reaches the target. The history comes from **time-blocked
  cross-validation** over the training window, so it covers ~13 minutes, not 3.
* **We are never sure of the baseline.** CUSUM measures "worse than normal", but "normal"
  (the average error) is itself an estimate. Two honest estimates of it (the
  cross-validated history and the calibration window) usually disagree a little. So the
  replays are split into 20 groups and each group's baseline is shifted by a random
  amount of that size (`mean_uncertainty` in `monitors.py`). Within a group we average run
  lengths; across groups we average *alarm rates*, because a stream whose baseline was
  set too low alarms all the time and a stream set too high cannot make up for it.
  Averaging run lengths across groups got this backwards and made the threshold *lower*
  (a bug we found and fixed; a test now guards it).
* The threshold is **recomputed after every retrain**: a retrained model's history is
  only ~4 minutes long, so its baseline is less certain and its threshold must be higher.
  A fixed threshold made alarms cascade after a retrain.
* Result: about one false alarm per hour on calm data (target 0.7), down from about
  three, while the harmful shift is still caught in every run (now after about 14–24 s instead
  of ~10 s; fewer false alarms cost a little speed).

### 3.6 Reactions (`stream.py`), our main idea
| Alarm | What we do | Why |
|---|---|---|
| feature alarm only | keep the model, **reweight** the calibration set | inputs moved; the rule may still hold, retraining would waste data |
| performance alarm (CUSUM) | **refit** on the newest matured window, calibrate on a later disjoint window | the rule broke |
| refit does not beat old model | keep the old model (**champion vs challenger**), retry if alarms continue | a refit on little data can be worse |
| no alarm | ACI keeps adapting | cheap and always on |

Every policy uses the **same refit routine**, so comparisons are fair.

### 3.7 Regime memory (our extra idea, `policy "regime_bank"` in `stream.py`)
Markets often *come back* to a state they were in before: news spikes, then calm returns,
then another spike. Retraining from scratch each time takes minutes, because the new
model needs a window of fresh, matured labels. So we **keep every model we have adopted**
(up to 4). Every 30 seconds we score each stored model on the last 60 seconds of matured
labels (a switch must win in both 30-second halves and by 3 standard errors, and at least 2 minutes must have passed since the last switch). If a stored model beats the one in use by a clear margin, we **switch to it at once**
(and recalibrate its conformal sets on the same window). No retraining, no waiting.
* Only matured labels are used, and a stored model is always out-of-sample on the window
  it is scored on, so there is no leakage.
* A switch cancels a pending refit that a performance alarm had scheduled, because the stored
  model already fixes what the refit was for.
* Evidence: scenario `recurring` (harmful regime, recovery, harmful regime again).

### 3.8 The market-maker lens (`metrics.py: quote_value_steps`)
Optiver is a market maker. A market maker quotes both a buy and a sell price and is hurt
when it trades just before the price moves against it (*adverse selection*). If our model
is confident the price will rise, the market maker should **pull its sell quote**. Each pull
gains the price move it avoids and loses the half-spread it would have earned. We add
these up in *ticks* and call it **quote-pull value**. A stale model gets negative value
(it pulls the wrong side). This is a toy score that assumes fills do not depend on our
forecast, so it is a measuring stick, not a profit claim.

### 3.9 The app (`server.py`, `demo.py`, `web/`)
The page has four views: **Simulations**, **Real market**, **Live** and **Your data**. Each
shows the market as candlesticks (a box from the first to the last price of a few seconds, a
thin line for the high and low) with a triangle for what the model forecast and whether it was
right; the Live charts grow to the right as new data arrives.

`suretick serve` starts a tiny web server (Python standard library only) on your computer and
opens the page in `web/`. The page draws everything itself, with no external libraries or
internet needed. It ships with results already computed (`web/data/*.json`) so it opens
instantly, and the "Run this seed" button asks the server to compute any other seed in a
background process. The same static files are published on GitHub Pages, where the
server-only parts (new seeds, live mode, uploads) are replaced by install instructions.

### 3.10 Live mode (`live.py`)
`suretick live` streams Binance's public order book (top 5 levels, every 100 ms; no account)
into `LiveEngine`, which runs the same rules as policy `regime_bank`, one snapshot at a
time:
* **Matured labels only.** The forecast made at time t is checked at t + 1 s, when the
  price is known. A test checks that no label exists before then.
* **Starts instantly** from a model shipped in `live_models/` (trained on 20 minutes of
  recorded Binance data, calibrated on the next 5; `scripts/build_live_models.py`).
  Markets without one are learned from the stream first (about 14 minutes).
* **Training never blocks forecasting.** Retraining runs in a background thread; the
  100 ms loop keeps forecasting with the old model until the new one is ready.
* Everything else is the replay engine: ACI, CUSUM, champion vs challenger, regime memory,
  KS input monitor with reweighting.
* The live view shows the forecast with its probabilities, running coverage and accuracy,
  the market-maker score, which model is in use, and a log of every alarm and reaction.

### 3.11 Real market and your data (`realdata.py`, `analyze.py`)
* **Real market**: `scripts/build_real_demo.py` cuts windows around scheduled US releases
  (and calm stretches) from the recordings, using exactly the frozen rules in
  `configs/events.yaml`, replays all four policies and saves the result for the app.
* **Your data**: upload a CSV (`bid_px_1, bid_sz_1, ask_px_1, ask_sz_1`, ... one row per
  snapshot), or run `suretick analyze book.csv`. The first 30% trains, the next 10%
  calibrates, the rest is replayed. Bad files are refused at once with a plain reason
  (missing columns, crossed books, too few rows). `suretick sample-data` writes an example.

### 3.12 The trust layer (`trust.py`, `forecasts.py`; the full story is in [`TRUST.md`](TRUST.md))
Everything above is *our* forecaster. A trading firm has its own, and it also asks: "when the
market changes, should my desk keep using the forecast?" `TrustLayer` answers that for **any**
model that outputs probabilities for (down, flat, up). At each step it says:
* **act**: the model is trusted and this forecast is strong enough, so pull the quote on that side;
* **hold**: the model is trusted, but this forecast is too weak to act on;
* **stand down**: the model has stopped working, so do not use it.

It watches the model's own errors with the CUSUM of section 3.5 (its alarm level is set so a
false stand-down is rare). While standing down it keeps scoring the model and fits a tiny
correction (three inputs, so a few hundred labels are enough where a retrain needs thousands);
the correction is adopted only if it beats the raw model on rows it has not seen, and the
layer returns to the model once the market goes back to what the model knows. It cannot fix a
model that has lost the signal altogether: then it stays in stand-down, and that is the right
answer. Try it: `suretick sample-forecasts f.csv`, then `suretick trust f.csv`.

On the Simulations and Real market pages, the chart "What would a trading desk have done?" shows
three running totals (act on everything, commit rule, trust layer) with the stand-down and
remapped stretches shaded.

## 4. How we know it works

* `scripts/run_benchmark.py`: 5 synthetic scenarios x 20 seeds x 7 policies. The synthetic
  generator (`data/synthetic.py`) injects a covariate shift and/or a concept shift at
  known times, so we can measure detection delay and miss rate.
* Metrics (`metrics.py`): accuracy, coverage, set size, abstention, non-abstained accuracy,
  detection delay, detected (miss rate = 1 - detected), false alarms per hour, refits,
  unnecessary refits.
* 95% **bootstrap confidence intervals** over seeds (`report.py`).
* `scripts/run_real.py`: the same policies on recorded Binance books around CPI, FOMC,
  NFP and screened volatility shocks.

## 5. Run it yourself

These are macOS and Linux Terminal commands. On Windows PowerShell, make and enter the environment with
`py -3 -m venv .venv` and `.venv\Scripts\Activate.ps1`; the rest is the same.

```bash
python3 -m venv .venv && source .venv/bin/activate     # once
pip install -e ".[dev,research]"                  # once
pytest                                                   # all tests, ~75 s
python scripts/run_mvp.py                                # 1-minute demo + figure
python scripts/check_calibration.py --seeds 6            # false-alarm check
python scripts/run_benchmark.py --seeds 20 --jobs 8      # full benchmark (~8 min)
python scripts/make_figures.py                           # report figures
python scripts/bench_latency.py                          # hot-path latency
suretick serve                                              # the interactive app
suretick live --symbol btcusdt                              # the app, on the live page
suretick analyze book.csv                                   # your own order book, in the terminal
suretick build-demo                                         # rebuild the app's simulation data
python scripts/build_real_demo.py                        # rebuild the Real market page
python scripts/build_live_models.py                      # retrain the shipped live models
```

## 6. Questions a judge may ask (and short answers)

* **Why not just retrain every time KS fires?** Most KS alarms are harmless; in our
  benchmark about 2 in 3 are never followed by a performance alarm, and KS often misses
  the harmful shift entirely (it only sees inputs).
* **Is 90% coverage guaranteed?** On average over time, yes (ACI's long-run guarantee). Not
  within every short regime. We report coverage per phase so you can see it.
* **Why so many abstentions?** One-second direction is hard to predict. We claim
  calibrated uncertainty, not a money machine. When we do forecast (singleton sets), the
  accuracy is much higher than overall accuracy.
* **Could the results leak the future?** Labels pass through the maturity gate, splits are
  purged with an embargo, refits only use matured labels (asserted in code), and tests
  check all three.
* **Couldn't a firm just build this itself?** Parts of it, yes, and that is the point: the trust
  layer wraps the firm's own model. What it adds is the hard part to get right: an alarm level
  with a known false-alarm rate on autocorrelated data, an adapter that is adopted only after it
  beats the raw model on unseen rows, and no leakage of labels (tests prove it).
* **Does the trust layer make money?** On a model that is never updated, after a rules change:
  yes in simulation (+0.22 against −0.98 for acting blindly and +0.12 for the commit rule alone).
  On recorded Bitcoin it matched the commit rule and earned less than trading every forecast under
  our toy score; so we call it a risk control.
* **Does it work on a real market, live?** Yes: open the Live tab. It forecasts Bitcoin
  every 100 ms from a model trained on recorded data, checks every forecast one second
  later and adapts (recalibrates, retrains, switches models) as the market moves.
