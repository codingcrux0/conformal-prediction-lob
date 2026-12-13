# SureTick: a market forecast that knows when it stops working

[![CI](https://github.com/codingcrux0/conformal-prediction-lob/actions/workflows/ci.yml/badge.svg)](https://github.com/codingcrux0/conformal-prediction-lob/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Calibrated, shift-aware order book forecasting, live.** SureTick predicts whether a price
will go down, stay flat or go up in the next second, and wraps every forecast in an answer
set that is right 90% of the time. It watches for market changes, tells **harmless**
changes from **harmful** ones, retrains only when it must, and **remembers past regimes**
so it can switch back to the right model within seconds when a regime returns. It runs on
simulated markets, on recorded Bitcoin order books, **live on Binance**, and on your own
data.

Built by Team Triple torrent (Aditya Rai, Sarvesh Shrirao, Rushank Bhoir) for the
IITB-Optiver Perceptron Hackathon 2026, Theme 3, Problem 4: *order book forecasting under
regime shifts*.

![Live mode forecasting Bitcoin](docs/live.png)

**Try it:** open the online demo at <https://codingcrux0.github.io/conformal-prediction-lob/>
(simulations and recorded markets), or install it to get live mode and your own data.

## Quick start

You need Python 3.10 or newer (check with `python3 --version`). A virtual environment works on
every system and avoids the usual install errors:

```bash
python3 -m venv suretick-env
source suretick-env/bin/activate        # Windows: suretick-env\Scripts\activate
pip install suretick
suretick serve                          # or: suretick live
```

Your browser opens at `http://127.0.0.1:8000`. Next time, run the `source` line again, then
`suretick serve`. To update: `pip install -U suretick`. On macOS, run `brew install libomp` once
first (LightGBM needs it; without it the app still opens but cannot train models).

If the install fails on a Mac:

| You see | Cause | Fix |
|---|---|---|
| `command not found: pip` | macOS only has `pip3` outside a virtual environment | Use the recipe above; inside it `pip` exists |
| `No matching distribution found` | Apple's built-in Python is 3.9, too old | `brew install python`, then use `python3` from Homebrew in the recipe |
| `externally-managed-environment` | Homebrew's Python refuses global installs | Use the recipe above |
| `command not found: suretick` | The environment is not active | Run the `source` line again |
| `Address already in use` (versions before 0.3.3) | Another SureTick is still running on port 8000 | Open `http://127.0.0.1:8000/`, or add `--port 8010`. From 0.3.3 the app moves to the next free port by itself |

| View | What you see |
|---|---|
| **Simulations** | Five markets with changes injected at known times; four approaches compared; run any random seed. Each run also has a contour map of coverage or accuracy over time: hover a line to see what it means. |
| **Real market** | Recorded Bitcoin order books from Binance replayed through every approach. |
| **Live** | The whole system on Binance right now: a forecast every 100 ms, checked one second later, adapting as the market moves. Eight charts, the live order book, a confusion matrix, monitor levels, answer-set sizes, 24 session statistics and a CSV export. No account or key. |
| **Your data** | Upload an order book CSV and get the same scoreboard and charts. |

From the terminal:

```bash
suretick live --symbol ethusdt         # the app, straight on the live page (BTC, ETH, SOL start instantly)
suretick sample-data book.csv          # an example order book CSV
suretick analyze book.csv              # analyse an order book without the browser
```

Live mode uses the internet to read Binance's public order book. On start the app also asks
PyPI once, in the background, whether a newer release exists, and shows a notice with the update
command if so (`pip install -U suretick`). That request sends nothing about you or your data;
set `SURETICK_NO_UPDATE_CHECK=1` to turn it off. The server only accepts connections from your
own computer.

<details>
<summary>Docker, and running from a clone (tests, research scripts)</summary>

```bash
docker build -t suretick https://github.com/codingcrux0/conformal-prediction-lob.git
docker run --rm -p 127.0.0.1:8000:8000 suretick      # then open http://127.0.0.1:8000
```

```bash
git clone https://github.com/codingcrux0/conformal-prediction-lob.git
cd conformal-prediction-lob
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev,research]"
pytest                      # 60 tests, about 75 seconds
python scripts/run_mvp.py   # one-minute command-line demo with a figure
```
</details>

## The idea in 60 seconds

Order books (the lists of waiting buy and sell orders) are predictable for a moment, and then
the market changes its behaviour around news, volatility spikes or thin liquidity. A model
trained on the old behaviour keeps producing confident forecasts that are now wrong. For a
market maker that means quoting on the wrong side: **adverse selection**.

```
order book ─► features ─► LightGBM ─► conformal answer set ─► forecast, or "not sure"
                              ▲                  ▲
         stored models ◄──────┤                  │ matured labels only (no peeking ahead)
        (regime memory)       │                  │
                       ┌──────┴────────┐   ┌─────┴───────────┐
                       │ input monitor │   │ error monitor   │
                       │ KS + domain   │   │ CUSUM on how    │
                       │ classifier    │   │ wrong we are    │
                       └──────┬────────┘   └─────┬───────────┘
                              ▼                  ▼
          inputs only changed: keep the model,   the model got worse: switch to a stored
          reweight the calibration data          model that fits, or retrain a new one
```

1. **Forecast.** Gradient-boosted trees read multi-level order-flow imbalance, queue
   imbalance, spread and depth.
2. **Stay honest.** Conformal prediction (with adaptive coverage updates) gives a set of
   answers that contains the truth about 90% of the time. One answer is a confident forecast;
   several answers mean "not sure" and we abstain.
3. **Tell shifts apart.** Input-only changes (a thinner book, but the same price rule) are
   usually harmless, so we keep the model and reweight the calibration data. Changes that
   hurt the model's errors trigger a fix.
4. **Remember regimes.** Every adopted model is kept. Every second we score the stored models
   on the last 30 seconds of settled outcomes and switch to a clearly better one at once.

## What is new here

| Idea | Why it matters |
|---|---|
| **Retrain only when it hurts.** Input alarms reweight; only error alarms act. | About two in three input alarms are harmless, so "retrain on every alarm" wastes effort and can make things worse. |
| **Regime memory.** A bank of past models and instant switching. | A returning regime is fixed in seconds instead of minutes (the delay of retraining on fresh labels). |
| **Thresholds that respect the data.** Alarm limits come from the data's own autocorrelation and from how uncertain the error baseline is. | A textbook KS test fires on 97% of checks in a calm market. Ours: about one false error alarm per hour. |
| **A market-maker score.** Forecast quality as adverse-selection ticks. | Turns "accuracy" into the quantity a trading desk cares about. |
| **Live, with the same guarantees.** The full system on a real exchange feed. Features, model and conformal set take 0.06 ms (P99); the whole live step, monitors included, about 0.3 ms alone and up to about 1 ms on a busy laptop, against a 100 ms feed interval. | Not only a backtest: the same rules run on Binance, with training off the hot path. |
| **No leakage by construction.** Labels reach every learner only after they settle; splits are purged with an embargo. | Prevents the silent look-ahead bugs that fake most backtests. Tests enforce it, live mode included. |

We are not aware of prior work combining shift-type-aware conformal adaptation with a
regime bank for order book forecasting, but we have not done an exhaustive literature search.

## Results

### Simulated markets

Shifts are injected at known times, so detection delay can be measured. Every policy uses
the same model and the same retraining routine, and they differ only in *when* and *how*
they react. Mean and 95% bootstrap interval over **20 random seeds**
(`python scripts/run_benchmark.py --seeds 20`).

![Policies compared on the recurring-regime scenario](reports/figures/policies_recurring.png)

**A harmful regime comes, goes and returns** (the scenario where regime memory matters):

| | Static | Retrain on KS alarm | Retrain on Page-Hinkley | Shift-aware | **+ regime memory** |
|---|---|---|---|---|---|
| Coverage while the harmful regime returns (promise 0.90) | 0.62 | 0.71 | 0.70 | 0.90 | **0.90** [0.897, 0.902] |
| Accuracy while it returns | 0.22 | 0.29 | 0.27 | 0.27 | **0.49** [0.49, 0.50] |
| Coverage over the whole stream | 0.72 | 0.76 | 0.83 | 0.90 | **0.90** |
| Accuracy when it commits to one answer | 0.35 | 0.42 | 0.50 | 0.66 | **0.71** [0.71, 0.72] |
| Market-maker value (ticks per step) | −0.25 | −0.15 | −0.03 | +0.08 | **+0.15** [0.14, 0.16] |
| Retrains / switches to a stored model | 0 / 0 | 1.6 / 0 | 2.9 / 0 | 3.3 / 0 | 1.7 / 2.3 |

**A harmless shift, then a harmful one** (no regime returns):

| | Static | Retrain on KS alarm | Retrain on Page-Hinkley | **Shift-aware** |
|---|---|---|---|---|
| Coverage during the harmful shift | 0.59 | 0.65 | 0.63 | **0.90** |
| Accuracy after the harmful shift | 0.22 | 0.26 | 0.49 | **0.49** |
| Coverage over the whole stream | 0.76 | 0.80 | 0.85 | **0.90** |
| Harmful shift detected by | n/a | KS in 25% of runs | Page-Hinkley in 100%, in about 26 s | CUSUM in 100%, in about 14–18 s |

**False alarms on a calm market** (no shift at all): our error monitor raises 1.1 false
alarms per hour [0.5, 1.8] (target 0.7) and retrains 0.4 times per 30-minute run, while
matching the static model's accuracy (0.625 vs 0.626).

### Real Bitcoin order books

A calm evening on Binance (2 Dec 2026, 21:20–00:00 UTC; trained on the first hour,
calibrated on the next 20 minutes, replayed for 80 minutes):

| | Static | Retrain on KS alarm | **Shift-aware (+ memory)** |
|---|---|---|---|
| Coverage (promise 0.90) | 0.79 | 0.79 | **0.90** |
| Accuracy of the top guess | 0.69 | 0.69 | 0.69 |
| Accuracy when it commits to one answer | 0.72 | 0.72 | **0.80** |
| Says "not sure" | 28% | 28% | 63% |
| Market-maker value (ticks per step) | **+22.6** | **+22.6** | +5.6 |
| Alarms / retrains | – | 0 / 0 | 0 / 0 |

Even a quiet real market drifts enough that a calibration made 20 minutes earlier stops
holding its promise (0.79 instead of 0.90); ours held it. The price is caution: it
abstains more often, so it earns less on this measuring stick. Event windows around the
US jobs report (4 Dec), the Fed decision (9 Dec) and CPI (10 Dec) are added to the app's
Real market page as they are recorded.

**Live:** a 26-minute live session on Bitcoin (4 Dec 2026, learned from the stream) checked
7,680 forecasts and held 89.9% coverage, with 69% accuracy when it committed to one answer.

### Honest limitations

* **Memory only helps when regimes return.** Without a return, "shift-aware" and "+ regime
  memory" are equal (0.487 vs 0.487 accuracy after the harmful shift).
* **Page-Hinkley retraining matches us after a one-time shift** (0.486 vs 0.487 accuracy).
  Our advantage over it is calibration (0.90 vs 0.85 coverage) and value, not raw accuracy.
* **A harmless-only shift still costs a little.** A static model is marginally better there
  (accuracy 0.621 vs 0.618; value +0.25 vs +0.23).
* **Fewer false alarms cost some speed.** The error monitor now catches a harmful shift in
  14–24 s (it was about 10–16 s when it raised three times as many false alarms).
* **One-second direction is hard.** Our policies abstain 73–88% of the time in the
  simulations and 63–92% on Bitcoin. This project claims calibrated uncertainty, not
  trading profit.
* **Real data is still small:** one calm window and one live session so far. The
  market-maker score is a toy measuring stick that assumes fills do not depend on the
  forecast; it is not a profit claim.

About 67% of KS input alarms are *not* followed by an error alarm within five minutes, and KS
catches the harmful shift in only 25–95% of runs (after 4–7 minutes), while the error monitor
catches it in 100% of runs within seconds.

### Why textbook tests fail here (`scripts/check_calibration.py`, calm market)

| Monitor | False alarms per hour |
|---|---|
| KS test with the textbook (independent rows) threshold | **34.4** (fires on 97% of checks) |
| KS test with our block-permutation threshold | 4.4 |
| Domain-classifier AUC, same method | 0.6 |
| CUSUM on errors, run-length calibrated with baseline uncertainty | 1.4 (was 2.4 before the fix; target 0.7) |

10 calm runs of 30 minutes each (5 hours, so every single alarm adds 0.2 per hour); the
20-seed benchmark measures 1.1 per hour [0.5, 1.8] for the error monitor inside the full system.

Order book features are autocorrelated, so tests that assume independent rows are unusable.

### Speed (`scripts/bench_latency.py`, one CPU core, Apple M4)

| Hot path, per snapshot | P50 | P99 |
|---|---|---|
| Incremental features | 0.014 ms | 0.018 ms |
| LightGBM probabilities | 0.027 ms | 0.037 ms |
| Weighted conformal set | 0.004 ms | 0.006 ms |
| **Total** | **0.045 ms** | **0.058 ms** (budget: 1 ms) |

The monitors run off the hot path: a KS check takes 1.5 ms and a domain-classifier check
3.4 ms. Retraining runs in a background thread in live mode.

## Real data and live mode

`scripts/collect_binance.py` records live Binance order books (top 20 levels every 100 ms;
public data, no account or key). Two machines can record at once and the loader merges them.

```bash
caffeinate -dims python scripts/collect_binance.py --symbols btcusdt ethusdt   # leave running
python scripts/run_real.py --calm 4         # event study with the frozen rules in configs/events.yaml
python scripts/build_real_demo.py           # put the recorded windows on the app's Real market page
python scripts/build_live_models.py         # retrain the models live mode starts from
```

## Repository map

```
src/suretick/        the library: data, features, models, conformal, monitors, stream engine
src/suretick/live.py live mode (LiveEngine + the Binance stream); live_models/ holds its shipped models
src/suretick/web/    the app (plain HTML, CSS, JavaScript; no build step, no tracking)
scripts/          benchmark, figures, calibration check, latency, collector, real-data runners
tests/            60 tests (leakage, conformal coverage, monitors, live engine, uploads, server safety)
docs/             LEARN.md (every idea explained from zero), DEMO.md (finals script), TEAM.md
```

* [`docs/LEARN.md`](docs/LEARN.md): a beginner's guide to every idea, file by file.
* [`docs/DEMO.md`](docs/DEMO.md): the 3-minute demo, the backup plan and judges' questions.
* [`CONTEXT.md`](CONTEXT.md): project rules, decisions and current state.

## Feedback and contributing

Tried it? [Tell us what worked and what did not](https://github.com/codingcrux0/conformal-prediction-lob/issues/new?template=feedback.yml)
(a short form). Found a bug? [Open a bug report](https://github.com/codingcrux0/conformal-prediction-lob/issues/new?template=bug.yml).
Pull requests are welcome: run `pytest` and `ruff check .` first.

## References

Cont, Kukanov & Stoikov (2014), *The price impact of order book events* ·
Gibbs & Candès (2021), *Adaptive conformal inference under distribution shift* ·
Tibshirani, Barber, Candès & Ramdas (2019), *Conformal prediction under covariate shift* ·
Page (1954), *Continuous inspection schemes* ·
Cao et al. (2022), *DSLOB: a synthetic limit order book dataset for benchmarking forecasting
algorithms under distributional shift*.

## License

MIT. See [`LICENSE`](LICENSE).
