# lobcp: a market forecast that knows when it stops working

[![CI](https://github.com/codingcrux0/conformal-prediction-lob/actions/workflows/ci.yml/badge.svg)](https://github.com/codingcrux0/conformal-prediction-lob/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Calibrated, shift-aware order book forecasting.** `lobcp` predicts whether a price will go
down, stay flat or go up in the next second, and wraps every forecast in an answer set that is
right 90% of the time. It watches for market changes, tells **harmless** changes from
**harmful** ones, retrains only when it must, and **remembers past regimes** so it can switch
back to the right model within seconds when a regime returns.

Built by Team Triple torrent (Aditya Rai, Sarvesh Shrirao, Rushank Bhoir) for the
IITB-Optiver Perceptron Hackathon 2026, Theme 3, Problem 4: *order book forecasting under
regime shifts*.

![The interactive app](docs/app.png)

**Try it:** open the live demo at <https://codingcrux0.github.io/conformal-prediction-lob/>
or run it on your own computer in two commands (below).

## Quick start

You need Python 3.10 or newer.

```bash
pip install git+https://github.com/codingcrux0/conformal-prediction-lob.git
lobcp serve
```

Your browser opens at `http://127.0.0.1:8000`. Nothing leaves your computer, and the
install takes under a minute. Pick a market scenario, compare four policies, and press **Run
this seed** to simulate any random seed yourself.

<details>
<summary>Run from a clone (for development, tests and the research scripts)</summary>

```bash
git clone https://github.com/codingcrux0/conformal-prediction-lob.git
cd conformal-prediction-lob
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev,research,collect]"
lobcp serve            # the app
pytest                 # 40 tests, about 30 seconds
python scripts/run_mvp.py   # one-minute command-line demo with a figure
```
</details>

Useful options: `lobcp serve --port 9000`, `lobcp serve --no-browser`. By default the server
only accepts connections from your own computer.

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
| **Retrain only when it hurts.** Input alarms reweight; only error alarms act. | Most input alarms are harmless, so naive "retrain on every alarm" wastes effort and can make things worse. |
| **Regime memory.** A bank of past models and instant switching. | A returning regime is fixed in seconds instead of minutes (the delay of retraining on fresh labels). |
| **Autocorrelation-aware thresholds.** Alarm limits come from the data itself, not from textbook tables. | A textbook KS test fires on 97% of checks in a calm market, which makes it useless here. |
| **A market-maker score.** Forecast quality as adverse-selection ticks. | Turns "accuracy" into the quantity a trading desk cares about. |
| **No leakage by construction.** Labels reach every learner only after they settle; splits are purged with an embargo. | Prevents the silent look-ahead bugs that fake most backtests. Tests enforce it. |

We are not aware of prior work combining shift-type-aware conformal adaptation with a
regime bank for order book forecasting, but we have not done an exhaustive literature search.

## Results

Synthetic order books with shifts injected at known times, so detection delay can be
measured. Every policy uses the same model and the same retraining routine, and they differ
only in *when* and *how* they react. Mean and 95% bootstrap interval over **20 random seeds**.

![Policies compared on the recurring-regime scenario](reports/figures/policies_recurring.png)

**A harmful regime comes, goes and returns** (the scenario where regime memory matters):

| | Static | Retrain on KS alarm | Retrain on Page-Hinkley | Shift-aware | **+ regime memory** |
|---|---|---|---|---|---|
| Coverage while the harmful regime returns (promise 0.90) | 0.62 | 0.71 | 0.70 | 0.90 | **0.90** [0.895, 0.901] |
| Accuracy while it returns | 0.22 | 0.29 | 0.27 | 0.27 | **0.49** [0.46, 0.50] |
| Coverage over the whole stream | 0.72 | 0.76 | 0.83 | 0.90 | **0.90** |
| Accuracy when it commits to one answer | 0.35 | 0.42 | 0.50 | 0.66 | **0.71** [0.70, 0.72] |
| Market-maker value (ticks per step) | −0.25 | −0.15 | −0.03 | +0.08 | **+0.15** [0.14, 0.16] |
| Retrains / switches to a stored model | 0 / 0 | 1.6 / 0 | 2.9 / 0 | 3.1 / 0 | 1.4 / 2.1 |

**A harmless shift, then a harmful one** (no regime returns):

| | Static | Retrain on KS alarm | Retrain on Page-Hinkley | **Shift-aware** |
|---|---|---|---|---|
| Coverage during the harmful shift | 0.59 | 0.65 | 0.63 | **0.89** |
| Accuracy after the harmful shift | 0.22 | 0.26 | **0.49** | 0.47 |
| Harmful shift detected by | n/a | KS in 25% of runs | CUSUM in 100%, in about 10 s | CUSUM in 100%, in about 10 s |

### Honest limitations

* **Memory only helps when regimes return.** Without a return, "shift-aware" and "+ regime
  memory" are equal (0.52 vs 0.52 accuracy in the harmless-then-harmful scenario).
* **Page-Hinkley retraining matches us after a one-time shift** (0.49 vs 0.47 accuracy). Our
  advantage over it is calibration (0.90 vs 0.85 coverage) and value, not raw accuracy.
* **A harmless-only shift costs us a little.** A static model is marginally better there
  (accuracy 0.621 vs 0.617; value +0.25 vs +0.23) because about one retrain per run is
  unnecessary.
* **The error monitor still over-alarms on calm data:** about 3 false alarms per hour against
  a target of 0.7.
* **One-second direction is hard.** Our policies abstain 74–88% of the time, depending on the scenario. This project claims
  calibrated uncertainty, not trading profit.
* **Synthetic data.** Real-data results around CPI, FOMC and NFP (4–10 Dec 2026) will be added
  after those events. The market-maker score is a toy measuring stick that assumes fills do
  not depend on the forecast; it is not a profit claim.

About 68% of KS input alarms are *not* followed by an error alarm within five minutes, and KS
catches the harmful shift in only 25–95% of runs (after 4–7 minutes), while the error monitor
catches it in 100% of runs within seconds. Reproduce all of this with
`python scripts/run_benchmark.py --seeds 20`.

### Why textbook tests fail here (`scripts/check_calibration.py`, calm market)

| Monitor | False alarms per hour |
|---|---|
| KS test with the textbook (independent rows) threshold | **34.4** (fires on 97% of checks) |
| KS test with our block-permutation threshold | 4.4 |
| Domain-classifier AUC, same method | 0.6 |
| CUSUM, run-length calibrated | 2.4 |

Order book features are autocorrelated, so tests that assume independent rows are unusable.

### Speed (`scripts/bench_latency.py`, one CPU core, Apple M4)

| Hot path, per snapshot | P50 | P99 |
|---|---|---|
| Incremental features | 0.014 ms | 0.018 ms |
| LightGBM probabilities | 0.027 ms | 0.037 ms |
| Weighted conformal set | 0.004 ms | 0.006 ms |
| **Total** | **0.045 ms** | **0.058 ms** (budget: 1 ms) |

The monitors run off the hot path: a KS check takes 1.5 ms and a domain-classifier check 3.4 ms.

## Real data

`scripts/collect_binance.py` records live Binance order books (top 20 levels every 100 ms; public
data, no account or key). Two machines can record at once and the loader merges them.
`scripts/run_real.py` then replays every policy around scheduled releases and automatically
screened volatility shocks, following the rules in [`configs/events.yaml`](configs/events.yaml).

```bash
python scripts/collect_binance.py --symbols btcusdt ethusdt     # leave running
python scripts/run_real.py --calm 4                            # event study
```

## Repository map

```
src/lobcp/        the library: data, features, models, conformal, monitors, stream engine, app
src/lobcp/web/    the app (plain HTML, CSS, JavaScript; no build step, no tracking, works offline)
scripts/          benchmark, figures, calibration check, latency, collector, real-data runner
tests/            40 tests (leakage, conformal coverage, monitors, server safety)
docs/             LEARN.md (every idea explained from zero), TEAM.md, app screenshot
```

* [`docs/LEARN.md`](docs/LEARN.md): a beginner's guide to every idea, file by file.
* [`CONTEXT.md`](CONTEXT.md): project rules, decisions and current state.

The same static files power the GitHub Pages demo. To publish your own copy, enable
**Settings → Pages → Source: GitHub Actions**; the workflow in `.github/workflows/pages.yml`
does the rest.

## References

Cont, Kukanov & Stoikov (2014), *The price impact of order book events* ·
Gibbs & Candès (2021), *Adaptive conformal inference under distribution shift* ·
Tibshirani, Barber, Candès & Ramdas (2019), *Conformal prediction under covariate shift* ·
Page (1954), *Continuous inspection schemes* ·
Cao et al. (2022), *DSLOB: a synthetic limit order book dataset for benchmarking forecasting
algorithms under distributional shift*.

## License

MIT. See [`LICENSE`](LICENSE).
