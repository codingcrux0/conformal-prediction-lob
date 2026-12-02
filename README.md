# Calibrated under regime shift

**Shift-type-aware, conformally calibrated limit order book forecasting.**
Techfest IIT Bombay, Perceptron hackathon, Theme 3, Problem 4. Team Triple torrent:
Aditya Rai, Sarvesh Shrirao, Rushank Bhoir.

We predict whether the mid price moves **down, flat or up in the next second** from the
order book. We also keep the forecast **honest when the market changes**:

* every forecast is a **conformal prediction set** that contains the truth 90% of the time
  (a single class = forecast; more classes = "not sure", we abstain);
* two kinds of monitors run alongside it. **Feature monitors** (KS test, domain classifier)
  ask *did the inputs change?* A **performance monitor** (CUSUM on conformal scores) asks
  *did the model get worse?*;
* the reaction depends on the kind of shift. An input-only shift **reweights** the
  calibration set (weighted conformal) and keeps the model. Harm **refits** the model, and
  the refit is kept only if it beats the old model on fresh data.

![Timeline: our coverage stays at 90% through both shifts](reports/figures/mvp_timeline.png)

## Results (synthetic benchmark, 20 seeds per scenario, mean and 95% bootstrap CI)

Synthetic order books with a **harmless covariate shift** (thin, wide book; same price
rule) at minute 7 and a **harmful concept shift** (order imbalance starts predicting the
opposite move) at minute 17. Every policy uses the same model and the same refit routine.

| "both shifts" scenario | Static | KS-triggered retrain | Page-Hinkley retrain | **Ours** |
|---|---|---|---|---|
| Coverage during the harmful shift (target 0.90) | 0.59 [0.57, 0.61] | 0.65 [0.62, 0.69] | 0.63 [0.60, 0.66] | **0.89 [0.89, 0.90]** |
| Coverage over the whole stream | 0.76 | 0.80 | 0.85 | **0.90** |
| Accuracy after the harmful shift | 0.22 | 0.26 [0.23, 0.30] | **0.49 [0.46, 0.51]** | 0.47 [0.45, 0.49] |
| Accuracy when not abstaining | 0.49 | 0.53 | 0.64 | **0.73 [0.73, 0.75]** |
| Harmful shift detected | n/a | 25% of runs | 100% | **100%** |
| Detection delay, harmful shift | n/a | 245 s | 26 s | **10 s** |
| Refit attempts per run (models actually swapped) | 0 | 1.4 (0.75) | 1.4 (1.2) | 1.8 (1.35) |

![Policies compared](reports/figures/policies_both.png)

**What this shows**

* **Calibration holds.** Ours is the only policy that keeps 90% coverage in every phase of
  every scenario. ACI alone also holds coverage, but without a refit its sets stay wide
  and its accuracy stays at the static model's 0.22.
* **KS alarms are mostly harmless (H1).** 77% of KS alarms are never followed by a
  performance alarm. KS catches the harmful shift in only 25% (both) to 65% (concept only)
  of runs, after minutes. CUSUM catches it in every run, in about 10 seconds.
* **Ours beats KS-triggered retraining (H3)** on accuracy after the shift (0.47 vs 0.26),
  coverage (0.90 vs 0.80) and detection.

**Where we do not win (yet)**

* **Page-Hinkley retraining** reaches the same post-shift accuracy (0.49 vs 0.47, CIs
  overlap). Our advantage over it is calibration (0.90 vs 0.85 coverage) and accuracy
  when we commit to a forecast.
* **CUSUM still over-alarms on calm data:** 2.4 false alarms per hour against a target of
  0.7. Its threshold comes from ~13 minutes of history, which misses some rare
  strong-trend bursts. CUSUM also fires during the harmless shift in 60% of runs. Thanks
  to champion vs challenger only 0.4 models per run are swapped, and accuracy loses just
  0.7 points (0.614 vs 0.621).
* **One-second direction is hard.** Sets often hold 2 or 3 classes, so we abstain 70-85%
  of the time. We claim calibrated uncertainty, not trading profit.

### Why textbook tests fail here (`scripts/check_calibration.py`, 10 calm seeds)

| Monitor on a calm market | False alarms per hour |
|---|---|
| KS with textbook i.i.d. threshold | **34.4** (fires on 97% of checks) |
| KS with our permutation threshold | 4.4 |
| Domain-classifier AUC, permutation threshold | 0.6 |
| CUSUM, ARL0-calibrated (target 0.7) | 2.4 |

Order book features are autocorrelated, so tests that assume independent rows are
useless. Every threshold here is learned from the reference data itself.

### Latency (`scripts/bench_latency.py`, one core, Apple M4 laptop)

| Hot path per snapshot | P50 | P99 |
|---|---|---|
| Incremental features | 0.014 ms | 0.018 ms |
| LightGBM probabilities | 0.027 ms | 0.037 ms |
| Weighted conformal set | 0.004 ms | 0.006 ms |
| **Total** | **0.045 ms** | **0.058 ms** (budget 1 ms) |

Monitors run off the hot path: a KS check takes 1.5 ms and a domain-AUC check 3.4 ms,
both once per second or less.

### Real data

`scripts/collect_binance.py` records Binance BTC/ETH/SOL books (top 20 levels, 100 ms)
and two machines can record together for redundancy. `scripts/run_real.py` replays every
policy around NFP (4 Dec), FOMC (9 Dec), CPI (10 Dec) and screened volatility shocks,
following the rules in `configs/events.yaml`. **Real-tier results will be added here
after those events.**

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,collect]"
pytest                                         # 25 tests, ~10 s
python scripts/run_mvp.py                      # 1-minute demo: forecasters, alarms, reactions, figure
python scripts/run_benchmark.py --seeds 20     # full benchmark (~10 min on 8 cores)
python scripts/make_figures.py                 # figures from the benchmark
python scripts/check_calibration.py            # false alarms on a calm market
python scripts/bench_latency.py                # hot-path latency
python scripts/collect_binance.py              # record live order books (leave running)
python scripts/run_real.py --calm 4            # real-tier event study
```

## Read more

* [`docs/LEARN.md`](docs/LEARN.md): every idea explained for beginners, file by file.
* [`docs/TEAM.md`](docs/TEAM.md): who owns what, and the next tasks.
* [`CONTEXT.md`](CONTEXT.md): project rules, layout and decision log.

## References

Cont, Kukanov & Stoikov (2014), The price impact of order book events. ·
Gibbs & Candes (2021), Adaptive conformal inference under distribution shift. ·
Tibshirani, Barber, Candes & Ramdas (2019), Conformal prediction under covariate shift. ·
Page (1954), Continuous inspection schemes. ·
Cao et al. (2022), DSLOB: a synthetic LOB dataset for benchmarking under distributional shift.
