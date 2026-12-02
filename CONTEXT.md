# CONTEXT: rules, decisions and current state

Read this first before changing anything. Update it at the end of every work session
(state + decision log). Newest decisions at the bottom.

## What we are building

Techfest IIT Bombay, Perceptron hackathon, Theme 3 (Markets & Trading Intelligence),
Problem 4: order book forecasting under regime shifts. Team "Triple torrent":
Aditya Rai (lead), Sarvesh Shrirao, Rushank Bhoir. Background: `docs/abstract.pdf`
(context only; its dates and schedule are not binding).

One sentence: a 1-second order book direction forecaster whose conformal prediction sets
stay calibrated through market shifts, and which retrains only when a shift actually
hurts.

## Ground rules

1. **No leakage, ever.** Features use the past only; labels pass through the maturity
   gate; train/calibration windows are purged with an embargo `>= h`; refits use only
   matured labels (asserted in `stream.py`). Any change touching these must keep
   `tests/test_features.py`, `tests/test_stream.py` and `tests/test_online.py` green.
2. **Honest numbers.** Every reported number comes from a script in `scripts/` that anyone
   can re-run with the same seeds. Report confidence intervals and misses, not only wins.
   If a result is bad, say so in the README.
3. **Fair baselines.** All policies share one forecaster, one refit routine (window sizes,
   champion vs challenger) and one conformal layer; they differ only in when/how they react.
4. **Freeze the real-tier rules before looking at results.** `configs/events.yaml` (event
   times, shock screen, windows, dead-band rule) is changed only *before* an event is
   evaluated, and every change goes through a pull request.
5. **Tests before claims.** `pytest` and `ruff check .` pass before every merge.
6. **Data stays out of git.** `data/` and `results/` are ignored; curated figures go to
   `reports/`.
7. **Keep it small.** No new dependency or file without a clear use; delete dead code.
8. **Commits** are authored by the teammate who makes them, with a plain message saying
   what changed and why.

## Layout

```
src/lobcp/            the library (import as `lobcp`)
  data/synthetic.py   synthetic order books with injected covariate / concept shifts
  data/binance.py     loader for recorded Binance books (merges redundant collectors)
  features.py         features, dead-band labels, purged splits, tick inference
  online.py           incremental features for live use (same numbers, microseconds)
  models.py           LightGBM + majority / persistence / logistic; out-of-fold probs
  conformal.py        split, weighted and adaptive (ACI) conformal; density ratio
  monitors.py         KS, domain AUC, CUSUM, Page-Hinkley; threshold calibration
  stream.py           prequential engine, maturity gate, policies, reactions
  experiment.py       book -> (X, y, windows); run every policy
  metrics.py          per-run metrics; report.py aggregates with bootstrap CIs
  screen.py           unscheduled shock screen (real tier)
  plots.py            figures
  demo.py             builds the app's JSON (4 policies, 1 scenario)
  server.py, cli.py   `lobcp serve` (stdlib HTTP server, localhost only) and `lobcp build-demo`
  web/                the app: plain HTML/CSS/JS + shipped data; also published on GitHub Pages
scripts/              runnable entry points (each has usage in its docstring)
tests/                pytest suite (~10 s)
configs/events.yaml   real-tier rules (frozen per rule 4)
.github/workflows/    ci.yml (ruff + pytest), pages.yml (publishes src/lobcp/web)
docs/                 LEARN.md (beginner guide), TEAM.md (roles/tasks), abstract.pdf
reports/figures/      curated figures for README and slides
```

## Official dates (from the organisers' PDF, `docs/Perceptron_Hackathon_by_optive_PS.pdf` not stored)

Finals: **15-18 Dec 2026** at IIT Bombay (Optiver + IIT Bombay judges; top 3 overall). Round 2
needs a working build that demonstrates the Minimum Viable scope and any stretch goals.
Judging weights: technical soundness 25%, problem understanding 20%, novelty 20%, evaluation
rigor 15%, clarity 10%, team readiness 10%. Midway report was due 1 Dec.

## Current state (2 Dec 2026)

* Done: pipeline, 7 policies incl. **regime memory**, synthetic benchmark (5 scenarios x 20
  seeds), market-maker **value** metric, false-alarm check, latency benchmark, Binance
  collector + loader + event runner, **interactive app** (`lobcp serve`, GitHub Pages),
  figures, 40 tests, CI.
* Running: a Binance collector on Aditya's laptop since 2 Dec 17:36 UTC (`data/collector.log`).
* Next: second collector (Sarvesh), real-tier runs after NFP (4 Dec), FOMC (9 Dec),
  CPI (10 Dec); real-data tab in the app; slides. See `docs/TEAM.md`.

## Decision log

* **Ticks, not basis points**, for spread/returns/labels: price drift made
  basis-point features look shifted and caused false KS alarms.
* **Split-half, whole-window permutation null** for feature-monitor thresholds: shuffling
  small blocks under-estimated chance differences (3x too many alarms).
* **Out-of-fold error history** for performance-monitor thresholds: a 3-minute
  calibration window never contained the strong-trend bursts that the live stream has;
  CUSUM false alarms fell from ~13/h to ~2.4/h on calm data (target 0.7: still open).
* **Mean-jitter in ARL calibration**: covers the error in the estimated baseline mean.
* **Champion vs challenger at every refit**: refits on 2000 rows were often worse than
  the original model; a refit is now adopted only if it beats the old model on fresh,
  unseen calibration data. If it loses while alarms continue, retry on fresher data.
* **Dead-band "balanced" for real BTC**: its spread is almost always 1 tick, so half a
  spread would make nearly every move up/down; use the training tercile of |move|.
* **Online feature engine**: pandas feature rebuild took 2.3 ms per snapshot (over the
  1 ms budget); the incremental version takes ~0.02 ms with identical outputs.
* **Metrics count zero-alarm runs**: false-alarm rates were first computed only over runs
  that had at least one alarm (biased up); fixed, and miss rate added.
* **Regime bank** (`regime_bank` policy): keep up to 4 adopted models and switch to the one that
  best fits the last 30 s of matured labels. Cuts the reaction to a returning regime from
  minutes (a refit needs 2,600 fresh steps) to seconds. Stays out of the way elsewhere.
* **Quote-pull value** metric: turns forecast failures into an adverse-selection number a
  market maker understands. Explicitly a toy (fills assumed independent of the forecast).
* **App built with no framework**: stdlib server + plain JS/SVG keeps installation to five
  Python packages, works offline, and the same files run on GitHub Pages. Colours are the
  validated blue/orange/aqua/yellow slots with dash patterns as a second cue.
* **Slim install**: matplotlib and pyyaml moved to the optional `research` extra.
