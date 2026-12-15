# SureTick: a market forecast that knows when it stops working

[![CI](https://github.com/codingcrux0/conformal-prediction-lob/actions/workflows/ci.yml/badge.svg)](https://github.com/codingcrux0/conformal-prediction-lob/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Calibrated, shift-aware order book forecasting, live.** SureTick predicts whether a price
will go down, stay flat or go up in the next second, and wraps every forecast in an answer
set that is right 90% of the time. It watches for market changes, tells **harmless**
changes from **harmful** ones, retrains when its own errors rise (not on every change in the inputs), and **remembers past regimes**
so it can switch back to the right model in about a minute when a regime returns. It runs on
simulated markets, on recorded Bitcoin order books, **live on Binance**, and on your own
data.

Built by Team Triple torrent (Aditya Rai, Sarvesh Shrirao, Rushank Bhoir) for the
IITB-Optiver Perceptron Hackathon 2026, Theme 3, Problem 4: *order book forecasting under
regime shifts*.

![Live mode forecasting Bitcoin](docs/live.png)

**Try it:** open the online demo at <https://codingcrux0.github.io/conformal-prediction-lob/>
(simulations and recorded markets), or install it to get live mode and your own data.

## Quick start

You need Python 3.9 or newer (check with `python3 --version`; on Windows, `py -3 --version`). The three lines
below make a private environment, install SureTick into it and open the app. They call the environment's
own programs by path, so there is nothing to "activate" and nothing to forget.

**macOS and Linux: Terminal commands**

```bash
python3 -m venv suretick-env
suretick-env/bin/pip install -U suretick
suretick-env/bin/suretick serve
```

**Windows: PowerShell commands**

```powershell
cd $HOME
py -3 -m venv suretick-env
suretick-env\Scripts\pip install -U suretick
suretick-env\Scripts\suretick serve
```

On Windows, open PowerShell from the Start menu, not "Run as administrator": an administrator window starts in
`C:\Windows\System32`, where Windows refuses to create folders (`Access is denied`). The first line, `cd $HOME`,
moves you to your own folder either way. These lines are PowerShell; in Command Prompt (a different program) write `cd %USERPROFILE%` instead of `cd $HOME`.

Your browser opens at `http://127.0.0.1:8000`. Press Ctrl+C in the terminal to stop it.

* **Next time**, run only the last line (from the folder where you made `suretick-env`; on Windows, `cd $HOME` first).
* **To update**, run only the middle line, then the last. The `-U` matters: without it pip keeps an old copy.
* **If the `suretick` command is not found**, run it as `suretick-env/bin/python -m suretick serve`
  (Windows: `suretick-env\Scripts\python -m suretick serve`). That form needs nothing on your PATH.
* **On macOS**, `brew install libomp` is optional. Without it, live mode still forecasts with the shipped
  models, but it cannot retrain itself while running (the Live event log says so once).

If the install fails:

| You see | Cause | Fix |
|---|---|---|
| `Access is denied: 'C:\\Windows\\System32\\suretick-env'` (Windows) | PowerShell was opened as administrator, so the folder is made inside `C:\Windows\System32` | Close it, open PowerShell normally from the Start menu, and run all four lines again (the first, `cd $HOME`, moves you to your own folder) |
| `The module 'suretick-env' could not be loaded` (Windows) | The environment was never created (the line above failed), so there is no `suretick-env\Scripts\pip` | Fix the error on the first line, then run the lines again in order |
| `LightGBM could not load its OpenMP library` (older versions, Mac) | LightGBM needs `libomp`, which macOS does not include | Update (`suretick-env/bin/pip install -U suretick`): from 0.5.15 live mode works without it. Optional: `brew install libomp` to let it retrain |
| `No matching distribution found for suretick` | Your Python is older than 3.9 (check `python3 --version`) | Install Python 3.12 from <https://www.python.org/downloads/> (Mac: or `brew install python`), then run the recipe again |
| `command not found: python3` (Linux) | Python is not installed | `sudo apt install python3 python3-venv` (Debian, Ubuntu) or your system's equivalent |
| `ensurepip is not available` or `No module named venv` (Linux) | The `venv` part of Python is a separate package | `sudo apt install python3-venv`, delete the `suretick-env` folder and run the recipe again |
| `'py' is not recognized` (Windows) | Python is not installed, or was installed without the launcher | Install Python from <https://www.python.org/downloads/>, then reopen the terminal. Or use `python -m venv suretick-env` |
| `Python was not found; run without arguments to install from the Microsoft Store` (Windows) | The Store shortcut is answering, not a real Python | Install Python from python.org, or turn off "App execution aliases" for python in Windows Settings |
| `The system cannot find the path specified` or `is not recognized` on `suretick-env\Scripts\...` (Windows) | The first line did not finish, or you are in a different folder | Run the three lines again, in order, from one folder |
| `command not found: pip` or `suretick` | Plain `pip` and `suretick` only exist when the environment is active | Use the lines above, which call them by path |
| `externally-managed-environment` | Homebrew's or Debian's Python refuses global installs | Use the lines above, which install into the private environment |
| `Address already in use` (before 0.3.3) | Another SureTick is already running on port 8000 | Open `http://127.0.0.1:8000/`, or add `--port 8010`. From 0.3.3 the app moves to the next free port by itself |
| Windows asks whether to allow Python through the firewall | The app serves its page on your own computer | Allow on private networks; it only listens on `127.0.0.1` |

These commands are tested, not just written: `scripts/check_install.py` runs them in a fresh environment
on Linux, macOS and Windows after every release and once a week (see `.github/workflows/install-check.yml`),
and the same steps run on every push.

The app has six pages, one tab each along the top: **Home** (the landing page, with a link to every other page), then **Live**, **Simulations**, **Real market**, **Your data**, and **How it works** (the four ideas, the trust layer and the install steps) last. Each page has its own text and charts, and the address bar follows the tab, so the back button works.

| Page | What you see |
|---|---|
| **Simulations** | Six markets (one is a crash) with changes injected at known times; four approaches compared; ten saved runs of each show at once, and any other seed is simulated on the spot (15 to 30 s). Each run shows **the market as candlesticks with the model's forecasts on top** (a triangle per forecast: right, wrong or not sure), a chart of what a trading desk would have done with and without the trust layer, and a contour map of coverage or accuracy over time. |
| **Real market** | Recorded Bitcoin order books from Binance replayed through every approach, with the same candlestick and forecast chart: the newest clean sudden moves and calm stretches in the recording (`scripts/build_real_demo.py`). |
| **Live** | The whole system on Binance right now: a forecast every 100 ms, checked one second later, adapting as the market moves. Three tabs: **Market** (the forecast on the left, with a live scorecard, and a candlestick chart on the right with forecast triangles, a crosshair, an order-book activity strip, zoom on both axes, and drag or swipe sideways to scroll back through the last four hours, and pinch to zoom out and see more of it at once), **Accuracy** (headline tiles, a confusion matrix, answer-set sizes and over 30 session statistics, including the up or down calls it made and how often they were right) and **Graphs** (coverage and accuracy, market-maker value, "not sure" share, answer-set mix, alarm levels, spread, book imbalance, the live order book and an event log), plus a CSV export. Charts grow to the right in real time (the last ten minutes, then they scroll). No account or key. |
| **Your data** | Upload an order book CSV and get the same scoreboard and charts. It copes with the usual mess: comma, semicolon or tab separated, `.csv.gz`, timestamps in seconds, milliseconds, microseconds or nanoseconds (or dates), rows out of order or repeated, a few empty or crossed rows (dropped, and the page says so), any number of levels from one to twenty, any price scale. Files over 50,000 rows use their first 50,000. Anything it cannot use gets a plain-words reason. |

From the terminal:

```bash
suretick live --symbol ethusdt         # the app, straight on the live page (all six markets start within seconds)
suretick live --call-target 0.8        # fewer, surer up/down calls (default 0.75)
suretick serve --log-dir logs --webhook http://localhost:9000/hook   # audit log and alerts (see Operations)
suretick sample-data book.csv          # an example order book CSV
suretick analyze book.csv              # analyse an order book without the browser
suretick sample-forecasts f.csv        # an example file of forecasts from some model
suretick trust f.csv --out d.csv       # act / hold / stand down on those forecasts (docs/TRUST.md)
```

Live mode uses the internet to read Binance's public order book. When the market changes it says so in a banner
above the dashboard: amber ("the order book looks different from what the model was trained on": the inputs
moved, nothing has gone wrong yet, the calibration is reweighted), red ("the model is getting worse": its own
mistakes crossed the alarm level, so it is retraining) and green once it has adapted, with a mark in the tab title
while a warning is showing. On start the app also asks
PyPI once, in the background, whether a newer release exists, and shows a notice with the update
command if so (`python -m pip install -U suretick`, written for your system). That request sends nothing about you or your data;
set `SURETICK_NO_UPDATE_CHECK=1` to turn it off. The server only accepts connections from your
own computer.

<details>
<summary>Docker, and running from a clone (tests, research scripts)</summary>

```bash
docker build -t suretick https://github.com/codingcrux0/conformal-prediction-lob.git
docker run --rm -p 127.0.0.1:8000:8000 suretick      # then open http://127.0.0.1:8000
```

macOS and Linux (Terminal commands):

```bash
git clone https://github.com/codingcrux0/conformal-prediction-lob.git
cd conformal-prediction-lob
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,research]"
pytest                      # 228 tests
python scripts/run_mvp.py   # one-minute command-line demo with a figure
```

Windows (PowerShell commands): the same, but make and enter the environment with
`py -3 -m venv .venv` and `.venv\Scripts\Activate.ps1`.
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
4. **Remember regimes.** Every adopted model is kept. Every 30 seconds we score the stored models
   on the last minute of settled outcomes and switch to a clearly better one at once.

## What is new here

| Idea | Why it matters |
|---|---|
| **Retrain less, on error alarms only.** Input alarms reweight; only error alarms act, and a new model is adopted only if it beats the old one on fresh data. | About two in three input alarms are harmless, so "retrain on every alarm" wastes effort and can make things worse. On a harmless-only shift it tried 0.45 retrains per run (0.25 unnecessary) against 1.55 (0.9) for retraining on every KS alarm. It is not zero: in the demo seed it tried three and kept the old model each time. |
| **Regime memory.** A bank of past models and instant switching. | A returning regime is fixed in about a minute (a check every 30 s that needs 60 s of settled outcomes) instead of the several minutes retraining on fresh labels takes. |
| **Thresholds that respect the data.** Alarm limits come from the data's own autocorrelation and from how uncertain the error baseline is. | A textbook KS test fires on 97% of checks in a calm market. Ours: about one false error alarm per hour. |
| **A market-maker score.** Forecast quality as adverse-selection ticks. | Turns "accuracy" into the quantity a trading desk cares about. |
| **Live, with the same guarantees.** The full system on a real exchange feed. Features, model and conformal set take 0.016 ms (median) and 0.026 ms (P99) in the benchmark loop on a quiet machine. In the live app, which wakes every 100 ms, a laptop's CPU caches go cold between snapshots and the same work takes about 0.4 ms (the Live page shows the real number); the whole step with the drift checks averages about 0.5 ms, against a 100 ms feed interval. | Not only a backtest: the same rules run on Binance, with training off the hot path. |
| **A trust layer for any model.** `TrustLayer` turns any forecaster's probabilities into *act*, *hold* or *stand down*, notices when the model has broken, and tries a small, tested correction instead of waiting for a full retrain (details: [`docs/TRUST.md`](docs/TRUST.md)). | A desk can keep its own model and still get the safety net. A model that is never updated lost 0.98 ticks per step after a rules change when acted on blindly; with the layer it earned +0.22. |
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

| | Static | Adaptive conformal only (ACI) | Retrain on KS alarm | Retrain on Page-Hinkley | Shift-aware | **+ regime memory** |
|---|---|---|---|---|---|---|
| Coverage while the harmful regime returns (promise 0.90) | 0.62 | 0.90 | 0.71 | 0.70 | 0.90 | **0.89** [0.893, 0.896] |
| Accuracy while it returns | 0.22 | 0.22 | 0.29 | 0.27 | 0.27 | **0.45** [0.44, 0.46] |
| Coverage over the whole stream | 0.71 | 0.90 | 0.76 | 0.83 | 0.90 | **0.90** |
| Accuracy when it commits to one answer | 0.35 | 0.63 | 0.42 | 0.50 | 0.66 | **0.71** [0.70, 0.71] |
| Market-maker value (ticks per step) | −0.25 | +0.06 | −0.15 | −0.03 | +0.08 | **+0.145** [0.138, 0.153] |
| Retrains / switches to a stored model | 0 / 0 | 0 / 0 | 1.6 / 0 | 2.9 / 0 | 3.3 / 0 | 1.6 / 2.0 |

**Read the coverage row carefully.** Adaptive conformal inference alone (no retraining, no
memory) already holds coverage at 0.90 over the whole run. What the shift-aware reactions and
regime memory add is accuracy and value (0.45 against 0.22 while the regime returns, 0.71
against 0.63 when committing), not the coverage promise itself.

**A harmless shift, then a harmful one** (no regime returns):

| | Static | Adaptive conformal only (ACI) | Retrain on KS alarm | Retrain on Page-Hinkley | **Shift-aware** |
|---|---|---|---|---|---|
| Coverage during the harmful shift | 0.59 | 0.90 | 0.65 | 0.63 | **0.90** |
| Accuracy after the harmful shift | 0.22 | 0.22 | 0.26 | 0.49 | **0.49** |
| Coverage over the whole stream | 0.76 | 0.90 | 0.80 | 0.85 | **0.90** |
| Harmful shift detected by | n/a | n/a (no detector) | KS in 25% of runs | Page-Hinkley in 100%, in about 26 s | CUSUM in 100%, in about 14–18 s (24 s when it is the only shift) |

**A crash, an aftershock and a recovery** (`python scripts/run_benchmark.py --scenarios crash --seeds 20
--out results/benchmark_crash`; 20 seeds). At about 7 minutes the book loses nine tenths of its depth, the spread
widens five times, prices jump around three times as much at random and imbalance predicts the opposite move;
at about 12 minutes an aftershock (thin book, the old rule half back); at about 20 minutes it is over.

| | Static | Adaptive conformal only (ACI) | Retrain on KS alarm | Retrain on Page-Hinkley | Shift-aware | **+ regime memory** |
|---|---|---|---|---|---|---|
| Coverage during the crash (promise 0.90) | 0.65 [0.62, 0.69] | 0.90 | 0.68 | 0.67 | 0.90 | **0.90** |
| Coverage over the whole stream | 0.83 | 0.90 | 0.85 | 0.82 | 0.90 | **0.90** |
| Top-guess accuracy during the crash | 0.33 | 0.33 | 0.34 | 0.34 | 0.35 | **0.35** |
| Accuracy when it commits to one answer | 0.65 | 0.74 | 0.59 | 0.55 | 0.71 | **0.74** |
| Market-maker value (ticks per step) | −0.08 | +0.15 | −0.15 | −0.20 | +0.07 | **+0.14** |
| Retrains | 0 | 0 | 2.9 | 1.7 | 2.1 | 2.2 |

What this shows, and what it does not. **Nobody can predict direction during the crash**: top-guess accuracy is
about a third for every approach, which is chance among three outcomes. What SureTick does is keep its promise:
the answer sets widen, it says "not sure" far more often, and coverage stays at 0.90 while a fixed model's falls to
0.65. Adaptive conformal inference alone does the same, and shift-aware reactions and regime memory add little on
top in this scenario (memory has no regime to return to until the recovery). The error alarm noticed the crash in
about 90% of runs, after about 28 s on average; the input alarm (KS) in all 20, after about 18 s.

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

Across the **five shock windows** with clean recordings (moments the frozen screen in
`configs/events.yaml` flagged as sudden moves; 48 other candidate windows, three
calm windows and the three scheduled releases had too many gaps in the feed, or no
recording, and were skipped by the rule, not by us) the same pattern
holds: coverage 0.90 [0.90, 0.90] for ours against 0.86 [0.81, 0.90] for the static model, and
during the five minutes after the event 0.90 against 0.79 [0.69, 0.89]. Accuracy when
committing to one answer is 0.76 [0.69, 0.80] against 0.74 [0.69, 0.77]. Value is 8.1 against
11.1 ticks per step (intervals overlap widely), because ours abstains more (73% against 59%).

**The four windows on the app's Real market page (14 Dec 2026)** do not all favour us, and the
page says so. The model that never updates kept 92–93% coverage in three of the four windows
(ours: 90%), and sagged to 82% in the 14:47 shock. In that shock it earned more under the toy
score (24.7 against 10.1 ticks per step), because ours abstains more (96% against 90%). Acting
on every forecast also earned 2 to 6 times more than the trust layer in all four windows. Our
claim on real data is the calibrated 90% answer set, not a higher toy score. When the answer
set has one answer it was right 66–78% of the time (the 90% counts every set, wide ones
included).

**Live:** a 26-minute live session on Bitcoin (4 Dec 2026, learned from the stream) checked
7,680 forecasts and held 89.9% coverage, with 69% accuracy when it committed to one answer.

### What "accuracy" means here, and why it is not 80%

The forecast is three-way (down, flat or up over the next second), and on Bitcoin the mid price does
not move at all in about half of all seconds, so one number hides three different claims.
`scripts/check_accuracy.py` trains on 25.4 hours of unbroken recording and tests on the newest
4.2 hours it never saw (Bitcoin, 15 Dec 2026), with the model live mode trains:

| Held-out test, Bitcoin | 20 min of training | 2 h | 25.4 h |
|---|---|---|---|
| Top guess, three-way (flat is 41% of the rows) | 49.2% | 51.3% | **51.4%** |
| Up vs down, on the rows where the price moved | 68.5% | 70.4% | **70.8%** |
| Top guess, most confident 20% of forecasts | 58.2% | 61.1% | **59.6%** |

(These move by a few points with the test window: an earlier window gave 57.1%, 72.6% and 71.0%.
Rerun the script on your own recording before quoting a number.)

When it commits to one answer, the commit layer holds the accuracy it promises (65% by default) and
reached 80% on the calm real window above. A figure above 80% usually answers a different question,
such as up vs down only, a long horizon, or a wide flat band where "flat" is most of the data, so
compare label definitions before comparing percentages. We do not claim 80% on the raw one-second
three-way question, because none of the changes we tried reaches it on recorded Binance books: more training
data adds about a point, more trees add nothing (40 trees score the same as 200), and a richer
feature set (45 features) added 1.5 points in an offline test but would change every benchmark
number above, so it is not shipped.

### Every coin, measured the same way

The same script (`scripts/check_accuracy.py --days 1 --test-h 1.5`, the model live mode trains, tested on
stretches it never saw; 15 Dec 2026) for all six markets. Training amounts differ because Bitcoin, Ether and
Solana have been recorded longer; the shipped models were trained on 70 to 185 minutes each.

| Market | Flat share of seconds (= what always saying "flat" scores) | Top guess, three-way | Up vs down, where the price moved | Top guess, most confident 20% |
| --- | --- | --- | --- | --- |
| Bitcoin | 48.2% | 55.7% | 71.6% | 67.2% |
| Ether | 51.1% | 58.0% | 75.4% | 69.2% |
| Solana | 77.9% | 78.1% | 77.4% | 87.5% |
| BNB | 60.3% | 59.7% | 73.9% | 63.9% |
| XRP | 78.9% | 76.5% | 75.9% | 86.3% |
| Dogecoin | 81.4% | 80.4% | 76.1% | 86.8% |

How to read it. **Up vs down is the fair comparison across coins:** 72% to 77% on all six, so no coin is behind
Bitcoin on direction. **The three-way figure is not comparable**, because the share of seconds in which the price
does not move differs a lot (48% for Bitcoin, 81% for Dogecoin, whose tick is large next to its price). Only for
Bitcoin and Ether does the top guess clearly beat always saying "flat" (by about 7 points); for the other four it
ties or trails it, so their value is in the answer sets (a one-minute live check of each coin, about 420 to 520
forecasts, gave coverage between 88% and 93%: a small sample) and in the confident calls, not in the three-way percentage. The Live page now shows "always flat scores X%" next to
the top-guess accuracy so nobody mistakes a 78% for skill. These are single test windows of 2 to 3 hours: they move
by a few points between windows.

### Directional calls: up or down, only when the model is very sure

Live mode also issues **calls**: "up" or "down", made only when the model's lean is confident enough
that the recent calls were right at least `--call-target` of the time (default 0.75; a rule like the
commit rule above, but on the up-or-down lean, so a "flat" top guess never counts as a call). A call
that ends with the price unchanged counts as a miss. `scripts/check_calls.py` measures what the rule
can reach on held-out Bitcoin (the newest 4.2 hours, one second ahead):

| Share of snapshots called | Calls per hour | Right | Right when the price moved |
|---|---|---|---|
| 20% | 7,200 | 65.7% | 82.6% |
| 10% | 3,600 | 72.0% | 85.4% |
| 5% | 1,800 | 74.2% | 84.8% |
| 2% | 720 | 77.4% | 85.2% |
| 1% | 360 | 76.8% | 84.0% |

"Right when the price moved" leaves out the calls that ended flat. A flat outcome is neither a gain
nor a loss before costs, but it still pays half the spread, so quote that column only with that
sentence next to it. The strict column tops out in the mid-70s: no share of calls reached 80%, so
`--call-target` values above about 0.77 make almost no calls on Bitcoin. In a live Bitcoin session
(15 Dec 2026, about 3.5 minutes) the rule made 179 calls (3,137 an hour), 75.0% to 80.5% of them
right as the session ran (104 and 179 calls), and 82–87% right when the price moved. A few
minutes of calls is a small sample (plus or minus 6 points), so the Live page shows the count next to
the rate. Shorter horizons make the strict number worse, not better, because the price rarely moves
within 100 ms: at 300 ms the strict figure for the top 1% is 73.1% and at 100 ms it is 62.9%
(`--horizons 1 3 10`), although "right when it moved" reaches 90–97% there, which is probably where
many published 80%+ figures come from.

### The trust layer: what a desk does with a forecast that might be wrong

Full write-up with all scenarios: [`docs/TRUST.md`](docs/TRUST.md). A model that is never
updated, then the market changes its rules (value in ticks per step, 20 seeds, 95% intervals;
`python scripts/run_trust.py --seeds 20`):

| | Act on every forecast | Commit rule only | **Trust layer** |
|---|---|---|---|
| Rules change | −0.98 | +0.12 | **+0.22** [0.20, 0.24] |
| Rules change, then return | −0.76 | +0.14 | **+0.22** [0.20, 0.23] |
| Nothing changes | +0.55 | +0.58 | +0.59 |
| The signal disappears | −0.35 | +0.13 | +0.13 |

It stood down 29 to 40 s after a rules change, never stood down in the 40 runs with no harmful
change, adopted a corrected model about 97 s after the shift, and did not invent a fix when the
signal vanished (the last row: it earns what the commit rule earns). On our own adaptive
systems the gain is small (+0.18 against +0.15 on a rules change), and on five recorded
Bitcoin shock windows it matched the commit rule (+11.4 against +10.8 ticks per step, wide
intervals), while acting on every forecast earned more under this toy score. Treat it as a
risk control, not a profit claim.

### Honest limitations

* **Retraining less is not retraining never.** The error alarm can trip on a harmless shift. Over
  20 seeds the system tried 0.45 retrains per run (0.25 unnecessary), against 1.55 (0.9) for
  retraining on every KS alarm. Regime memory switches back in about a minute, not seconds.
* **Plain adaptive conformal inference already keeps coverage at 0.90.** Our reactions add
  accuracy and value on top of it, not the coverage promise.
* **Memory only helps when regimes return.** Without a return, "shift-aware" and "+ regime
  memory" are equal (0.487 vs 0.490 accuracy after the harmful shift).
* **Page-Hinkley retraining matches us after a one-time shift** (0.486 vs 0.487 accuracy).
  Our advantage over it is calibration (0.90 vs 0.85 coverage) and value, not raw accuracy.
* **A harmless-only shift still costs a little.** A static model is marginally better there
  (accuracy 0.621 vs 0.618; value +0.25 vs +0.23).
* **Fewer false alarms cost some speed.** The error monitor now catches a harmful shift in
  14–24 s (it was about 10–16 s when it raised three times as many false alarms).
* **The 90% promise is overall, not per class.** In a live Bitcoin session the coverage was 88%
  when the price really went down, 97% when it stayed flat and 88% when it went up (the Live page
  shows it under Session statistics): flat outcomes are over-covered, moves slightly under-covered.
  A per-class (Mondrian) calibration would fix that and is not built yet.
* **One-second direction is hard.** Our policies abstain 73–88% of the time in the
  simulations and 63–92% on Bitcoin. This project claims calibrated uncertainty, not
  trading profit.
* **Real data is still small:** one calm window, five shock windows with clean data and one live
  session so far. The
  market-maker score is a toy measuring stick that assumes fills do not depend on the
  forecast; it is not a profit claim.

About 67% of KS input alarms are *not* followed by an error alarm within five minutes, and KS
catches the harmful shift in only 25–95% of runs (after 4–7 minutes), while the error monitor
catches it in 100% of runs, in about 14–24 s.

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
| Incremental features | 0.008 ms | 0.013 ms |
| LightGBM probabilities (one row, C interface) | 0.006 ms | 0.011 ms |
| Weighted conformal set | 0.002 ms | 0.004 ms |
| **Total** | **0.016 ms** | **0.026 ms** (budget: 1 ms) |
| Trust layer: `decide` (each forecast) | 0.016 ms | 0.078 ms |
| Trust layer: `observe` (each label) | 0.019 ms | 0.288 ms |

Those are back-to-back runs. Fed at the live rate of one snapshot per 100 ms, the same code took 0.46 ms
at the median on the same laptop (checked by pacing a replay at 100 ms), because the core idles and its caches
cool between snapshots; busy-waiting 30 ms of every 100 only got that down to 0.14 ms.

The monitors run off the hot path: a KS check takes 1.4 ms and a domain-classifier check
3.4 ms. Retraining runs in a background thread in live mode. The trust layer starts in 0.8 s
(once) and adopting a remap takes about 2.3 s of one core (once per harmful shift); call
`observe` from a worker thread if a pause that long is not acceptable.

## Operations: log, alerts, metrics

All optional and off by default; none of them can stop the forecasts (a failure is counted, never raised).

| Need | How |
|---|---|
| **Audit log** | `suretick serve --log-dir logs` writes one JSON object per line (every chart point and every event) to `logs/suretick-<market>-<utc time>.jsonl`, flushed at once. |
| **Alerts** | `--webhook URL` POSTs each event (alarm, retrain, model switch) as JSON `{"source", "version", "symbol", "event"}` from a background thread (3 s timeout, never on the forecasting path; http or https only). |
| **Metrics** | `GET /api/live/metrics` is the live state in the Prometheus text format (coverage, accuracy, calls, per-class coverage, alarms, forecast time, counters of the log and webhook); `GET /api/health` returns `{"status": "ok", "version", "live"}`. |
| **Call target** | `--call-target 0.8` (0.5 to 0.95) sets the accuracy the live up/down calls aim for; fewer calls, but surer ones. |

## Real data and live mode

`scripts/collect_binance.py` records live Binance order books (top 20 levels every 100 ms;
public data, no account or key). Two machines can record at once and the loader merges them.

```bash
caffeinate -dims python scripts/collect_binance.py --symbols btcusdt ethusdt   # leave running
python scripts/run_real.py --calm 4         # event study with the frozen rules in configs/events.yaml
python scripts/build_real_demo.py           # put the recorded windows on the app's Real market page
python scripts/build_live_models.py         # retrain the models live mode starts from
python scripts/keep_training.py --every-min 120   # keep retraining from the recording, swap only if better
```

`keep_training.py` trains a candidate on the newest unbroken recording and scores it against the shipped
model on the last 30 minutes, which neither has seen (up or down, on rows where the price moved). It replaces
a model only when the candidate is better by more than chance (a paired test) and by at least 0.2 points, so
it can never ship a worse one. Live sessions also keep adapting on their own (recalibration, retraining on
the last four minutes when an alarm fires, regime memory); the script keeps the model they start from fresh.
A new shipped model reaches users with the next release.

## Repository map

```
src/suretick/        the library: data, features, models, conformal, monitors, stream engine
src/suretick/trust.py the trust layer (act / hold / stand down, remap adapter); forecasts.py reads forecast files
src/suretick/live.py live mode (LiveEngine + the Binance stream); live_models/ holds its shipped models
src/suretick/ops.py  audit log, alert webhook and Prometheus metrics for live mode
src/suretick/retrain.py  the rule that decides whether a retrained model replaces the shipped one
src/suretick/web/    the app (plain HTML, CSS, JavaScript; no build step, no tracking)
scripts/          benchmark, figures, calibration check, latency, collector, real-data runners, check_install.py (the install test)
tests/            228 tests (leakage, conformal coverage, monitors, trust layer, live engine, uploads, server safety)
docs/             LEARN.md (every idea explained from zero), TRUST.md (the trust layer), DEMO.md (finals script), pitch/ (the PowerPoint pitch deck), TEAM.md
```

* [`docs/LEARN.md`](docs/LEARN.md): a beginner's guide to every idea, file by file.
* [`docs/TRUST.md`](docs/TRUST.md): the trust layer, how to use it with your own model, and its evidence and limits.
* [`docs/DEMO.md`](docs/DEMO.md): the 3-minute demo, the backup plan and judges' questions.
* [`docs/study-guide/`](docs/study-guide/SureTick-study-guide.pdf): a 28-page plain-English study guide (every idea, why it was chosen, what was not chosen, the honest results, 42 judge questions with answers). `guide.html` is its source; print it to PDF with Chrome.
* [`docs/pitch/`](docs/pitch/README.md): the PowerPoint pitch deck (`SureTick-pitch.pptx`, built in the owner's template, with animations, transitions, speaker notes and a button that opens the live app; PDF backup included).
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
