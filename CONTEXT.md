# CONTEXT: rules, decisions and current state

Read this first before changing anything. Update it at the end of every work session
(state + decision log). Newest decisions at the bottom.

## What we are building

Techfest IIT Bombay, Perceptron hackathon, Theme 3 (Markets & Trading Intelligence),
Problem 4: order book forecasting under regime shifts. Team "Triple torrent":
Aditya Rai (lead), Sarvesh Shrirao, Rushank Bhoir. Background: `docs/abstract.pdf`
(context only; its dates and schedule are not binding).

One sentence: a 1-second order book direction forecaster whose conformal prediction sets
stay calibrated through market shifts, and which retrains when its own errors rise (not on
every change in the inputs).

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
src/suretick/            the library (import as `suretick`)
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
  demo.py             builds the app's JSON (4 policies, any prepared stream)
  analyze.py          "Your data": read and check a CSV order book, analyse it
  realdata.py         event windows on recordings (shared by run_real and the Real market page)
  live.py             live mode: LiveEngine (one snapshot at a time) + LiveRunner (Binance stream)
  live_models/        models shipped for live mode (LightGBM text format, gzipped JSON)
  server.py, cli.py   `suretick serve | live | analyze | sample-data | build-demo` (stdlib HTTP server)
  web/                the app: plain HTML/CSS/JS + shipped data; also published on GitHub Pages
scripts/              runnable entry points (each has usage in its docstring)
tests/                pytest suite (~75 s)
configs/events.yaml   real-tier rules (frozen per rule 4)
.github/workflows/    ci.yml (tests; clean install on Linux/macOS/Windows; Docker), pages.yml,
                      release.yml (tag v* -> PyPI via trusted publishing + GitHub release)
Dockerfile            container image (CI builds and smoke-tests it)
docs/                 LEARN.md (beginner guide), TEAM.md (roles), DEMO.md (finals script), abstract.pdf
reports/figures/      curated figures for README and slides
```

## Official dates (from the organisers' PDF, `docs/Perceptron_Hackathon_by_optive_PS.pdf` not stored)

Finals: **15-18 Dec 2026** at IIT Bombay (Optiver + IIT Bombay judges; top 3 overall). Round 2
needs a working build that demonstrates the Minimum Viable scope and any stretch goals.
Judging weights: technical soundness 25%, problem understanding 20%, novelty 20%, evaluation
rigor 15%, clarity 10%, team readiness 10%. Midway report was due 1 Dec.

## Current state (14 Dec 2026, version 0.4.0; the lines below are from 5 Dec and kept for the history)

* Done: pipeline, 7 policies incl. **regime memory**, synthetic benchmark (5 scenarios x 20
  seeds), market-maker **value** metric, false-alarm check, latency benchmark, Binance
  collector + loader + event runner, the app with four views (**Simulations, Real market,
  Live, Your data**), live mode on Binance with shipped models, CSV analysis (app + CLI),
  Docker, PyPI release workflow (v0.3.0 published, v0.3.1 adds the Live dashboard: eight charts,
  order book, confusion matrix, 24 statistics, CSV export), project renamed SureTick, feedback
  issue form, demo script (`docs/DEMO.md`), 61 tests, CI.
* Running: the Binance collector on Aditya's laptop (restarted 4 Dec 03:46 UTC; gaps in
  `data/README.md`).
* Next: after NFP (4 Dec 13:30 UTC), FOMC (9 Dec) and CPI (10 Dec): `python
  scripts/build_real_demo.py` and `python scripts/run_real.py --calm 4`, then add the
  real-data numbers to the README. The 4 Dec NFP was missed (laptop slept); keep it plugged in
  with the lid open until after CPI.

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
* **CUSUM threshold, take two (4 Dec)**: false alarms were ~3/h because (a) the ARL
  calibration averaged run lengths across simulated baselines, so uncertainty about the
  baseline *lowered* the threshold; now rates are averaged across baseline groups
  (harmonic mean of per-group ARL0); (b) the threshold was fixed after the first fit, so a
  refit's short, uncertain history caused alarm cascades; now it is recomputed at every
  rebuild with `mean_uncertainty` (1-minute batch standard error plus half the gap between
  the out-of-fold and calibration means). Cost: detection ~20-30 s instead of ~10 s.
* **Live mode reuses the rules, not the code path**: `LiveEngine` re-implements the replay
  engine's steps for one snapshot at a time (bounded buffers, background training). Tests
  replay a simulated stream through it (warm-up, matured labels only, reaction to a
  harmful shift, shipped-model round trip).
* **LightGBM loaded lazily**: its macOS wheel needs Homebrew's libomp; the app now opens
  without it and training explains the one-line fix (`brew install libomp`).
* **Shipped live models are text, not pickles**: LightGBM's own model format inside gzipped
  JSON, so loading a model file can never execute code.
* **Liquid-glass frontend merged (12 Dec)**: Sarvesh's redesign (`index.html`, `style.css`,
  new `effects.js`; `app.js` untouched) is in. Fixes made on top: light theme by default (dark
  only when the visitor switches, remembered), fonts served from `web/fonts/` instead of
  Google Fonts (works offline; in the wheel via package-data), intro plays once per browser
  session with Esc to skip, hero numbers rewritten to ones the README backs (90% vs 62%
  static, 14-18 s detection, 65% commit promise as a target, 0.058 ms P99; the count-up now
  reads its final values from the page text), plain-language copy and team roles that match
  `docs/TEAM.md`, charts redrawn on theme change, no endless background animation, text
  colours darkened for 4.5:1 contrast. Still to do: replay mode, commit-layer scoreboards,
  real-events timeline; the 65% hero figure becomes a measured one after the benchmark rerun.
  Design sources credited in `style.css`/`effects.js` comments need their licences confirmed
  with Sarvesh.
* **Updates reach everyone without breaking (12 Dec)**: (1) every Pages deploy stamps the commit
  id into the page and `app.js` (`scripts/stamp_web.py`, called by `pages.yml`; "dev" in the
  source, a test keeps the placeholders matched). A browser that holds an old page with the new
  script reloads once under `?build=<id>` (once per build, so no loop); scripts and CSS carry
  `?v=<id>`; shipped data is fetched with `no-cache`. (2) Installed apps send `no-store`, so an
  install always shows its own matching frontend; old installs are unaffected by new releases.
  (3) `updates.py`: one background request to PyPI at start, shown as a dismissible notice and a
  footer version; off with `SURETICK_NO_UPDATE_CHECK=1`. Only versions from 0.3.2 on can show the
  notice. Release = bump version in `pyproject.toml` and `__init__.py`, push a `v` tag.
* **Busy port (12 Dec, 0.3.3)**: a second `suretick serve/live` used to crash with
  `OSError: Address already in use` while the first was still running. Now the default port moves
  to the next free one (up to 20) and says so; an explicit `--port` that is busy stops with one
  plain sentence. README has an install-error table; the site install box uses a virtual
  environment (`python3 -m venv`) because macOS has no `pip`, Apple's Python is 3.9, and
  Homebrew's refuses global installs.
* **Polish pass (13 Dec, 0.3.4 and 0.3.5)**: owner asked for no team or maker details on the site,
  so the team section, the menu link and the footer credit are gone (README/docs keep them); the
  hackathon name is also off the intro and hero. Scroll: progress bar, header shadow, hero and
  background drift, and blocks that rise in with a short stagger (`setupScroll` in `effects.js`,
  classes are removed after the animation so hover tilt works; off under reduced motion). The contour
  map (`contour.js`) was built in 0.3.4 and removed on 16 Dec 2026 at the owner's request; do not bring it back.
  A live depth map was not built: the live
  engine keeps only 5 book levels per side. **"How it works" stays as four plain cards.** A 3D warp
  carousel was tried in 0.3.4 and the owner rejected it ("the content looks insanely bad"), so it
  was removed in 0.3.5; do not bring it back.
* **Trust layer (14 Dec, 0.4.0)**: `trust.py` + `forecasts.py` + `suretick trust | sample-forecasts` +
  `docs/TRUST.md`. Model-agnostic act / hold / stand-down on any (down, flat, up) forecaster; CUSUM with
  ARL0 calibrated on block bootstrap, a three-input multinomial remap adopted by champion/challenger,
  labels only through `observe` (a test scrambles later labels). `scripts/run_trust.py` is the
  benchmark: 6 scenarios x 20 seeds (settings tuned on seeds 100-103, reported on 0-19) plus the real
  windows (`results/trust`, `results/trust_real`). `signal_lost` is a deliberate negative control:
  the layer must not invent a fix, and it does not. Honest result: strong against a frozen model after a
  sign-flip concept shift (+0.22 vs +0.13 stand-down only), near zero on our adaptive systems, equal to
  the commit rule on five real shock windows, and acting on every forecast earns more on real BTC under
  the toy score. Not yet wired into Live mode. Leads table was skipped (not needed).
* **Candles and forecast charts (14 Dec)**: the owner asked "where are the candle graphs and the market
  prediction graphs" (only accuracy charts existed). Added: `web/candles.js` (thin candlesticks, line
  toggle, forecast triangles up under / down over the candle, filled = right, hollow = wrong, faded =
  not sure), `payload["price"]` (5 s buckets) and per-policy `call/hit/sure` in `demo.py`, a "The market"
  chart on Simulations, Real market and Your data, and on Live. Two giant 1-minute boxes were the owner's
  complaint: candles now keep at least 48 columns and a 14 px body cap. Simulation JSON and the real
  window were regenerated for the new fields. Live charts now keep a fixed 10-minute window (candles: 60
  columns) so new data joins on the right instead of the chart being redrawn; no fade-in on updates,
  and the crosshair and tip survive each refresh.
* **Bugs found on the way**: (1) the redraw removed the first `svg` of a chart host, which was a legend
  swatch, so the page grew without limit; now `:scope > svg`. (2) pandas 3 stores datetimes in
  microseconds, so comparing `astype("int64")` with `Timestamp.value` (ns) emptied `real_index.json`;
  use `searchsorted(Timestamp)`.
* **Live candles and donut (14 Dec, 0.4.1)**: the first candles were flat dashes because the shortest
  fallback was a 1 s candle holding one price sample. Live points now carry the open/high/low of their second
  (`o`, `h`, `l`, from the ten 100 ms steps); candles use 3 s or longer, and until 8 candles exist the price is a
  line with a note. "Answer set sizes" is now a donut (four shares of one whole, with a legend and hover).
  0.4.2: the average-answers line became "What the model says over time", a stacked area of the 0/1/2/3-answer
  shares (`mix` on each live point; `drawChart` got `stack: true`). Idea from a pasted TanStack streamgraph
  (React, made-up data, not used); a wiggle baseline was left out because the layers always add to 100%.
* **Six pages (14 Dec, 0.5.0)**: the page tabs moved into the header (Home, How it works, Simulations, Real
  market, Live, Your data). Hash routes `#home #how #sim #real #live #data`; old `#about`, `#install` and
  `#<scenario>` links still work. Home holds only the hero numbers, an Explore card per page, six animated
  feature cards and the install line. The shared results block is moved into the active page by `showView`.
  Charts sweep in once when scrolled into view; live charts and resize rebuilds do not replay
  (`data-redraw` flag, `style.animation = "none"`). A pasted shadcn feature-grid (React, third-party logos)
  was not used; only its card look was borrowed. `tests/test_web_build.py` checks tabs against pages and links.
* **Install line is `pip install -U suretick` (14 Dec, 0.5.1)**: plain `pip install` keeps an already installed
  older copy, so people who "ran the commands" still got the old app. Every instruction now uses `-U`.
* **Blank, blinking Live charts and tab order (14 Dec, 0.5.2)**: the tab order is now Home, Live, Simulations,
  Real market, Your data, How it works. Empty chart cards had no explanation while Binance data had not arrived
  (and axes-only charts during the model's learning phase): they now say why (`chartNote`), and after 12 s
  without data the Live page tells people to check the internet and VPN. Live chart svgs carry `data-still`
  (effects.js no longer relies on reading `style.animation` back), rebuilds on resize or theme change skip the
  entrance (`data-redraw`), and the resize observer only redraws when the page *width* changes (the live page
  grew taller every second, which rebuilt every chart twice a second). The feed tries three addresses in turn
  (`FEED_FALLBACKS`) with a clearer "Cannot reach Binance" message.
* **One continuous update on Live (14 Dec, 0.5.3)**: the live charts no longer swap their `<svg>` each second
  (`host._svg`, `host._candleSvg` are kept and only their contents are replaced). The newest stretch of each
  line and area grows from the previous point to the new one over the time since the last update
  (`startTail` / `tweenTails`, one `requestAnimationFrame` loop), so lines keep moving. Chips, tiles and the
  statistics list are built once and only change text. Cards on the live page have no backdrop blur (a blur over
  content that changes every second flickers). Headless Chrome showed no blank frames either before or after,
  so this was checked by DOM changes (zero node changes per tick) rather than by eye.
* **Speed, accuracy and Real market refresh (15 Dec, 0.5.5 and 0.5.6)**:
  - Latency. `Booster.predict` costs ~40 µs per call whatever the model size; `models.RowPredictor` calls LightGBM's
    single-row C interface (~4-5 µs, same numbers, falls back to `Booster.predict` if the call is missing).
    `OnlineFeatures` uses running sums (11.8 -> 6.7 µs), `DensityRatio.row` replaces the sklearn pipeline per row,
    and live mode trains 40 trees at learning rate 0.15 (`live.live_model`; same accuracy as 200 at 20 min, 1 h
    and 2 h of data, checked with `scripts/check_accuracy.py` style held-out tests). Hot path: P50 16 µs
    (was 45), P99 26 µs on a quiet M4 (was 57). The live page now reports snapshot-to-forecast time separately
    from the whole step (the KS drift check adds ~1 ms once a second to the mean).
  - Accuracy. Held-out Bitcoin (newest 4 h, trained on 23.7 h before): three-way 57.1%, up vs down when the
    price moved 72.6%, most confident fifth 71.0%. 80% three-way is not reachable on raw one-second labels;
    the README explains this and the Live page shows "Up or down right, when the price moved". Shipped models
    train on the newest unbroken stretch (`scripts/build_live_models.py --train-min`), not 20 minutes.
    A 45-feature set scored +1.5 points offline but was not shipped (it changes every benchmark number).
  - Live charts: the rate charts need 100 snapshots of book history before the first forecast (10 s), one more
    second to check it and 2 s of checked forecasts, so ~13 s; the cards now count down instead of staying empty.
  - Real market page: newest clean windows (2 sudden moves, 2 calm stretches, all 14 Dec) from
    `scripts/build_real_demo.py`; the scheduled releases (4, 9, 10 Dec) were skipped by the gap rule because the
    laptop slept while recording.
  - Pacing matters: replayed back-to-back the engine needs 21 µs per forecast, paced at the live 100 ms it needs
    ~460 µs on this laptop (cold caches after each sleep; spinning 30 ms of each 100 only reached 135 µs). The
    16 µs figure is the benchmark loop, the Live page shows the live one, and the docs say both.
  - BNB, XRP and DOGE used to wait ~14 minutes ("learned from the stream"); they now ship models trained on a
    45-minute recording made on 15 Dec.
* **Stale servers cause "disappearing graphs" (14 Dec, 0.5.4)**: a `suretick serve` left running keeps the Python
  it started with, so the footer, tab order and page code stay old until it is restarted. The user's blinking
  charts and old tab order were version 0.5.1 still running; `pip install -U suretick` then restart fixes it.
  Also, the answer-size donut is now built once and updated in place (`sizes._donut`). Checked on a fresh
  0.5.4 server: eight chart svgs plus candles persist, zero blank samples over 8 s.
* **Numbers refreshed for 0.4.0 (14 Dec)**: the README's regime-memory column predated the 11 Dec
  "stop model flapping" change. Rerunning `run_benchmark.py --seeds 20` shows the regime bank now earns
  0.45 accuracy while a harmful regime returns (it was 0.49), coverage 0.894, value +0.145, 1.6 retrains
  and 2.0 switches; all other columns and the calm false-alarm numbers are unchanged. The README and the
  hero (89%, 0.057 ms) now match. Real windows: five shock windows and one calm window have clean data
  (the recorder had gaps; the three scheduled releases were skipped by the rule).
- **Live dashboard (branch `live-dashboard`, not released).** The Live page is three tabs: Market (the forecast
  card fills the left column, about a quarter of the width, and the candle chart the rest; the tabs sit on the
  right of the market-picker bar), Accuracy (tiles, confusion table, answer sizes,
  session statistics) and Graphs (every chart, the order book, the log); `#live/btcusdt/acc` links to a tab.
  The candle chart (`candles.js`) is modelled on the 21st.dev "Candle Chart": price scale on the right with a
  last-price badge, a crosshair that reads the bar and shows its price on the scale, a strip under the candles,
  wheel or drag zoom on the price scale, wheel on the time row for more or fewer candles, a draggable divider
  for the strip, double-click to reset, and a slide when a new candle opens (candles fill from the left). The strip is **order-book
  activity** (`act` per point: size added or taken at the best five levels, from `OnlineFeatures.flow`), not
  traded volume: the depth feed has none, and the page says so. The poller skips a request while one is in
  flight and keeps only points it has not shown, so a slow answer cannot draw a point twice.
- **0.5.7 (15 Dec): the live dashboard released.** Everything in the three entries above, plus: the chart draws
  1-second candles from the start and steps up to the chosen length as history builds (no line fallback). A
  headline style named `.call` once hid the forecast triangles (the chart's own class): the headline is
  `.fc-call` now and a test guards the name. Checked in a real browser against live Binance: all six markets
  forecast within 12 to 14 s with no gaps in the points; tabs, arrow keys, zoom, hover, bucket and chart-type
  switches, Stop and Start, CSV export and the other pages ran with no console errors.
- **0.5.8 (15 Dec): calls, operations, honest accuracy refresh.** `LiveEngine` now makes directional calls
  (`call_ctl`, a second `CommitControl` on max(p_up, p_down), target `--call-target`, default 0.75; a call that
  ends flat is a miss) and keeps per-true-class coverage; both are in the snapshot (`calls`,
  `coverage_by_class`) and in new Session-statistics rows (no layout change). `ops.py` adds an audit log
  (`--log-dir`, JSON lines, flushed per record), an alert webhook (`--webhook`, background thread, dropped on
  failure) and `/api/live/metrics` (Prometheus text) plus `/api/health`. The engine tells its `sinks` about
  every point and event; a failing sink is removed, never the stream. `scripts/check_calls.py` reproduces the
  call table. Findings: strict call accuracy tops out in the mid-70s on BTC (no share reached 80%);
  coverage is 88/97/88% for down/flat/up (marginal, not per-class); README accuracy numbers were refreshed
  from `check_accuracy.py` on the newer 4.2 h test window (51.4% three-way, 70.8% up vs down, 59.6% top fifth).
  Not built (needs new data or days): trade-flow features, futures lead-lag, fee- and queue-aware simulator,
  deep-model baseline, public benchmark runs, per-class calibration.
- **0.5.9 (15 Dec): uploads that survive real files.** Stress test of `analyze.py` with about 45 messy variants of a
  recorded book found and fixed: epoch ms/us/ns timestamps (read as 100 s apart, or refused), a numeric `time`
  column (crashed with a raw error), semicolon/tab files ("missing columns"), `.gz` files, shuffled or repeated
  timestamps (analysed as garbage), a coarse clock (many rows per second), 1% bad rows refused (now up to 5%
  dropped, with a note in the story) and 500,000-row files that would have run about 25 minutes (now the first
  50,000 rows, about 2 to 3 minutes). Any engine error during an analysis now reaches the page as a plain
  `BookError`. Checked end to end through the real server and a real browser (gzip, semicolons, shuffled,
  epoch ms). Also tested: one model trained on BTC+ETH+SOL together versus one per coin, on each coin's newest
  4 h: pooled was equal or slightly worse (BTC top-2% calls 74.8% vs 77.4% strict), so models stay per coin.
  SOL's 75% three-way is the flat class (it rarely moves in 100 ms), not skill. BNB, XRP and DOGE have under
  an hour unbroken recorded, so their shipped models stay as they are; a second recorder now runs for them
  (`scripts/collect_binance.py --symbols bnbusdt xrpusdt dogeusdt`); retrain with
  `scripts/build_live_models.py --symbols bnbusdt xrpusdt dogeusdt` once there are a few unbroken hours.
- **0.5.10 (15 Dec): gated continuous training, six-coin soak.** `scripts/keep_training.py` (loop with
  `--every-min`) trains a candidate on the newest unbroken stretch, holds back the last 30 minutes, scores
  candidate and shipped model on them (`retrain.py`: up-or-down hits on moved rows, paired one-sided 5% test
  and at least 0.2 points) and replaces a model only if it wins; a first pass kept BTC and SOL and replaced
  ETH. Soak of every coin through the real server, 150 s each: forecasts from 12 s, 0 gaps or duplicates in
  the chart points, no NaN or errors, coverage 0.90 to 0.93, forecast p50 0.47 to 0.52 ms, 12 of 12 rapid
  coin switches right. Directional calls were 0 in every 150 s window (the rule needs enough confident, mostly
  right guesses to meet the 0.75 target; it speaks later or not at all in quiet minutes).
- **0.5.11 (15 Dec): scroll back and zoom out on the candle chart.** The page now keeps four hours of points
  (`HISTORY_POINTS`) and every candle of them (the old 200-candle cap is gone); the chart shows a window of
  `state.live.zoom.n` candles (12 to 600) that ends at `zoom.end`, a time in minutes (null follows the newest
  candle, so candles forming on the right do not move a scrolled-back chart). Drag the plot sideways, swipe,
  shift+wheel, or use the new back/forward/minus/plus/Live buttons in the chart bar; pinch or the wheel on the
  time row changes how many candles show; zoomed out past the history it shows all of it across the width.
  Gliding is off while scrolled back. Layout otherwise unchanged. Checked in a real browser against live BTC.
- **0.5.12 (15 Dec): installs that work for everyone, and a check that keeps it so.** A friend's install
  failed with "suretick doesn't exist". Reproduced the likeliest cause: Apple's built-in Python 3.9 answers
  `No matching distribution found` because the package required 3.10. Now `requires-python >=3.9` (only three
  `zip(strict=)` calls needed removing; the same analysis gives identical numbers on 3.9 and 3.12, and the suite
  passes on both). The README, the site's How page, the Live and Your-data boxes and the home card now give
  separate Mac/Linux and Windows lines that call the environment's programs by path (no `source ...activate`,
  which does not exist in Windows' Command Prompt and is blocked by PowerShell's default policy), plus a table of
  the errors people actually meet (old Python, `python3-venv` missing on Debian/Ubuntu, `py` not found, the
  Microsoft Store shortcut, firewall prompt). New `python -m suretick` (`__main__.py`) works when the command is
  not on PATH. The update notice now shows the exact command for this install (`"<python>" -m pip install -U
  suretick`, from `/api/status` `update_command`). Two harmless library warnings (numpy 2.0 on macOS "encountered
  in matmul", scikit-learn 1.10 "'C' was deprecated") were filling the terminal (58,000 lines on Python 3.9) and
  are filtered in `__init__.py`. **Checking it:** `scripts/check_install.py` follows the README in a fresh
  environment (venv, `pip install -U`, `suretick --version`, `python -m suretick`, serve, page, one simulation
  in the worker process). CI runs it on Linux, macOS and Windows with Python 3.9 and 3.12 on every push (from the
  wheel built from the commit), and `.github/workflows/install-check.yml` runs it against PyPI on Linux, macOS and
  Windows with 3.9, 3.12 and 3.14 after every release (`release.yml` job `verify`) and every Monday. The unit tests
  also run on 3.9, 3.12 and 3.14. `tests/test_install_docs.py` keeps README, site and script copies identical.
  **Rule from the owner: after every release, confirm the install check is green and the README/site commands
  still match the check; if either fails, fix it before anything else.**
- **0.5.13 (15 Dec): chart buttons removed.** Owner: the trackpad is enough. The back, forward, minus and plus
  buttons in the candle chart bar are gone (and `zoomTime`); drag or sideways swipe scrolls, pinch or the wheel on
  the time row zooms. Only the **Live** button remains, and it shows only while the chart is scrolled back.
- **0.5.14 (15 Dec): full code review and fixes.** Rushank's legend-size CSS fix (`figure.chart svg` was stretching
  legend icons) reviewed and kept. Four independent line-by-line reviews of all 12,800 lines, every finding
  reproduced before fixing. Engine: a failing step now shows "error" instead of freezing the page; a failed first
  training retries after 60 s, not every step; a bad `--log-dir` no longer reads as a network error; a two-class
  training window gave wrong probabilities (one LightGBM column written into both slots), fixed everywhere; the
  retrain gate now tests on blocks of 30 rows (row-level test falsely promoted 27% of equal models, now about 6%);
  `suretick_up` is 0 unless a market is streaming; `python -m suretick` returns the exit code; model files are saved
  atomically; webhook close never blocks. Core: commit threshold no longer accepts a lucky prefix of tied
  probabilities; trust `stress` reads 1 during a stand-down (was 0); online features copy their inputs; clear errors
  for a too-short book, a bad `n_sims`, and blank `move_ticks`. Server: a crashed worker no longer breaks the app
  (pool rebuilt), requests with a foreign Host or Origin get 403 on a loopback server (DNS rebinding and
  cross-site POSTs), `analyze book.csv.gz` works, fixed content types (a Windows registry could serve `.js` as
  text), malformed requests get an answer, a busy job refuses a second upload before reading it, 60 s socket
  timeout, SIGTERM shuts down cleanly (`docker stop`), bad CLI arguments give one line not a traceback, `--port 0`
  is an error. Release workflow now runs ruff and the tests before publishing. Frontend: chart is keyboard
  operable (arrows scroll, + / - zoom, Home resets) and pinch works on touch; vertical swipes scroll the page
  again (`touch-action: pan-y`); stray `}` and its dropped rule removed without changing the look; stale-response
  guards for tabs and live polling; Stop no longer restarts when you return to the page; failed fetches show a
  message instead of a stuck button. Not done (noted): the trust adapter stops retrying after about 3,900 rows of
  one stand-down (changing it would move published trust numbers), `:has()` needs Firefox 121+, HEAD requests get 501.
- **0.5.15 (15 Dec): Live works without OpenMP; Windows admin-folder error.** A friend's Mac (Python 3.9, no
  Homebrew libomp) showed "LightGBM could not load its OpenMP library ... retrying in 1 s" forever, because the
  shipped models are LightGBM text and even loading one needed the compiled library. New `treemodel.py`
  (`TextBooster`) reads that text and evaluates the trees with numpy: identical probabilities to
  `Booster.predict` (difference 0.0 on all six shipped models, with NaNs), about 75 us per row. `SavedModel` uses
  LightGBM when it loads and `TextBooster` when not (`models.lightgbm_ready()`); the engine skips training when
  LightGBM is missing and writes one "note" event ("Retraining is off ... brew install libomp") instead of failing
  each time. Checked by running the real server with `sys.modules["lightgbm"] = None`: forecasts from 12 s.
  Second report: a Windows PowerShell opened "as administrator" starts in `C:\Windows\System32`, so
  `py -3 -m venv suretick-env` died with "Access is denied" and every later command cascaded. The Windows
  recipe now starts with `cd $HOME` (README, How page, Live and Your-data boxes, the home card, tests), with a note
  about administrator windows and two new troubleshooting rows. `brew install libomp` is now optional.

- **0.5.16 (15 Dec): speed, a market-change warning, better coin models, honest per-coin numbers.** Owner's list:
  slow simulations, slow Real-market graphs, every coin as good as Bitcoin, a warning for market changes, indicators,
  command labels, text check everywhere. **Simulations:** the four policies ran one after another in one process
  (42 s for the heaviest scenario, most of it recalibrating the monitors); `demo.run_policies` now runs them in a
  small process pool with a sequential fallback and identical results (tested): 21 s heaviest, 15 s calm (the page says 15 to 30 s). The
  Run button counts seconds. **Real market / tabs:** the graphs drew in 30 ms locally but each click cost about
  0.4 s on GitHub Pages (`cache: "no-cache"` revalidates every file); every JSON is now fetched once, kept, and the
  rest prefetched after the page is up; a "Loading the charts" line shows only if a load takes over 250 ms.
  **Warning:** `LiveEngine._warning()` turns the newest alarm or recovery event into a banner (amber input alarm,
  red error alarm, green adapted; clears 120 s after the event, or when the retrain it set off ends), a mark in the tab
  title, tests for both. It fires about 40 s after Start on every coin, because the shipped models were trained on
  an earlier session and the KS test sees today's book as different: the wording says exactly that, not "the
  market changed". **Coins:** BNB (108 min) and DOGE (180 min) retrained and accepted by the gate (held-out up-vs-down
  77.7% vs 75.8%, 77.5% vs 72.1%); XRP kept (a 150-min candidate scored 74.7% vs 73.9% on 7,237 moved rows: not
  significant). `keep_training.py` got `--max-gap-s` (default 5): DOGE's quiet book trips the 2 s gap rule about every
  15 min, which capped its unbroken stretches under an hour. Same-protocol held-out table for all six coins is in the
  README: up-vs-down 72-77% on every coin, but three-way accuracy is only above "always flat" for BTC and ETH (the
  others sit still in 60-81% of seconds), so the Live tiles now print "always flat scores X%" next to the top guess.
  **Indicators (RSI, MACD, moving averages...) were deliberately not added:** price-only transforms of a series the
  model already sees through 5 levels of order-book features, they would suggest a trading-signal claim we cannot
  support, and Optiver judges would read them as noise. **Commands:** every block is labelled "macOS and Linux:
  Terminal commands" or "Windows: PowerShell commands" (the Windows recipe uses `cd $HOME`, which is PowerShell, so
  the old "or Command Prompt" label was wrong; Command Prompt needs `cd %USERPROFILE%`); the in-app update command
  is written per shell (`updates.update_command`, PowerShell needs `&` before a quoted path). **Release history
  note:** the 0.5.15 `verify` job for macos-latest 3.14 and the CI macOS 3.9 job were cancelled because GitHub never
  gave them a runner (no steps ran), not because of the package; the other 8 install checks passed.
- **Pitch deck (15 Dec, after 0.5.16; docs only, no release).** `docs/pitch/`: one self-contained HTML deck (no install,
  works offline; `index.html`, `deck.css`, `deck.js`, Syne + Inter + JetBrains Mono in `fonts/`, real screenshots of the
  0.5.16 app in `assets/`) plus `SureTick-pitch.pdf`. 11 slides for the pitch (about 5 min; key **S** gives the 8-slide
  3-minute cut) and 4 appendix slides. The demo slide has a button / key **D** that opens the running app (default
  `http://127.0.0.1:8000/`, editable) in a full-screen overlay with Live / Real market / Simulations shortcuts, an
  "app not running" help panel and a "use the online demo" fallback. Presenter window (key **P**) shows notes, a timer and
  the next slide. Built from the content plan agreed with the owner: sourced evidence only (Fed note 2021, SEC 2013,
  SEC/CFTC 2010 report), honest numbers only, a "what we do not claim" box and a "not built yet" column. Checked with a
  headless-Chrome harness: no element outside its slide on any of the 15, no console errors, keys/steps/cut/jump/notes/
  presenter/demo overlay all pass, PDF has 15 clean pages. Print CSS deliberately drops the gradient-mask card borders
  and gradient text (they render as grey boxes in some PDF viewers). Headline font is Syne at weight 700: at 800 it is too
  wide for the layouts. Not used: the Canva and Envato links (they need a login and cannot be fetched), so the style is
  the owner's reference described in words (black, white, metallic, modern) rather than a copy of the template.
- **Pitch deck, second version (15 Dec): PowerPoint in the owner's Canva template.** The first deck (`docs/pitch/interactive-html/`)
  was an all-black web page and did not use the template the owner had given (the links could not be fetched, and the
  owner then attached the .pptx). `docs/pitch/SureTick-pitch.pptx` is now the main deck: the template file is the starting
  point (master, ribbons, circle icons, embedded League Spartan and Open Sauce), 14 pitch slides plus 3 appendix, our
  real screenshots swapped into the photo slots, speaker notes on every slide, entrance animations (fade, float, zoom,
  wipe; click groups on slides 2, 6 and 10) and transitions (fade, push, wipe, black fade; Reveal and Ripple with a fade
  fallback), a "3-minute version" custom show, and clickable buttons on the demo slide that open the running app.
  Built with python-pptx and raw XML (the build scripts were temporary and are not kept). Checked: file re-opens, no duplicate
  shape ids, every animation target exists, node ids in order, 17 renders compared by eye in LibreOffice (which does not
  play animations). **Not tested in PowerPoint itself** (not available here): open it once, click through, and tell me
  if PowerPoint asks to repair it or an animation misbehaves. The embedded fonts lack `→ µ ≈`, so the deck avoids them.
- **Pitch deck, third version (15 Dec).** Owner: drop the question slide and slides that do not serve the pitch, use their
  title fonts, fix overflow, better animations. Now 10 slides (title, problem, cost, how it works, demo, before/after,
  honest numbers, what is different, roadmap, thank you); the question is asked aloud on the problem slide. Removed: the
  question slide, solution (the demo shows it), team (names on the title), three appendix slides. Every text box is now
  sized by measuring the text with the real font files, shrinking if needed (the build reports no slide overflows).
  Titles use Playfair Display SemiBold and labels Josefin Sans SemiBold as stand-ins for the owner's Cariles and CS Stroud,
  which are paid Envato fonts and are not on this Mac; both are embedded in the .pptx as uncompressed EOT, the same format
  the template used for its own fonts. Swap in the real fonts when the owner provides the files. Still not opened in
  PowerPoint itself.

- **0.5.17 (15 Dec): ten wording and number mistakes found in an outside review, all checked and fixed.** Every point
  was verified against the code and the data files first (nine fully valid, "retrain only when it hurts" partly).
  **Fixed:** (1) the candle caption said "next ten seconds"; the horizon is 10 steps of 100 ms = 1 s. (2) Regime memory
  was sold as "within seconds"; it checks every 30 s (`bank_window` 300 steps) and needs two windows of evidence, and
  the recurring demo switches 51 s and 61 s after the changes, so every page, the demo story (also in the data JSON),
  both decks and DEMO.md now say "about a minute". (3) The dashed line was "where the rule changed"; in simulations it
  marks an injected change (shape of the book, price rule, or both) and on real data a volatility burst. (4) "Not sure"
  had two meanings on Live: the card and the share chart use the commit rule (recent accuracy), the triangles used
  set size. `live.py` now sets `fsure = not abstain`, so card, triangles and chart agree; the answer-size chart no longer
  uses the words confident / not sure (it counts 1, 2, 3 or 0 answers) and says so. Simulations and real replays still
  fade a triangle when the set has more than one answer, and the caption says so. (5) 0.026 ms is the 99th percentile,
  not the "slowest 1%": relabelled. (6) Plain adaptive conformal inference (`aci_only`) also holds 0.90 coverage;
  the README tables now carry that column, the hero tile and notes say memory's gain is accuracy (0.45 vs 0.22), not
  coverage. (7) "Retrains only when it hurts" became "retrains when its own errors rise"; the 20-seed harmless-only
  numbers (0.45 retrains, 0.25 unnecessary, against 1.55 and 0.9 for KS) and the demo seed's three tried-and-kept
  retrains are stated. (8) The Real market page text, README and DEMO.md now say the static model kept 92-93% coverage
  in three of four 14 Dec windows, earned more in the 14:47 shock (24.7 vs 10.1 ticks per step), and that acting on every
  forecast beat the trust layer 2.3x-6.2x in all four. (9) The 90% counts every answer set; sets with one answer were right
  66-78% on the four windows. (10) Detection time is 14-24 s everywhere (the 'both' scenario alone gives 14-18 s; LEARN.md
  and DEMO.md said 20-30 s); `reports/figures/policies_recurring.png` was a 4 Dec file showing 0.49, regenerated from the
  benchmark it shows 0.45 like the README; on the hosted page the Live card now reads "Install to watch it live".
  Pitch deck: slide 4 and 8 wording, a caveat in the slide 6 notes, PDF regenerated. `tests/test_claims.py` guards the
  horizon, the "about a minute" wording, the demo's switch delay, the detection figure and the latency label.
  Not done on purpose: the simulation charts still show four policies (no ACI-only line), to keep the layout.
- **Instant simulations and a crash scenario (15 Dec, 0.5.18).** Owner: simulations take a minute, and which one shows a
  crash? A run costs 21-27 s (the two heavy policies, mostly monitor calibration; floor about 13 s with the pool), so
  seeds 0-9 of every scenario are now saved with the app (`suretick build-demo --seeds 10 --keep-existing`, index lists
  `seeds`) and the Run button shows them at once; other seeds still simulate (15-30 s). New scenario `crash` (regime
  `CRASH`: depth x0.12, spread +6, impact -1.2, random price noise x3; `AFTERSHOCK`; return at 20 min; `Regime.noise_scale`
  defaults to 1 and the old scenarios generate byte-identical data, tested). 20 seeds (results/benchmark_crash): coverage
  during the crash 0.65 static vs 0.90 ours, but also 0.90 for ACI-only; top-guess accuracy about a third for everyone;
  error alarm in about 90% of runs after about 28 s. Honest reading: a crash shows the promise holding, not prediction.

* **Easy to get wrong (16 Dec 2026)**: the Live page's "Confident / Not sure" is the commit rule (65% target), while simulations and replays call a set with more or fewer than one answer "not sure". On the simulated market logistic regression (0.674) edged LightGBM (0.659) in `scripts/run_mvp.py`, so never claim LightGBM is best. Regime memory checks every 30 s, not every second.
* **Contour map removed, upload sped up (16 Dec 2026)**: owner asked for the contour map to go (`contour.js`,
  its HTML, CSS and tests); do not bring it back. Your data page now has a "See an example result" button
  that shows a saved analysis of the sample CSV at once (`web/data/upload_example.json`, rebuilt with
  `python scripts/build_sample_upload.py` whenever the analysis changes; it also works on the hosted page).
  A real upload of 26,000 rows takes about 18 s (it was 22 s) and 50,000 rows about 40 s: `max_ks` now checks only
  the points of the small window (proved identical to the full check by a test), the rest is model fitting.
  Four policies run in parallel processes; it cannot be instant for arbitrary data. 230 tests.
