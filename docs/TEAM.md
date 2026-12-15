# Team roles and tasks

The code base is complete enough to demo end to end. What remains is **real data,
checking, understanding, and presenting**. Every task below is small, has exact commands,
and a "done when" line. Tick the box in this file in your pull request when you finish.

Everyone first (30 minutes):
- [ ] Set up. macOS and Linux (Terminal): `python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev,research]"`. Windows (PowerShell): `py -3 -m venv .venv; .venv\Scripts\Activate.ps1; pip install -e ".[dev,research]"`
- [ ] Run `pytest` (all green), `suretick serve` (the app opens in your browser; try all four views) and `python scripts/run_mvp.py` (prints a demo, saves a figure).
- [ ] Read [`LEARN.md`](LEARN.md) sections 1 to 3 and the part about your own modules.

---

## Aditya Rai — forecaster, baselines, latency, final story (lead)

Owns: `models.py`, `features.py`, `online.py`, `scripts/bench_latency.py`, README, slides.

- [ ] **A1. Baseline table.** Run `python scripts/run_mvp.py`; copy the 4 forecaster
      accuracies into the slides. *Done when* the slide shows LightGBM vs majority,
      persistence and logistic with one sentence on what it means.
- [ ] **A2. Feature importance.** In a notebook, fit `make_model("lightgbm")` on the
      synthetic training window and plot `model_.feature_importances_`. *Done when* one
      figure + one sentence ("imbalance features carry the signal") is in `reports/`.
- [ ] **A3. Latency.** Run `python scripts/bench_latency.py` on your laptop and on one
      teammate's. *Done when* both P99 numbers are in the README results table.
- [ ] **A4. Story and demo.** Rehearse [`DEMO.md`](DEMO.md) out loud three times with the
      live app (Live, Real market, Simulations), including the backup plan and the questions.

## Sarvesh Shrirao — data collection and the real-data pipeline

Owns: `scripts/collect_binance.py`, `src/suretick/data/binance.py`, `scripts/run_real.py`,
`configs/events.yaml`.

- [ ] **S1. Start your collector TODAY and keep it running until 11 Dec.**
      `caffeinate -dims python scripts/collect_binance.py --symbols btcusdt ethusdt solusdt`
      (macOS; on Windows/Linux drop `caffeinate -dims` and disable sleep in power settings).
      Laptop plugged in, lid open. Aditya's laptop runs the second, redundant collector.
      *Done when* `data/raw/<your machine>/btcusdt/` gains a file every hour.
- [ ] **S2. Daily health check (2 minutes).** `tail data/collector.log` and
      `ls data/raw/*/btcusdt | tail`. Restart the collector if it stopped. Write gaps
      (start/end time UTC) in `data/README.md`.
- [ ] **S3. Check release times** the day before each event at bls.gov/schedule and
      federalreserve.gov (NFP 4 Dec 13:30 UTC, FOMC 9 Dec 19:00 UTC, CPI 10 Dec 13:30 UTC).
      Fix `configs/events.yaml` in a pull request *before* the event if anything moved.
- [ ] **S4. Share recordings.** After each event day, zip that day's `data/raw/<machine>`
      folder to the team drive (never to git; files are large).
- [ ] **S5. First real run.** After NFP (4 Dec), merge both machines' folders under
      `data/raw/` and run `python scripts/run_real.py --calm 4`. *Done when*
      `results/real/summary.md` exists and you can say which windows were skipped and why
      (see `results/real/windows.csv`). Then run `python scripts/build_real_demo.py` so the
      event appears on the app's Real market page, and open a pull request with the new
      `src/suretick/web/data/real_*.json` files.

## Rushank Bhoir — monitors, conformal layer, evaluation

Owns: `conformal.py`, `monitors.py`, `stream.py`, `metrics.py`, `report.py`,
`scripts/run_benchmark.py`, `scripts/check_calibration.py`.

- [ ] **R1. Understand and explain.** Read `conformal.py` and `monitors.py` with
      LEARN.md section 3.4-3.5 next to you. *Done when* you can explain to the team, on a
      whiteboard, (a) how `q_hat` is computed, (b) the ACI update, (c) why the textbook KS
      threshold over-alarms.
- [ ] **R2. Reproduce the benchmark.** `python scripts/run_benchmark.py --seeds 20 --jobs 8`
      then `python scripts/make_figures.py`. *Done when* your `results/benchmark/summary.md`
      matches the README numbers (same seeds = same numbers) and the figures look right.
- [ ] **R3. Calibration evidence.** `python scripts/check_calibration.py --seeds 10`. Put the
      four printed numbers in the slides ("textbook KS false alarms per hour vs ours").
- [ ] **R4. Sensitivity check.** Re-run the benchmark with `--seeds 10` after changing one
      setting at a time in `StreamConfig` (`gamma` 0.002 / 0.01; `window` 200 / 600). Save
      each `summary.md` under `reports/sensitivity/`. *Done when* one table says which
      results stay the same (they should) and which move.
- [ ] **R5. Real-tier tables.** With Sarvesh's `results/real/summary.md`, write the
      real-data results paragraph: coverage before/after events, detection delay, false
      alarms in calm windows.

---

## How we work in git (avoid overwriting each other)

1. `git checkout main && git pull` before you start.
2. `git checkout -b <your-name>/<task>` (e.g. `sarvesh/s3-event-times`).
3. Commit small: `git add <files you changed>` then `git commit -m "What changed"`.
4. `git push -u origin <branch>` and open a pull request; one teammate reviews.
5. Never commit `data/`, `results/`, `.venv/` or `.env` (already in `.gitignore`).
6. Run `pytest` and `ruff check .` before every pull request.
