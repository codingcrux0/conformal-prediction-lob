# Data

Nothing in this folder is committed to git (see `.gitignore`), except this file.

* `raw/<machine>/<symbol>/<YYYYMMDD_HH>.<run id>.jsonl.gz`: recordings from
  `scripts/collect_binance.py`, one file per symbol, UTC hour and collector run.
* `collector.log`: the collector's progress log.

Share recordings through the team drive, not git.

## Feed gaps log

Write every known gap here (both machines), in UTC.

| machine | from | to | reason |
|---|---|---|---|
| Aditya's MacBook Air | 2026-12-02 18:23 | 2026-12-02 18:59 | laptop ran out of battery and hibernated; collector reconnected on wake |
