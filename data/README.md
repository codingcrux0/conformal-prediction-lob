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
| Aditya's MacBook Air | 2026-12-03 00:25 | 2026-12-04 03:46 | collector process ended (laptop closed); restarted 4 Dec 03:46 |
| Aditya's MacBook Air | 2026-12-04 03:59 | 2026-12-04 04:18 | many 1-4 s gaps while heavy CPU jobs ran in parallel (about 1.7% of rows) |
| Aditya's MacBook Air | 2026-12-04 04:29 | 2026-12-04 04:35 | collector paused for 6 minutes (laptop slept) |
| Aditya's MacBook Air | 2026-12-04 12:27 | 2026-12-04 20:54 | laptop slept on battery for 8.5 hours; **the US jobs report (13:30 UTC) was not recorded** |
| Aditya's MacBook Air | 2026-12-07 13:00 | 2026-12-08 09:00 | several hours without files (13-16, 21, 23, 02-05, 07-08 UTC): laptop asleep |
| Aditya's MacBook Air | 2026-12-08 12:28 | 2026-12-11 10:56 | **recorder crashed** on one Binance message without `lastUpdateId`; **the Fed decision (9 Dec) and CPI (10 Dec) were not recorded**. Fixed: such messages are now skipped and any other error reconnects |

**Lessons:** a closed lid on battery always sleeps the Mac, whatever `caffeinate` says. Keep the laptop plugged in with the lid open, and prefer `caffeinate -dims`
(stops display, idle and system sleep) over `caffeinate -i`. Avoid heavy parallel jobs
on the recording machine around scheduled events.
