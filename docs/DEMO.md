# The finals demo: script, backup plan and judges' questions

Three minutes, one laptop, the app. Rehearse it out loud at least three times.

## Before you go on stage

1. Laptop **plugged in**, Wi-Fi connected, notifications off.
2. In a terminal: `suretick serve`. The browser opens the app.
3. Open the **Live** tab and press **Start** on Bitcoin at least 5 minutes before your
   slot, so the running scores have something to show.
4. Keep a second tab on the **Real market** view and a third on **Simulations →
   A harmful regime that comes, goes and returns**. They load at once (the data is fetched ahead).
5. **Run** is instant for seeds 0 to 9 (they are saved with the app). Do not type a seed above 9 on stage: it is
   simulated on the spot and takes 15 to 30 seconds.
6. Expect an **amber banner** about 40 seconds after Start: "the order book looks different from what the
   model was trained on". It is real, not a fault: the shipped model was trained on an earlier session, so the
   live book differs from it, the calibration is reweighted and coverage holds. Use it (see the script).

## What the Live page shows (for the question round)

The Live tab has three pages, switched by the tabs on the right of the market bar (or the left and
right arrow keys). **Market**: the forecast for the next second on the left (Down, Flat, Up, and a
plain "Confident" or "Not sure" call) with a four-number scorecard, and the price as candlesticks on
the right, with a triangle for each forecast. Hover for the exact bar; scroll or drag on the price
scale to zoom the price, scroll on the time row to show more or fewer candles, double-click an axis
to reset. The strip under the candles is order-book activity, not traded volume (the feed has none).
**Accuracy**: headline tiles, a confusion matrix (what happened vs the top guess), answer-set sizes,
over 30 session statistics (including the up or down calls it made and how often they were right, alarms, retrains, stored models, calibration size and processing
time) and a CSV download of the whole session. **Graphs**: coverage and accuracy, market-maker
value, "not sure" share, answer-set mix, how close the two alarms are to firing, spread, book
imbalance, the order book as it is now and an event log. Above all three pages a **banner** appears when the market changes: amber when the inputs look different
(nothing has gone wrong yet), red when the model's own mistakes cross the alarm level (it is retraining), green
once it has adapted; it clears two minutes after the event. Next to "Top guess right" the page shows what
always guessing the most common outcome would score ("Always flat scores 48%"), so a high number on a quiet coin
is not mistaken for skill. The numbers are live: do not quote any of them before the session has run for at
least 5 minutes.

## The 3-minute script

**0:00 The problem (30 s).** "A market maker quotes prices all day using short-term
forecasts. Markets change their rules without warning, around news, volatility or thin
books. A model trained an hour ago keeps making confident forecasts that are now wrong,
and nobody notices until money is lost. We built a forecaster that notices."

**0:30 The answer, live (45 s).** Show the **Live** tab. "This is Bitcoin on Binance,
right now. Every 100 ms we forecast whether the price goes down, stays flat or goes up in
the next second. The model never gives a single guess without an answer set: one answer
means confident, several mean 'not sure', and we abstain. The promise is that the set
contains the truth 90% of the time. You can see the coverage since we started: it is
holding the promise." Point at the Coverage number in the scorecard (it holds near 90%), then open **Graphs** to show the coverage line.
If the amber banner is up, say: "It just noticed the live book no longer looks like the day it was trained on,
reweighted itself, and the promise still holds. If its own mistakes rose, this turns red and it retrains."

**1:15 Why it matters, on recorded data (45 s).** Show the **Real market** view. "Here we
replayed a recorded Bitcoin session through four approaches. A fixed model's promise
sagged to about 79%: even a quiet market drifts. Ours stayed at 90%. The honest cost:
ours says 'not sure' more often, so it earns less in our market-maker score. We would
rather say 'not sure' than be confidently wrong."

**2:00 What is new (45 s).** Show **Simulations → comes, goes and returns**. "Three ideas.
First, we tell harmless changes from harmful ones: a change in the inputs only reweights
our calibration, and only a rise in our own errors triggers retraining. Second, regime
memory: we keep past models, so when a regime returns we switch back in about a minute instead
of retraining for several minutes. Watch the blue line jump back about a minute after minutes 20 and 28, when the
market recovers and when the harmful regime returns, while the others lag. Third, every threshold is learned from the data's own autocorrelation; the textbook
test fires on 97% of checks in a calm market."

**Optional, in place of the last 15 s of "What is new".** On Simulations, scroll to "What would a trading
desk have done?". "Firms keep their own models, so we built a trust layer that wraps any
forecaster. Here the model was frozen and the market changed its rules: acting blindly loses,
the layer stands down within about 40 seconds and then repairs itself." Do not say it earns
more on real Bitcoin: it matched the commit rule there.

**If a judge asks "what happens in a crash?"** Open **Simulations → A market crash, an aftershock and a
recovery** (seed 0, ready at once). "The book empties to a tenth of its depth, the spread widens five times, prices jump
three times as much and the signal flips. Watch the coverage chart: a model that never updates falls to 57% on this run
(65% on average over 20 runs), ours stays at 90%, because the answer sets widen and it says 'not sure'." Then be honest
before they ask: "Nobody can predict direction in a crash; accuracy is about a third for every approach. Our job
is to know that and say so. Plain adaptive conformal prediction does the same; the extra machinery shows its value in
the comes-goes-and-returns market, where memory switches back and accuracy recovers." The error alarm noticed the
crash in about 90% of runs, after about 28 s. For a real burst of volatility, use the 03:53 or 14:47 windows on
**Real market** (and say that the model that never updates earned more in the 14:47 window).

**2:45 Close (15 s).** "It is open source, installs with one command, runs live, and you
can upload your own order book. Thank you."

## If something fails

| Problem | What to do |
|---|---|
| No internet | Skip Live. Real market and Simulations work offline (the data ships with the app). |
| The banner is red | A real alarm: "the model is getting worse". Say so, and point at the event log: it is retraining. Do not hide it. |
| Live shows "Connection lost" | Say "the exchange connection dropped; it reconnects by itself" and move to Real market. |
| The laptop dies | The online demo: https://codingcrux0.github.io/conformal-prediction-lob/ on any phone or laptop. |
| A judge wants numbers | README results tables (20 seeds, 95% intervals) and `results/benchmark/summary.md`. |

## Questions judges are likely to ask

**Is 90% coverage guaranteed?** On average over time, yes: adaptive conformal inference
has a long-run guarantee that holds even when the data shift. Not inside every short
window, which is why we chart rolling coverage and report it per phase.

**Why abstain so much?** On Bitcoin and Ether the system says "not sure" about 80% of the time,
because one-second direction is close to a coin flip most of the time (on quieter coins it is
less). When it does commit, accuracy is higher: about 70% on live Bitcoin, against about 52% to 56% for
the top guess overall. Abstaining is the honest answer.

**How do you know you are not cheating with future data?** Labels reach every learner only
after they mature (one second later, the maturity gate); training and calibration
windows are separated by an embargo; refits only use matured labels, and there are tests
for all three, including one for live mode.

**Why not retrain on every alarm?** In our benchmark about two in three input alarms were
harmless, and a retrain on a few minutes of data is often worse than the old model. We
only adopt a retrained model if it beats the old one on fresh data (champion vs
challenger).

**What does the market-maker score mean?** If we are confident the price will rise, a
market maker should pull its sell quote; the score adds up the move avoided minus the
spread given up, in ticks. It is a measuring stick, not a profit claim: it assumes fills
do not depend on our forecast.

**Couldn't a firm just build this?** Parts of it, and the layer wraps the firm's own model, so
nothing is replaced. The hard parts are the alarm level with a known false-alarm rate on
autocorrelated data, a correction adopted only after it beats the raw model on unseen rows,
and no leakage (tests prove it).

**Does the trust layer make money?** In simulation, on a model that is never updated, yes
(+0.22 ticks per step against −0.98 for acting blindly). On recorded Bitcoin it matched the
commit rule (five shock windows, wide intervals), and acting on every forecast earned more under
our toy score. It is a risk control, not a profit claim.

**Is 90% the same as 90% accuracy?** No. The 90% is how often the true outcome is inside the
answer set, counting wide sets. When the set has one answer, the top guess was right 66% to 78% of
the time on the four recorded windows.

**Doesn't the plain adaptive method give 90% too?** Yes: adaptive conformal inference alone holds
coverage near 0.90 (it is in the README tables as "ACI only"). What the shift-aware reactions and regime
memory add is accuracy and value: 0.45 against 0.22 while a harmful regime returns.

**Does the static model always lose on real data?** No. On three of the four 14 Dec windows it kept
92% to 93% coverage and earned more under the toy score; it sagged to 82% in the 14:47 shock. Say so.

**Do you adapt to a crash?** In a crash the market becomes unpredictable, and we do not claim to predict it:
top-guess accuracy is about a third for every approach (20 runs). What adapts is the uncertainty: the answer sets
widen and coverage stays at 0.90 where a fixed model's falls to 0.65. Plain adaptive conformal prediction does the same.

**What are the weaknesses?** Regime memory only helps when regimes return. After a one-time
shift, retraining on Page-Hinkley alarms matches our accuracy; we win on calibration.
Detection now takes about 14–24 s, the price of cutting false alarms to about one per
hour. Real-data results cover a handful of windows so far.

**How fast is it?** In a tight loop on one core, from snapshot to forecast (features, model,
conformal set) the median is about 16 microseconds and 99% of forecasts take under about 26
to 42 microseconds, depending on how busy the laptop is (the budget is 1 ms). In the live app the
feed delivers one snapshot every 100 ms, the laptop's core idles in between, and the same work
takes about 0.5 ms; the Live page shows that real number under Session statistics. Retraining
runs in a background thread. Some trading systems quote 10 to 20 microseconds: that is
usually compiled code on a pinned core, and ours is Python.

**Why is accuracy not 80%?** Because that number answers a different question. On raw
one-second Bitcoin moves the price does not move at all in half the seconds. Across three unseen test
windows (3 to 4 hours each), three-way accuracy on Bitcoin is 51% to 57% (always guessing "flat" scores 48%),
and up-versus-down when the price moved is 71% to 73%. When the system commits to one answer it reaches the
accuracy it promises (65% by default, 80% on the calm recorded window). The numbers come from
`scripts/check_accuracy.py`; the README has the same table for all six coins. If asked why Solana or Dogecoin
show 78% to 80%: the price sits still in about four of five seconds there, so doing nothing scores the same;
the page prints that baseline next to the number.

**Who did what?** Answer as a team: Aditya (forecaster, app, story), Sarvesh (data
collection, real-data pipeline), Rushank (monitors, conformal layer, evaluation).
