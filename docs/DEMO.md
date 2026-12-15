# The finals demo: script, backup plan and judges' questions

Three minutes, one laptop, the app. Rehearse it out loud at least three times.

## Before you go on stage

1. Laptop **plugged in**, Wi-Fi connected, notifications off.
2. In a terminal: `suretick serve`. The browser opens the app.
3. Open the **Live** tab and press **Start** on Bitcoin at least 5 minutes before your
   slot, so the running scores have something to show.
4. Keep a second tab on the **Real market** view and a third on **Simulations →
   A harmful regime that comes, goes and returns**.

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
imbalance, the order book as it is now and an event log. The numbers are live: do not quote any of
them before the session has run for at least 5 minutes.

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

**1:15 Why it matters, on recorded data (45 s).** Show the **Real market** view. "Here we
replayed a recorded Bitcoin session through four approaches. A fixed model's promise
sagged to about 79%: even a quiet market drifts. Ours stayed at 90%. The honest cost:
ours says 'not sure' more often, so it earns less in our market-maker score. We would
rather say 'not sure' than be confidently wrong."

**2:00 What is new (45 s).** Show **Simulations → comes, goes and returns**. "Three ideas.
First, we tell harmless changes from harmful ones: a change in the inputs only reweights
our calibration, and only a rise in our own errors triggers retraining. Second, regime
memory: we keep past models, so when a regime returns we switch back in seconds instead
of retraining for minutes. Watch the blue line jump back at minutes 20 and 28, when the
market recovers and when the harmful regime returns, while the others lag. Third, every threshold is learned from the data's own autocorrelation; the textbook
test fires on 97% of checks in a calm market."

**Optional, in place of the last 15 s of "What is new".** On Simulations, scroll to "What would a trading
desk have done?". "Firms keep their own models, so we built a trust layer that wraps any
forecaster. Here the model was frozen and the market changed its rules: acting blindly loses,
the layer stands down within about 40 seconds and then repairs itself." Do not say it earns
more on real Bitcoin: it matched the commit rule there.

**2:45 Close (15 s).** "It is open source, installs with one command, runs live, and you
can upload your own order book. Thank you."

## If something fails

| Problem | What to do |
|---|---|
| No internet | Skip Live. Real market and Simulations work offline (the data ships with the app). |
| Live shows "Connection lost" | Say "the exchange connection dropped; it reconnects by itself" and move to Real market. |
| The laptop dies | The online demo: https://codingcrux0.github.io/conformal-prediction-lob/ on any phone or laptop. |
| A judge wants numbers | README results tables (20 seeds, 95% intervals) and `results/benchmark/summary.md`. |

## Questions judges are likely to ask

**Is 90% coverage guaranteed?** On average over time, yes: adaptive conformal inference
has a long-run guarantee that holds even when the data shift. Not inside every short
window, which is why we chart rolling coverage and report it per phase.

**Why abstain so much (60–88%)?** One-second direction is close to a coin flip most of the
time. When we do commit, accuracy is much higher (about 80% on recorded Bitcoin vs 69%
for the top guess overall). Abstaining is the honest answer.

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

**What are the weaknesses?** Regime memory only helps when regimes return. After a one-time
shift, retraining on Page-Hinkley alarms matches our accuracy; we win on calibration.
Detection now takes about 20–30 s, the price of cutting false alarms to about one per
hour. Real-data results cover a handful of windows so far.

**How fast is it?** In a tight loop on one core, from snapshot to forecast (features, model,
conformal set) the median is about 16 microseconds and 99% of forecasts take under about 30
to 50 microseconds, depending on how busy the laptop is (the budget is 1 ms). In the live app the
feed delivers one snapshot every 100 ms, the laptop's core idles in between, and the same work
takes about 0.4 ms; the Live page shows that real number under Session statistics. Retraining
runs in a background thread. Some trading systems quote 10 to 20 microseconds: that is
usually compiled code on a pinned core, and ours is Python.

**Why is accuracy not 80%?** Because that number answers a different question. On raw
one-second Bitcoin moves the price does not move at all in half the seconds. Three-way
accuracy on four unseen hours is 57%, and up-versus-down when the price moved is 73%. When
the system commits to one answer it reaches the accuracy it promises (65% by default, 80% on
the calm recorded window). The numbers come from `scripts/check_accuracy.py`.

**Who did what?** Answer as a team: Aditya (forecaster, app, story), Sarvesh (data
collection, real-data pipeline), Rushank (monitors, conformal layer, evaluation).
