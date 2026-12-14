# The trust layer: what a firm does with a forecast that might be wrong

Read [`LEARN.md`](LEARN.md) sections 1 to 3 first. This page is about one question:
**when a market changes its rules, what should the desk do?**

## The problem, as the desk sees it

A market maker quotes a buy price and a sell price all day. A short-term forecast ("the
price is about to go up") tells it which quote is about to go stale, so it can pull that
quote before a faster trader picks it off. The forecast earns money only through that
decision.

Then the market changes its rules (news, a crash, a thin book). The model keeps producing
forecasts that look exactly as confident as before, and they are now wrong. Nothing on the
screen says so. The labels needed to check a forecast only arrive a second later, and one
second of evidence says little. So the desk finds out from its profit and loss.

Three separate things go wrong, and a better model fixes none of them:

1. **Nobody knows the model broke.** The forecast looks normal.
2. **Fixing the model is slow.** A full retrain needs thousands of fresh labelled rows,
   minutes of market data during which the broken model keeps quoting.
3. **There is no honest way to say "do not use it right now".** A single number
   ("up, 80%") has no off switch.

## What the trust layer does

`TrustLayer` wraps **any** forecaster that returns probabilities for (down, flat, up). It is
not tied to our model: a firm can keep its own. At every step it answers with one of three
actions:

| Action | Meaning |
|---|---|
| `act` | The model is trusted and this forecast is strong enough. `side` says which quote to pull. |
| `hold` | The model is trusted, but this forecast is not strong enough. Quote as usual. |
| `stand_down` | The model has stopped working. Do not use it. |

Behind those actions there are three states:

1. **Healthy.** The model is trusted. A CUSUM watches the model's own errors on every label
   as it matures. Its threshold is set so a false stand-down happens about once every 83
   minutes of calm (50,000 steps), measured on block-bootstrap replays so that the
   autocorrelation of market data is counted.
2. **Standing down.** The model is still scored on every matured label (a shadow check),
   and the layer tries a small correction.
3. **Remapped.** The correction is a three-input multinomial logistic regression from the
   model's own log-probabilities to the true class, fitted on the few hundred labels that
   matured since the change. It is adopted only if it beats the raw model on later rows it
   never saw (a champion/challenger test with a margin and a significance bar). If the
   market goes back to what the raw model knows, the layer hands back to the model. If the
   remap itself stops working, the layer stands down again.

A full retrain needs thousands of rows. The remap needs about a few hundred, because it has
three inputs, not dozens of features. That is the gap it covers.

What it **cannot** do: fix a model that has lost the signal altogether. A remap can only
undo what is visible in the model's output probabilities (a sign flip, a bias). If the
price stops responding to anything the model sees, the layer stays in stand-down and the
desk earns nothing, which is better than losing money. The benchmark has a scenario for
exactly this (`signal_lost`) and it must show that the layer does not invent a fix.

## How to use it

With your own model, in Python:

```python
from suretick import TrustLayer

layer = TrustLayer().calibrate(cal_probs, cal_y)   # out-of-sample forecasts of YOUR model
for t, probs in enumerate(stream_of_forecasts):     # one forecast per step
    d = layer.decide(probs)                          # act / hold / stand_down, plus a reason
    ...
    if t >= horizon:                                 # when an outcome matures, tell the layer
        layer.observe(ids[t - horizon], true_class)  # in order, and never earlier than that
```

When the firm retrains its model: `layer.recalibrate(new_cal_probs, new_cal_y)`.

From a file, no code:

```bash
suretick sample-forecasts f.csv        # an example (a model trained once, then the market turns)
suretick trust f.csv --out decisions.csv
```

The CSV has `p_down,p_flat,p_up,y` and, if you want the money score, `move_ticks` and
`half_spread_ticks`. The report says when the layer stood down, when it remapped, how the
desk would have done acting on every forecast, on the commit rule alone, and on the layer.

## No leakage, by construction

Labels reach the layer only through `observe`, and a test scrambles every label after a
chosen row to prove that decisions up to that row plus the horizon do not change
(`tests/test_trust.py`). `replay()` enforces the same rule for recorded data.

## What it costs

| | Cost |
|---|---|
| `decide` (every forecast) | 0.016 ms median, 0.078 ms slowest 1% (one core, Apple M4) |
| `observe` (every label) | 0.019 ms median, 0.288 ms slowest 1% |
| Start-up (once) | 0.8 s: it sets the false-alarm threshold by simulation |
| Adopting a remap (once per harmful shift) | about 2.3 s, for the same reason. Call `observe` from a worker thread if a pause is not acceptable |

(`python scripts/bench_latency.py` prints these.)

## Evidence

Setup: 20 simulated markets per scenario (`python scripts/run_trust.py --seeds 20`), three
forecasting systems, four ways of acting on each. "Value" is the market-maker score of
[`LEARN.md`](LEARN.md) section 3.8 (ticks per step; a toy score that assumes fills do not
depend on the forecast). Intervals are 95% bootstrap over seeds. The settings were tuned on
separate runs (seeds 100 to 103); the numbers below come from seeds 0 to 19.

**A model that is never updated, then the market changes its rules** (`static`, standing in
for a firm's frozen production model; value over the whole run):

| Scenario | Act on every forecast | Commit rule only | Trust layer without the remap | **Trust layer** |
|---|---|---|---|---|
| Rules change (concept shift) | −0.98 | +0.12 | +0.13 | **+0.22** [0.20, 0.24] |
| Rules change, then they return | −0.76 | +0.14 | +0.14 | **+0.22** [0.20, 0.23] |
| Inputs and rules both change | −0.78 | +0.18 | +0.19 | **+0.20** [0.19, 0.21] |
| Inputs change only | +0.10 | +0.27 | +0.28 | +0.28 |
| Nothing changes | +0.55 | +0.58 | +0.59 | +0.59 |
| The signal disappears | −0.35 | +0.13 | +0.13 | +0.13 |

What this says:

* **Acting on every forecast loses money after a rules change** (−0.98 ticks per step), and the
  desk cannot see it happening. The commit rule alone already avoids most of that loss
  (it simply stops committing), and the layer's stand-down matches it.
* **The remap earns on top of standing down** when the market's rules changed in a way the
  model's outputs can reveal: +0.22 against +0.13 for the concept shift (intervals do not
  overlap). In the five minutes after the shift it turns a loss of −0.04 ticks per step into a
  gain of +0.06. It adopts a fix about 97 s [82, 113] after the shift, against several minutes
  for a retrain.
* **The layer notices fast and rarely cries wolf.** It stood down 29 to 40 s after a concept
  shift. On the 20 calm runs and the 20 inputs-only runs it never stood down once, so those
  rows match the commit rule.
* **It does not invent a fix.** When the signal disappears (`signal_lost`) the layer stays in
  stand-down about half the time, runs a remapped model for only 1 to 5% of the time, and the
  value equals the commit rule's (+0.13). It earns nothing in the dead stretch and loses
  nothing, which is the point.

**The adaptive systems of this project** (`shift_aware`, `regime_bank`) already repair
themselves, so there is less for the layer to add: with `regime_bank` the layer gives +0.18
against +0.15 for the commit rule on a concept shift and +0.18 against +0.16 on a returning
regime, and on "both" it ties (+0.19 against +0.18). The intervals nearly touch, so read it as:
the layer is a safety net for any forecaster, and it costs our own system nothing.

**Recorded Bitcoin, event windows** (`python scripts/run_real.py`, the frozen rules in
`configs/events.yaml`; 5 shock windows and 1 calm window had clean data; same settings as the
simulations, nothing tuned on them): the layer earned +11.4 ticks per step [7.3, 15.5], the
commit rule +10.8 [6.6, 15.4]. During the five minutes after an event it earned +16.4
[1.6, 42.1] against +7.1 [2.6, 12.1] for the commit rule, but the intervals are wide and a
second look at more windows is needed. **Acting on every forecast earned far more in this
measuring stick** (+49 ticks per step [23, 88]): on real Bitcoin, with a spread of one tick,
the toy score rewards trading all the time, and the layer adopted a remap in only 2% of the
time, so these windows gave it little to fix. On today's real data the layer is a risk control,
not a profit claim.

Everything is written to `results/trust/summary.md` and `results/trust_real/summary.md`.

## Honest limits

* **The simulated concept shift is a sign flip.** A remap is built for exactly that, so it
  looks good there. In real markets we have not yet recorded a shift that the model's own
  outputs could undo.
* **Our own adaptive systems gain little from it.** The layer helps most for a model that
  nobody retrains.
* **The real-market evidence is thin:** 5 shock windows and 1 calm window with clean data
  (the recorder had gaps around the other events), and the intervals are wide. We do not claim
  a real-market profit.
* **A remap cannot find a signal that is gone,** and stand-down costs the value of the trades the
  model would have got right in the dead time (about 40 s before the first alarm, and while
  standing down).
* **Start-up and adopting a remap cost a few seconds of one core.** Run `observe` on a worker
  thread if a pause is unacceptable.
* **The layer is not wired into Live mode yet.** It runs on recorded and simulated streams, on
  your forecasts via `suretick trust`, and on the Simulations and Real market pages (a "Trust
  layer" chart with shaded stand-down and remapped stretches).
