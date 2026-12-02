# conformal-prediction-lob

**Shift-Type-Aware, Conformally Calibrated Limit Order Book Forecasting**

Short-horizon (`h ≈ 1 s`) limit order book (LOB) price-direction forecasting paired with asynchronous distribution-shift monitoring and **Adaptive Conformal Inference (ACI)**. Instead of failing silently when market regimes change—or retraining needlessly on harmless input shifts—the system distinguishes **covariate shifts `P(x)`** from **harmful concept shifts `P(y|x)`**, abstains when uncertain, and refits only when performance degrades.

---

## Why This Exists

Financial order books shift rapidly around macro announcements (CPI, FOMC, NFP) and liquidity shocks:
1. **Delayed, overlapping labels:** A 1-second forecast made at time `t` cannot be graded until `t + h`, so monitoring must wait for matured labels to avoid future leakage.
2. **Not every shift breaks the model:** A volume spike changes `P(x)` (covariate shift) while the order-flow-to-price rule `P(y|x)` still holds. Naive per-feature Kolmogorov–Smirnov (KS) tests trigger expensive, unnecessary retraining.
3. **Autocorrelation:** Consecutive LOB snapshots are serially correlated, causing standard statistical tests to over-alarm unless calibrated with block-permutation thresholds.
4. **Honest uncertainty:** Conformal prediction sets over `{down, flat, up}` maintain ~90% long-run coverage—issuing singleton forecasts when confident and abstaining on multi-label or empty sets.

---

## Architecture Overview

1. **Hot Path (Prediction):**
   - `Features`: Multi-level Order-Flow Imbalance (OFI), queue imbalance, spread, and depth.
   - `Forecaster`: LightGBM outputting class probabilities over `{down, flat, up}` with a `±θ` dead-band.
   - `ACI Conformal Layer`: Updates miscoverage rate `α_{t+1} = α_t + γ(α - err_t)` on matured labels; outputs singleton forecast or abstains.
2. **Label-Maturity Gate:** Releases ground-truth labels `y_t` only at `t + h` to monitors and calibration windows.
3. **Off-Hot-Path Monitors & Router:**
   - **Feature Monitor `P(x)`:** Rolling per-feature KS test (block-permutation threshold) + domain-classifier AUC.
   - **Performance Monitor:** CUSUM detector on conformal nonconformity scores to detect harmful shifts.
   - **Shift-Type-Aware Router:**
     - *Feature alarm only:* Keep model; reweight/recalibrate conformal scores.
     - *Performance alarm:* Refit model on recent matured window; recalibrate on a disjoint later window.
     - *No alarm:* Continue online ACI updates.

---

## Repository Structure

```text
conformal-prediction-lob/
├── README.md
├── CONTRIBUTING.md               # Git workflow & branch rules for teammates
├── requirements.txt
├── configs/
│   └── default.yaml              # Horizon, dead-band, ACI, and monitor parameters
├── data/
│   ├── raw/                      # Synthetic streams, LOBSTER samples, crypto depth (gitignored)
│   └── processed/                # Extracted feature matrices (gitignored)
├── src/
│   ├── data/
│   │   └── synthetic_lob.py      # Synthetic LOB stream with known covariate & concept shifts
│   ├── features/
│   │   └── lob_features.py       # Multi-level OFI, queue imbalance, spread, depth, ±θ labels
│   ├── models/
│   │   ├── baselines.py          # Majority-class, persistence, and logistic regression
│   │   └── lgbm_forecaster.py    # LightGBM mid-price direction forecaster
│   ├── monitoring/
│   │   ├── maturity_gate.py      # Enforces t + h label maturity (zero future leakage)
│   │   ├── feature_monitor.py    # Rolling KS with block-permutation calibration
│   │   └── perf_monitor.py       # CUSUM detector on conformal nonconformity scores
│   └── conformal/
│       ├── aci.py                # Adaptive Conformal Inference + abstention logic
│       └── router.py             # Shift-type-aware adaptation router
├── scripts/
│   └── run_mvp_demo.py           # Runs baselines vs. KS-retrain vs. shift-aware conformal
└── dashboard/
    └── app.py                    # Localhost web dashboard for live visual inspection
```

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/codingcrux0/conformal-prediction-lob.git
cd conformal-prediction-lob
```

### 2. Create a Python virtual environment and install dependencies
Requires **Python 3.10+**.

```bash
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Quick Start: Run the Local Demo

### Option A — Launch the interactive localhost dashboard
```bash
python3 -m dashboard.app
```
Then open **[http://localhost:8000](http://localhost:8000)** in your browser to inspect:
- Real-time replay across **Calm → Covariate Shift → Concept Shift** regimes.
- Side-by-side comparison of **Static LightGBM**, **KS-Triggered Retrain**, and **Shift-Type-Aware Conformal (Ours)**.
- Accuracy, 90% conformal coverage, abstention rate, and refit counts.

### Option B — Run the CLI benchmark script
```bash
python3 -m scripts.run_mvp_demo
```

---

## Team Ownership

| Member | Module Ownership | Primary Branch |
| :--- | :--- | :--- |
| **Aditya Rai** | Forecaster, baselines, latency benchmarking | `feat/forecaster-baselines` |
| **Sarvesh Shrirao** | Synthetic generator, LOBSTER/crypto collectors, features | `feat/data-pipeline` |
| **Rushank Bhoir** | Shift monitors, conformal ACI layer, evaluation | `feat/monitors-conformal` |

See [CONTRIBUTING.md](CONTRIBUTING.md) for step-by-step Git collaboration instructions.
