# conformal-prediction-lob

**Shift-Type-Aware, Conformally Calibrated Limit Order Book Forecasting**

Short-horizon limit order book (LOB) direction forecasting paired with asynchronous distribution-shift monitoring and Adaptive Conformal Inference (ACI) so models abstain under high uncertainty and retrain only when a regime shift harms performance.

## Architecture Overview

1. **Forecaster:** LightGBM predicting short-horizon (`h ≈ 1 s`) mid-price direction (`down`, `flat`, `up` with a `±θ` dead-band) from multi-level order-flow imbalance (OFI), queue imbalance, spread, and depth.
2. **Label-Maturity Gate:** Delays supervision until `t + h` so monitors and calibration never leak future labels.
3. **Two Asynchronous Monitors:**
   - *Feature monitor `P(x)`:* Rolling per-feature Kolmogorov–Smirnov (KS) tests with block-permutation calibration + domain-classifier AUC.
   - *Performance monitor:* CUSUM detector on conformal nonconformity scores to catch harmful concept shifts.
4. **Shift-Type-Aware Router & ACI:** Reweights calibration on feature-only alarms, refits + recalibrates on performance alarms, and outputs conformal prediction sets (issuing singleton forecasts and abstaining on multi-label or empty sets).

## Quick Start (for every teammate)

1. Clone the repository:
   ```bash
   git clone https://github.com/codingcrux0/conformal-prediction-lob.git
   cd conformal-prediction-lob
   ```
2. Create and activate a local Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the MVP demo (once implemented):
   ```bash
   python3 scripts/run_mvp_demo.py
   ```
