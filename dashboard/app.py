"""Self-contained localhost web dashboard for live simulation & visual inspection."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import parse_qs, urlparse

from scripts.run_mvp_demo import run_simulation


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>conformal-prediction-lob · Live Regime Shift Demo</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #121931;
      --border: #232f54;
      --text: #e6ecff;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
      --purple: #a855f7;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .container { max-width: 1220px; margin: 0 auto; padding: 24px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: center; gap: 16px; margin-bottom: 20px;
      border-bottom: 1px solid var(--border); padding-bottom: 16px;
    }
    h1 { margin: 0; font-size: 1.45rem; }
    .subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
    .controls {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      background: var(--card); border: 1px solid var(--border);
      padding: 10px 14px; border-radius: 10px;
    }
    label { font-size: 0.82rem; color: var(--muted); display: flex; flex-direction: column; gap: 3px; }
    input, select {
      background: #0b1020; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 5px 8px; width: 90px; font-size: 0.88rem;
    }
    button {
      background: var(--accent); color: #051020; border: none; border-radius: 8px;
      padding: 9px 16px; font-weight: 700; cursor: pointer; font-size: 0.9rem;
    }
    button:disabled { opacity: 0.5; cursor: wait; }
    .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 18px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 16px; margin-bottom: 18px; }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 16px;
    }
    .kpi-title { font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.6rem; font-weight: 700; margin: 6px 0 4px; }
    .kpi-sub { font-size: 0.82rem; color: var(--muted); }
    .chart-title { font-size: 0.98rem; font-weight: 600; margin: 0 0 6px; }
    .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.8rem; color: var(--muted); margin-bottom: 8px; }
    .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }
    canvas { width: 100%; height: 240px; display: block; }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .pill {
      display: inline-block; padding: 2px 8px; border-radius: 999px;
      font-size: 0.75rem; font-weight: 600;
    }
    .pill-refit { background: rgba(239,68,68,0.18); color: #fca5a5; }
    .pill-reweight { background: rgba(245,158,11,0.18); color: #fcd34d; }
    .pill-abstain { background: rgba(168,85,247,0.18); color: #d8b4fe; }
    .explain {
      background: rgba(56,189,248,0.08); border: 1px solid rgba(56,189,248,0.28);
      border-radius: 10px; padding: 12px 14px; margin-bottom: 18px; font-size: 0.88rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>conformal-prediction-lob · Live Localhost Demo</h1>
        <div class="subtitle">Shift-Type-Aware, Conformally Calibrated Limit Order Book Forecasting</div>
      </div>
      <div class="controls">
        <label>Seed <input id="seed" type="number" value="42" /></label>
        <label>ACI &gamma; <input id="gamma" type="number" step="0.01" value="0.05" /></label>
        <label>CUSUM h <input id="cusumH" type="number" step="0.5" value="12.0" /></label>
        <button id="runBtn" onclick="loadSimulation()">Run Simulation</button>
      </div>
    </header>

    <div class="explain">
      <strong>What you are watching:</strong> We stream 3,000 synthetic 5-level order-book snapshots across three regimes:
      <strong>Calm</strong> (steps 0–1199) &rarr;
      <strong style="color: var(--amber);">Covariate Shift P(x)</strong> at step 1200 (volume jumps 3&times;, rules unchanged) &rarr;
      <strong style="color: var(--red);">Concept Shift P(y|x)</strong> at step 2000 (price-impact rules invert).
      Watch how <em>KS-Retrain</em> panics at step 1200, while <em>Shift-Aware (Ours)</em> keeps the model on P(x), adapts via ACI + reweighting, and refits only when CUSUM catches the harmful P(y|x) break.
    </div>

    <div class="grid-4" id="kpis"></div>

    <div class="grid-2">
      <div class="card">
        <div class="chart-title">Rolling Prediction Accuracy (80-step window)</div>
        <div class="legend">
          <span><span class="dot" style="background:#ef4444"></span>Static LightGBM</span>
          <span><span class="dot" style="background:#f59e0b"></span>KS-Triggered Retrain</span>
          <span><span class="dot" style="background:#22c55e"></span>Shift-Aware (Ours, non-abstained)</span>
        </div>
        <canvas id="accChart"></canvas>
      </div>

      <div class="card">
        <div class="chart-title">Rolling Conformal Coverage vs. 90% Target</div>
        <div class="legend">
          <span><span class="dot" style="background:#ef4444"></span>Split Conformal (Static)</span>
          <span><span class="dot" style="background:#38bdf8"></span>ACI + Shift-Aware (Ours)</span>
          <span><span class="dot" style="background:#94a3b8"></span>90% Target</span>
        </div>
        <canvas id="covChart"></canvas>
      </div>

      <div class="card">
        <div class="chart-title">Feature Monitor (Max KS) vs. Performance Monitor (CUSUM)</div>
        <div class="legend">
          <span><span class="dot" style="background:#f59e0b"></span>Max Rolling KS (Inputs P(x))</span>
          <span><span class="dot" style="background:#a855f7"></span>CUSUM / 10 (Errors P(y|x))</span>
        </div>
        <canvas id="monChart"></canvas>
      </div>

      <div class="card">
        <div class="chart-title">Calm Baseline Comparison &amp; Abstention Rate</div>
        <div id="baselineTable" style="margin-bottom: 12px;"></div>
        <div class="legend">
          <span><span class="dot" style="background:#a855f7"></span>Ours Abstention Rate (non-singleton sets)</span>
        </div>
        <canvas id="absChart" style="height: 145px;"></canvas>
      </div>
    </div>

    <div class="card">
      <div class="chart-title">Monitor &amp; Adaptation Event Log</div>
      <div id="eventsTable"></div>
    </div>
  </div>

  <script>
    function drawLineChart(canvasId, seriesList, steps, meta, yMin, yMax, targetLine) {
      const canvas = document.getElementById(canvasId);
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = rect.width * dpr;
      canvas.height = rect.height * dpr;
      const ctx = canvas.getContext("2d");
      ctx.scale(dpr, dpr);

      const W = rect.width, H = rect.height;
      const pad = { l: 42, r: 16, t: 14, b: 26 };
      const plotW = W - pad.l - pad.r;
      const plotH = H - pad.t - pad.b;

      ctx.clearRect(0, 0, W, H);
      const xMin = steps[0], xMax = steps[steps.length - 1];
      const xToPx = x => pad.l + ((x - xMin) / (xMax - xMin)) * plotW;
      const yToPx = y => pad.t + (1 - (y - yMin) / (yMax - yMin)) * plotH;

      // Grid lines
      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 1;
      ctx.font = "11px sans-serif";
      ctx.fillStyle = "#94a3b8";
      for (let i = 0; i <= 4; i++) {
        const yv = yMin + (i / 4) * (yMax - yMin);
        const py = yToPx(yv);
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
        ctx.fillText(yv.toFixed(2), 4, py + 4);
      }

      // Shift markers
      function drawShiftMarker(step, color, label) {
        if (step < xMin || step > xMax) return;
        const px = xToPx(step);
        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = color;
        ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
        ctx.fillStyle = color;
        ctx.fillText(label, px + 4, pad.t + 12);
        ctx.restore();
      }
      drawShiftMarker(meta.covariate_shift_step, "#f59e0b", "P(x) shift");
      drawShiftMarker(meta.concept_shift_step, "#ef4444", "P(y|x) shift");

      if (targetLine !== null && targetLine !== undefined) {
        const py = yToPx(targetLine);
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "#94a3b8";
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
        ctx.restore();
      }

      // Data lines
      for (const s of seriesList) {
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < steps.length; i++) {
          const val = s.data[i];
          if (val === null || val === undefined) { started = false; continue; }
          const clamped = Math.max(yMin, Math.min(yMax, val));
          const px = xToPx(steps[i]);
          const py = yToPx(clamped);
          if (!started) { ctx.moveTo(px, py); started = true; }
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }

      // X axis labels
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("Step " + xMin, pad.l, H - 6);
      ctx.fillText("Step " + xMax, W - pad.r - 58, H - 6);
    }

    async function loadSimulation() {
      const btn = document.getElementById("runBtn");
      btn.disabled = true;
      btn.textContent = "Running...";
      const seed = document.getElementById("seed").value;
      const gamma = document.getElementById("gamma").value;
      const cusumH = document.getElementById("cusumH").value;

      const resp = await fetch(`/api/run?seed=${seed}&gamma=${gamma}&cusum_h=${cusumH}`);
      const data = await resp.json();
      renderDashboard(data);
      btn.disabled = false;
      btn.textContent = "Run Simulation";
    }

    function renderDashboard(data) {
      const s = data.summary;
      const pct = v => (v * 100).toFixed(1) + "%";

      document.getElementById("kpis").innerHTML = `
        <div class="card">
          <div class="kpi-title">Post-Concept-Shift Accuracy</div>
          <div class="kpi-value" style="color:var(--green)">${pct(s.shift_aware.post_concept_non_abstained_acc)}</div>
          <div class="kpi-sub">Static: ${pct(s.static.post_concept_acc)} · KS-Retrain: ${pct(s.ks_retrain.post_concept_acc)}</div>
        </div>
        <div class="card">
          <div class="kpi-title">Long-Run Coverage (Target 90%)</div>
          <div class="kpi-value" style="color:var(--accent)">${pct(s.shift_aware.overall_coverage)}</div>
          <div class="kpi-sub">Post-shift: ${pct(s.shift_aware.post_concept_coverage)} (Static: ${pct(s.static.post_concept_coverage)})</div>
        </div>
        <div class="card">
          <div class="kpi-title">Model Refits Triggered</div>
          <div class="kpi-value">${s.shift_aware.refits} <span style="font-size:0.95rem;color:var(--muted)">vs ${s.ks_retrain.refits} (KS)</span></div>
          <div class="kpi-sub">Reweights on P(x): ${s.shift_aware.reweights} · Calm false alarms: ${s.shift_aware.false_alarms_calm}</div>
        </div>
        <div class="card">
          <div class="kpi-title">Abstention &amp; Set Size (Ours)</div>
          <div class="kpi-value" style="color:var(--purple)">${pct(s.shift_aware.abstention_rate)}</div>
          <div class="kpi-sub">Mean conformal set size: ${s.shift_aware.mean_set_size.toFixed(2)} classes</div>
        </div>
      `;

      const steps = data.series.steps;
      drawLineChart("accChart", [
        { color: "#ef4444", data: data.series.acc_static },
        { color: "#f59e0b", data: data.series.acc_ks },
        { color: "#22c55e", data: data.series.acc_aware },
      ], steps, data.meta, 0.0, 1.0, null);

      drawLineChart("covChart", [
        { color: "#ef4444", data: data.series.cov_static },
        { color: "#38bdf8", data: data.series.cov_aware },
      ], steps, data.meta, 0.3, 1.0, 0.9);

      const scaledCusum = data.series.cusum_stat.map(v => Math.min(1.5, v / 10.0));
      drawLineChart("monChart", [
        { color: "#f59e0b", data: data.series.ks_stat },
        { color: "#a855f7", data: scaledCusum },
      ], steps, data.meta, 0.0, 1.5, data.meta.ks_threshold);

      drawLineChart("absChart", [
        { color: "#a855f7", data: data.series.abstain_aware },
      ], steps, data.meta, 0.0, 1.0, null);

      const baseRows = Object.entries(s.baselines_calm)
        .map(([k, v]) => `<tr><td>${k}</td><td><strong>${pct(v)}</strong></td></tr>`)
        .join("");
      document.getElementById("baselineTable").innerHTML =
        `<table><thead><tr><th>Calm Baseline</th><th>Accuracy</th></tr></thead><tbody>${baseRows}</tbody></table>`;

      const evRows = data.events.map(ev => `
        <tr>
          <td>${ev.step}</td>
          <td>${ev.system}</td>
          <td><span class="pill ${ev.action === 'refit' ? 'pill-refit' : (ev.action === 'abstain' ? 'pill-abstain' : 'pill-reweight')}">${ev.action}</span></td>
          <td>${ev.reason}</td>
        </tr>
      `).join("");
      document.getElementById("eventsTable").innerHTML = evRows
        ? `<table><thead><tr><th>Step</th><th>System</th><th>Action</th><th>Trigger Reason</th></tr></thead><tbody>${evRows}</tbody></table>`
        : `<div class="kpi-sub">No monitor events triggered for these thresholds.</div>`;
    }

    loadSimulation();
  </script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    """Serves the dashboard HTML and `/api/run` JSON simulation endpoint."""

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/run":
            qs = parse_qs(parsed.query)
            seed = int(qs.get("seed", ["42"])[0])
            gamma = float(qs.get("gamma", ["0.05"])[0])
            cusum_h = float(qs.get("cusum_h", ["12.0"])[0])
            result = run_simulation(seed=seed, aci_gamma=gamma, cusum_h=cusum_h)
            body = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"Dashboard running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
