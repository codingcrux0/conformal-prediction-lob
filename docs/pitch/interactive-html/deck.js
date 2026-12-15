/* SureTick pitch deck engine: scaled canvas, steps, notes, presenter window, 3-minute cut, live demo overlay. */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const params = new URLSearchParams(location.search);
  const presenter = params.has("presenter");
  const revealAll = params.get("steps") === "all";
  const all = [...document.querySelectorAll(".slide")];
  const deck = $("#deck"), host = $("#host");
  let cut = params.get("cut") === "short";
  let list = all.slice();
  let cur = 0, step = 0, presenterWin = null;
  if (presenter) document.body.classList.add("presenter");

  const titleOf = (s) => s.dataset.title || "";
  const notesOf = (s) => (s.querySelector(".notes")?.textContent || "").trim().replace(/\n[ \t]+/g, "\n");
  const maxStep = (s) => [...s.querySelectorAll("[data-step]")].reduce((m, e) => Math.max(m, +e.dataset.step), 0);

  /* ---------- scale the 1920x1080 canvas to the window ---------- */
  function fit() {
    const r = host.getBoundingClientRect();
    deck.style.transform = `translate(-50%, -50%) scale(${Math.min(r.width / 1920, r.height / 1080)})`;
  }
  addEventListener("resize", fit);

  /* ---------- the slides in play (all, or the 3-minute cut) ---------- */
  function buildList() { list = cut ? all.filter((s) => s.hasAttribute("data-short")) : all.slice(); }

  function apply() {
    all.forEach((s) => {
      const idx = list.indexOf(s);
      s.classList.toggle("active", idx === cur);
      s.classList.toggle("before", idx !== -1 && idx < cur);
    });
    const s = list[cur];
    s.querySelectorAll("[data-step]").forEach((e) => e.classList.toggle("on", revealAll || +e.dataset.step <= step));
    const n = String(cur + 1).padStart(2, "0"), t = String(list.length).padStart(2, "0");
    $("#cnt").innerHTML = `<b>${n}</b> / ${t}${cut ? " · 3 MIN" : ""}`;
    $("#bar").style.width = ((cur + 1) / list.length) * 100 + "%";
    $("#notesBody").textContent = notesOf(s) || "No notes for this slide.";
    $("#notesTitle").textContent = `Notes · ${titleOf(s)}`;
    if (presenter) drawPresenter();
    document.title = `SureTick · ${titleOf(s)}`;
  }

  function enter() {
    const s = list[cur];
    s.querySelectorAll(".rise, .pop").forEach((el, i) => { if (!el.style.getPropertyValue("--i")) el.style.setProperty("--i", i); });
    s.querySelectorAll(".count").forEach(countUp);
  }

  function countUp(el) {
    const to = parseFloat(el.dataset.to), dec = +(el.dataset.dec || 0), pre = el.dataset.pre || "", suf = el.dataset.suf || "";
    const fmt = (v) => pre + v.toFixed(dec) + suf;
    cancelAnimationFrame(el._raf);
    const t0 = performance.now() + 500, dur = 1700;
    el.textContent = fmt(0);
    const tick = (now) => {
      const k = Math.min(Math.max((now - t0) / dur, 0), 1), e = 1 - Math.pow(1 - k, 4);
      el.textContent = fmt(to * e);
      if (k < 1) el._raf = requestAnimationFrame(tick); else el.textContent = fmt(to);
    };
    el._raf = requestAnimationFrame(tick);
  }

  function go(i, st = 0, fromRemote = false) {
    cur = Math.max(0, Math.min(list.length - 1, i));
    step = st;
    apply();
    enter();
    if (!presenter) { try { history.replaceState(null, "", "#" + (all.indexOf(list[cur]) + 1)); } catch { /* file URL quirks */ } }
    if (!fromRemote) sync();
  }
  const next = () => { if (step < maxStep(list[cur])) { step++; apply(); sync(); } else if (cur < list.length - 1) go(cur + 1, 0); };
  const prev = () => { if (step > 0) { step--; apply(); sync(); } else if (cur > 0) go(cur - 1, maxStep(list[cur - 1])); };
  function setCut(on) {
    const here = list[cur];
    cut = on; buildList();
    let i = list.indexOf(here);
    if (i < 0) i = Math.max(0, list.findIndex((s) => all.indexOf(s) >= all.indexOf(here)));
    go(i < 0 ? 0 : i, 0);
  }

  /* ---------- presenter window ---------- */
  function sync() { if (presenterWin && !presenterWin.closed) presenterWin.postMessage({ t: "state", id: all.indexOf(list[cur]), step, cut }, "*"); }
  let t0 = 0, running = false, shown = 0, tickT = null;
  function drawPresenter() {
    const s = list[cur], n = list[cur + 1];
    $("#pvNotes").textContent = notesOf(s) || "No notes for this slide.";
    $("#pvNext").innerHTML = n ? `Next: <b>${titleOf(n)}</b>` : "<b>Last slide</b>";
    const m = maxStep(s);
    $("#pvStep").textContent = `${cur + 1} / ${list.length}${m ? ` · step ${step} of ${m} (→ reveals the next part)` : ""}`;
  }
  function clock() {
    const sec = Math.floor(((running ? performance.now() - t0 : 0) + shown) / 1000);
    $("#pvTime").textContent = `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;
  }
  function startClock() { if (!running) { running = true; t0 = performance.now(); tickT = setInterval(clock, 500); } }
  function openPresenter() {
    if (presenterWin && !presenterWin.closed) { presenterWin.focus(); return; }
    const u = new URL(location.href); u.search = "?presenter=1"; u.hash = "";
    presenterWin = window.open(u.href, "suretick-presenter", "width=1440,height=800");
    if (!presenterWin) alert("The browser blocked the presenter window. Allow pop-ups for this page and press P again.");
  }
  addEventListener("message", (e) => {
    const d = e.data || {};
    if (presenter && d.t === "state") {
      if (d.cut !== cut) { cut = d.cut; buildList(); }
      const i = list.findIndex((s) => all.indexOf(s) === d.id);
      cur = Math.max(0, i); step = d.step; apply(); enter(); startClock();
    } else if (!presenter && d.t === "hello") sync();
    else if (!presenter && d.t === "cmd") { ({ next, prev })[d.c]?.(); }
  });
  function cmd(c) { if (presenter && window.opener) window.opener.postMessage({ t: "cmd", c }, "*"); else ({ next, prev })[c](); }

  /* ---------- the live demo (the real app, over the demo slide) ---------- */
  const frame = $("#demoFrame");
  const DEF = "http://127.0.0.1:8000/";
  $("#demoUrl").value = localStorage.getItem("st-demo-base") || DEF;
  const base = () => { let b = ($("#demoUrl").value || DEF).trim(); if (!/^https?:\/\//.test(b)) b = "http://" + b; return b.endsWith("/") ? b : b + "/"; };
  async function openDemo(hash) {
    $("#demo").hidden = false;
    const b = base();
    let ok = true;
    try { await fetch(b + "api/health", { mode: "no-cors", cache: "no-store" }); } catch { ok = false; }
    $("#demoOff").hidden = ok;
    if (!ok) return;
    localStorage.setItem("st-demo-base", b);
    const url = b + "#" + (hash || "live");
    if (frame.dataset.url !== url) { frame.dataset.url = url; frame.src = url; }
    frame.focus();
  }
  const closeDemo = () => { $("#demo").hidden = true; };
  document.querySelectorAll("[data-demo]").forEach((b) => b.addEventListener("click", () => openDemo(b.dataset.demo)));
  $("#demoBack").addEventListener("click", closeDemo);
  $("#demoGo").addEventListener("click", () => { frame.dataset.url = ""; openDemo("live"); });
  $("#demoHosted").addEventListener("click", () => { $("#demoUrl").value = "https://codingcrux0.github.io/conformal-prediction-lob/"; frame.dataset.url = ""; openDemo("sim/recurring"); });

  /* ---------- jump list, notes, keys, touch ---------- */
  function openJump() {
    const box = $("#jumpList"); box.replaceChildren();
    list.forEach((s, i) => {
      const b = document.createElement("button");
      b.className = i === cur ? "cur" : "";
      b.innerHTML = `<span>${String(i + 1).padStart(2, "0")}</span>${titleOf(s)}`;
      b.onclick = () => { $("#jump").hidden = true; go(i, 0); };
      box.append(b);
    });
    $("#jump").hidden = false;
  }
  const fullscreen = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.());

  addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target.matches?.("input, textarea")) { if (e.key === "Enter" && e.target.id === "demoUrl") $("#demoGo").click(); return; }
    const k = e.key;
    if (!$("#demo").hidden) { if (k === "Escape") closeDemo(); return; }
    if (!$("#jump").hidden) { if (k === "Escape" || k === "g" || k === "G") $("#jump").hidden = true; return; }
    if (["ArrowRight", "ArrowDown", "PageDown", " ", "Enter"].includes(k)) { e.preventDefault(); cmd("next"); }
    else if (["ArrowLeft", "ArrowUp", "PageUp", "Backspace"].includes(k)) { e.preventDefault(); cmd("prev"); }
    else if (k === "Home") go(0);
    else if (k === "End") go(list.length - 1);
    else if (k === "f" || k === "F") fullscreen();
    else if (k === "n" || k === "N") $("#notes").hidden = !$("#notes").hidden;
    else if (k === "p" || k === "P") openPresenter();
    else if (k === "d" || k === "D") openDemo("live");
    else if (k === "s" || k === "S") setCut(!cut);
    else if (k === "g" || k === "G" || k === "j" || k === "J") openJump();
    else if (k === "Escape") { $("#notes").hidden = true; }
    $("#hint").classList.add("off");
  });
  $(".navzone.l").addEventListener("click", () => cmd("prev"));
  $(".navzone.r").addEventListener("click", () => cmd("next"));
  let sx = null;
  addEventListener("touchstart", (e) => { sx = e.touches[0].clientX; }, { passive: true });
  addEventListener("touchend", (e) => { if (sx == null) return; const dx = e.changedTouches[0].clientX - sx; sx = null; if (Math.abs(dx) > 60) cmd(dx < 0 ? "next" : "prev"); }, { passive: true });
  addEventListener("hashchange", () => {  // a link such as index.html#7 while the deck is open
    const h = parseInt(location.hash.slice(1), 10), i = list.indexOf(all[h - 1]);
    if (h > 0 && i >= 0 && i !== cur) go(i, 0, true);
  });
  document.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () => go(+b.dataset.goto)));
  $("#pvReset")?.addEventListener("click", () => { shown = 0; t0 = performance.now(); clock(); });
  $("#pvPrev")?.addEventListener("click", () => cmd("prev"));
  $("#pvNextBtn")?.addEventListener("click", () => cmd("next"));
  $("#jumpClose").addEventListener("click", () => { $("#jump").hidden = true; });

  /* ---------- the hero chart on the title slide: a forecast, its answer band, a regime shift and the recovery ---------- */
  function smooth(pts) {
    let d = `M${pts[0][0]},${pts[0][1]}`;
    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[i - 1] || pts[i], p1 = pts[i], p2 = pts[i + 1], p3 = pts[i + 2] || p2;
      d += ` C${p1[0] + (p2[0] - p0[0]) / 6},${p1[1] + (p2[1] - p0[1]) / 6} ${p2[0] - (p3[0] - p1[0]) / 6},${p2[1] - (p3[1] - p1[1]) / 6} ${p2[0]},${p2[1]}`;
    }
    return d;
  }
  function heroChart() {
    const svg = $("#heroChart"); if (!svg) return;
    const y = [330, 322, 328, 315, 318, 306, 310, 298, 302, 291, 295, 287, 291, 283, 287, 280, 284, 277, 281, 275, 279, 273, 277, 272,
      292, 318, 304, 342, 326, 362, 346, 372, 356, 380, 366, 374, 364, 370, 362, 366];
    const n = y.length, shift = 24, x0 = 30, dx = 700 / (n - 1);
    const hw = y.map((_, i) => (i < shift ? 24 : i < 30 ? 24 + (i - shift + 1) * 8 : i < 35 ? 72 : 72 - (i - 34) * 8));
    const pts = y.map((v, i) => [x0 + i * dx, v + 40]);
    const up = pts.map((p, i) => [p[0], p[1] - hw[i]]), dn = pts.map((p, i) => [p[0], p[1] + hw[i]]).reverse();
    const band = smooth(up) + ` L${dn[0][0]},${dn[0][1]}` + smooth(dn).replace(/^M[^C]*/, "") + " Z";
    const sx = x0 + shift * dx, ax = x0 + 27 * dx, gx = x0 + 36 * dx;
    const grid = [120, 220, 320, 420, 520].map((v) => `<line x1="0" x2="760" y1="${v}" y2="${v}" stroke="rgba(255,255,255,.07)"/>`).join("");
    svg.innerHTML = `
      <defs>
        <linearGradient id="bandg" x1="0" x2="1"><stop offset="0" stop-color="#4f8cff" stop-opacity=".30"/><stop offset=".55" stop-color="#fbbf24" stop-opacity=".22"/><stop offset="1" stop-color="#34d399" stop-opacity=".26"/></linearGradient>
        <linearGradient id="lineg" x1="0" x2="1"><stop offset="0" stop-color="#cfd3da"/><stop offset=".5" stop-color="#fff"/><stop offset="1" stop-color="#cfd3da"/></linearGradient>
      </defs>
      ${grid}
      <path d="${band}" fill="url(#bandg)" opacity=".0"><animate attributeName="opacity" from="0" to="1" begin="1.2s" dur="1.6s" fill="freeze"/></path>
      <line x1="${sx}" x2="${sx}" y1="60" y2="560" stroke="#fb7a4d" stroke-width="2.5" stroke-dasharray="9 9"/>
      <text x="${sx - 12}" y="48" fill="#fb7a4d" font-family="Inter" font-size="23" font-weight="600" text-anchor="end">market changes</text>
      <path class="draw" d="${smooth(pts)}" fill="none" stroke="url(#lineg)" stroke-width="5" stroke-linecap="round"/>
      <g transform="translate(${ax} ${pts[27][1]})"><circle r="9" fill="#fbbf24"/><circle r="9" fill="none" stroke="#fbbf24" stroke-width="3" style="transform-box:fill-box;transform-origin:center;animation:pulse 2.2s ease-out infinite"/></g>
      <text x="${ax + 18}" y="${pts[27][1] - 82}" fill="#fbbf24" font-family="Inter" font-size="23" font-weight="600">alarm</text>
      <g transform="translate(${gx} ${pts[36][1]})"><circle r="9" fill="#34d399"/></g>
      <text x="${gx - 4}" y="${pts[36][1] + 112}" fill="#34d399" font-family="Inter" font-size="23" font-weight="600" text-anchor="middle">adapted</text>
      <text x="30" y="300" fill="#8aa7ff" font-family="Inter" font-size="23" font-weight="600">90% answer set</text>`;
    const p = svg.querySelector(".draw"); p.style.setProperty("--len", Math.ceil(p.getTotalLength()) + 4);
  }

  /* ---------- start ---------- */
  document.fonts.ready.then(() => {
    heroChart();
    fit();
    buildList();
    const h = parseInt(location.hash.slice(1), 10);
    if (h > 0 && h <= all.length) {
      if (cut && !all[h - 1].hasAttribute("data-short")) { cut = false; buildList(); }
      go(Math.max(0, list.indexOf(all[h - 1])), 0, true);
    } else go(0, 0, true);
    if (presenter && window.opener) window.opener.postMessage({ t: "hello" }, "*");
    setTimeout(() => $("#hint")?.classList.add("off"), 9000);
    if (revealAll || presenter) $("#hint")?.classList.add("off");
    if (presenter) clock();
  });
  fit();
})();
