"use strict";

/* Additive visual & animation layer for SureTick.
 * Strictly zero business-logic mutations: app.js retains full control of routing,
 * simulation fetching, CSV analysis, live polling, scoreboard, and SVG chart data.
 */
(function () {
  const prefersReduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Damped spring curve from liquid-glass-tab-bar.tsx (~14% overshoot)
  const SPRING_Z = 0.53;
  const SPRING_WN = 11.1;
  const SPRING_WD = SPRING_WN * Math.sqrt(1 - SPRING_Z * SPRING_Z);
  const SPRING_K = SPRING_Z / Math.sqrt(1 - SPRING_Z * SPRING_Z);
  const spring = (t) =>
    t <= 0 ? 0 : 1 - Math.exp(-SPRING_Z * SPRING_WN * t) * (Math.cos(SPRING_WD * t) + SPRING_K * Math.sin(SPRING_WD * t));

  // ------------------------------------------------------------------ 1. Sun/Moon WAAPI Theme Toggle
  const MOON = { side: -1, spin: 25 };
  const SUN = { side: 1, spin: 120 };
  const ARC_RADIUS = 115;
  const QUARTER_TURN = Math.PI / 2;
  const KEYFRAME_STEPS = 30;
  const DURATION = 1350;
  const PAGE_FADE_MS = 380;
  const SKY_EASING = "cubic-bezier(0.65, 0, 0.35, 1)";
  const FADE_ID = "sun-moon-theme-fade";
  const FADE_PROPS = "color, background-color, border-color, outline-color, text-decoration-color, fill, stroke";

  const easeInCubic = (t) => t * t * t;
  const easeOutBack = (t) => {
    const overshoot = 1.4;
    return 1 + (overshoot + 1) * Math.pow(t - 1, 3) + overshoot * Math.pow(t - 1, 2);
  };
  const arcPoint = (side, angle) => ({
    x: side * ARC_RADIUS * Math.sin(angle),
    y: ARC_RADIUS * (1 - Math.cos(angle)),
  });

  function settingKeyframes(body) {
    return Array.from({ length: KEYFRAME_STEPS + 1 }, (_, i) => {
      const t = i / KEYFRAME_STEPS;
      const travelled = easeInCubic(t);
      const pt = arcPoint(body.side, travelled * QUARTER_TURN);
      return {
        offset: t,
        transform: `translate(${pt.x}%, ${pt.y}%) rotate(${body.side * body.spin * travelled}deg)`,
        opacity: t < 0.55 ? 1 : (1 - t) / 0.45,
      };
    });
  }

  function risingKeyframes(body) {
    return Array.from({ length: KEYFRAME_STEPS + 1 }, (_, i) => {
      const t = i / KEYFRAME_STEPS;
      const remaining = 1 - easeOutBack(t);
      const pt = arcPoint(body.side, remaining * QUARTER_TURN);
      return {
        offset: t,
        transform: `translate(${pt.x}%, ${pt.y}%) rotate(${body.side * body.spin * remaining}deg) scale(${1 - 0.28 * remaining})`,
        opacity: Math.min(1, t / 0.3),
      };
    });
  }

  const KF = {
    moonSets: settingKeyframes(MOON),
    moonRises: risingKeyframes(MOON),
    sunSets: settingKeyframes(SUN),
    sunRises: risingKeyframes(SUN),
  };

  function setupThemeToggle() {
    const btn = document.getElementById("themeToggle");
    const moon = document.getElementById("moonBody");
    const sun = document.getElementById("sunBody");
    const night = document.getElementById("nightSky");
    const day = document.getElementById("daySky");
    if (!btn || !moon || !sun || !night || !day) return;

    let current = document.documentElement.classList.contains("dark") ? "dark" : "light";
    let flight = [];
    let fadeTimer = 0;

    function paintResting(theme) {
      const isDark = theme === "dark";
      btn.dataset.state = theme;
      btn.setAttribute("aria-label", isDark ? "Switch to light theme" : "Switch to dark theme");
      night.style.opacity = isDark ? "1" : "0";
      day.style.opacity = isDark ? "0" : "1";
      moon.style.transform = isDark ? "none" : `translate(${MOON.side * ARC_RADIUS}%, ${ARC_RADIUS}%)`;
      moon.style.opacity = isDark ? "1" : "0";
      sun.style.transform = !isDark ? "none" : `translate(${SUN.side * ARC_RADIUS}%, ${ARC_RADIUS}%)`;
      sun.style.opacity = !isDark ? "1" : "0";
      const meta = document.querySelector('meta[name="theme-color"]');
      if (meta) meta.setAttribute("content", isDark ? "#000000" : "#ffffff");
    }

    paintResting(current);

    if (!prefersReduced() && typeof night.animate === "function") {
      const stars = night.querySelectorAll("[data-star]");
      const durations = [2100, 2600, 1900, 2900, 2300, 2500];
      stars.forEach((star, i) => {
        star.animate([{ opacity: 0.35 }, { opacity: 1 }, { opacity: 0.35 }], {
          duration: durations[i] || 2400,
          delay: -i * 530,
          iterations: Infinity,
          easing: "ease-in-out",
        });
      });
    }

    function applyPageFade() {
      if (prefersReduced()) return;
      let style = document.getElementById(FADE_ID);
      if (!style) {
        style = document.createElement("style");
        style.id = FADE_ID;
        document.head.appendChild(style);
      }
      style.textContent = `*, *::before, *::after { transition-property: ${FADE_PROPS} !important; transition-duration: ${PAGE_FADE_MS}ms !important; transition-timing-function: cubic-bezier(0.22, 1, 0.36, 1) !important; transition-delay: 0s !important; }`;
      clearTimeout(fadeTimer);
      fadeTimer = window.setTimeout(() => style.remove(), PAGE_FADE_MS + 100);
    }

    btn.addEventListener("click", () => {
      const next = current === "dark" ? "light" : "dark";
      current = next;
      try { localStorage.setItem("suretick-theme", next); } catch (e) {}

      applyPageFade();
      document.documentElement.classList.toggle("dark", next === "dark");
      document.documentElement.classList.toggle("light", next !== "dark");
      paintResting(next);

      // The charts read their colours from the theme when they are drawn, so draw them again.
      document.documentElement.dataset.redraw = "1";  // the same charts in new colours: no entrance
      if (typeof render === "function") render();
      if (typeof renderLiveCharts === "function") renderLiveCharts();
      setTimeout(() => delete document.documentElement.dataset.redraw, 0);

      if (flight.length > 0) {
        flight.forEach((a) => a.reverse());
        return;
      }
      if (typeof moon.animate !== "function" || prefersReduced()) return;

      const toLight = next === "light";
      const setting = (toLight ? moon : sun).animate(toLight ? KF.moonSets : KF.sunSets, {
        duration: DURATION * 0.65,
        fill: "both",
      });
      const rising = (toLight ? sun : moon).animate(toLight ? KF.sunRises : KF.moonRises, {
        duration: DURATION * 0.64,
        delay: DURATION * 0.36,
        fill: "both",
      });
      const skyOpts = { duration: DURATION, easing: SKY_EASING, fill: "both" };
      const pair = [
        setting,
        rising,
        night.animate([{ opacity: toLight ? 1 : 0 }, { opacity: toLight ? 0 : 1 }], skyOpts),
        day.animate([{ opacity: toLight ? 0 : 1 }, { opacity: toLight ? 1 : 0 }], skyOpts),
      ];
      flight = pair;
      Promise.all(pair.map((a) => a.finished)).then(
        () => {
          if (flight !== pair) return;
          flight = [];
          pair.forEach((a) => a.cancel());
          paintResting(current);
        },
        () => {}
      );
    });
  }

  // ------------------------------------------------------------------ 2. Spring-Animated Liquid Glass Lenses
  function attachSpringLens(container, lensEl, selector) {
    if (!container || !lensEl) return;
    let cur = null;
    let raf = 0;

    const activeBtn = () => {
      const btns = Array.from(container.querySelectorAll(selector));
      return btns.find((b) => b.getAttribute("aria-selected") === "true") || btns[0] || null;
    };

    const paint = (r) => {
      lensEl.style.left = r.x + "px";
      lensEl.style.top = r.y + "px";
      lensEl.style.width = r.w + "px";
      lensEl.style.height = r.h + "px";
    };

    const moveTo = (btn, animate) => {
      if (!btn || !btn.offsetWidth || !btn.offsetHeight) {
        lensEl.style.opacity = "0";
        return;
      }
      lensEl.style.opacity = "1";
      const to = { x: btn.offsetLeft, y: btn.offsetTop, w: btn.offsetWidth, h: btn.offsetHeight };
      if (!cur || !animate || prefersReduced()) {
        cancelAnimationFrame(raf);
        cur = to;
        paint(cur);
        return;
      }
      const from = { ...cur };
      cancelAnimationFrame(raf);
      const t0 = performance.now();
      const tick = (now) => {
        const t = (now - t0) / 1000;
        const p = t > 1.2 ? 1 : spring(t);
        cur = {
          x: from.x + (to.x - from.x) * p,
          y: from.y + (to.y - from.y) * p,
          w: from.w + (to.w - from.w) * p,
          h: from.h + (to.h - from.h) * p,
        };
        paint(cur);
        if (p !== 1) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    };

    const obs = new MutationObserver(() => moveTo(activeBtn(), true));
    obs.observe(container, { subtree: true, childList: true, attributes: true, attributeFilter: ["aria-selected"] });

    if (typeof ResizeObserver === "function") {
      new ResizeObserver(() => moveTo(activeBtn(), false)).observe(container);
    }
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => moveTo(activeBtn(), false));
    }
    requestAnimationFrame(() => moveTo(activeBtn(), false));
  }

  function setupLenses() {
    attachSpringLens(document.getElementById("views"), document.getElementById("viewsLens"), "button[role='tab']");

    ["tabs", "realTabs"].forEach((id) => {
      const box = document.getElementById(id);
      if (!box) return;
      const lens = document.createElement("div");
      lens.className = "tab-lens";
      lens.setAttribute("aria-hidden", "true");
      box.prepend(lens);
      attachSpringLens(box, lens, "button[role='tab']");
    });
  }

  // ------------------------------------------------------------------ 3. Hero Stagger + Count-Up Telemetry
  function runHeroChoreography() {
    const heroNodes = [
      [".hero-pill", 0],
      [".hero h1", 80],
      [".hero .lead", 160],
      [".hero-glass", 180],
    ];
    heroNodes.forEach(([sel, delay]) => {
      const el = document.querySelector(sel);
      if (!el) return;
      el.classList.add("hero-stagger");
      el.style.setProperty("--d", delay + "ms");
    });
    document.body.classList.add("hero-ready");

    countUpMetrics();
  }

  // Each number in the final text counts up from zero; the text itself stays the source of truth.
  // The Home page calls this again every time it is shown.
  let countRun = 0;
  function countUpMetrics() {
    if (prefersReduced()) return;
    const run = ++countRun;
    const metricEls = Array.from(document.querySelectorAll(".hero-metrics .hm-v"));
    const specs = metricEls.map((el) => {
      el.dataset.final = el.dataset.final || el.textContent;
      const text = el.dataset.final;
      const nums = text.match(/\d+(?:\.\d+)?/g) || [];
      return { text, nums: nums.map(Number), dec: nums.map((n) => (n.split(".")[1] || "").length) };
    });
    const format = (spec, p) => {
      let i = 0;
      return spec.text.replace(/\d+(?:\.\d+)?/g, () => {
        const k = i++;
        return (spec.nums[k] * p).toFixed(spec.dec[k]);
      });
    };
    const t0 = performance.now();
    const dur = 950;
    const step = (now) => {
      if (run !== countRun) return;  // a newer count has started
      const raw = Math.min(1, (now - t0) / dur);
      const p = 1 - Math.pow(1 - raw, 3);
      metricEls.forEach((el, idx) => {
        el.textContent = raw < 1 ? format(specs[idx], p) : specs[idx].text;
      });
      if (raw < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  window.SureFX = { countUp: countUpMetrics };

  // ------------------------------------------------------------------ 4. Guideline Fan Preloader (plays cleanly on load + replayable)
  function setupPreloader() {
    const el = document.getElementById("preloader");
    const skip = document.getElementById("preloaderSkip");
    const replayBtns = [document.getElementById("replayIntro")].filter(Boolean);
    if (!el) {
      runHeroChoreography();
      return;
    }

    let timers = [];
    let heroStarted = false;

    function clearTimers() {
      timers.forEach((t) => clearTimeout(t));
      timers = [];
    }

    function finish() {
      clearTimers();
      el.classList.add("is-leaving");
      if (!heroStarted) {
        heroStarted = true;
        runHeroChoreography();
        if (!prefersReduced()) {
          document.querySelectorAll("figure.chart svg").forEach((svg) => {
            if (typeof svg.animate === "function") {
              svg.animate(
                [{ clipPath: "inset(0 100% 0 0)", opacity: 0.45 }, { clipPath: "inset(0 0% 0 0)", opacity: 1 }],
                { duration: 820, delay: 180, easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "backwards" }
              );
            }
          });
        }
      }
      window.setTimeout(() => {
        el.hidden = true;
        el.classList.remove("is-open", "is-fan", "is-collapse", "is-leaving");
      }, 420);
    }

    function play() {
      if (prefersReduced()) {
        if (!heroStarted) { heroStarted = true; runHeroChoreography(); }
        return;
      }
      clearTimers();
      el.classList.remove("is-open", "is-fan", "is-collapse", "is-leaving");
      el.hidden = false;
      requestAnimationFrame(() => {
        el.classList.add("is-open");
        timers.push(window.setTimeout(() => el.classList.add("is-fan"), 220));
        timers.push(window.setTimeout(() => el.classList.add("is-collapse"), 1300));
        timers.push(window.setTimeout(finish, 1680));
      });
    }

    if (skip) skip.addEventListener("click", finish);
    el.addEventListener("click", (e) => { if (e.target === el) finish(); });
    replayBtns.forEach((b) => b.addEventListener("click", play));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !el.hidden) finish(); });

    let seen = false;
    try { seen = sessionStorage.getItem("suretick-intro") === "1"; sessionStorage.setItem("suretick-intro", "1"); } catch (e) {}
    if (seen) {
      heroStarted = true;
      runHeroChoreography();
    } else {
      play();
    }
  }

  // ------------------------------------------------------------------ 5. Animated SVG Chart Wipe (without touching app.js!)
  // A new chart sweeps in from the left once it is on screen. Live charts (which grow in place and are
  // rebuilt every second) and charts rebuilt by a window resize are left alone.
  function setupChartAnimations() {
    if (prefersReduced() || typeof IntersectionObserver !== "function") return;
    const EASE = "cubic-bezier(0.22, 1, 0.36, 1)";
    const run = (svg) => {
      if (svg._played || !svg.isConnected) return;
      svg._played = true;
      const sweep = svg.animate(
        [{ clipPath: "inset(0 100% 0 0)", opacity: 0.4 }, { clipPath: "inset(0 0% 0 0)", opacity: 1 }],
        { duration: 1100, easing: EASE },
      );
      sweep.onfinish = sweep.oncancel = () => { svg.style.clipPath = ""; };
      svg.querySelectorAll(".candle, .call").forEach((el, i) => {  // candles and forecast triangles rise in turn
        el.animate(
          [{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }],
          { duration: 520, delay: Math.min(i * 16, 700), easing: EASE, fill: "backwards" },
        );
      });
    };
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (!en.isIntersecting) return;
        io.unobserve(en.target);
        run(en.target);
      });
    }, { threshold: 0.2 });
    const hold = (svg) => {
      svg.style.clipPath = "inset(0 100% 0 0)";  // hidden until it scrolls into view
      io.observe(svg);
      setTimeout(() => { io.unobserve(svg); run(svg); }, 3000);  // a hidden tab never reports visibility
    };
    const obs = new MutationObserver((mutations) => {
      if (document.documentElement.dataset.redraw) return;
      for (const m of mutations) {
        for (const node of m.addedNodes) {
          if (node.nodeType !== 1 || node.tagName.toLowerCase() !== "svg" || typeof node.animate !== "function") continue;
          if (node.dataset.still) continue;  // a live chart: it is rebuilt every second and must never be hidden or swept
          hold(node);
        }
      }
    });
    document.querySelectorAll("figure.chart").forEach((fig) => obs.observe(fig, { childList: true }));
  }

  // ------------------------------------------------------------------ 6. 3D Specular Tilt & Scroll Reveal
  function setupGlassPolish() {
    const tiltSel = ".hero-glass, .about-card, .tile";
    document.addEventListener("pointermove", (e) => {
      const card = e.target.closest?.(".glass-surface, .tile");
      if (!card) return;
      const r = card.getBoundingClientRect();
      const x = e.clientX - r.left;
      const y = e.clientY - r.top;
      card.style.setProperty("--mx", `${x}px`);
      card.style.setProperty("--my", `${y}px`);
      if (!prefersReduced() && card.matches(tiltSel)) {
        const rx = ((y / r.height) - 0.5) * -4.5;
        const ry = ((x / r.width) - 0.5) * 4.5;
        card.style.transform = `perspective(900px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) translateY(-2px)`;
      }
    }, { passive: true });

    document.addEventListener("pointerout", (e) => {
      const card = e.target.closest?.(tiltSel);
      if (card && !card.contains(e.relatedTarget)) {
        card.style.transform = "";
      }
    }, { passive: true });
  }

  // ------------------------------------------------------------------ 7. Scroll: progress bar, reveal, parallax
  // One scroll listener (passive, one animation frame at a time) drives the progress bar, the header shadow
  // and a gentle drift of the hero and the background. Blocks of the page rise into place as they arrive.
  function setupScroll() {
    const root = document.documentElement;
    const bar = document.createElement("div");
    bar.className = "scroll-progress";
    bar.setAttribute("aria-hidden", "true");
    document.body.append(bar);
    const header = document.querySelector(".top");
    const drift = [document.querySelector(".ambient-bg"), document.querySelector(".hero")].filter(Boolean);
    let queued = false;
    const update = () => {
      queued = false;
      const y = window.scrollY;
      bar.style.transform = `scaleX(${Math.min(1, y / Math.max(1, root.scrollHeight - innerHeight))})`;
      if (header) header.classList.toggle("scrolled", y > 8);
      const tip = document.getElementById("tip");
      if (tip) tip.hidden = true;  // a tooltip left behind when the page moves under a resting pointer
      if (!prefersReduced()) drift.forEach((el) => el.style.setProperty("--scroll", Math.min(y, 1400).toFixed(0)));
    };
    addEventListener("scroll", () => { if (!queued) { queued = true; requestAnimationFrame(update); } }, { passive: true });
    addEventListener("resize", update, { passive: true });
    update();

    if (prefersReduced() || typeof IntersectionObserver !== "function") return;
    const SELECTORS = [
      ".page-head", ".sec-title", ".xcard", ".fcard", ".home-install", ".controls", ".story", ".scoreboard-wrap", ".chart-toolbar",
      "figure.chart", ".table-view", ".live-top > .now", ".panels > .panel", "#liveStats", ".about-card", ".limits-box", ".install-box",
    ];
    const settle = (el) => {
      const done = () => el.classList.remove("reveal", "is-in", "reveal-fast");
      el.addEventListener("transitionend", (e) => { if (e.target === el && e.propertyName === "transform") done(); }, { once: true });
      setTimeout(done, 1800);  // if the transition never fires (hidden tab), still hand the element back
    };
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        const el = en.target;
        if (!en.isIntersecting && en.boundingClientRect.top >= 0) return;  // below the view: wait for it
        io.unobserve(el);
        if (!en.isIntersecting) {  // scrolled past (a link jumped over it): show it without a show
          el.classList.add("reveal-fast", "is-in");
          settle(el);
          return;
        }
        requestAnimationFrame(() => { el.classList.add("is-in"); settle(el); });
      });
    }, { threshold: 0.08, rootMargin: "0px 0px -6% 0px" });
    const seen = new Set();
    const watch = () => {
      document.querySelectorAll(SELECTORS.join(",")).forEach((el) => {
        if (seen.has(el)) return;
        seen.add(el);
        // Neighbours that arrive together follow each other by a short step.
        const kin = [...el.parentElement.children].filter((c) => c.matches(SELECTORS.join(",")));
        el.style.setProperty("--rd", `${Math.min(kin.indexOf(el), 5) * 80}ms`);
        el.classList.add("reveal");
        io.observe(el);
      });
    };
    watch();
    // Blocks the app adds later (charts, live panels) join in too.
    let pending = false;
    new MutationObserver(() => {
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => { pending = false; watch(); });
    }).observe(document.querySelector("main"), { childList: true, subtree: true });
  }

  setupThemeToggle();
  setupLenses();
  setupChartAnimations();
  setupPreloader();
  setupGlassPolish();
  setupScroll();
})();
