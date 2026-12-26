// Usage dashboard — fetches /api/usage and renders barplots (native canvas).
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);

  const state = {
    accessToken: localStorage.getItem("access_token") || "",
    days: parseInt(localStorage.getItem("usageDays"), 10) || 30,
    data: null,
  };

  // ---------- API helper (same contract as app.js) ----------
  async function api(path, options = {}) {
    const headers = { ...(options.headers || {}) };
    if (state.accessToken) headers["Authorization"] = `Bearer ${state.accessToken}`;
    if (options.body && !(options.body instanceof FormData) && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const resp = await fetch(path, { ...options, headers });
    if (resp.status === 401 && !state.accessToken) {
      const token = prompt("This server requires an access token. Enter it (stored only in your browser):");
      if (token) {
        state.accessToken = token;
        localStorage.setItem("access_token", token);
        return api(path, options);
      }
    }
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const data = await resp.json();
        if (data.error) msg = data.error;
      } catch (_) { /* ignore */ }
      throw new Error(msg);
    }
    return resp.json();
  }

  // ---------- Theme ----------
  function applyTheme() {
    const theme = localStorage.getItem("theme") || "dark";
    document.documentElement.dataset.theme = theme === "light" ? "light" : "dark";
  }
  applyTheme();
  $("#theme-toggle").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    localStorage.setItem("theme", cur);
    applyTheme();
    renderAll();
  });

  // ---------- Formatting ----------
  function fmtInt(n) {
    return new Intl.NumberFormat("fr-FR").format(Math.round(n));
  }
  function fmtTokens(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
    return String(Math.round(n));
  }
  function fmtCost(n) {
    if (n >= 100) return n.toFixed(0) + " €";
    if (n >= 1) return n.toFixed(2) + " €";
    return n.toFixed(4) + " €";
  }
  function fmtEnergy(n) {
    if (n >= 1000) return (n / 1000).toFixed(2) + " MWh";
    if (n >= 1) return n.toFixed(2) + " kWh";
    return (n * 1000).toFixed(1) + " Wh";
  }
  function fmtCo2(n) {
    if (n >= 1000) return (n / 1000).toFixed(2) + " tCO₂eq";
    return n.toFixed(2) + " kgCO₂eq";
  }
  function fmtDate(ts) {
    return new Date(ts * 1000).toLocaleDateString("fr-FR", { day: "numeric", month: "short", year: "numeric" });
  }
  function fmtDateShort(ts) {
    return new Date(ts * 1000).toLocaleDateString("fr-FR", { day: "numeric", month: "short" });
  }

  // ---------- Canvas helpers ----------
  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const W = rect.width;
    const H = rect.height;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);
    return { ctx, W, H };
  }

  function themeColors() {
    const css = getComputedStyle(document.documentElement);
    return {
      text: css.getPropertyValue("--text").trim() || "#e6e9ef",
      muted: css.getPropertyValue("--muted").trim() || "#9aa3b2",
      border: css.getPropertyValue("--border").trim() || "#2a2f3a",
    };
  }

  // Nice "round" step for axis ticks.
  function niceStep(max, targetTicks) {
    const raw = max / targetTicks;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    let step;
    if (norm <= 1) step = 1;
    else if (norm <= 2) step = 2;
    else if (norm <= 5) step = 5;
    else step = 10;
    return step * mag;
  }

  // ---------- Barplot (native canvas) ----------
  function drawBarChart(canvas, items, { value, format, color }) {
    const { ctx, W, H } = setupCanvas(canvas);
    const { text, muted, border } = themeColors();

    // Measure the widest y-axis label to size the left padding.
    const values = items.map((it) => value(it));
    const max = Math.max(1, ...values);
    ctx.font = "11px system-ui, sans-serif";
    const step = niceStep(max, 4);
    const top = Math.ceil(max / step) * step;
    let maxLabelW = 0;
    for (let v = 0; v <= top; v += step) {
      maxLabelW = Math.max(maxLabelW, ctx.measureText(format(v)).width);
    }

    const padL = maxLabelW + 14;
    const padR = 10;
    const padT = 26;
    const padB = 52;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    // Grid lines + y-axis labels
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let v = 0; v <= top; v += step) {
      const y = padT + plotH - (plotH * v) / top;
      ctx.strokeStyle = border;
      ctx.globalAlpha = 0.35;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = muted;
      ctx.fillText(format(v), padL - 8, y);
    }

    // Y axis line
    ctx.strokeStyle = border;
    ctx.globalAlpha = 0.8;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + plotH);
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Bars
    const n = items.length;
    const slot = plotW / n;
    const barW = Math.min(64, slot * 0.62);
    items.forEach((it, i) => {
      const v = value(it);
      const h = (v / top) * plotH;
      const x = padL + slot * i + (slot - barW) / 2;
      const y = padT + plotH - h;
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.9;
      ctx.beginPath();
      ctx.roundRect(x, y, barW, Math.max(0, h), 4);
      ctx.fill();
      ctx.globalAlpha = 1;

      // Value on top
      if (h > 14) {
        ctx.fillStyle = text;
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.font = "600 11px system-ui, sans-serif";
        ctx.fillText(format(v), x + barW / 2, y - 3);
      }

      // Label under bar (rotated if too many bars)
      ctx.fillStyle = muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.font = "10px system-ui, sans-serif";
      const label = it.model.length > 20 ? it.model.slice(0, 18) + "…" : it.model;
      if (slot < 70) {
        // Rotate labels 45° to avoid overlap
        ctx.save();
        ctx.translate(x + barW / 2, padT + plotH + 6);
        ctx.rotate(-Math.PI / 4);
        ctx.textAlign = "right";
        ctx.fillText(label, 0, 0);
        ctx.restore();
      } else {
        ctx.fillText(label, x + barW / 2, padT + plotH + 6);
      }
    });

    // X axis line
    ctx.strokeStyle = border;
    ctx.globalAlpha = 0.8;
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(W - padR, padT + plotH);
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Tooltip
    canvas.onmousemove = (e) => {
      const r = canvas.getBoundingClientRect();
      const mx = e.clientX - r.left;
      const idx = Math.floor((mx - padL) / slot);
      if (idx < 0 || idx >= n) { canvas.title = ""; return; }
      const it = items[idx];
      canvas.title = `${it.model}\n${format(value(it))}`;
    };
    canvas.onmouseleave = () => { canvas.title = ""; };
  }

  // ---------- Line chart (usage over time) ----------
  function drawLineChart(canvas, series, { value, format, color, label }) {
    const { ctx, W, H } = setupCanvas(canvas);
    const { text, muted, border } = themeColors();

    const data = series.filter((d) => value(d) > 0);
    if (!data.length) {
      ctx.fillStyle = muted;
      ctx.font = "13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("No usage data for this period.", W / 2, H / 2);
      return;
    }

    const max = Math.max(1, ...data.map((d) => value(d)));
    ctx.font = "11px system-ui, sans-serif";
    const step = niceStep(max, 4);
    const top = Math.ceil(max / step) * step;
    let maxLabelW = 0;
    for (let v = 0; v <= top; v += step) {
      maxLabelW = Math.max(maxLabelW, ctx.measureText(format(v)).width);
    }

    const padL = maxLabelW + 14;
    const padR = 10;
    const padT = 26;
    const padB = 40;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    // Y grid + labels
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let v = 0; v <= top; v += step) {
      const y = padT + plotH - (plotH * v) / top;
      ctx.strokeStyle = border;
      ctx.globalAlpha = 0.35;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = muted;
      ctx.fillText(format(v), padL - 8, y);
    }

    // X labels (dates) — pick ~6 ticks
    const xTicks = 6;
    const xStep = Math.max(1, Math.ceil(data.length / xTicks));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.font = "10px system-ui, sans-serif";
    for (let i = 0; i < data.length; i += xStep) {
      const x = padL + (i / (data.length - 1)) * plotW;
      ctx.fillStyle = muted;
      ctx.fillText(fmtDateShort(data[i].day), x, padT + plotH + 8);
    }

    // Axes
    ctx.strokeStyle = border;
    ctx.globalAlpha = 0.8;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + plotH);
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(W - padR, padT + plotH);
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Area fill
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    data.forEach((d, i) => {
      const x = padL + (i / (data.length - 1)) * plotW;
      const y = padT + plotH - (value(d) / top) * plotH;
      ctx.lineTo(x, y);
    });
    ctx.lineTo(W - padR, padT + plotH);
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.15;
    ctx.fill();
    ctx.globalAlpha = 1;

    // Line
    ctx.beginPath();
    data.forEach((d, i) => {
      const x = padL + (i / (data.length - 1)) * plotW;
      const y = padT + plotH - (value(d) / top) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.lineWidth = 1;

    // Points
    ctx.fillStyle = color;
    data.forEach((d, i) => {
      const x = padL + (i / (data.length - 1)) * plotW;
      const y = padT + plotH - (value(d) / top) * plotH;
      ctx.beginPath();
      ctx.arc(x, y, 2.5, 0, Math.PI * 2);
      ctx.fill();
    });

    // Tooltip
    canvas.onmousemove = (e) => {
      const r = canvas.getBoundingClientRect();
      const mx = e.clientX - r.left;
      const i = Math.round(((mx - padL) / plotW) * (data.length - 1));
      if (i < 0 || i >= data.length) { canvas.title = ""; return; }
      const d = data[i];
      canvas.title = `${fmtDate(d.day)}\n${label}: ${format(value(d))}`;
    };
    canvas.onmouseleave = () => { canvas.title = ""; };
  }

  // ---------- Rendering ----------
  function renderSummary() {
    const el = $("#usage-summary");
    const t = state.data.totals;
    const cards = [
      { label: "Total tokens", value: fmtTokens(t.total_tokens), sub: `${fmtTokens(t.prompt_tokens)} prompt / ${fmtTokens(t.completion_tokens)} completion` },
      { label: "Requests", value: fmtInt(t.requests), sub: `over ${state.data.days} days` },
      { label: "Cost", value: fmtCost(t.cost), sub: "estimated" },
      { label: "Energy", value: fmtEnergy(t.kwh), sub: "consumed" },
      { label: "CO₂", value: fmtCo2(t.kg_co2eq), sub: "carbon footprint" },
    ];
    el.innerHTML = cards.map((c) => `
      <div class="usage-summary-card">
        <div class="usage-summary-label">${c.label}</div>
        <div class="usage-summary-value">${c.value}</div>
        <div class="usage-summary-sub">${c.sub}</div>
      </div>
    `).join("");
  }

  function renderTable() {
    const models = state.data.per_model.filter((m) => !m.error);
    const body = $("#usage-table-body");
    if (!models.length) {
      body.innerHTML = `<tr><td colspan="8" class="usage-empty">No usage data for this period.</td></tr>`;
      return;
    }
    body.innerHTML = models.map((m) => `
      <tr>
        <td class="usage-table-model">${m.model}</td>
        <td class="num">${fmtInt(m.requests)}</td>
        <td class="num">${fmtTokens(m.prompt_tokens)}</td>
        <td class="num">${fmtTokens(m.completion_tokens)}</td>
        <td class="num">${fmtTokens(m.total_tokens)}</td>
        <td class="num">${fmtCost(m.cost)}</td>
        <td class="num">${fmtEnergy(m.kwh)}</td>
        <td class="num">${fmtCo2(m.kg_co2eq)}</td>
      </tr>
    `).join("");
  }

  function renderCharts() {
    const models = state.data.per_model.filter((m) => !m.error);
    if (!models.length) {
      document.querySelectorAll("#usage-charts-row canvas").forEach((c) => {
        c.outerHTML = `<div class="usage-empty">No usage data for this period.</div>`;
      });
      return;
    }
    const palette = ["#4f8cff", "#6ea8ff", "#34c98f", "#f2b84b", "#e5534b", "#9b6bff", "#4bc9e5", "#f28bb8"];
    const colorFor = (i) => palette[i % palette.length];

    drawBarChart($("#chart-tokens"), models, {
      value: (m) => m.total_tokens,
      format: fmtTokens,
      color: colorFor(0),
    });
    drawBarChart($("#chart-cost"), models, {
      value: (m) => m.cost,
      format: fmtCost,
      color: colorFor(1),
    });
    drawBarChart($("#chart-energy"), models, {
      value: (m) => m.kwh,
      format: fmtEnergy,
      color: colorFor(2),
    });
    drawBarChart($("#chart-co2"), models, {
      value: (m) => m.kg_co2eq,
      format: fmtCo2,
      color: colorFor(3),
    });
    drawBarChart($("#chart-requests"), models, {
      value: (m) => m.requests,
      format: fmtInt,
      color: colorFor(4),
    });

    // History line chart (total tokens per day)
    drawLineChart($("#chart-history"), state.data.series || [], {
      value: (d) => d.total_tokens,
      format: fmtTokens,
      color: colorFor(0),
      label: "Total tokens",
    });
  }

  function renderLimits() {
    const section = $("#usage-limits");
    const limits = state.data.limits || [];
    if (!limits.length) { section.hidden = true; return; }
    section.hidden = false;
    const body = $("#usage-limits-body");
    const typeLabel = {
      tpm: "tokens / min",
      tpd: "tokens / day",
      rpm: "requests / min",
      rpd: "requests / day",
    };
    body.innerHTML = limits.map((m) => `
      <div class="usage-limit-model">
        <div class="usage-limit-name">${m.model}</div>
        <div class="usage-limit-rows">
          ${m.limits.map((l) => {
            // Show consumption (used / limit) instead of remaining.
            const used = l.value != null ? Math.max(0, l.value - l.remaining) : null;
            const pct = used != null ? Math.min(100, (used / l.value) * 100) : 0;
            return `
              <div class="usage-limit-row">
                <span class="usage-limit-type">${typeLabel[l.type] || l.type}</span>
                <span class="usage-limit-bar"><span class="usage-limit-fill" style="width:${pct}%"></span></span>
                <span class="usage-limit-nums">${used != null ? fmtInt(used) : "∞"} / ${l.value != null ? fmtInt(l.value) : "∞"}</span>
              </div>
            `;
          }).join("")}
        </div>
      </div>
    `).join("");
  }

  function renderAll() {
    if (!state.data) return;
    renderSummary();
    renderTable();
    renderCharts();
    renderLimits();
  }

  // ---------- Load ----------
  async function load() {
    // Keep the previous results visible while refreshing — only show the
    // loading placeholder on the very first load (no data yet).
    const summary = $("#usage-summary");
    const firstLoad = !state.data;
    if (firstLoad) {
      summary.innerHTML = `<div class="usage-summary-loading">Loading usage…</div>`;
    } else {
      summary.classList.add("refreshing");
    }
    try {
      state.data = await api(`/api/usage?days=${state.days}`);
      renderAll();
    } catch (err) {
      if (firstLoad) {
        summary.innerHTML = `<div class="usage-error">Failed to load usage: ${escapeHtml(String(err.message || err))}</div>`;
      } else {
        // Keep showing the old data; surface the error discreetly.
        const banner = document.createElement("div");
        banner.className = "usage-error usage-error-inline";
        banner.textContent = `Refresh failed: ${err.message || err}`;
        summary.prepend(banner);
      }
    } finally {
      summary.classList.remove("refreshing");
    }
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  $("#usage-days").value = String(state.days);
  $("#usage-days").addEventListener("change", (e) => {
    state.days = parseInt(e.target.value, 10) || 30;
    localStorage.setItem("usageDays", String(state.days));
    load();
  });

  window.addEventListener("resize", () => renderAll());

  load();
})();
