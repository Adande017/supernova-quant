/* Supernova Quant Crypto Paper Trading & ML Dashboard */

const state = {
  symbol: "BTCUSDT",
  interval: "15m",
  candles: [],
  signal: null,
  meta: null,
  source: "",
  paper: null,
  tickers: [],
  mlModel: null,
  references: [],
  hoverIdx: -1,
  configHydrated: false,
};

const $ = (id) => document.getElementById(id);

function fmtUsd(v, decimals = 2) {
  const num = Number(v || 0);
  const sign = num < 0 ? "-" : "";
  return `${sign}$${Math.abs(num).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}`;
}

function fmtPrice(v) {
  const num = Number(v || 0);
  if (num >= 1000) return num.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (num >= 1) return num.toLocaleString("en-US", { minimumFractionDigits: 3, maximumFractionDigits: 4 });
  return num.toLocaleString("en-US", { minimumFractionDigits: 5, maximumFractionDigits: 6 });
}

function fmtTime(tsMsOrIso) {
  const d = typeof tsMsOrIso === "number" ? new Date(tsMsOrIso) : new Date(tsMsOrIso);
  if (Number.isNaN(d.getTime())) return String(tsMsOrIso || "");
  return d.toISOString().replace("T", " ").slice(5, 16);
}

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3400);
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

/* ---------- Tickers ---------- */
async function loadTickers() {
  try {
    const res = await api("/api/market/tickers");
    state.tickers = res.tickers || [];
    renderTickers();
  } catch (err) {
    console.error("Ticker error:", err);
  }
}

function renderTickers() {
  const bar = $("tickerBar");
  if (!state.tickers.length) return;
  const scanMap = {};
  if (state.paper && Array.isArray(state.paper.lastScan)) {
    state.paper.lastScan.forEach((s) => { scanMap[s.symbol] = s; });
  }
  bar.innerHTML = state.tickers
    .map((t) => {
      const chg = Number(t.changePct24h || 0);
      const cls = chg >= 0 ? "pos" : "neg";
      const active = t.symbol === state.symbol ? "active" : "";
      const sc = scanMap[t.symbol];
      const trendHtml = sc
        ? `<span class="${sc.trend === "UPTREND" ? "pos" : sc.trend === "DOWNTREND" ? "neg" : "muted"}">${sc.trend === "UPTREND" ? "▲ UP" : sc.trend === "DOWNTREND" ? "▼ DN" : "• MIX"}</span> · C:${Number(sc.carverForecast || 0).toFixed(0)}`
        : (t.source || "LIVE");
      return `
        <div class="ticker-card ${active}" data-sym="${t.symbol}">
          <div>
            <div class="ticker-sym">${t.symbol.replace("USDT", "/USDT")}</div>
            <div class="muted" style="font-size:10px">${trendHtml}</div>
          </div>
          <div style="text-align:right">
            <div class="ticker-px">$${fmtPrice(t.price)}</div>
            <div class="ticker-chg ${cls}">${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%</div>
          </div>
        </div>
      `;
    })
    .join("");

  bar.querySelectorAll(".ticker-card").forEach((el) => {
    el.addEventListener("click", () => {
      const sym = el.getAttribute("data-sym");
      if (sym && sym !== state.symbol) {
        state.symbol = sym;
        $("selectSymbol").value = sym;
        $("ticketSymbol").textContent = sym;
        renderTickers();
        loadCandles();
      }
    });
  });
}

/* ---------- Candles & Canvas Chart ---------- */
async function loadCandles() {
  try {
    const res = await api(`/api/market/candles?symbol=${state.symbol}&interval=${state.interval}&limit=140`);
    state.candles = res.candles || [];
    state.signal = res.signal || null;
    state.meta = res.meta || null;
    state.source = res.source || "";
    $("sourceBadge").textContent = `FEED: ${(state.source || "LIVE").toUpperCase()}`;
    renderSignalHeader();
    drawPriceChart();
  } catch (err) {
    showToast(`Chart error: ${err.message}`);
  }
}

function renderSignalHeader() {
  const badge = $("liveSignalBadge");
  const footer = $("signalFooter");
  const sig = state.signal;
  if (!sig) return;

  badge.className = "badge";
  if (sig.action === "BUY") {
    badge.classList.add("badge-buy");
    badge.textContent = "SIGNAL: LONG";
  } else if (sig.action === "SHORT") {
    badge.classList.add("badge-sell");
    badge.textContent = "SIGNAL: SHORT";
  } else if (sig.action === "SELL" || sig.action === "COVER") {
    badge.classList.add("badge-sell");
    badge.textContent = `SIGNAL: ${sig.action}`;
  } else {
    badge.classList.add("badge-hold");
    badge.textContent = "SIGNAL: HOLD";
  }

  const metaLine = state.meta && state.meta.summary ? ` | ${state.meta.summary}` : "";
  footer.textContent =
    `${state.symbol} (${state.interval}) · Last: $${fmtPrice(sig.close)} · ` +
    `EMA: ${fmtPrice(sig.emaFast)}/${fmtPrice(sig.emaSlow)}/${fmtPrice(sig.emaTrend)} · ` +
    `RSI(14): ${sig.rsi} · ATR(14): ${fmtPrice(sig.atr)}${metaLine}`;
}

function drawPriceChart() {
  const canvas = $("priceChart");
  const wrap = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const W = wrap.clientWidth;
  const H = wrap.clientHeight;
  if (W < 40 || H < 40) return;

  canvas.width = Math.floor(W * dpr);
  canvas.height = Math.floor(H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  ctx.fillStyle = "#131518";
  ctx.fillRect(0, 0, W, H);

  const data = state.candles;
  if (!data.length) return;

  const padL = 12;
  const padR = 72;
  const padT = 18;
  const padB = 22;
  const rsiH = 82;
  const gap = 14;
  const priceH = H - padT - padB - rsiH - gap;
  const chartW = W - padL - padR;

  let minP = Infinity;
  let maxP = -Infinity;
  for (const c of data) {
    minP = Math.min(minP, c.low, c.emaFast, c.emaSlow, c.emaTrend);
    maxP = Math.max(maxP, c.high, c.emaFast, c.emaSlow, c.emaTrend);
  }
  const span = Math.max(1e-9, maxP - minP);
  minP -= span * 0.05;
  maxP += span * 0.05;

  const xAt = (i) => padL + ((i + 0.5) / data.length) * chartW;
  const yPrice = (p) => padT + ((maxP - p) / (maxP - minP)) * priceH;

  // Price grid lines
  ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
  ctx.lineWidth = 1;
  ctx.font = '11px "IBM Plex Mono", ui-monospace, monospace';
  ctx.fillStyle = "#7f8590";
  for (let g = 0; g <= 4; g++) {
    const frac = g / 4;
    const y = padT + frac * priceH;
    const p = maxP - frac * (maxP - minP);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillText(fmtPrice(p), W - padR + 6, y + 4);
  }

  // Candlesticks
  const candleW = Math.max(2, Math.floor((chartW / data.length) * 0.66));
  data.forEach((c, i) => {
    const x = xAt(i);
    const up = c.close >= c.open;
    const color = up ? "#2ebd85" : "#e05260";

    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, yPrice(c.high));
    ctx.lineTo(x, yPrice(c.low));
    ctx.stroke();

    const yO = yPrice(c.open);
    const yC = yPrice(c.close);
    const top = Math.min(yO, yC);
    const bodyH = Math.max(1.5, Math.abs(yC - yO));
    ctx.fillStyle = color;
    ctx.fillRect(x - candleW / 2, top, candleW, bodyH);

    // Buy / Short / Sell markers
    if (c.buySignal) {
      const yMark = yPrice(c.low) + 10;
      ctx.fillStyle = "#2ebd85";
      ctx.beginPath();
      ctx.moveTo(x, yMark - 6);
      ctx.lineTo(x - 4.5, yMark + 3);
      ctx.lineTo(x + 4.5, yMark + 3);
      ctx.closePath();
      ctx.fill();
    } else if (c.shortSignal || c.sellSignal) {
      const yMark = yPrice(c.high) - 10;
      ctx.fillStyle = "#e05260";
      ctx.beginPath();
      ctx.moveTo(x, yMark + 6);
      ctx.lineTo(x - 4.5, yMark - 3);
      ctx.lineTo(x + 4.5, yMark - 3);
      ctx.closePath();
      ctx.fill();
    }
  });

  // EMA overlays (quiet monochrome-slate hierarchy instead of rainbow)
  const drawLine = (key, color, width = 1.3) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    data.forEach((c, i) => {
      const x = xAt(i);
      const y = yPrice(c[key]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  drawLine("emaTrend", "#555d6b", 1.25);
  drawLine("emaSlow", "#8e98a8", 1.3);
  drawLine("emaFast", "#e4e7ed", 1.4);

  // RSI Sub-Panel
  const rsiTop = padT + priceH + gap;
  const yRsi = (r) => rsiTop + ((100 - Math.max(0, Math.min(100, r))) / 100) * rsiH;

  ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
  ctx.beginPath();
  ctx.moveTo(padL, rsiTop);
  ctx.lineTo(W - padR, rsiTop);
  ctx.stroke();

  [70, 50, 30].forEach((lvl) => {
    const y = yRsi(lvl);
    ctx.strokeStyle = lvl === 50 ? "rgba(255,255,255,0.06)" : "rgba(255,255,255,0.12)";
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#7f8590";
    ctx.fillText(String(lvl), W - padR + 6, y + 3);
  });

  ctx.fillStyle = "#7f8590";
  ctx.fillText("RSI(14)", padL + 4, rsiTop + 12);

  ctx.strokeStyle = "#b4b9c2";
  ctx.lineWidth = 1.35;
  ctx.beginPath();
  data.forEach((c, i) => {
    const x = xAt(i);
    const y = yRsi(c.rsi);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Hover Crosshair
  if (state.hoverIdx >= 0 && state.hoverIdx < data.length) {
    const x = xAt(state.hoverIdx);
    ctx.strokeStyle = "rgba(236, 238, 242, 0.25)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, H - padB);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

/* ---------- Paper State & Rendering ---------- */
async function loadPaperState() {
  try {
    const res = await api("/api/paper/state");
    applyPaperState(res.state);
  } catch (err) {
    console.error("Paper state error:", err);
  }
}

function applyPaperState(st) {
  if (!st) return;
  state.paper = st;

  // Bot status badge & Start/Stop button
  const badge = $("botStatusBadge");
  const btn = $("btnStartStop");
  if (st.botRunning) {
    badge.className = "badge badge-running";
    badge.textContent = st.multiPairScan
      ? `BOT RUNNING (ALL 6 PAIRS · ${st.interval})`
      : `BOT RUNNING (${st.symbol} ${st.interval})`;
    btn.textContent = "Stop Auto-Bot";
    btn.className = "btn btn-danger";
  } else {
    badge.className = "badge badge-idle";
    badge.textContent = "BOT IDLE";
    btn.textContent = "Start Auto-Bot";
    btn.className = "btn btn-primary";
  }

  // Kill-Switch Banner
  const kb = $("killSwitchBanner");
  if (st.killSwitchTriggered) {
    kb.classList.remove("hidden");
    $("killSwitchText").textContent = st.killSwitchReason || "Daily drawdown limit reached.";
  } else {
    kb.classList.add("hidden");
  }

  // KPIs
  $("kpiEquity").textContent = fmtUsd(st.equityUsdt);
  $("kpiInitial").textContent = `Initial: ${fmtUsd(st.initialBalance)}`;
  $("kpiCash").textContent = fmtUsd(st.cashUsdt);
  $("kpiPositionsCount").textContent = `${st.positions.length} open position${st.positions.length === 1 ? "" : "s"}`;

  const tp = Number(st.totalPnlUsdt || 0);
  $("kpiTotalPnl").textContent = `${tp >= 0 ? "+" : ""}${fmtUsd(tp)}`;
  $("kpiTotalPnl").className = `kpi-value ${tp >= 0 ? "pos" : "neg"}`;
  $("kpiTotalPnlPct").textContent = `${tp >= 0 ? "+" : ""}${Number(st.totalPnlPct || 0).toFixed(2)}%`;

  const dp = Number(st.dailyPnlUsdt || 0);
  $("kpiDailyPnl").textContent = `${dp >= 0 ? "+" : ""}${fmtUsd(dp)}`;
  $("kpiDailyPnl").className = `kpi-value ${dp >= 0 ? "pos" : "neg"}`;
  $("kpiKillLimit").textContent = `Daily: ${dp >= 0 ? "+" : ""}${Number(st.dailyPnlPct || 0).toFixed(2)}% · Kill-Switch: -${st.maxDailyLossPct}%`;

  $("kpiWinRate").textContent = `${Number(st.winRatePct || 0).toFixed(1)}%`;
  $("kpiClosedCount").textContent = `${st.totalClosedTrades} closed trade${st.totalClosedTrades === 1 ? "" : "s"}`;

  // Hydrate strategy config inputs once on initial load
  if (!state.configHydrated && st.strategy) {
    state.configHydrated = true;
    const s = st.strategy;
    $("cfgEmaFast").value = s.ema_fast;
    $("cfgEmaSlow").value = s.ema_slow;
    $("cfgEmaTrend").value = s.ema_trend;
    $("cfgRsiMin").value = s.rsi_buy_min;
    $("cfgRsiMax").value = s.rsi_buy_max;
    $("cfgAtrSl").value = s.atr_sl_mult;
    $("cfgAtrTp").value = s.atr_tp_mult;
    $("cfgRiskPct").value = s.risk_per_trade_pct;
    $("cfgMaxPosPct").value = s.max_position_pct;
    $("cfgTrailing").checked = Boolean(s.trailing_stop);
    $("cfgAllowShort").checked = Boolean(s.allow_short !== false);
    $("cfgMultiPair").checked = Boolean(st.multiPairScan !== false);
    $("cfgKillPct").value = st.maxDailyLossPct;
    $("cfgPollSec").value = st.pollSeconds;
  }
  renderTickers();

  // Open Positions Table
  $("tabPosCount").textContent = st.positions.length;
  const posBody = $("positionsTbody");
  if (!st.positions.length) {
    posBody.innerHTML = `<tr><td colspan="8" class="empty-cell">No open paper positions. Start the Auto-Bot or place a manual Paper Buy.</td></tr>`;
  } else {
    posBody.innerHTML = st.positions
      .map((p) => {
        const upnl = Number(p.unrealizedPnl || 0);
        const cls = upnl >= 0 ? "pos" : "neg";
        const side = p.side || "LONG";
        const sideBadge = `<span class="side-pill ${side === "SHORT" ? "side-short" : "side-long"}">${side}</span>`;
        return `
          <tr>
            <td><strong>${p.symbol}</strong>${sideBadge}</td>
            <td>${Number(p.qty).toFixed(6)}</td>
            <td>$${fmtPrice(p.entryPrice)}</td>
            <td>$${fmtPrice(p.lastPrice || p.entryPrice)}</td>
            <td class="neg">$${fmtPrice(p.stopLoss)}</td>
            <td class="pos">$${fmtPrice(p.takeProfit)}</td>
            <td class="${cls}">${upnl >= 0 ? "+" : ""}${fmtUsd(upnl)} (${Number(p.unrealizedPnlPct || 0).toFixed(2)}%)</td>
            <td><button class="btn btn-sell btn-xs" data-close-sym="${p.symbol}">Close</button></td>
          </tr>
        `;
      })
      .join("");
    posBody.querySelectorAll("[data-close-sym]").forEach((btnClose) => {
      btnClose.addEventListener("click", () => handleManualOrder("CLOSE", btnClose.getAttribute("data-close-sym")));
    });
  }

  // Permanent Closed Trades Ledger
  $("tabTradeCount").textContent = st.lifetimeTradeCount ?? st.trades.length;
  const trBody = $("tradesTbody");
  if (!st.trades.length) {
    trBody.innerHTML = `<tr><td colspan="8" class="empty-cell">No closed paper trades yet.</td></tr>`;
  } else {
    trBody.innerHTML = st.trades
      .map((t) => {
        const cls = Number(t.pnlUsdt) >= 0 ? "pos" : "neg";
        const side = t.side || "LONG";
        const sideBadge = `<span class="side-pill ${side === "SHORT" ? "side-short" : "side-long"}">${side}</span>`;
        return `
          <tr>
            <td>${fmtTime(t.closedAt)}</td>
            <td><strong>${t.symbol}</strong>${sideBadge}</td>
            <td>$${fmtPrice(t.entryPrice)}</td>
            <td>$${fmtPrice(t.exitPrice)}</td>
            <td>${Number(t.qty).toFixed(6)}</td>
            <td class="${cls}">${Number(t.pnlUsdt) >= 0 ? "+" : ""}${fmtUsd(t.pnlUsdt)}</td>
            <td class="${cls}">${Number(t.pnlPct) >= 0 ? "+" : ""}${Number(t.pnlPct).toFixed(2)}%</td>
            <td>${t.reason} (${t.side || "LONG"})</td>
          </tr>
        `;
      })
      .join("");
  }

  // Permanent Activity Logs
  const logCountEl = $("tabLogCount");
  if (logCountEl) logCountEl.textContent = st.lifetimeEventCount ?? (st.logs ? st.logs.length : 0);
  const logsEl = $("logsList");
  if (!st.logs || !st.logs.length) {
    logsEl.innerHTML = `<div class="empty-cell">No activity logged yet. Click "Run 1 Tick" or "Start Auto-Bot".</div>`;
  } else {
    logsEl.innerHTML = st.logs
      .map(
        (l) => `
        <div class="log-item">
          <span class="log-time">${fmtTime(l.time)}</span>
          <span class="log-lvl ${l.level}">${l.level}</span>
          <span>${l.message}</span>
        </div>`
      )
      .join("");
  }
}

/* ---------- Actions ---------- */
async function handleManualOrder(action, symOverride = null) {
  const symbol = symOverride || state.symbol;
  const usdt = (action === "BUY" || action === "SHORT") ? Number($("manualUsdt").value || 1000) : null;
  try {
    const res = await api("/api/paper/order", {
      method: "POST",
      body: JSON.stringify({ action, symbol, usdt_amount: usdt }),
    });
    applyPaperState(res.state);
    showToast(
      action === "BUY"
        ? `Paper LONG filled for ${symbol}`
        : action === "SHORT"
          ? `Paper SHORT filled for ${symbol}`
          : `Closed paper position for ${symbol}`
    );
  } catch (err) {
    showToast(err.message);
  }
}

async function saveConfig() {
  const payload = {
    symbol: state.symbol,
    interval: state.interval,
    pollSeconds: Number($("cfgPollSec").value),
    maxDailyLossPct: Number($("cfgKillPct").value),
    multiPairScan: $("cfgMultiPair").checked,
    strategy: {
      ema_fast: Number($("cfgEmaFast").value),
      ema_slow: Number($("cfgEmaSlow").value),
      ema_trend: Number($("cfgEmaTrend").value),
      rsi_buy_min: Number($("cfgRsiMin").value),
      rsi_buy_max: Number($("cfgRsiMax").value),
      atr_sl_mult: Number($("cfgAtrSl").value),
      atr_tp_mult: Number($("cfgAtrTp").value),
      risk_per_trade_pct: Number($("cfgRiskPct").value),
      max_position_pct: Number($("cfgMaxPosPct").value),
      trailing_stop: $("cfgTrailing").checked,
      allow_short: $("cfgAllowShort").checked,
    },
  };
  try {
    const res = await api("/api/paper/config", { method: "POST", body: JSON.stringify(payload) });
    applyPaperState(res.state);
    await loadCandles();
    showToast("Strategy & risk rules updated.");
  } catch (err) {
    showToast(err.message);
  }
}

async function runBacktest() {
  const btn = $("btnRunBacktest");
  btn.disabled = true;
  btn.textContent = "Running Backtest…";
  try {
    const payload = {
      symbol: state.symbol,
      interval: state.interval,
      limit: Number($("btLimit").value),
      initial_capital: Number($("btCapital").value || 10000),
      ema_fast: Number($("cfgEmaFast").value),
      ema_slow: Number($("cfgEmaSlow").value),
      ema_trend: Number($("cfgEmaTrend").value),
      rsi_buy_min: Number($("cfgRsiMin").value),
      rsi_buy_max: Number($("cfgRsiMax").value),
      atr_sl_mult: Number($("cfgAtrSl").value),
      atr_tp_mult: Number($("cfgAtrTp").value),
      trailing_stop: $("cfgTrailing").checked,
      allow_short: $("cfgAllowShort").checked,
      risk_per_trade_pct: Number($("cfgRiskPct").value),
      max_position_pct: Number($("cfgMaxPosPct").value),
    };
    const res = await api("/api/backtest", { method: "POST", body: JSON.stringify(payload) });
    renderBacktestResults(res);
    showToast(`Backtest complete on ${res.symbol} (${res.interval}) via ${res.source}`);
  } catch (err) {
    showToast(`Backtest error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Historical Backtest";
  }
}

function renderBacktestResults(res) {
  const r = res.result;
  $("btResultsWrap").classList.remove("hidden");
  $("btMeta").textContent = `${res.symbol} · ${res.interval} · Source: ${res.source} · ${r.totalTrades} simulated trades`;

  const retCls = r.netPnl >= 0 ? "pos" : "neg";
  $("btStatsGrid").innerHTML = `
    <div class="bt-stat"><div class="lbl">Final Equity</div><div class="val">${fmtUsd(r.finalEquity)}</div></div>
    <div class="bt-stat"><div class="lbl">Net P&amp;L</div><div class="val ${retCls}">${r.netPnl >= 0 ? "+" : ""}${fmtUsd(r.netPnl)} (${r.totalReturnPct >= 0 ? "+" : ""}${r.totalReturnPct}%)</div></div>
    <div class="bt-stat"><div class="lbl">Win Rate</div><div class="val">${r.winRatePct}%</div></div>
    <div class="bt-stat"><div class="lbl">Profit Factor</div><div class="val">${r.profitFactor}</div></div>
    <div class="bt-stat"><div class="lbl">Max Drawdown</div><div class="val neg">-${r.maxDrawdownPct}%</div></div>
    <div class="bt-stat"><div class="lbl">Sharpe Ratio</div><div class="val">${r.sharpeRatio}</div></div>
  `;

  drawEquityChart(r.equityCurve || [], r.initialCapital);

  const tbody = $("btTradesTbody");
  if (!r.trades || !r.trades.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">No trades triggered in this lookback window with current filters. Try widening RSI bounds or increasing candles lookback.</td></tr>`;
  } else {
    tbody.innerHTML = r.trades
      .slice()
      .reverse()
      .map((t) => {
        const cls = t.pnl >= 0 ? "pos" : "neg";
        return `
          <tr>
            <td>${fmtTime(t.entryTime)}</td>
            <td>${fmtTime(t.exitTime)}</td>
            <td>$${fmtPrice(t.entryPrice)}</td>
            <td>$${fmtPrice(t.exitPrice)}</td>
            <td>${t.qty}</td>
            <td class="${cls}">${t.pnl >= 0 ? "+" : ""}${fmtUsd(t.pnl)}</td>
            <td class="${cls}">${t.pnlPct >= 0 ? "+" : ""}${t.pnlPct}%</td>
            <td>${t.reason} (${t.side || "LONG"})</td>
          </tr>
        `;
      })
      .join("");
  }
}

function drawEquityChart(curve, initialCap) {
  const canvas = $("equityChart");
  const wrap = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const W = wrap.clientWidth;
  const H = wrap.clientHeight;
  if (W < 40 || H < 40 || !curve.length) return;

  canvas.width = Math.floor(W * dpr);
  canvas.height = Math.floor(H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  ctx.fillStyle = "#131518";
  ctx.fillRect(0, 0, W, H);

  const padL = 12, padR = 72, padT = 14, padB = 18;
  const cw = W - padL - padR;
  const ch = H - padT - padB;

  let minE = initialCap, maxE = initialCap;
  for (const pt of curve) {
    minE = Math.min(minE, pt.equity);
    maxE = Math.max(maxE, pt.equity);
  }
  const span = Math.max(10, maxE - minE);
  minE -= span * 0.08;
  maxE += span * 0.08;

  const xAt = (i) => padL + (i / Math.max(1, curve.length - 1)) * cw;
  const yAt = (e) => padT + ((maxE - e) / (maxE - minE)) * ch;

  // Baseline
  const yBase = yAt(initialCap);
  ctx.strokeStyle = "rgba(255,255,255,0.14)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(padL, yBase);
  ctx.lineTo(W - padR, yBase);
  ctx.stroke();
  ctx.setLineDash([]);

  const finalEq = curve[curve.length - 1].equity;
  const lineCol = finalEq >= initialCap ? "#2ebd85" : "#e05260";

  // Area fill
  ctx.beginPath();
  curve.forEach((pt, i) => {
    const x = xAt(i), y = yAt(pt.equity);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(xAt(curve.length - 1), H - padB);
  ctx.lineTo(xAt(0), H - padB);
  ctx.closePath();
  ctx.fillStyle = finalEq >= initialCap ? "rgba(46,189,133,0.09)" : "rgba(224,82,96,0.09)";
  ctx.fill();

  // Equity Line
  ctx.strokeStyle = lineCol;
  ctx.lineWidth = 1.75;
  ctx.beginPath();
  curve.forEach((pt, i) => {
    const x = xAt(i), y = yAt(pt.equity);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#7f8590";
  ctx.font = '11px "IBM Plex Mono", ui-monospace, monospace';
  ctx.fillText(fmtUsd(maxE, 0), W - padR + 6, padT + 10);
  ctx.fillText(fmtUsd(initialCap, 0), W - padR + 6, yBase + 4);
  ctx.fillText(fmtUsd(minE, 0), W - padR + 6, H - padB);
}

/* ---------- Event Wiring ---------- */
function bindEvents() {
  $("selectSymbol").addEventListener("change", (e) => {
    state.symbol = e.target.value;
    $("ticketSymbol").textContent = state.symbol;
    renderTickers();
    loadCandles();
  });

  $("intervalGroup").querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("intervalGroup").querySelectorAll(".pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.interval = btn.getAttribute("data-interval");
      loadCandles();
    });
  });

  $("btnRefreshChart").addEventListener("click", () => {
    loadTickers();
    loadCandles();
    loadPaperState();
  });

  $("btnStartStop").addEventListener("click", async () => {
    try {
      const running = state.paper && state.paper.botRunning;
      if (!running) {
        await saveConfig();
      }
      const res = await api(running ? "/api/paper/bot/stop" : "/api/paper/bot/start", { method: "POST" });
      applyPaperState(res.state);
      showToast(running ? "Auto-bot stopped." : "Auto-bot started in Paper Mode.");
    } catch (err) {
      showToast(err.message);
    }
  });

  $("btnTick").addEventListener("click", async () => {
    try {
      const res = await api("/api/paper/tick", { method: "POST" });
      applyPaperState(res.state);
      await loadCandles();
      showToast("Evaluated 1 live strategy tick.");
    } catch (err) {
      showToast(err.message);
    }
  });

  const doReset = async () => {
    try {
      const res = await api("/api/paper/reset", {
        method: "POST",
        body: JSON.stringify({ initial_balance: 10000 }),
      });
      applyPaperState(res.state);
      showToast("Paper wallet reset to $10,000.00 USDT.");
    } catch (err) {
      showToast(err.message);
    }
  };
  $("btnReset").addEventListener("click", doReset);
  $("btnResetFromBanner").addEventListener("click", doReset);

  $("btnManualBuy").addEventListener("click", () => handleManualOrder("BUY"));
  $("btnManualShort").addEventListener("click", () => handleManualOrder("SHORT"));
  $("btnManualClose").addEventListener("click", () => handleManualOrder("CLOSE"));

  document.querySelectorAll(".quick-amounts .pill").forEach((p) => {
    p.addEventListener("click", () => {
      $("manualUsdt").value = p.getAttribute("data-amt");
    });
  });

  $("btnSaveConfig").addEventListener("click", saveConfig);
  $("btnRunBacktest").addEventListener("click", runBacktest);
  $("btnTrainMl").addEventListener("click", trainMlModel);
  $("btnRefreshIntel").addEventListener("click", () => loadIntel(true));

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
      tab.classList.add("active");
      const target = tab.getAttribute("data-tab");
      $(`tab-${target}`).classList.add("active");
    });
  });

  // Hover tooltip on candlestick chart
  const canvas = $("priceChart");
  const tooltip = $("chartTooltip");
  canvas.addEventListener("mousemove", (e) => {
    if (!state.candles.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const padL = 12, padR = 72;
    const cw = rect.width - padL - padR;
    const idx = Math.floor(((x - padL) / cw) * state.candles.length);
    if (idx < 0 || idx >= state.candles.length) {
      state.hoverIdx = -1;
      tooltip.classList.add("hidden");
      drawPriceChart();
      return;
    }
    state.hoverIdx = idx;
    const c = state.candles[idx];
    tooltip.classList.remove("hidden");
    tooltip.innerHTML =
      `<span>${fmtTime(c.timestamp)}</span>` +
      `<span>O: ${fmtPrice(c.open)}</span>` +
      `<span>H: ${fmtPrice(c.high)}</span>` +
      `<span>L: ${fmtPrice(c.low)}</span>` +
      `<span>C: ${fmtPrice(c.close)}</span>` +
      `<span>RSI: ${c.rsi}</span>`;
    drawPriceChart();
  });

  canvas.addEventListener("mouseleave", () => {
    state.hoverIdx = -1;
    tooltip.classList.add("hidden");
    drawPriceChart();
  });

  window.addEventListener("resize", drawPriceChart);
}

/* ---------- ML Trainer & Research Library ---------- */
async function loadMlStatus() {
  try {
    const res = await api("/api/ml/status");
    state.mlModel = res.model || null;
    state.references = res.references || [];
    renderMlPanel();
  } catch (err) {
    console.error("ML status error:", err);
  }
}

async function trainMlModel() {
  const btn = $("btnTrainMl");
  btn.disabled = true;
  btn.textContent = "Training ML Model…";
  try {
    const payload = {
      symbol: state.symbol,
      interval: state.interval,
      limit: Number($("mlLimit").value || 500),
      pt_mult: Number($("mlPt").value || 2.2),
      sl_mult: Number($("mlSl").value || 1.5),
      horizon: Number($("mlHorizon").value || 16),
    };
    const res = await api("/api/ml/train", { method: "POST", body: JSON.stringify(payload) });
    state.mlModel = res.model;
    renderMlPanel();
    await loadCandles();
    showToast(`Supernova Quant ML trained on ${res.model.symbol} (${res.model.samples} samples).`);
  } catch (err) {
    showToast(`Training error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Train Supernova ML Model";
  }
}

function renderMlPanel() {
  const m = state.mlModel;
  const grid = $("mlStatsGrid");
  const featEl = $("mlFeaturesList");
  const refEl = $("referencesList");

  if (state.references.length) {
    refEl.innerHTML = state.references
      .map((r) => {
        const titleHtml = r.url
          ? `<a href="${r.url}" target="_blank" rel="noopener noreferrer">${r.title} ↗</a>`
          : r.title;
        return `
          <div class="ref-item">
            <div class="ref-title">${titleHtml}</div>
            <div class="ref-applied">${r.applied}</div>
          </div>`;
      })
      .join("");
  }

  if (!m) {
    grid.innerHTML = `<div class="bt-stat"><div class="lbl">Model Status</div><div class="val">Not Trained</div></div>`;
    return;
  }

  const v = m.validation || {};
  $("mlMeta").textContent = `Trained on ${m.symbol} (${m.interval}) · ${m.samples} Triple-Barrier samples · Updated ${fmtTime(m.trainedAt)} UTC`;
  const retCls = Number(v.oosCumReturnPct || 0) >= 0 ? "pos" : "neg";
  grid.innerHTML = `
    <div class="bt-stat"><div class="lbl">OOS Accuracy</div><div class="val">${v.oosAccuracyPct}%</div></div>
    <div class="bt-stat"><div class="lbl">OOS Precision</div><div class="val">${v.oosPrecisionPct}%</div></div>
    <div class="bt-stat"><div class="lbl">OOS ROC-AUC</div><div class="val">${v.oosAuc}</div></div>
    <div class="bt-stat"><div class="lbl">OOS Cum Return</div><div class="val ${retCls}">${v.oosCumReturnPct >= 0 ? "+" : ""}${v.oosCumReturnPct}%</div></div>
    <div class="bt-stat"><div class="lbl">Permutation p-val</div><div class="val">${v.permutationPValue}</div></div>
    <div class="bt-stat"><div class="lbl">OOS Signals Taken</div><div class="val">${v.oosSignalsTaken} / ${v.oosSamples}</div></div>
  `;

  const feats = m.featureImportance || [];
  const maxAbs = Math.max(0.05, ...feats.map((f) => f.absWeight));
  featEl.innerHTML = feats
    .map((f) => {
      const pct = Math.min(100, (f.absWeight / maxAbs) * 100);
      const col = f.weight >= 0 ? "#2ebd85" : "#e05260";
      return `
        <div class="feat-row">
          <span>${f.feature}</span>
          <div class="feat-bar-bg"><div class="feat-bar-fill" style="width:${pct.toFixed(1)}%;background:${col}"></div></div>
          <span class="${f.weight >= 0 ? "pos" : "neg"}" style="text-align:right">${f.weight >= 0 ? "+" : ""}${f.weight.toFixed(3)}</span>
        </div>`;
    })
    .join("");
}

/* ---------- Live News & Macro Intelligence ---------- */
async function loadIntel(force = false) {
  try {
    const res = await api(force ? "/api/intel/refresh" : "/api/intel", { method: force ? "POST" : "GET" });
    renderIntel(res.intel);
    if (force) showToast("Live News, Fear & Greed, and Funding Rates refreshed.");
  } catch (err) {
    console.error("Intel error:", err);
  }
}

function renderIntel(intel) {
  if (!intel) return;
  const badge = $("intelBadge");
  if (badge) {
    badge.className = "badge badge-hold";
    const fng = intel.fearGreed ? intel.fearGreed.value : 50;
    badge.textContent = `INTEL: ${intel.regime} (${intel.compositeScore >= 0 ? "+" : ""}${intel.compositeScore}) · F&G ${fng}`;
  }

  const sumEl = $("intelSummary");
  if (sumEl) {
    sumEl.textContent = `${intel.guardrailNote} | Active Sources: ${(intel.sourcesActive || []).join(" · ")}`;
  }

  const grid = $("intelStatsGrid");
  if (grid) {
    const fng = intel.fearGreed || { value: 50, classification: "Neutral" };
    const scCls = intel.compositeScore >= 0 ? "pos" : "neg";
    grid.innerHTML = `
      <div class="bt-stat"><div class="lbl">Composite Sentiment</div><div class="val ${scCls}">${intel.compositeScore >= 0 ? "+" : ""}${intel.compositeScore} / 100</div></div>
      <div class="bt-stat"><div class="lbl">Market Regime</div><div class="val">${intel.regime}</div></div>
      <div class="bt-stat"><div class="lbl">Crypto Fear &amp; Greed</div><div class="val">${fng.value} (${fng.classification})</div></div>
      <div class="bt-stat"><div class="lbl">Avg Futures Funding</div><div class="val">${Number(intel.avgFundingPct || 0).toFixed(4)}%</div></div>
      <div class="bt-stat"><div class="lbl">Auto-Long Guardrail</div><div class="val ${intel.allowLong ? "pos" : "neg"}">${intel.allowLong ? "OPEN" : "PAUSED"}</div></div>
      <div class="bt-stat"><div class="lbl">Auto-Short Guardrail</div><div class="val ${intel.allowShort ? "pos" : "neg"}">${intel.allowShort ? "OPEN" : "PAUSED"}</div></div>
    `;
  }

  const list = $("intelHeadlines");
  if (list) {
    const items = intel.headlines || [];
    if (!items.length) {
      list.innerHTML = `<div class="empty-cell">No headlines fetched yet. Click Refresh Live News.</div>`;
    } else {
      list.innerHTML = items
        .map((h) => {
          const sCls = h.sentiment > 0 ? "pos" : h.sentiment < 0 ? "neg" : "muted";
          const tag = h.sentiment > 0 ? `+${h.sentiment}` : String(h.sentiment);
          return `
            <div class="ref-item">
              <div class="ref-title">
                <a href="${h.link || "#"}" target="_blank" rel="noopener noreferrer">${h.title} ↗</a>
              </div>
              <div class="ref-applied">${h.source} · ${h.published || "Live"} · Sentiment: <strong class="${sCls}">${tag}</strong></div>
            </div>`;
        })
        .join("");
    }
  }
}

async function runFortranPredictor(askAi) {
  const statusEl = $("f90Status");
  const reportEl = $("f90Report");
  const aiEl = $("f90AiOut");
  if (!reportEl) return;
  statusEl.textContent = askAi ? "Running Long/Short Calibration + Supernova AI..." : "Running Long/Short Calibration...";
  reportEl.textContent = "Computing OLS + Holt + ATR profit calibration on live candles...";
  if (askAi) aiEl.textContent = "Querying Supernova AI (127.0.0.1:8091)...";
  try {
    const res = await fetch("/api/fortran/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        symbol: state.symbol || "BTCUSDT",
        interval: state.interval || "15m",
        limit: 60,
        horizon: Number($("f90Horizon")?.value || 5),
        alpha: Number($("f90Alpha")?.value || 0.45),
        stake_usdt: Number($("f90Stake")?.value || 1000),
        ask_ai: Boolean(askAi),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction failed");
    reportEl.textContent = data.formattedReport || JSON.stringify(data, null, 2);
    statusEl.textContent = `${data.symbol} (${data.interval}) · WINNER: ${data.winner} · Long EV: $${data.long?.expectedProfitUsdt} | Short EV: $${data.short?.expectedProfitUsdt}`;
    if (askAi && data.aiAnalysis) aiEl.textContent = data.aiAnalysis;
  } catch (err) {
    reportEl.textContent = "Error: " + err.message;
    statusEl.textContent = "Failed";
  }
}

async function scanAllFortranMarkets(endpoint = "/api/fortran/scan-all", title = "ALL-MARKET FORTRAN 90 RANKING") {
  const statusEl = $("f90Status");
  const reportEl = $("f90Report");
  if (!reportEl) return;
  statusEl.textContent = "Scanning markets (Long vs Short EV)...";
  reportEl.textContent = "Running Fortran 90 + 10,000-Sim Monte Carlo across pairs...";
  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        interval: state.interval || "15m",
        limit: 60,
        horizon: Number($("f90Horizon")?.value || 5),
        alpha: Number($("f90Alpha")?.value || 0.45),
        stake_usdt: Number($("f90Stake")?.value || 1000),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Scan failed");
    const lines = [`=== ${title} (${data.interval}, Stake: $${data.stakeUsdt}) ===`];
    for (const m of (data.markets || [])) {
      lines.push(
        `${m.symbol.padEnd(10)} | WINNER: ${m.winner.padEnd(14)} | Long EV: ${m.longEvUsdt >= 0 ? "+" : ""}${m.longEvUsdt.toFixed(2)} (${m.longWinPct}%) | Short EV: ${m.shortEvUsdt >= 0 ? "+" : ""}${m.shortEvUsdt.toFixed(2)} (${m.shortWinPct}%) | R²=${m.r2}`
      );
    }
    reportEl.textContent = lines.join("\n");
    const top = data.markets?.[0];
    statusEl.textContent = top ? `Top Market: ${top.symbol} -> ${top.winner} (EV $${top.bestEvUsdt.toFixed(2)})` : "Scan complete";
  } catch (err) {
    reportEl.textContent = "Error: " + err.message;
    statusEl.textContent = "Scan failed";
  }
}

/* ---------- Boot ---------- */
async function boot() {
  bindEvents();
  $("btnF90Predict")?.addEventListener("click", () => runFortranPredictor(false));
  $("btnF90Scan")?.addEventListener("click", () => scanAllFortranMarkets("/api/fortran/scan-all", "CRYPTO FORTRAN 90 RANKING"));
  $("btnF90Forex")?.addEventListener("click", () => scanAllFortranMarkets("/api/fortran/scan-forex", "FOREX & GOLD FORTRAN 90 RANKING"));
  $("btnF90Ai")?.addEventListener("click", () => runFortranPredictor(true));
  await Promise.all([loadTickers(), loadCandles(), loadPaperState(), loadMlStatus(), loadIntel(false)]);
  setInterval(() => {
    loadTickers();
    loadPaperState();
  }, 12000);
  setInterval(loadCandles, 20000);
  setInterval(() => loadIntel(false), 180000);
}

boot();
