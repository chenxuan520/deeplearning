/* Transformer Grokking & Looped Transformer Interactive Microscope (Zero-CDN Canvas2D) */
(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var TWO_PI = Math.PI * 2;

  function prepCanvas(canvas) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(160, Math.floor(rect.width || 420));
    var h = Math.max(120, Math.floor(rect.height || 260));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function hsl(h, s, l, a) {
    return "hsla(" + Math.round(h) + "," + s + "%," + l + "%," + (a === undefined ? 1 : a) + ")";
  }

  // ==================== TAB ROUTING (supports #grokking / #loop) ====================
  function setActiveLab(name) {
    var target = name === "loop" ? "loop" : "grokking";
    document.querySelectorAll("[data-lab-tab]").forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-lab-tab") === target);
    });
    $("lab-grokking").classList.toggle("active", target === "grokking");
    $("lab-loop").classList.toggle("active", target === "loop");
    if (window.location.hash !== "#" + target) {
      try { history.replaceState(null, "", "#" + target); } catch (_) {}
    }
    // Redraw visible canvases cleanly after display switch
    setTimeout(function () {
      if (target === "grokking") renderGrokAll();
      else renderLoopAll();
    }, 20);
  }

  document.querySelectorAll("[data-lab-tab]").forEach(function (b) {
    b.addEventListener("click", function () {
      setActiveLab(b.getAttribute("data-lab-tab"));
    });
  });

  // ==================== LAB 1: GROKKING STATE & RENDERERS ====================
  var gkData = null;
  var gkState = {
    ctrlMode: false,
    snapIdx: 0,
    freqKey: null,
    playing: false,
    playTimer: null,
    a: 37,
    b: 89,
    enabledFreqs: {}, // frequency k -> bool for live circuit surgery
  };

  function curSnaps() {
    if (!gkData) return [];
    return gkState.ctrlMode ? gkData.snapshots_ctrl : gkData.snapshots_main;
  }

  function curCurves() {
    if (!gkData) return [];
    return gkState.ctrlMode ? gkData.curves_ctrl : gkData.curves_main;
  }

  function curSnap() {
    var arr = curSnaps();
    if (!arr.length) return null;
    var i = Math.max(0, Math.min(arr.length - 1, gkState.snapIdx));
    return arr[i];
  }

  function setupGrokUI() {
    var m = gkData.meta;
    $("metaBanner").textContent =
      "Colab " + m.gpu + " GPU 真实训练 · Grokking (" + m.params.toLocaleString() + " 参数) + Looped Transformer 实测";

    gkState.freqKey = String(m.top3_freqs[0]);
    var freqWrap = $("gkFreqBtns");
    freqWrap.innerHTML = "";
    m.top3_freqs.forEach(function (fk, i) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn" + (i === 0 ? " active" : "");
      btn.textContent = "主频 k=" + fk;
      btn.style.padding = "3px 8px";
      btn.style.fontSize = "11px";
      btn.addEventListener("click", function () {
        gkState.freqKey = String(fk);
        freqWrap.querySelectorAll("button").forEach(function (x) { x.classList.remove("active"); });
        btn.classList.add("active");
        drawGrokCircle();
      });
      freqWrap.appendChild(btn);
    });

    // Build ablation chips for top 8 key frequencies
    var ab = gkData.ablation;
    var chips = $("gkAblationChips");
    chips.innerHTML = "";
    ab.ablate_single.forEach(function (item) {
      gkState.enabledFreqs[item.removed_freq] = true;
      var chip = document.createElement("button");
      chip.type = "button";
      chip.className = "freq-chip";
      chip.dataset.fk = String(item.removed_freq);
      chip.title = "仅切除频率 k=" + item.removed_freq + " 后真实 PyTorch 测试准确率: " + (item.test_acc * 100).toFixed(1) + "%";
      chip.textContent = "k=" + item.removed_freq + " (" + (item.power_share * 100).toFixed(1) + "%)";
      chip.addEventListener("click", function () {
        var k = item.removed_freq;
        gkState.enabledFreqs[k] = !gkState.enabledFreqs[k];
        chip.classList.toggle("off", !gkState.enabledFreqs[k]);
        drawGrokPhasor();
      });
      chips.appendChild(chip);
    });

    // Exact GPU-verified ablation summary callout boxes
    $("gkAblationSummary").innerHTML =
      '<div class="ab-box">' +
      '  <b>✅ 只留前 6 根主频（删掉 90% 其余频谱）</b>' +
      '  <div class="ab-num c-mint">' + (ab.only_top6.test_acc * 100).toFixed(1) + '%</div>' +
      '  <div class="ab-sub">真实测试集（' + gkData.meta.n_test.toLocaleString() + ' 题）准确率依然满分！证明整个网络真正干活的就是这 6 根三角频率（test_loss=' + ab.only_top6.test_loss + '）。</div>' +
      '</div>' +
      '<div class="ab-box">' +
      '  <b>💥 只删这 6 根主频（保留 90% 其余频谱）</b>' +
      '  <div class="ab-num c-pink">' + (ab.remove_top6.test_acc * 100).toFixed(2) + '%</div>' +
      '  <div class="ab-sub">真实测试集瞬间崩回瞎猜水平（低于 1/113）！前 6 频率独占 <strong>' + (gkData.snapshots_main.reduce(function(m, x){ return Math.max(m, x.top6_frac || 0); }, 0) * 100).toFixed(1) + '%</strong> 频谱能量。</div>' +
      '</div>';

    // Default slider to converged Grokked state so first impression is stunning!
    jumpToMilestone("grok");
  }

  function jumpToMilestone(kind) {
    stopGrokPlay();
    var snaps = curSnaps();
    if (!snaps.length) return;
    var targetIdx = 0;
    if (kind === "init") {
      targetIdx = 0;
    } else if (kind === "memo") {
      // First snapshot where train_acc >= 0.99 and test_acc < 0.25
      for (var i = 0; i < snaps.length; i++) {
        if (snaps[i].train_acc >= 0.98 && snaps[i].test_acc < 0.25) { targetIdx = i; break; }
      }
      if (targetIdx === 0) targetIdx = Math.min(snaps.length - 1, 5);
    } else if (kind === "grok") {
      // Highest test_acc snapshot in main grok phase
      var best = -1;
      for (var j = 0; j < snaps.length; j++) {
        if (snaps[j].phase !== "ungrok" && snaps[j].test_acc >= best) {
          best = snaps[j].test_acc;
          targetIdx = j;
        }
      }
    } else if (kind === "ungrok") {
      if (gkState.ctrlMode) {
        gkState.ctrlMode = false;
        $("gkCtrlToggle").classList.remove("active");
        snaps = curSnaps();
      }
      targetIdx = snaps.length - 1;
    }
    gkState.snapIdx = targetIdx;
    syncGrokSliderBounds();
    renderGrokAll();
  }

  function syncGrokSliderBounds() {
    var snaps = curSnaps();
    var sl = $("gkSlider");
    sl.max = Math.max(0, snaps.length - 1);
    sl.value = Math.min(gkState.snapIdx, snaps.length - 1);
  }

  function stopGrokPlay() {
    gkState.playing = false;
    if (gkState.playTimer) { clearInterval(gkState.playTimer); gkState.playTimer = null; }
    $("gkPlayBtn").textContent = "▶ 自动播放完整相变";
  }

  function startGrokPlay() {
    var snaps = curSnaps();
    if (!snaps.length) return;
    if (gkState.snapIdx >= snaps.length - 1) gkState.snapIdx = 0;
    gkState.playing = true;
    $("gkPlayBtn").textContent = "⏸ 暂停播放";
    gkState.playTimer = setInterval(function () {
      var arr = curSnaps();
      if (gkState.snapIdx >= arr.length - 1) {
        stopGrokPlay();
        return;
      }
      gkState.snapIdx++;
      $("gkSlider").value = gkState.snapIdx;
      renderGrokAll();
    }, 240);
  }

  function updateGrokHeader() {
    var s = curSnap();
    if (!s) return;
    $("gkStepRead").textContent = "Step " + s.step.toLocaleString();
    $("gkTrAcc").textContent = (s.train_acc * 100).toFixed(1) + "%";
    $("gkTeAcc").textContent = (s.test_acc * 100).toFixed(1) + "%";
    $("gkL2").textContent = s.weight_l2.toFixed(1);
    $("gkF6").textContent = (s.top6_frac * 100).toFixed(1) + "%";
    $("gkModeTag").textContent = gkState.ctrlMode ? "对照组 λ=0 (无衰减)" : (s.phase === "ungrok" ? "砍题反顿悟 (λ=3.5)" : "AdamW (λ=1.2)");

    var box = $("gkPhaseBox");
    var html = "";
    var cls = "phase-box";
    if (gkState.ctrlMode) {
      cls += " memo";
      html = "<span><strong>🧪 对照组（关闭 Weight Decay, λ=0）：</strong>没有权重税收逼迫模型压缩，训练集虽早已 100%，但 113 个词嵌入永远是一团杂乱噪点，测试集卡死在 <strong>" + (s.test_acc * 100).toFixed(1) + "%</strong> 永不顿悟。</span>";
    } else if (s.phase === "ungrok") {
      cls += " ungrok";
      html = "<span><strong>💥 第四幕 · 反顿悟 (Ungrokking)：</strong>把训练集突然砍小到 6% 后，维持通用傅里叶电路的权重代价反而高于硬背少量题目——优化器亲手拆毁圆环，测试准确率跌至 <strong>" + (s.test_acc * 100).toFixed(1) + "%</strong>！</span>";
    } else if (s.step === 0 || s.train_acc < 0.70) {
      html = "<span><strong>🌀 第一幕 · 随机初始化：</strong>权重完全随机，113 个数字在嵌入空间里杂乱无章，频谱是平坦白噪声，训练与测试准确率都接近瞎猜（1/113 ≈ 0.9%）。</span>";
    } else if (s.test_acc < 0.25) {
      cls += " memo";
      html = "<span><strong>📚 第二幕 · 死记硬背平台期：</strong>训练集已冲到 <strong>" + (s.train_acc * 100).toFixed(1) + "%</strong>，测试集却只有 <strong>" + (s.test_acc * 100).toFixed(1) + "%</strong>！但注意看右上频谱与前 6 主频占比（<strong>" + (s.top6_frac * 100).toFixed(1) + "%</strong>）：泛化圆环电路正在地下悄悄发芽！</span>";
    } else if (s.test_acc < 0.95) {
      cls += " grok";
      html = "<span><strong>⚡ 第三幕 · 顿悟相变爆发中！</strong>泛化电路终于压倒笨重的死记硬背电路：测试准确率正在垂直飙升（<strong>" + (s.test_acc * 100).toFixed(1) + "%</strong>），词嵌入肉眼可见地向时钟圆环坍缩！</span>";
    } else {
      cls += " grok";
      html = "<span><strong>✨ 顿悟完成 · 权重清理态：</strong>测试集 <strong>" + (s.test_acc * 100).toFixed(1) + "%</strong>！笨重的背题记忆被权重衰减清理干净（L2 显著回落），113 个数字严丝合缝排在圆环上，前 6 主频独揽 <strong>" + (s.top6_frac * 100).toFixed(1) + "%</strong> 能量！</span>";
    }
    box.className = cls;
    box.innerHTML = html;

    var p = gkData.meta.p;
    var ans = (gkState.a + gkState.b) % p;
    $("gkAnsBadge").textContent = "(" + gkState.a + " + " + gkState.b + ") mod " + p + " = " + ans;
  }

  // Panel A: 2D Fourier Embedding Circle Collapse
  function drawGrokCircle() {
    var s = curSnap();
    if (!s) return;
    var cv = prepCanvas($("cvCircle"));
    var ctx = cv.ctx, w = cv.w, h = cv.h;
    ctx.clearRect(0, 0, w, h);

    var pts = s.circles[gkState.freqKey];
    if (!pts) return;
    var xs = pts[0], ys = pts[1];
    var p = xs.length;
    var cx = w * 0.5, cy = h * 0.5;
    var R = Math.min(w, h) * 0.39;

    // Reference unit circle & crosshairs (3Blue1Brown style)
    ctx.strokeStyle = "rgba(88, 213, 247, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, TWO_PI);
    ctx.moveTo(cx - R * 1.15, cy); ctx.lineTo(cx + R * 1.15, cy);
    ctx.moveTo(cx, cy - R * 1.15); ctx.lineTo(cx, cy + R * 1.15);
    ctx.stroke();

    // Draw sequential chords n -> (n + step_k) so a perfect circle lights up as a crisp ring!
    var fk = parseInt(gkState.freqKey, 10) || 1;
    // Find modular inverse of fk mod p so adjacent points on the k-circle are connected cleanly!
    var invK = 1;
    for (var m = 1; m < p; m++) {
      if ((m * fk) % p === 1) { invK = m; break; }
    }
    ctx.beginPath();
    for (var i = 0; i < p; i++) {
      var n1 = (i * invK) % p;
      var n2 = ((i + 1) * invK) % p;
      var x1 = cx + xs[n1] * R, y1 = cy - ys[n1] * R;
      var x2 = cx + xs[n2] * R, y2 = cy - ys[n2] * R;
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
    }
    var ringAlpha = 0.14 + 0.42 * s.test_acc;
    ctx.strokeStyle = "rgba(245, 200, 91, " + ringAlpha.toFixed(2) + ")";
    ctx.lineWidth = 1.0;
    ctx.stroke();

    // Draw all 113 token embedding points colored by circular phase
    var ans = (gkState.a + gkState.b) % p;
    for (var n = 0; n < p; n++) {
      var px = cx + xs[n] * R;
      var py = cy - ys[n] * R;
      var hue = ((n * fk) % p) / p * 360;
      ctx.fillStyle = hsl(hue, 82, 62, 0.88);
      ctx.beginPath();
      ctx.arc(px, py, 3.0, 0, TWO_PI);
      ctx.fill();
    }

    // Highlight selected a, b, and (a+b) mod p with glowing vectors!
    var specials = [
      { n: gkState.a, label: "a=" + gkState.a, col: "#58d5f7" },
      { n: gkState.b, label: "b=" + gkState.b, col: "#5ae4b8" },
      { n: ans, label: "a+b=" + ans, col: "#f5c85b" },
    ];
    specials.forEach(function (sp) {
      var px = cx + xs[sp.n] * R;
      var py = cy - ys[sp.n] * R;
      ctx.strokeStyle = sp.col;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(px, py);
      ctx.stroke();

      ctx.fillStyle = sp.col;
      ctx.beginPath();
      ctx.arc(px, py, 5.5, 0, TWO_PI);
      ctx.fill();
      ctx.strokeStyle = "#050912";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.font = "bold 11px ui-monospace, monospace";
      ctx.fillStyle = sp.col;
      ctx.textAlign = px >= cx ? "left" : "right";
      ctx.fillText(sp.label, px + (px >= cx ? 8 : -8), py + 4);
    });

    ctx.fillStyle = "rgba(147, 167, 198, 0.85)";
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText("频率 k=" + fk + " 嵌入投影平面 (cos, sin) · 113 个词元", 12, 18);
  }

  // Panel B: 1D Fourier Power Spectrum (56 frequencies)
  function drawGrokSpectrum() {
    var s = curSnap();
    if (!s) return;
    var cv = prepCanvas($("cvSpectrum"));
    var ctx = cv.ctx, w = cv.w, h = cv.h;
    ctx.clearRect(0, 0, w, h);

    var dp = s.diag_power;
    var ep = s.emb_power;
    var nF = dp.length - 1; // 1..56
    var padL = 38, padR = 14, padT = 24, padB = 28;
    var cw = w - padL - padR, ch = h - padT - padB;

    var maxV = 0.08;
    for (var i = 1; i <= nF; i++) {
      if (dp[i] > maxV) maxV = dp[i];
      if (ep[i] > maxV) maxV = ep[i];
    }
    maxV = Math.min(1.0, maxV * 1.12);

    // Horizontal grid
    ctx.strokeStyle = "rgba(110,152,214,0.14)";
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillStyle = "rgba(147,167,198,0.8)";
    ctx.textAlign = "right";
    for (var g = 0; g <= 3; g++) {
      var gy = padT + (g / 3) * ch;
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + cw, gy); ctx.stroke();
      ctx.fillText(Math.round(maxV * (1 - g / 3) * 100) + "%", padL - 5, gy + 3);
    }

    var bw = cw / nF;
    var topPeaks = [];
    for (var k = 1; k <= nF; k++) {
      var x = padL + (k - 1) * bw;
      // Embedding power (cyan translucent background bar)
      var eh = (ep[k] / maxV) * ch;
      ctx.fillStyle = "rgba(88, 213, 247, 0.32)";
      ctx.fillRect(x + 0.5, padT + ch - eh, Math.max(1.5, bw - 1), eh);

      // Logit 2D diagonal power (luminous gold bar)
      var dh = (dp[k] / maxV) * ch;
      var isHot = dp[k] > 0.04;
      ctx.fillStyle = isHot ? "#f5c85b" : "rgba(245, 200, 91, 0.5)";
      ctx.fillRect(x + 1.2, padT + ch - dh, Math.max(1.5, bw - 2.4), dh);

      if (isHot) {
        topPeaks.push({ k: k, v: dp[k], x: x + bw * 0.5, y: padT + ch - dh });
      }
    }

    // Label top glowing laser peaks
    topPeaks.sort(function (a, b) { return b.v - a.v; });
    ctx.textAlign = "center";
    ctx.font = "bold 10px ui-monospace, monospace";
    ctx.fillStyle = "#fff4cc";
    topPeaks.slice(0, 7).forEach(function (pk) {
      ctx.fillText("k=" + pk.k, pk.x, Math.max(14, pk.y - 5));
    });

    $("gkPeakInfo").textContent = topPeaks.length
      ? "主频: " + topPeaks.slice(0, 5).map(function (x) { return "k=" + x.k; }).join(", ")
      : "白噪声分布（尚未结晶）";

    // X-axis ticks
    ctx.fillStyle = "rgba(147,167,198,0.8)";
    ctx.font = "10px ui-monospace, monospace";
    [1, 10, 20, 30, 40, 50, 56].forEach(function (k) {
      var tx = padL + (k - 0.5) * bw;
      ctx.fillText(String(k), tx, h - 8);
    });
    ctx.textAlign = "left";
    ctx.fillText("频率 k (1..56)", padL, h - 8 < 0 ? 10 : padT - 8);
  }

  // Panel C: Full Training / Test / Weight L2 / Fourier Concentration Curve with Playhead
  function drawGrokCurve() {
    var curves = curCurves();
    var s = curSnap();
    if (!curves.length || !s) return;
    var cv = prepCanvas($("cvCurve"));
    var ctx = cv.ctx, w = cv.w, h = cv.h;
    ctx.clearRect(0, 0, w, h);

    var padL = 40, padR = 14, padT = 22, padB = 28;
    var cw = w - padL - padR, ch = h - padT - padB;
    var maxStep = curves[curves.length - 1].step || 1;
    var maxL2 = 1;
    for (var i = 0; i < curves.length; i++) {
      if (curves[i].weight_l2 > maxL2) maxL2 = curves[i].weight_l2;
    }

    var xOf = function (st) { return padL + (st / maxStep) * cw; };
    var yAcc = function (v) { return padT + ch * (1 - v); };

    // Highlight Ungrokking zone if in main run
    if (!gkState.ctrlMode && gkData.meta.ungrok_start_step < maxStep) {
      var ux = xOf(gkData.meta.ungrok_start_step);
      ctx.fillStyle = "rgba(255, 107, 139, 0.08)";
      ctx.fillRect(ux, padT, padL + cw - ux, ch);
      ctx.strokeStyle = "rgba(255, 107, 139, 0.45)";
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(ux, padT); ctx.lineTo(ux, padT + ch); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#ff8fa3";
      ctx.font = "10px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("砍题续训(反顿悟)", ux + 4, padT + 12);
    }

    // Grid
    ctx.strokeStyle = "rgba(110,152,214,0.14)";
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillStyle = "rgba(147,167,198,0.8)";
    ctx.textAlign = "right";
    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (v) {
      var y = yAcc(v);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + cw, y); ctx.stroke();
      ctx.fillText(Math.round(v * 100) + "%", padL - 5, y + 3);
    });

    function plotLine(getter, color, width, dash) {
      ctx.save();
      if (dash) ctx.setLineDash(dash);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      var started = false;
      for (var k = 0; k < curves.length; k++) {
        var val = getter(curves[k]);
        if (val === null || val === undefined) continue;
        var px = xOf(curves[k].step), py = yAcc(val);
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    plotLine(function (d) { return d.weight_l2 / maxL2; }, "#a78bfa", 1.5, [3, 3]);
    plotLine(function (d) { return d.top6_frac; }, "#58d5f7", 1.8, [5, 3]);
    plotLine(function (d) { return d.train_acc; }, "#5ae4b8", 2.0);
    plotLine(function (d) { return d.test_acc; }, "#f5c85b", 2.5);

    // Current step vertical playhead
    var curX = xOf(s.step);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(curX, padT);
    ctx.lineTo(curX, padT + ch);
    ctx.stroke();

    ctx.fillStyle = "#f5c85b";
    ctx.beginPath();
    ctx.arc(curX, yAcc(s.test_acc), 4.5, 0, TWO_PI);
    ctx.fill();

    // Legend row at top
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "left";
    var legs = [
      { t: "— 训练准确率", c: "#5ae4b8" },
      { t: "— 测试准确率", c: "#f5c85b" },
      { t: "--- 前6主频能量", c: "#58d5f7" },
      { t: "··· 权重L2(归一)", c: "#a78bfa" },
    ];
    var lx = padL;
    legs.forEach(function (lg) {
      ctx.fillStyle = lg.c;
      ctx.fillText(lg.t, lx, 14);
      lx += 96;
    });

    // X-axis labels
    ctx.fillStyle = "rgba(147,167,198,0.8)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "left"; ctx.fillText("0", padL, h - 8);
    ctx.textAlign = "center"; ctx.fillText(Math.round(maxStep * 0.5).toLocaleString() + " 步", padL + cw * 0.5, h - 8);
    ctx.textAlign = "right"; ctx.fillText(maxStep.toLocaleString(), padL + cw, h - 8);
  }

  // Panel D: Interactive Clock-Hand Phasor Adder + Live Frequency Ablation Wave
  function drawGrokPhasor() {
    var s = curSnap();
    if (!s || !gkData) return;
    var cv = prepCanvas($("cvPhasor"));
    var ctx = cv.ctx, w = cv.w, h = cv.h;
    ctx.clearRect(0, 0, w, h);

    var p = gkData.meta.p;
    var a = gkState.a, b = gkState.b, ans = (a + b) % p;
    var trig = s.trig_amp; // exact fitted cosine amplitudes for k=1..56 at current step!

    // Left 36%: Unit circle phasor addition for top enabled frequency
    var activeKeys = gkData.ablation.key_freqs.filter(function (k) { return gkState.enabledFreqs[k] !== false; });
    var showK = activeKeys.length ? activeKeys[0] : gkData.meta.top3_freqs[0];

    var cx = w * 0.17, cy = h * 0.52;
    var R = Math.min(w * 0.13, h * 0.37);
    ctx.strokeStyle = "rgba(88, 213, 247, 0.22)";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, TWO_PI); ctx.stroke();

    function drawHand(val, col, label, lenMult) {
      var ang = TWO_PI * showK * val / p;
      var x2 = cx + Math.cos(ang) * R * lenMult;
      var y2 = cy - Math.sin(ang) * R * lenMult;
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.0;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x2, y2); ctx.stroke();
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(x2, y2, 3.6, 0, TWO_PI); ctx.fill();
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = x2 >= cx ? "left" : "right";
      ctx.fillText(label, x2 + (x2 >= cx ? 5 : -5), y2 + 3);
    }
    drawHand(a, "#58d5f7", "θa", 0.78);
    drawHand(b, "#5ae4b8", "θb", 0.88);
    drawHand(ans, "#f5c85b", "θa+θb", 1.0);

    ctx.fillStyle = "rgba(147,167,198,0.85)";
    ctx.font = "10px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("频率 k=" + showK + " 指针旋转相加", cx, 14);

    // Right 62%: Reconstructed logit interference wave across all c = 0..112 using ENABLED frequencies!
    var rx = w * 0.36, rw = w * 0.61;
    var ry = 22, rh = h - 42;
    var scores = new Float64Array(p);
    var maxAbs = 0.2;
    var disabledSet = {};
    Object.keys(gkState.enabledFreqs).forEach(function (k) {
      if (!gkState.enabledFreqs[k]) disabledSet[parseInt(k, 10)] = true;
    });

    for (var c = 0; c < p; c++) {
      var sum = 0;
      for (var k = 1; k < trig.length; k++) {
        if (disabledSet[k]) continue;
        var amp = trig[k];
        if (Math.abs(amp) < 0.01) continue;
        sum += amp * Math.cos(TWO_PI * k * (a + b - c) / p);
      }
      scores[c] = sum;
      if (Math.abs(sum) > maxAbs) maxAbs = Math.abs(sum);
    }

    var bestC = 0;
    for (var c2 = 1; c2 < p; c2++) if (scores[c2] > scores[bestC]) bestC = c2;

    // Zero baseline
    var y0 = ry + rh * 0.62;
    ctx.strokeStyle = "rgba(110,152,214,0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(rx, y0); ctx.lineTo(rx + rw, y0); ctx.stroke();

    // Interference wave polyline
    ctx.strokeStyle = bestC === ans ? "#5ae4b8" : "#ff6b8b";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (var c3 = 0; c3 < p; c3++) {
      var px = rx + (c3 / (p - 1)) * rw;
      var py = y0 - (scores[c3] / maxAbs) * (rh * 0.56);
      if (c3 === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Mark true answer c = (a+b) mod 113 and predicted peak
    var ansX = rx + (ans / (p - 1)) * rw;
    var ansY = y0 - (scores[ans] / maxAbs) * (rh * 0.56);
    ctx.fillStyle = "#f5c85b";
    ctx.beginPath(); ctx.arc(ansX, ansY, 4.5, 0, TWO_PI); ctx.fill();

    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = bestC === ans ? "#5ae4b8" : "#ff6b8b";
    ctx.fillText(
      "三角波干涉输出峰值: c=" + bestC + (bestC === ans ? " ✓ 精准命中正确答案!" : " ✗ 失准 (正确答案=" + ans + ")"),
      rx, 14
    );
    ctx.fillStyle = "rgba(147,167,198,0.8)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText("c = 0", rx, h - 6);
    ctx.textAlign = "center";
    ctx.fillText("正确答案 c=" + ans, ansX, h - 6);
    ctx.textAlign = "right";
    ctx.fillText("c = 112", rx + rw, h - 6);
  }

  function renderGrokAll() {
    if (!gkData) return;
    updateGrokHeader();
    drawGrokCircle();
    drawGrokSpectrum();
    drawGrokCurve();
    drawGrokPhasor();
  }

  // Bind Grokking Controls
  $("gkSlider").addEventListener("input", function (e) {
    stopGrokPlay();
    gkState.snapIdx = parseInt(e.target.value, 10) || 0;
    renderGrokAll();
  });
  $("gkPlayBtn").addEventListener("click", function () {
    if (gkState.playing) stopGrokPlay();
    else startGrokPlay();
  });
  document.querySelectorAll("[data-gk-jump]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      jumpToMilestone(btn.getAttribute("data-gk-jump"));
    });
  });
  $("gkCtrlToggle").addEventListener("click", function () {
    stopGrokPlay();
    gkState.ctrlMode = !gkState.ctrlMode;
    $("gkCtrlToggle").classList.toggle("active", gkState.ctrlMode);
    var snaps = curSnaps();
    gkState.snapIdx = Math.min(gkState.snapIdx, snaps.length - 1);
    syncGrokSliderBounds();
    renderGrokAll();
  });
  $("gkInputA").addEventListener("input", function (e) {
    gkState.a = ((parseInt(e.target.value, 10) || 0) % 113 + 113) % 113;
    renderGrokAll();
  });
  $("gkInputB").addEventListener("input", function (e) {
    gkState.b = ((parseInt(e.target.value, 10) || 0) % 113 + 113) % 113;
    renderGrokAll();
  });
  $("gkRandPair").addEventListener("click", function () {
    gkState.a = Math.floor(Math.random() * 113);
    gkState.b = Math.floor(Math.random() * 113);
    $("gkInputA").value = gkState.a;
    $("gkInputB").value = gkState.b;
    renderGrokAll();
  });

  // Click anywhere on Training Curve canvas to jump directly to nearest snapshot!
  $("cvCurve").addEventListener("click", function (e) {
    var curves = curCurves();
    var snaps = curSnaps();
    if (!curves.length || !snaps.length) return;
    var rect = e.target.getBoundingClientRect();
    var frac = (e.clientX - rect.left - 40) / Math.max(1, rect.width - 54);
    var targetStep = Math.max(0, Math.min(1, frac)) * curves[curves.length - 1].step;
    var bestIdx = 0, bestDiff = Infinity;
    for (var i = 0; i < snaps.length; i++) {
      var d = Math.abs(snaps[i].step - targetStep);
      if (d < bestDiff) { bestDiff = d; bestIdx = i; }
    }
    stopGrokPlay();
    gkState.snapIdx = bestIdx;
    $("gkSlider").value = bestIdx;
    renderGrokAll();
  });

  // ==================== LAB 2: LOOPED TRANSFORMER STATE & RENDERERS ====================
  var lpData = null;
  var lpState = {
    exIdx: 0,
    loopK: 1,
    playing: false,
    playTimer: null,
  };

  function setupLoopUI() {
    var m = lpData.meta;
    var abh = lpData.acc_by_hop;
    $("lpKpiStrip").innerHTML =
      '<div class="kpi"><div class="k">1层普通 (1× 参数)</div><div class="v c-pink">' + (abh.std_1l[7] * 100).toFixed(1) + '%</div><div style="font-size:11px;color:var(--muted);">' + m.params.std_1l.toLocaleString() + ' 参数 · H=8 跳</div></div>' +
      '<div class="kpi"><div class="k">4层普通 (4× 参数)</div><div class="v c-cyan">' + (abh.std_4l[7] * 100).toFixed(1) + '%</div><div style="font-size:11px;color:var(--muted);">' + m.params.std_4l.toLocaleString() + ' 参数 · H=8 跳</div></div>' +
      '<div class="kpi"><div class="k">1层 Loop (仅 1× 参数!)</div><div class="v c-mint">' + (abh.loop_deep[7] * 100).toFixed(1) + '%</div><div style="font-size:11px;color:var(--muted);">' + m.params.loop_deep.toLocaleString() + ' 参数 · H=8 跳</div></div>' +
      '<div class="kpi"><div class="k">超深度外推 (H=12 跳!)</div><div class="v c-gold">' + (abh.loop_deep[11] * 100).toFixed(1) + '%</div><div style="font-size:11px;color:var(--muted);">训练只见过 H≤8 · 普通 4L 仅 ' + (abh.std_4l[11] * 100).toFixed(1) + '%</div></div>';

    var wrap = $("lpExBtns");
    wrap.innerHTML = "";
    lpData.examples.forEach(function (ex, idx) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "btn" + (idx === 0 ? " active" : "");
      b.style.padding = "4px 9px";
      b.textContent = "#" + ex.id;
      b.addEventListener("click", function () {
        lpState.exIdx = idx;
        wrap.querySelectorAll("button").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
        renderLoopAll();
      });
      wrap.appendChild(b);
    });

    lpState.loopK = 6;
    $("lpSlider").value = 6;
    renderLoopAll();
  }

  function stopLoopPlay() {
    lpState.playing = false;
    if (lpState.playTimer) { clearInterval(lpState.playTimer); lpState.playTimer = null; }
    $("lpPlayBtn").textContent = "▶ 逐圈慢放潜空间思考";
  }

  function startLoopPlay() {
    if (lpState.loopK >= 12) lpState.loopK = 1;
    lpState.playing = true;
    $("lpPlayBtn").textContent = "⏸ 暂停慢放";
    $("lpSlider").value = lpState.loopK;
    renderLoopAll();
    lpState.playTimer = setInterval(function () {
      if (lpState.loopK >= 12) { stopLoopPlay(); return; }
      lpState.loopK++;
      $("lpSlider").value = lpState.loopK;
      renderLoopAll();
    }, 620);
  }

  function drawLoopGraph() {
    var ex = lpData.examples[lpState.exIdx];
    var K = lpState.loopK;
    var probs = ex.probs_by_loop[K - 1];
    var N = ex.edges.length;
    var cv = prepCanvas($("cvGraph"));
    var ctx = cv.ctx, w = cv.w, h = cv.h;
    ctx.clearRect(0, 0, w, h);

    var cx = w * 0.5, cy = h * 0.51;
    var R = Math.min(w, h) * 0.39;
    var pos = [];
    for (var i = 0; i < N; i++) {
      var ang = -Math.PI * 0.5 + TWO_PI * i / N;
      pos.push([cx + Math.cos(ang) * R, cy + Math.sin(ang) * R]);
    }

    // Draw all 16 background graph edges faintly
    ctx.strokeStyle = "rgba(110, 152, 214, 0.18)";
    ctx.lineWidth = 1.1;
    for (var u = 0; u < N; u++) {
      var v = ex.edges[u];
      var p1 = pos[u], p2 = pos[v];
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.stroke();
    }

    // Highlight ground-truth trajectory up to hop K!
    for (var step = 0; step < K; step++) {
      var a = ex.chain[step], b = ex.chain[step + 1];
      var pa = pos[a], pb = pos[b];
      var isLast = step === K - 1;
      ctx.strokeStyle = isLast ? "#f5c85b" : "rgba(88, 213, 247, 0.65)";
      ctx.lineWidth = isLast ? 2.8 : 1.7;
      ctx.beginPath();
      ctx.moveTo(pa[0], pa[1]);
      ctx.lineTo(pb[0], pb[1]);
      ctx.stroke();

      // Arrowhead
      var dx = pb[0] - pa[0], dy = pb[1] - pa[1];
      var len = Math.hypot(dx, dy) || 1;
      var ux = dx / len, uy = dy / len;
      var tipX = pb[0] - ux * 17, tipY = pb[1] - uy * 17;
      ctx.fillStyle = isLast ? "#f5c85b" : "#58d5f7";
      ctx.beginPath();
      ctx.moveTo(tipX, tipY);
      ctx.lineTo(tipX - ux * 8 - uy * 4.5, tipY - uy * 8 + ux * 4.5);
      ctx.lineTo(tipX - ux * 8 + uy * 4.5, tipY - uy * 8 - ux * 4.5);
      ctx.closePath();
      ctx.fill();
    }

    // Draw nodes with glowing probability halo from Loop-1L's real hidden state!
    var targetNode = ex.chain[K];
    var predNode = 0;
    for (var j = 1; j < N; j++) if (probs[j] > probs[predNode]) predNode = j;

    for (var n = 0; n < N; n++) {
      var px = pos[n][0], py = pos[n][1];
      var pr = probs[n];
      if (pr > 0.02) {
        var gr = ctx.createRadialGradient(px, py, 6, px, py, 16 + pr * 28);
        gr.addColorStop(0, n === targetNode ? "rgba(90, 228, 184, " + (0.25 + pr * 0.65).toFixed(2) + ")" : "rgba(255, 107, 139, " + (0.2 + pr * 0.55).toFixed(2) + ")");
        gr.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = gr;
        ctx.beginPath();
        ctx.arc(px, py, 16 + pr * 28, 0, TWO_PI);
        ctx.fill();
      }

      ctx.fillStyle = n === ex.start ? "#13314a" : "#0b1426";
      ctx.beginPath(); ctx.arc(px, py, 13, 0, TWO_PI); ctx.fill();

      ctx.strokeStyle =
        n === targetNode ? "#f5c85b"
        : n === ex.start ? "#58d5f7"
        : pr > 0.15 ? "#5ae4b8"
        : "rgba(110,152,214,0.45)";
      ctx.lineWidth = n === targetNode ? 2.8 : 1.5;
      ctx.stroke();

      ctx.fillStyle = n === targetNode ? "#fff7db" : "#dce8f8";
      ctx.font = "bold 11.5px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(String(n), px, py + 4);
    }

    ctx.fillStyle = "rgba(147,167,198,0.85)";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("起点=" + ex.start + " · 第 " + K + " 跳真值=" + targetNode + " · Loop 预测=" + predNode + " (" + (probs[predNode] * 100).toFixed(1) + "%)", 12, 18);
  }

  function drawLoopProbsAndTable() {
    var ex = lpData.examples[lpState.exIdx];
    var K = lpState.loopK;
    var probs = ex.probs_by_loop[K - 1];
    var truth = ex.chain[K];
    var loopPred = 0;
    for (var i = 1; i < probs.length; i++) if (probs[i] > probs[loopPred]) loopPred = i;
    var std1Pred = ex.std1_preds[K - 1];
    var std4Pred = ex.std4_preds[K - 1];

    $("lpHopRead").textContent = "K = " + K + " 圈";
    var ood = $("lpOodTag");
    if (K > 8) {
      ood.textContent = "🚀 超深度外推区 (训练未见 H=" + K + ")";
      ood.className = "pill gold";
    } else {
      ood.textContent = "训练内深度 (H=" + K + " ≤ 8)";
      ood.className = "pill";
    }

    var pathStr = ex.chain.slice(0, K + 1).join("→");
    $("lpChainBadge").textContent = "真路径: " + (pathStr.length > 30 ? "…" + pathStr.slice(-26) : pathStr);

    var box = $("lpNarrative");
    box.className = "phase-box " + (loopPred === truth ? "grok" : "ungrok");
    box.innerHTML =
      "<span><strong>第 " + K + " 圈潜空间状态：</strong>沿箭头连跳 " + K + " 步应到达节点 <strong>#" + truth + "</strong>（" +
      ex.chain[K - 1] + " → " + truth + "）。1 层 Loop 模型给节点 #" + loopPred + " 打出 <strong>" + (probs[loopPred] * 100).toFixed(1) + "%</strong> 置信度" +
      (loopPred === truth ? " ✅ 精准命中！" : " ❌ 出现偏移。") +
      (K > 8 ? " <em>（注意：训练期从未见过超过 8 跳的题，这是纯零样本深度外推！）</em>" : "") +
      "</span>";

    function fmtPred(pred, ok) {
      return '<span style="font-weight:700;color:' + (ok ? "#5ae4b8" : "#ff6b8b") + '">节点 #' + pred + (ok ? " ✓ 正确" : " ✗ 错误") + "</span>";
    }
    $("lpVerdictTable").innerHTML =
      '<table class="compare-table">' +
      '<thead><tr><th>模型架构</th><th>参数规模</th><th>H=' + K + ' 跳预测</th></tr></thead>' +
      '<tbody>' +
      '<tr><td>1 层普通 Transformer</td><td>1× (' + lpData.meta.params.std_1l.toLocaleString() + ')</td><td>' + fmtPred(std1Pred, std1Pred === truth) + '</td></tr>' +
      '<tr><td>4 层普通 Transformer</td><td><strong>4×</strong> (' + lpData.meta.params.std_4l.toLocaleString() + ')</td><td>' + fmtPred(std4Pred, std4Pred === truth) + '</td></tr>' +
      '<tr><td><strong>1 层 Looped (循环 ' + K + ' 圈)</strong></td><td><strong>1×</strong> (' + lpData.meta.params.loop_deep.toLocaleString() + ')</td><td>' + fmtPred(loopPred, loopPred === truth) + ' (' + (probs[loopPred] * 100).toFixed(0) + '%)</td></tr>' +
      '</tbody></table>';

    // Draw 16-bar probability distribution
    var cv = prepCanvas($("cvProbs"));
    var ctx = cv.ctx, w = cv.w, h = cv.h;
    ctx.clearRect(0, 0, w, h);
    var padL = 32, padR = 10, padT = 14, padB = 22;
    var cw = w - padL - padR, ch = h - padT - padB;
    var bw = cw / probs.length;

    ctx.strokeStyle = "rgba(110,152,214,0.14)";
    ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL + cw, padT); ctx.moveTo(padL, padT + ch); ctx.lineTo(padL + cw, padT + ch); ctx.stroke();

    for (var n = 0; n < probs.length; n++) {
      var bh = probs[n] * ch;
      var x = padL + n * bw + 3;
      ctx.fillStyle = n === truth ? "#f5c85b" : (probs[n] > 0.15 ? "#ff6b8b" : "#58d5f7");
      ctx.fillRect(x, padT + ch - bh, Math.max(4, bw - 6), bh);
      ctx.fillStyle = n === truth ? "#f5c85b" : "rgba(147,167,198,0.85)";
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(String(n), x + (bw - 6) * 0.5, h - 6);
    }
    ctx.fillStyle = "rgba(147,167,198,0.75)";
    ctx.textAlign = "right";
    ctx.fillText("100%", padL - 4, padT + 4);
    ctx.fillText("0%", padL - 4, padT + ch + 3);
  }

  function drawLoopBenchCharts() {
    // Chart 3: Accuracy by Hop Depth H=1..12
    var abh = lpData.acc_by_hop;
    var cv1 = prepCanvas($("cvLoopAcc"));
    var ctx = cv1.ctx, w = cv1.w, h = cv1.h;
    ctx.clearRect(0, 0, w, h);
    var padL = 40, padR = 16, padT = 26, padB = 28;
    var cw = w - padL - padR, ch = h - padT - padB;
    var xH = function (hop) { return padL + ((hop - 1) / 11) * cw; };
    var yA = function (v) { return padT + ch * (1 - v); };

    // OOD zone shading (H = 9..12)
    var oodX = xH(8.5);
    ctx.fillStyle = "rgba(245, 200, 91, 0.08)";
    ctx.fillRect(oodX, padT, padL + cw - oodX, ch);
    ctx.strokeStyle = "rgba(245, 200, 91, 0.45)";
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(oodX, padT); ctx.lineTo(oodX, padT + ch); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#f5c85b";
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("超深度外推区 (训练未见)", oodX + 5, padT + 13);

    // Grid
    ctx.strokeStyle = "rgba(110,152,214,0.14)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillStyle = "rgba(147,167,198,0.8)";
    ctx.textAlign = "right";
    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (v) {
      var y = yA(v);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + cw, y); ctx.stroke();
      ctx.fillText(Math.round(v * 100) + "%", padL - 5, y + 3);
    });

    function lineSeries(arr, col, width) {
      ctx.strokeStyle = col; ctx.lineWidth = width;
      ctx.beginPath();
      arr.forEach(function (v, idx) {
        var x = xH(idx + 1), y = yA(v);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = col;
      arr.forEach(function (v, idx) {
        ctx.beginPath(); ctx.arc(xH(idx + 1), yA(v), 3.3, 0, TWO_PI); ctx.fill();
      });
    }
    lineSeries(abh.std_1l, "#ff6b8b", 2.0);
    lineSeries(abh.std_4l, "#58d5f7", 2.2);
    lineSeries(abh.loop_deep, "#5ae4b8", 2.8);

    // Current slider K marker
    ctx.strokeStyle = "rgba(255,255,255,0.65)";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(xH(lpState.loopK), padT); ctx.lineTo(xH(lpState.loopK), padT + ch); ctx.stroke();

    ctx.font = "10.5px sans-serif"; ctx.textAlign = "left";
    ctx.fillStyle = "#5ae4b8"; ctx.fillText("● 1层 Loop (1×参数)", padL, 14);
    ctx.fillStyle = "#58d5f7"; ctx.fillText("● 4层普通 (4×参数)", padL + 128, 14);
    ctx.fillStyle = "#ff6b8b"; ctx.fillText("● 1层普通 (1×参数)", padL + 252, 14);

    ctx.fillStyle = "rgba(147,167,198,0.8)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "center";
    for (var hop = 1; hop <= 12; hop++) ctx.fillText("H=" + hop, xH(hop), h - 8);

    // Chart 4: Over-looping diagnostic (Fixed-K=4 vs Deep-Supervised on H=4)
    var ov = lpData.overloop_h4;
    var tgtK = ov.target_hop || 4;
    var cv2 = prepCanvas($("cvOverloop"));
    var c2 = cv2.ctx, w2 = cv2.w, h2 = cv2.h;
    c2.clearRect(0, 0, w2, h2);
    var cw2 = w2 - padL - padR, ch2 = h2 - padT - padB;
    var xK = function (k) { return padL + ((k - 1) / 11) * cw2; };
    var y2 = function (v) { return padT + ch2 * (1 - v); };

    c2.strokeStyle = "rgba(110,152,214,0.14)";
    c2.font = "10px ui-monospace, monospace";
    c2.fillStyle = "rgba(147,167,198,0.8)";
    c2.textAlign = "right";
    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (v) {
      var y = y2(v);
      c2.beginPath(); c2.moveTo(padL, y); c2.lineTo(padL + cw2, y); c2.stroke();
      c2.fillText(Math.round(v * 100) + "%", padL - 5, y + 3);
    });

    // Vertical guide at K=4 (the exact 4-hop target!)
    c2.strokeStyle = "rgba(245, 200, 91, 0.45)";
    c2.setLineDash([4, 3]);
    c2.beginPath(); c2.moveTo(xK(tgtK), padT); c2.lineTo(xK(tgtK), padT + ch2); c2.stroke();
    c2.setLineDash([]);
    c2.fillStyle = "#f5c85b";
    c2.font = "10px sans-serif";
    c2.textAlign = "left";
    c2.fillText("目标深度 K=" + tgtK, xK(tgtK) + 4, padT + 12);

    function plot2(arr, col, width) {
      c2.strokeStyle = col; c2.lineWidth = width;
      c2.beginPath();
      arr.forEach(function (v, idx) {
        var x = xK(idx + 1), y = y2(v);
        if (idx === 0) c2.moveTo(x, y); else c2.lineTo(x, y);
      });
      c2.stroke();
      c2.fillStyle = col;
      arr.forEach(function (v, idx) {
        c2.beginPath(); c2.arc(xK(idx + 1), y2(v), 3.3, 0, TWO_PI); c2.fill();
      });
    }
    plot2(ov.loop_fixed_k4, "#ff6b8b", 2.3);
    plot2(ov.loop_deep, "#5ae4b8", 2.3);

    c2.font = "10.5px sans-serif"; c2.textAlign = "left";
    c2.fillStyle = "#ff6b8b"; c2.fillText("● 固定4圈训练 (只在终点监督)", padL, 14);
    c2.fillStyle = "#5ae4b8"; c2.fillText("● 每圈深监督 (精确单步迭代算子)", padL + 195, 14);

    c2.fillStyle = "rgba(147,167,198,0.8)";
    c2.font = "10px ui-monospace, monospace";
    c2.textAlign = "center";
    for (var k = 1; k <= 12; k++) c2.fillText("K=" + k, xK(k), h2 - 8);
  }

  function renderLoopAll() {
    if (!lpData) return;
    drawLoopGraph();
    drawLoopProbsAndTable();
    drawLoopBenchCharts();
  }

  $("lpSlider").addEventListener("input", function (e) {
    stopLoopPlay();
    lpState.loopK = parseInt(e.target.value, 10) || 1;
    renderLoopAll();
  });
  $("lpPlayBtn").addEventListener("click", function () {
    if (lpState.playing) stopLoopPlay();
    else startLoopPlay();
  });

  window.addEventListener("resize", function () {
    if ($("lab-grokking").classList.contains("active")) renderGrokAll();
    else renderLoopAll();
  });

  // ==================== BOOTSTRAP: LOAD BOTH GPU TRACES ====================
  Promise.all([
    fetch("assets/grokking-gpu-trace.json").then(function (r) { return r.json(); }),
    fetch("assets/loop-gpu-trace.json").then(function (r) { return r.json(); }),
  ]).then(function (res) {
    gkData = res[0];
    lpData = res[1];
    setupGrokUI();
    setupLoopUI();
    var hash = (window.location.hash || "").replace("#", "");
    setActiveLab(hash === "loop" ? "loop" : "grokking");
  }).catch(function (err) {
    $("gkPhaseBox").textContent = "加载 GPU 轨迹数据失败: " + err.message;
  });
})();
