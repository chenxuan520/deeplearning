/* Inline GPU Mechanistic Microscope Labs for dl-book (Chapter 20 & Chapter 30)
   Mounts cleanly into [data-lab="grokking-gpu-microscope"] and [data-lab="loop-gpu-theater"]
   using native book.css tokens and zero external dependencies. */
(function () {
  "use strict";

  var TWO_PI = Math.PI * 2;
  var COL_PRIMARY = "#6ac3ff";
  var COL_ACCENT = "#8ef0d1";
  var COL_WARN = "#ffcf72";
  var COL_DANGER = "#ff8fa3";
  var COL_VIOLET = "#8b7bff";
  var COL_DIM = "rgba(182, 197, 225, 0.78)";
  var COL_GRID = "rgba(149, 176, 227, 0.14)";

  function prepCanvas(canvas) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(220, Math.floor(rect.width || 340));
    var h = Math.max(140, Math.floor(rect.height || 240));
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

  /* =========================================================================
   * LAB 1 (Chapter 30): Real GPU 1-Layer Transformer Grokking Microscope
   * ========================================================================= */
  function initGrokkingGpuMicroscope(root) {
    root.innerHTML =
      '<div class="gpu-lab">' +
      '  <div class="gpu-lab__bar">' +
      '    <div class="gpu-lab__btns">' +
      '      <button type="button" class="button button--primary" data-gk="play">▶ 播放相变</button>' +
      '      <button type="button" class="button button--ghost" data-gk-jump="init">① 随机噪点</button>' +
      '      <button type="button" class="button button--ghost" data-gk-jump="memo">② 死记硬背期</button>' +
      '      <button type="button" class="button button--ghost is-active" data-gk-jump="grok">③ 顿悟圆环</button>' +
      '      <button type="button" class="button button--ghost" data-gk-jump="ungrok">④ 砍题反顿悟</button>' +
      '    </div>' +
      '    <div class="gpu-lab__btns">' +
      '      <button type="button" class="button button--ghost" data-gk="ctrl">对比: λ=0 无衰减</button>' +
      '    </div>' +
      '  </div>' +
      '  <div class="gpu-lab__slider-row">' +
      '    <span style="font-size:0.8rem;color:var(--text-dim);white-space:nowrap">训练步数</span>' +
      '    <input type="range" min="0" max="37" step="1" value="0" data-gk="slider" aria-label="Grokking 训练步数" />' +
      '    <span class="gpu-lab__badge" data-gk="step-read">Step 0</span>' +
      '  </div>' +
      '  <div class="gpu-lab__phase" data-gk="phase">正在加载 Colab GPU 真实训练轨迹...</div>' +
      '  <div class="gpu-lab__kpis">' +
      '    <div class="gpu-lab__kpi"><div class="gpu-lab__kpi-k">训练准确率 (42%)</div><div class="gpu-lab__kpi-v" style="color:var(--accent)" data-gk="tr-acc">-</div></div>' +
      '    <div class="gpu-lab__kpi"><div class="gpu-lab__kpi-k">测试准确率 (58%)</div><div class="gpu-lab__kpi-v" style="color:var(--warn)" data-gk="te-acc">-</div></div>' +
      '    <div class="gpu-lab__kpi"><div class="gpu-lab__kpi-k">全网权重 L2</div><div class="gpu-lab__kpi-v" style="color:var(--primary-strong)" data-gk="l2">-</div></div>' +
      '    <div class="gpu-lab__kpi"><div class="gpu-lab__kpi-k">前 6 主频能量占比</div><div class="gpu-lab__kpi-v" style="color:var(--primary)" data-gk="f6">-</div></div>' +
      '  </div>' +
      '  <div class="gpu-lab__grid">' +
      '    <div class="gpu-lab__card">' +
      '      <div class="gpu-lab__card-head">' +
      '        <span class="gpu-lab__card-title">① 词嵌入 2D 傅里叶圆环坍缩</span>' +
      '        <div class="gpu-lab__btns" data-gk="freq-btns"></div>' +
      '      </div>' +
      '      <p class="gpu-lab__card-note">113 个数字嵌入向量在收敛主频平面的 2D 投影，细线连接相邻相位点。背题期是乱麻，顿悟后自动坍缩成精密时钟圆环。</p>' +
      '      <canvas class="gpu-lab__canvas" data-gk="cv-circle"></canvas>' +
      '    </div>' +
      '    <div class="gpu-lab__card">' +
      '      <div class="gpu-lab__card-head">' +
      '        <span class="gpu-lab__card-title">② 56 维傅里叶频谱“激光坍缩”</span>' +
      '        <span style="font-size:0.76rem;color:var(--warn)" data-gk="peak-info">-</span>' +
      '      </div>' +
      '      <p class="gpu-lab__card-note">金色=输出 Logit 2D 频谱，青色=词嵌入频谱。顿悟后模型自发砍掉 90% 杂频，只留 6 根刺眼主频峰。</p>' +
      '      <canvas class="gpu-lab__canvas" data-gk="cv-spec"></canvas>' +
      '    </div>' +
      '  </div>' +
      '  <div class="gpu-lab__card">' +
      '    <div class="gpu-lab__card-head">' +
      '      <span class="gpu-lab__card-title">③ 准确率、权重 L2 与地下主频生长曲线（点击曲线任意位置可跳转）</span>' +
      '    </div>' +
      '    <p class="gpu-lab__card-note">注意青色虚线（前 6 主频能量占比）：在测试准确率还趴在 1% 的平台期里，泛化电路早已在地下悄然攀升。</p>' +
      '    <canvas class="gpu-lab__canvas gpu-lab__canvas--sm" style="height:205px" data-gk="cv-curve"></canvas>' +
      '  </div>' +
      '  <div class="gpu-lab__card">' +
      '    <div class="gpu-lab__card-head">' +
      '      <span class="gpu-lab__card-title">④ 时钟指针加法器 &amp; 真实电路手术刀（频率消融）</span>' +
      '      <span style="font-size:0.78rem;color:var(--accent)" data-gk="ans-badge">-</span>' +
      '    </div>' +
      '    <div class="gpu-lab__probe">' +
      '      <label>a = <input type="number" min="0" max="112" value="37" data-gk="in-a" /></label>' +
      '      <label>b = <input type="number" min="0" max="112" value="89" data-gk="in-b" /></label>' +
      '      <button type="button" class="button button--ghost" style="padding:0.28rem 0.65rem;font-size:0.8rem" data-gk="rand">随机换题</button>' +
      '      <span style="font-size:0.78rem;color:var(--text-dim)">点击下方芯片可切除对应主频，观察干涉波形是否失准：</span>' +
      '    </div>' +
      '    <canvas class="gpu-lab__canvas gpu-lab__canvas--sm" data-gk="cv-phasor"></canvas>' +
      '    <div class="gpu-lab__chips" data-gk="chips"></div>' +
      '    <div class="gpu-lab__ab" data-gk="ab-summary"></div>' +
      '  </div>' +
      '</div>';

    var q = function (sel) { return root.querySelector('[data-gk="' + sel + '"]'); };
    var data = null;
    var st = { ctrl: false, idx: 0, fk: null, playing: false, timer: null, a: 37, b: 89, on: {} };

    function snaps() { return !data ? [] : (st.ctrl ? data.snapshots_ctrl : data.snapshots_main); }
    function curves() { return !data ? [] : (st.ctrl ? data.curves_ctrl : data.curves_main); }
    function snap() { var a = snaps(); return a.length ? a[Math.max(0, Math.min(a.length - 1, st.idx))] : null; }

    function stopPlay() {
      st.playing = false;
      if (st.timer) { clearInterval(st.timer); st.timer = null; }
      q("play").textContent = "▶ 播放相变";
    }

    function startPlay() {
      var a = snaps();
      if (!a.length) return;
      if (st.idx >= a.length - 1) st.idx = 0;
      st.playing = true;
      q("play").textContent = "⏸ 暂停";
      st.timer = setInterval(function () {
        var arr = snaps();
        if (st.idx >= arr.length - 1) { stopPlay(); return; }
        st.idx++;
        q("slider").value = st.idx;
        renderAll();
      }, 240);
    }

    function jump(kind) {
      stopPlay();
      if (kind === "ungrok" && st.ctrl) {
        st.ctrl = false;
        q("ctrl").classList.remove("is-active");
      }
      var a = snaps();
      if (!a.length) return;
      var target = 0;
      if (kind === "init") target = 0;
      else if (kind === "memo") {
        for (var i = 0; i < a.length; i++) {
          if (a[i].train_acc >= 0.98 && a[i].test_acc < 0.25) { target = i; break; }
        }
        if (target === 0) target = Math.min(a.length - 1, 5);
      } else if (kind === "grok") {
        var best = -1;
        for (var j = 0; j < a.length; j++) {
          if (a[j].phase !== "ungrok" && a[j].test_acc >= best) { best = a[j].test_acc; target = j; }
        }
      } else if (kind === "ungrok") {
        target = a.length - 1;
      }
      st.idx = target;
      q("slider").max = Math.max(0, a.length - 1);
      q("slider").value = target;
      root.querySelectorAll("[data-gk-jump]").forEach(function (b) {
        b.classList.toggle("is-active", b.getAttribute("data-gk-jump") === kind);
      });
      renderAll();
    }

    function drawCircle() {
      var s = snap(); if (!s) return;
      var cv = prepCanvas(q("cv-circle"));
      var ctx = cv.ctx, w = cv.w, h = cv.h;
      ctx.clearRect(0, 0, w, h);
      var pts = s.circles[st.fk]; if (!pts) return;
      var xs = pts[0], ys = pts[1], p = xs.length;
      var cx = w * 0.5, cy = h * 0.5, R = Math.min(w, h) * 0.38;

      ctx.strokeStyle = COL_GRID; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(cx, cy, R, 0, TWO_PI);
      ctx.moveTo(cx - R * 1.12, cy); ctx.lineTo(cx + R * 1.12, cy);
      ctx.moveTo(cx, cy - R * 1.12); ctx.lineTo(cx, cy + R * 1.12);
      ctx.stroke();

      var fk = parseInt(st.fk, 10) || 1;
      var invK = 1;
      for (var m = 1; m < p; m++) if ((m * fk) % p === 1) { invK = m; break; }
      ctx.beginPath();
      for (var i = 0; i < p; i++) {
        var n1 = (i * invK) % p, n2 = ((i + 1) * invK) % p;
        ctx.moveTo(cx + xs[n1] * R, cy - ys[n1] * R);
        ctx.lineTo(cx + xs[n2] * R, cy - ys[n2] * R);
      }
      ctx.strokeStyle = "rgba(255, 207, 114, " + (0.14 + 0.42 * s.test_acc).toFixed(2) + ")";
      ctx.lineWidth = 1.0; ctx.stroke();

      for (var n = 0; n < p; n++) {
        ctx.fillStyle = hsl(((n * fk) % p) / p * 360, 82, 66, 0.88);
        ctx.beginPath(); ctx.arc(cx + xs[n] * R, cy - ys[n] * R, 2.7, 0, TWO_PI); ctx.fill();
      }

      var ans = (st.a + st.b) % p;
      [
        { n: st.a, l: "a=" + st.a, c: COL_PRIMARY },
        { n: st.b, l: "b=" + st.b, c: COL_ACCENT },
        { n: ans, l: "a+b=" + ans, c: COL_WARN },
      ].forEach(function (sp) {
        var px = cx + xs[sp.n] * R, py = cy - ys[sp.n] * R;
        ctx.strokeStyle = sp.c; ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(px, py); ctx.stroke();
        ctx.fillStyle = sp.c; ctx.beginPath(); ctx.arc(px, py, 4.8, 0, TWO_PI); ctx.fill();
        ctx.font = "bold 10.5px ui-monospace, monospace";
        ctx.textAlign = px >= cx ? "left" : "right";
        ctx.fillText(sp.l, px + (px >= cx ? 7 : -7), py + 3);
      });
    }

    function drawSpec() {
      var s = snap(); if (!s) return;
      var cv = prepCanvas(q("cv-spec"));
      var ctx = cv.ctx, w = cv.w, h = cv.h;
      ctx.clearRect(0, 0, w, h);
      var dp = s.diag_power, ep = s.emb_power, nF = dp.length - 1;
      var padL = 34, padR = 10, padT = 20, padB = 24;
      var cw = w - padL - padR, ch = h - padT - padB;
      var maxV = 0.08;
      for (var i = 1; i <= nF; i++) {
        if (dp[i] > maxV) maxV = dp[i];
        if (ep[i] > maxV) maxV = ep[i];
      }
      maxV = Math.min(1.0, maxV * 1.12);

      ctx.strokeStyle = COL_GRID; ctx.lineWidth = 1;
      ctx.font = "10px ui-monospace, monospace"; ctx.fillStyle = COL_DIM; ctx.textAlign = "right";
      for (var g = 0; g <= 3; g++) {
        var gy = padT + (g / 3) * ch;
        ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + cw, gy); ctx.stroke();
        ctx.fillText(Math.round(maxV * (1 - g / 3) * 100) + "%", padL - 4, gy + 3);
      }

      var bw = cw / nF, peaks = [];
      for (var k = 1; k <= nF; k++) {
        var x = padL + (k - 1) * bw;
        var eh = (ep[k] / maxV) * ch;
        ctx.fillStyle = "rgba(106, 195, 255, 0.32)";
        ctx.fillRect(x + 0.4, padT + ch - eh, Math.max(1.4, bw - 0.8), eh);

        var dh = (dp[k] / maxV) * ch;
        ctx.fillStyle = dp[k] > 0.04 ? COL_WARN : "rgba(255, 207, 114, 0.48)";
        ctx.fillRect(x + 1, padT + ch - dh, Math.max(1.4, bw - 2), dh);
        if (dp[k] > 0.04) peaks.push({ k: k, v: dp[k], x: x + bw * 0.5, y: padT + ch - dh });
      }
      peaks.sort(function (a, b) { return b.v - a.v; });
      ctx.textAlign = "center"; ctx.font = "bold 9.5px ui-monospace, monospace"; ctx.fillStyle = "#fff5d6";
      peaks.slice(0, 6).forEach(function (pk) { ctx.fillText("k=" + pk.k, pk.x, Math.max(12, pk.y - 4)); });
      q("peak-info").textContent = peaks.length ? "主频: " + peaks.slice(0, 5).map(function (x) { return x.k; }).join(",") : "平坦白噪声";

      ctx.fillStyle = COL_DIM; ctx.font = "10px ui-monospace, monospace";
      [1, 15, 30, 45, 56].forEach(function (k) { ctx.fillText(String(k), padL + (k - 0.5) * bw, h - 7); });
    }

    function drawCurve() {
      var cs = curves(), s = snap(); if (!cs.length || !s) return;
      var cv = prepCanvas(q("cv-curve"));
      var ctx = cv.ctx, w = cv.w, h = cv.h;
      ctx.clearRect(0, 0, w, h);
      var padL = 36, padR = 12, padT = 22, padB = 24;
      var cw = w - padL - padR, ch = h - padT - padB;
      var maxStep = cs[cs.length - 1].step || 1, maxL2 = 1;
      for (var i = 0; i < cs.length; i++) if (cs[i].weight_l2 > maxL2) maxL2 = cs[i].weight_l2;
      var xOf = function (t) { return padL + (t / maxStep) * cw; };
      var yOf = function (v) { return padT + ch * (1 - v); };

      if (!st.ctrl && data.meta.ungrok_start_step < maxStep) {
        var ux = xOf(data.meta.ungrok_start_step);
        ctx.fillStyle = "rgba(255, 143, 163, 0.08)";
        ctx.fillRect(ux, padT, padL + cw - ux, ch);
        ctx.strokeStyle = "rgba(255, 143, 163, 0.5)"; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(ux, padT); ctx.lineTo(ux, padT + ch); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = COL_DANGER; ctx.font = "10px sans-serif"; ctx.textAlign = "left";
        ctx.fillText("砍题反顿悟", ux + 4, padT + 12);
      }

      ctx.strokeStyle = COL_GRID; ctx.font = "10px ui-monospace, monospace"; ctx.fillStyle = COL_DIM; ctx.textAlign = "right";
      [0, 0.5, 1].forEach(function (v) {
        var y = yOf(v); ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + cw, y); ctx.stroke();
        ctx.fillText(Math.round(v * 100) + "%", padL - 4, y + 3);
      });

      function line(fn, col, lw, dash) {
        ctx.save(); if (dash) ctx.setLineDash(dash);
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath();
        var started = false;
        for (var k = 0; k < cs.length; k++) {
          var v = fn(cs[k]); if (v === null || v === undefined) continue;
          if (!started) { ctx.moveTo(xOf(cs[k].step), yOf(v)); started = true; }
          else ctx.lineTo(xOf(cs[k].step), yOf(v));
        }
        ctx.stroke(); ctx.restore();
      }
      line(function (d) { return d.weight_l2 / maxL2; }, COL_VIOLET, 1.4, [3, 3]);
      line(function (d) { return d.top6_frac; }, COL_PRIMARY, 1.7, [5, 3]);
      line(function (d) { return d.train_acc; }, COL_ACCENT, 1.9);
      line(function (d) { return d.test_acc; }, COL_WARN, 2.3);

      var cx = xOf(s.step);
      ctx.strokeStyle = "rgba(255,255,255,0.85)"; ctx.lineWidth = 1.3;
      ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ch); ctx.stroke();
      ctx.fillStyle = COL_WARN; ctx.beginPath(); ctx.arc(cx, yOf(s.test_acc), 4, 0, TWO_PI); ctx.fill();

      ctx.font = "10px sans-serif"; ctx.textAlign = "left";
      ctx.fillStyle = COL_ACCENT; ctx.fillText("— 训练", padL, 13);
      ctx.fillStyle = COL_WARN; ctx.fillText("— 测试", padL + 48, 13);
      ctx.fillStyle = COL_PRIMARY; ctx.fillText("--- 前6主频能量", padL + 98, 13);
      ctx.fillStyle = COL_VIOLET; ctx.fillText("··· 权重L2", padL + 188, 13);

      ctx.fillStyle = COL_DIM; ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "left"; ctx.fillText("0", padL, h - 7);
      ctx.textAlign = "center"; ctx.fillText(Math.round(maxStep / 2).toLocaleString(), padL + cw * 0.5, h - 7);
      ctx.textAlign = "right"; ctx.fillText(maxStep.toLocaleString() + " 步", padL + cw, h - 7);
    }

    function drawPhasor() {
      var s = snap(); if (!s || !data) return;
      var cv = prepCanvas(q("cv-phasor"));
      var ctx = cv.ctx, w = cv.w, h = cv.h;
      ctx.clearRect(0, 0, w, h);
      var p = data.meta.p, a = st.a, b = st.b, ans = (a + b) % p, trig = s.trig_amp;
      q("ans-badge").textContent = "(" + a + " + " + b + ") mod " + p + " = " + ans;

      var activeKeys = data.ablation.key_freqs.filter(function (k) { return st.on[k] !== false; });
      var showK = activeKeys.length ? activeKeys[0] : data.meta.top3_freqs[0];

      var cx = w * 0.16, cy = h * 0.53, R = Math.min(w * 0.12, h * 0.36);
      ctx.strokeStyle = "rgba(106, 195, 255, 0.25)"; ctx.lineWidth = 1.1;
      ctx.beginPath(); ctx.arc(cx, cy, R, 0, TWO_PI); ctx.stroke();

      function hand(val, col, lbl, mult) {
        var ang = TWO_PI * showK * val / p;
        var x2 = cx + Math.cos(ang) * R * mult, y2 = cy - Math.sin(ang) * R * mult;
        ctx.strokeStyle = col; ctx.lineWidth = 1.9;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x2, y2); ctx.stroke();
        ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x2, y2, 3.2, 0, TWO_PI); ctx.fill();
        ctx.font = "9.5px ui-monospace, monospace"; ctx.textAlign = x2 >= cx ? "left" : "right";
        ctx.fillText(lbl, x2 + (x2 >= cx ? 4 : -4), y2 + 3);
      }
      hand(a, COL_PRIMARY, "θa", 0.78);
      hand(b, COL_ACCENT, "θb", 0.88);
      hand(ans, COL_WARN, "θa+θb", 1.0);
      ctx.fillStyle = COL_DIM; ctx.font = "10px sans-serif"; ctx.textAlign = "center";
      ctx.fillText("主频 k=" + showK + " 指针旋转", cx, 13);

      var rx = w * 0.35, rw = w * 0.62, ry = 22, rh = h - 40;
      var scores = new Float64Array(p), maxAbs = 0.2;
      for (var c = 0; c < p; c++) {
        var sum = 0;
        for (var k = 1; k < trig.length; k++) {
          if (st.on[k] === false) continue;
          if (Math.abs(trig[k]) < 0.01) continue;
          sum += trig[k] * Math.cos(TWO_PI * k * (a + b - c) / p);
        }
        scores[c] = sum;
        if (Math.abs(sum) > maxAbs) maxAbs = Math.abs(sum);
      }
      var bestC = 0;
      for (var c2 = 1; c2 < p; c2++) if (scores[c2] > scores[bestC]) bestC = c2;

      var y0 = ry + rh * 0.62;
      ctx.strokeStyle = COL_GRID; ctx.beginPath(); ctx.moveTo(rx, y0); ctx.lineTo(rx + rw, y0); ctx.stroke();
      ctx.strokeStyle = bestC === ans ? COL_ACCENT : COL_DANGER; ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (var c3 = 0; c3 < p; c3++) {
        var px = rx + (c3 / (p - 1)) * rw, py = y0 - (scores[c3] / maxAbs) * (rh * 0.56);
        if (c3 === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      var ax = rx + (ans / (p - 1)) * rw, ay = y0 - (scores[ans] / maxAbs) * (rh * 0.56);
      ctx.fillStyle = COL_WARN; ctx.beginPath(); ctx.arc(ax, ay, 4.2, 0, TWO_PI); ctx.fill();
      ctx.font = "10.5px sans-serif"; ctx.textAlign = "left";
      ctx.fillStyle = bestC === ans ? COL_ACCENT : COL_DANGER;
      ctx.fillText("干涉输出峰值 c=" + bestC + (bestC === ans ? " ✓ 精准命中" : " ✗ 失准 (真值=" + ans + ")"), rx, 13);
      ctx.fillStyle = COL_DIM; ctx.font = "9.5px ui-monospace, monospace";
      ctx.fillText("0", rx, h - 6);
      ctx.textAlign = "center"; ctx.fillText("真值 c=" + ans, ax, h - 6);
      ctx.textAlign = "right"; ctx.fillText("112", rx + rw, h - 6);
    }

    function renderAll() {
      var s = snap(); if (!s) return;
      q("step-read").textContent = "Step " + s.step.toLocaleString();
      q("tr-acc").textContent = (s.train_acc * 100).toFixed(1) + "%";
      q("te-acc").textContent = (s.test_acc * 100).toFixed(1) + "%";
      q("l2").textContent = s.weight_l2.toFixed(1);
      q("f6").textContent = (s.top6_frac * 100).toFixed(1) + "%";

      var box = q("phase"), cls = "gpu-lab__phase", txt = "";
      if (st.ctrl) {
        cls += " is-memo";
        txt = "<span><strong>对照组 (λ = 0)：</strong>关闭权重衰减后，训练集虽早已 100%，但 113 个数字永远是随机噪点，测试集卡死在 <strong>" + (s.test_acc * 100).toFixed(1) + "%</strong> 永不顿悟。</span>";
      } else if (s.phase === "ungrok") {
        cls += " is-ungrok";
        txt = "<span><strong>④ 砍题反顿悟：</strong>训练集砍至 6%（766 题）并加大衰减后，维持圆环电路比硬背更贵，优化器主动拆掉部分周期结构，测试准确率跌至 <strong>" + (s.test_acc * 100).toFixed(1) + "%</strong>。</span>";
      } else if (s.step === 0 || s.train_acc < 0.7) {
        txt = "<span><strong>① 随机初始化：</strong>权重完全随机，嵌入点杂乱无章，频谱呈白噪声，训练与测试准确率都约等于瞎猜（1/113）。</span>";
      } else if (s.test_acc < 0.25) {
        cls += " is-memo";
        txt = "<span><strong>② 死记硬背平台期：</strong>训练集已 <strong>" + (s.train_acc * 100).toFixed(1) + "%</strong>、测试集仅 <strong>" + (s.test_acc * 100).toFixed(1) + "%</strong>；但前 6 主频占比已暗中爬到 <strong>" + (s.top6_frac * 100).toFixed(1) + "%</strong>，圆环正在地下形成。</span>";
      } else if (s.test_acc < 0.95) {
        cls += " is-grok";
        txt = "<span><strong>③ 顿悟相变瞬间：</strong>泛化电路接管预测，测试准确率正在垂直起飞（<strong>" + (s.test_acc * 100).toFixed(1) + "%</strong>），113 个嵌入点肉眼可见地向时钟圆环坍缩！</span>";
      } else {
        cls += " is-grok";
        txt = "<span><strong>③ 顿悟完成 · 权重清理态：</strong>测试集 <strong>" + (s.test_acc * 100).toFixed(1) + "%</strong>！背题记忆被清理（L2 回落至 " + s.weight_l2.toFixed(1) + "），前 6 根傅里叶主频独占 <strong>" + (s.top6_frac * 100).toFixed(1) + "%</strong> 能量。</span>";
      }
      box.className = cls; box.innerHTML = txt;
      drawCircle(); drawSpec(); drawCurve(); drawPhasor();
    }

    q("slider").addEventListener("input", function (e) { stopPlay(); st.idx = parseInt(e.target.value, 10) || 0; renderAll(); });
    q("play").addEventListener("click", function () { if (st.playing) stopPlay(); else startPlay(); });
    root.querySelectorAll("[data-gk-jump]").forEach(function (b) {
      b.addEventListener("click", function () { jump(b.getAttribute("data-gk-jump")); });
    });
    q("ctrl").addEventListener("click", function () {
      stopPlay(); st.ctrl = !st.ctrl; q("ctrl").classList.toggle("is-active", st.ctrl);
      var a = snaps(); st.idx = Math.min(st.idx, a.length - 1);
      q("slider").max = Math.max(0, a.length - 1); q("slider").value = st.idx;
      renderAll();
    });
    q("in-a").addEventListener("input", function (e) { st.a = ((parseInt(e.target.value, 10) || 0) % 113 + 113) % 113; renderAll(); });
    q("in-b").addEventListener("input", function (e) { st.b = ((parseInt(e.target.value, 10) || 0) % 113 + 113) % 113; renderAll(); });
    q("rand").addEventListener("click", function () {
      st.a = Math.floor(Math.random() * 113); st.b = Math.floor(Math.random() * 113);
      q("in-a").value = st.a; q("in-b").value = st.b; renderAll();
    });
    q("cv-curve").addEventListener("click", function (e) {
      var cs = curves(), a = snaps(); if (!cs.length || !a.length) return;
      var r = e.target.getBoundingClientRect();
      var frac = (e.clientX - r.left - 36) / Math.max(1, r.width - 48);
      var tStep = Math.max(0, Math.min(1, frac)) * cs[cs.length - 1].step;
      var best = 0, bd = Infinity;
      for (var i = 0; i < a.length; i++) { var d = Math.abs(a[i].step - tStep); if (d < bd) { bd = d; best = i; } }
      stopPlay(); st.idx = best; q("slider").value = best; renderAll();
    });

    fetch("assets/grokking-gpu-trace.json").then(function (r) { return r.json(); }).then(function (d) {
      data = d;
      st.fk = String(d.meta.top3_freqs[0]);
      var fb = q("freq-btns");
      d.meta.top3_freqs.forEach(function (fk, idx) {
        var b = document.createElement("button");
        b.type = "button"; b.className = "button button--ghost" + (idx === 0 ? " is-active" : "");
        b.style.padding = "0.18rem 0.48rem"; b.style.fontSize = "0.75rem";
        b.textContent = "k=" + fk;
        b.addEventListener("click", function () {
          st.fk = String(fk);
          fb.querySelectorAll("button").forEach(function (x) { x.classList.remove("is-active"); });
          b.classList.add("is-active"); drawCircle();
        });
        fb.appendChild(b);
      });
      var ab = d.ablation, ch = q("chips");
      ab.ablate_single.forEach(function (item) {
        st.on[item.removed_freq] = true;
        var c = document.createElement("button");
        c.type = "button"; c.className = "gpu-lab__chip";
        c.textContent = "k=" + item.removed_freq + " (" + (item.power_share * 100).toFixed(1) + "%)";
        c.addEventListener("click", function () {
          st.on[item.removed_freq] = !st.on[item.removed_freq];
          c.classList.toggle("is-off", !st.on[item.removed_freq]);
          drawPhasor();
        });
        ch.appendChild(c);
      });
      var peakF6 = d.snapshots_main.reduce(function (m, x) { return Math.max(m, x.top6_frac || 0); }, 0);
      q("ab-summary").innerHTML =
        '<div class="gpu-lab__ab-box"><strong>只留前 6 主频（切除 90% 其余频谱）</strong>' +
        '<div class="gpu-lab__ab-num" style="color:var(--accent)">' + (ab.only_top6.test_acc * 100).toFixed(1) + '%</div>' +
        '真实 ' + d.meta.n_test.toLocaleString() + ' 道测试题依然满分（loss ' + ab.only_top6.test_loss + '），前 6 频独占 ' + (peakF6 * 100).toFixed(1) + '% 能量。</div>' +
        '<div class="gpu-lab__ab-box"><strong>只删这 6 根主频（保留 90% 其余频谱）</strong>' +
        '<div class="gpu-lab__ab-num" style="color:var(--danger)">' + (ab.remove_top6.test_acc * 100).toFixed(2) + '%</div>' +
        '真实测试集瞬间崩回瞎猜水平（低于 1/113，loss 飙至 ' + ab.remove_top6.test_loss + '）。</div>';
      jump("grok");
      window.addEventListener("resize", renderAll);
    }).catch(function (err) {
      q("phase").textContent = "加载 GPU 轨迹失败: " + err.message;
    });
  }

  /* =========================================================================
   * LAB 2 (Chapter 20): Real GPU Looped Transformer Multi-Hop Theater
   * ========================================================================= */
  function initLoopGpuTheater(root) {
    root.innerHTML =
      '<div class="gpu-lab">' +
      '  <div class="gpu-lab__kpis" data-lp="kpis"></div>' +
      '  <div class="gpu-lab__bar">' +
      '    <div class="gpu-lab__btns">' +
      '      <button type="button" class="button button--primary" data-lp="play">▶ 逐圈慢放思考</button>' +
      '      <span style="font-size:0.8rem;color:var(--text-dim);margin-left:0.2rem">测试图:</span>' +
      '      <span class="gpu-lab__btns" data-lp="ex-btns"></span>' +
      '    </div>' +
      '    <span class="gpu-lab__badge" data-lp="ood-tag">训练内深度</span>' +
      '  </div>' +
      '  <div class="gpu-lab__slider-row">' +
      '    <span style="font-size:0.8rem;color:var(--text-dim);white-space:nowrap">循环圈数 K</span>' +
      '    <input type="range" min="1" max="12" step="1" value="6" data-lp="slider" aria-label="Looped Transformer 循环圈数" />' +
      '    <span class="gpu-lab__badge" data-lp="hop-read">K = 6 圈</span>' +
      '  </div>' +
      '  <div class="gpu-lab__phase" data-lp="narr">正在加载 Colab GPU Looped Transformer 实测数据...</div>' +
      '  <div class="gpu-lab__grid">' +
      '    <div class="gpu-lab__card">' +
      '      <div class="gpu-lab__card-head">' +
      '        <span class="gpu-lab__card-title">① 潜空间逐圈跳步剧场（零 CoT 隐式推理）</span>' +
      '      </div>' +
      '      <p class="gpu-lab__card-note">青圈=起点，金框=第 K 跳真值；节点发出的青绿光晕大小=1 层 Loop 模型第 K 圈隐藏状态的真实 Softmax 概率。</p>' +
      '      <canvas class="gpu-lab__canvas gpu-lab__canvas--tall" data-lp="cv-graph"></canvas>' +
      '    </div>' +
      '    <div class="gpu-lab__card">' +
      '      <div class="gpu-lab__card-head">' +
      '        <span class="gpu-lab__card-title">② 同题模型判决 &amp; 16 节点概率分布</span>' +
      '      </div>' +
      '      <div data-lp="verdict"></div>' +
      '      <p class="gpu-lab__card-note" style="margin-top:0.55rem">1 层 Loop 在第 K 圈对 16 个节点的真实概率分布（金色柱=正确答案）：</p>' +
      '      <canvas class="gpu-lab__canvas gpu-lab__canvas--sm" data-lp="cv-probs"></canvas>' +
      '    </div>' +
      '  </div>' +
      '  <div class="gpu-lab__grid">' +
      '    <div class="gpu-lab__card">' +
      '      <div class="gpu-lab__card-head"><span class="gpu-lab__card-title">③ 推理深度墙与超深度外推 (H=1..12)</span></div>' +
      '      <p class="gpu-lab__card-note">1,024 张未知测试图。H=9..12 训练期从未见过：4 层普通模型（3.4× 参数）直接撞墙，1 层 Loop（1× 参数）全线 100% 外推。</p>' +
      '      <canvas class="gpu-lab__canvas" data-lp="cv-acc"></canvas>' +
      '    </div>' +
      '    <div class="gpu-lab__card">' +
      '      <div class="gpu-lab__card-head"><span class="gpu-lab__card-title">④ 固定圈数“超圈掉点” vs 深监督单步算子</span></div>' +
      '      <p class="gpu-lab__card-note">固定评估 H=4 目标：只监督终点 K=4 的红线在超圈 (K=6..12) 后漂移掉点 (100%→75.5%)；每圈深监督的青线第 4 圈 100% 命中后精准继续步进。</p>' +
      '      <canvas class="gpu-lab__canvas" data-lp="cv-over"></canvas>' +
      '    </div>' +
      '  </div>' +
      '</div>';

    var q = function (sel) { return root.querySelector('[data-lp="' + sel + '"]'); };
    var data = null;
    var st = { exIdx: 0, K: 6, playing: false, timer: null };

    function stopPlay() {
      st.playing = false;
      if (st.timer) { clearInterval(st.timer); st.timer = null; }
      q("play").textContent = "▶ 逐圈慢放思考";
    }

    function startPlay() {
      if (st.K >= 12) st.K = 1;
      st.playing = true;
      q("play").textContent = "⏸ 暂停";
      q("slider").value = st.K;
      renderAll();
      st.timer = setInterval(function () {
        if (st.K >= 12) { stopPlay(); return; }
        st.K++; q("slider").value = st.K; renderAll();
      }, 620);
    }

    function drawGraph() {
      var ex = data.examples[st.exIdx], K = st.K, probs = ex.probs_by_loop[K - 1], N = ex.edges.length;
      var cv = prepCanvas(q("cv-graph")), ctx = cv.ctx, w = cv.w, h = cv.h;
      ctx.clearRect(0, 0, w, h);
      var cx = w * 0.5, cy = h * 0.52, R = Math.min(w, h) * 0.38;
      var pos = [];
      for (var i = 0; i < N; i++) {
        var ang = -Math.PI * 0.5 + TWO_PI * i / N;
        pos.push([cx + Math.cos(ang) * R, cy + Math.sin(ang) * R]);
      }

      ctx.strokeStyle = "rgba(149, 176, 227, 0.16)"; ctx.lineWidth = 1;
      for (var u = 0; u < N; u++) {
        var p1 = pos[u], p2 = pos[ex.edges[u]];
        ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
      }

      for (var s = 0; s < K; s++) {
        var pa = pos[ex.chain[s]], pb = pos[ex.chain[s + 1]], last = s === K - 1;
        ctx.strokeStyle = last ? COL_WARN : "rgba(106, 195, 255, 0.65)";
        ctx.lineWidth = last ? 2.5 : 1.5;
        ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
        var dx = pb[0] - pa[0], dy = pb[1] - pa[1], len = Math.hypot(dx, dy) || 1;
        var ux = dx / len, uy = dy / len, tx = pb[0] - ux * 15, ty = pb[1] - uy * 15;
        ctx.fillStyle = last ? COL_WARN : COL_PRIMARY;
        ctx.beginPath();
        ctx.moveTo(tx, ty);
        ctx.lineTo(tx - ux * 7 - uy * 4, ty - uy * 7 + ux * 4);
        ctx.lineTo(tx - ux * 7 + uy * 4, ty - uy * 7 - ux * 4);
        ctx.closePath(); ctx.fill();
      }

      var truth = ex.chain[K], pred = 0;
      for (var j = 1; j < N; j++) if (probs[j] > probs[pred]) pred = j;
      for (var n = 0; n < N; n++) {
        var px = pos[n][0], py = pos[n][1], pr = probs[n];
        if (pr > 0.02) {
          var gr = ctx.createRadialGradient(px, py, 5, px, py, 14 + pr * 24);
          gr.addColorStop(0, n === truth ? "rgba(142,240,209," + (0.28 + pr * 0.62).toFixed(2) + ")" : "rgba(255,143,163," + (0.25 + pr * 0.5).toFixed(2) + ")");
          gr.addColorStop(1, "rgba(0,0,0,0)");
          ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(px, py, 14 + pr * 24, 0, TWO_PI); ctx.fill();
        }
        ctx.fillStyle = n === ex.start ? "#14334d" : "#0b1528";
        ctx.beginPath(); ctx.arc(px, py, 11.5, 0, TWO_PI); ctx.fill();
        ctx.strokeStyle = n === truth ? COL_WARN : (n === ex.start ? COL_PRIMARY : "rgba(149,176,227,0.4)");
        ctx.lineWidth = n === truth ? 2.4 : 1.3; ctx.stroke();
        ctx.fillStyle = n === truth ? "#fff8df" : "#dce8f8";
        ctx.font = "bold 10.5px ui-monospace, monospace"; ctx.textAlign = "center";
        ctx.fillText(String(n), px, py + 3.5);
      }
      ctx.fillStyle = COL_DIM; ctx.font = "10px sans-serif"; ctx.textAlign = "left";
      ctx.fillText("起点 #" + ex.start + " → 第 " + K + " 跳真值 #" + truth + " · Loop 预测 #" + pred + " (" + (probs[pred] * 100).toFixed(1) + "%)", 10, 15);
    }

    function drawProbsAndTable() {
      var ex = data.examples[st.exIdx], K = st.K, probs = ex.probs_by_loop[K - 1], truth = ex.chain[K];
      var pred = 0; for (var i = 1; i < probs.length; i++) if (probs[i] > probs[pred]) pred = i;
      var s1 = ex.std1_preds[K - 1], s4 = ex.std4_preds[K - 1];

      q("hop-read").textContent = "K = " + K + " 圈";
      q("ood-tag").textContent = K > 8 ? "超深度外推区 (训练未见 H=" + K + ")" : "训练内深度 (H=" + K + " ≤ 8)";
      q("ood-tag").style.color = K > 8 ? COL_WARN : COL_PRIMARY;

      var nb = q("narr");
      nb.className = "gpu-lab__phase " + (pred === truth ? "is-grok" : "is-ungrok");
      nb.innerHTML =
        "<span><strong>第 " + K + " 圈潜空间状态：</strong>" + ex.chain[K - 1] + " → <strong>#" + truth + "</strong>。" +
        "1 层 Loop 对节点 #" + pred + " 给出 <strong>" + (probs[pred] * 100).toFixed(1) + "%</strong> 置信度" +
        (pred === truth ? "（命中）" : "（偏移）") +
        (K > 8 ? "；训练时从未见过超过 8 跳的题，属于零样本深度外推。" : "。") + "</span>";

      var fmt = function (p, ok) { return '<strong style="color:' + (ok ? "var(--accent)" : "var(--danger)") + '">#' + p + (ok ? " ✓" : " ✗") + "</strong>"; };
      q("verdict").innerHTML =
        '<table class="calc-table" style="margin:0;font-size:0.8rem">' +
        '<thead><tr><th>模型</th><th>参数</th><th>H=' + K + ' 预测</th></tr></thead><tbody>' +
        '<tr><td>1 层普通</td><td>1×</td><td>' + fmt(s1, s1 === truth) + '</td></tr>' +
        '<tr><td>4 层普通</td><td><strong>3.4×</strong></td><td>' + fmt(s4, s4 === truth) + '</td></tr>' +
        '<tr><td><strong>1 层 Loop</strong></td><td><strong>1×</strong></td><td>' + fmt(pred, pred === truth) + '</td></tr>' +
        '</tbody></table>';

      var cv = prepCanvas(q("cv-probs")), ctx = cv.ctx, w = cv.w, h = cv.h;
      ctx.clearRect(0, 0, w, h);
      var padL = 28, padR = 8, padT = 12, padB = 20, cw = w - padL - padR, ch = h - padT - padB, bw = cw / probs.length;
      ctx.strokeStyle = COL_GRID;
      ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL + cw, padT); ctx.moveTo(padL, padT + ch); ctx.lineTo(padL + cw, padT + ch); ctx.stroke();
      for (var n = 0; n < probs.length; n++) {
        var bh = probs[n] * ch, x = padL + n * bw + 2;
        ctx.fillStyle = n === truth ? COL_WARN : (probs[n] > 0.15 ? COL_DANGER : COL_PRIMARY);
        ctx.fillRect(x, padT + ch - bh, Math.max(3, bw - 4), bh);
        ctx.fillStyle = n === truth ? COL_WARN : COL_DIM;
        ctx.font = "9.5px ui-monospace, monospace"; ctx.textAlign = "center";
        ctx.fillText(String(n), x + (bw - 4) * 0.5, h - 5);
      }
    }

    function drawBench() {
      var abh = data.acc_by_hop;
      var cv1 = prepCanvas(q("cv-acc")), ctx = cv1.ctx, w = cv1.w, h = cv1.h;
      ctx.clearRect(0, 0, w, h);
      var padL = 34, padR = 12, padT = 24, padB = 24, cw = w - padL - padR, ch = h - padT - padB;
      var xH = function (v) { return padL + ((v - 1) / 11) * cw; };
      var yA = function (v) { return padT + ch * (1 - v); };

      var oodX = xH(8.5);
      ctx.fillStyle = "rgba(255, 207, 114, 0.08)"; ctx.fillRect(oodX, padT, padL + cw - oodX, ch);
      ctx.strokeStyle = "rgba(255, 207, 114, 0.45)"; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(oodX, padT); ctx.lineTo(oodX, padT + ch); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = COL_WARN; ctx.font = "9.5px sans-serif"; ctx.textAlign = "left";
      ctx.fillText("外推区", oodX + 4, padT + 11);

      ctx.strokeStyle = COL_GRID; ctx.font = "9.5px ui-monospace, monospace"; ctx.fillStyle = COL_DIM; ctx.textAlign = "right";
      [0, 0.5, 1].forEach(function (v) {
        var y = yA(v); ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + cw, y); ctx.stroke();
        ctx.fillText(Math.round(v * 100) + "%", padL - 4, y + 3);
      });
      function drawS(arr, col, lw) {
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath();
        arr.forEach(function (v, i) { if (i === 0) ctx.moveTo(xH(i + 1), yA(v)); else ctx.lineTo(xH(i + 1), yA(v)); });
        ctx.stroke();
        ctx.fillStyle = col;
        arr.forEach(function (v, i) { ctx.beginPath(); ctx.arc(xH(i + 1), yA(v), 2.8, 0, TWO_PI); ctx.fill(); });
      }
      drawS(abh.std_1l, COL_DANGER, 1.8);
      drawS(abh.std_4l, COL_PRIMARY, 2.0);
      drawS(abh.loop_deep, COL_ACCENT, 2.5);
      ctx.strokeStyle = "rgba(255,255,255,0.65)"; ctx.lineWidth = 1.1;
      ctx.beginPath(); ctx.moveTo(xH(st.K), padT); ctx.lineTo(xH(st.K), padT + ch); ctx.stroke();

      ctx.font = "10px sans-serif"; ctx.textAlign = "left";
      ctx.fillStyle = COL_ACCENT; ctx.fillText("● 1L Loop", padL, 13);
      ctx.fillStyle = COL_PRIMARY; ctx.fillText("● 4L 普通", padL + 68, 13);
      ctx.fillStyle = COL_DANGER; ctx.fillText("● 1L 普通", padL + 132, 13);
      ctx.fillStyle = COL_DIM; ctx.font = "9.5px ui-monospace, monospace"; ctx.textAlign = "center";
      [1, 4, 8, 10, 12].forEach(function (hp) { ctx.fillText("H=" + hp, xH(hp), h - 7); });

      var ov = data.overloop_h4;
      var cv2 = prepCanvas(q("cv-over")), c2 = cv2.ctx, w2 = cv2.w, h2 = cv2.h;
      c2.clearRect(0, 0, w2, h2);
      var cw2 = w2 - padL - padR, ch2 = h2 - padT - padB;
      var xK = function (k) { return padL + ((k - 1) / 11) * cw2; };
      var y2 = function (v) { return padT + ch2 * (1 - v); };

      c2.strokeStyle = COL_GRID; c2.font = "9.5px ui-monospace, monospace"; c2.fillStyle = COL_DIM; c2.textAlign = "right";
      [0, 0.5, 1].forEach(function (v) {
        var y = y2(v); c2.beginPath(); c2.moveTo(padL, y); c2.lineTo(padL + cw2, y); c2.stroke();
        c2.fillText(Math.round(v * 100) + "%", padL - 4, y + 3);
      });
      c2.strokeStyle = "rgba(255,207,114,0.45)"; c2.setLineDash([4, 3]);
      c2.beginPath(); c2.moveTo(xK(4), padT); c2.lineTo(xK(4), padT + ch2); c2.stroke(); c2.setLineDash([]);
      c2.fillStyle = COL_WARN; c2.font = "9.5px sans-serif"; c2.textAlign = "left";
      c2.fillText("K=4 目标", xK(4) + 4, padT + 11);

      function draw2(arr, col, lw) {
        c2.strokeStyle = col; c2.lineWidth = lw; c2.beginPath();
        arr.forEach(function (v, i) { if (i === 0) c2.moveTo(xK(i + 1), y2(v)); else c2.lineTo(xK(i + 1), y2(v)); });
        c2.stroke();
        c2.fillStyle = col;
        arr.forEach(function (v, i) { c2.beginPath(); c2.arc(xK(i + 1), y2(v), 2.8, 0, TWO_PI); c2.fill(); });
      }
      draw2(ov.loop_fixed_k4, COL_DANGER, 2.2);
      draw2(ov.loop_deep, COL_ACCENT, 2.0);
      c2.font = "10px sans-serif"; c2.textAlign = "left";
      c2.fillStyle = COL_DANGER; c2.fillText("● 固定4圈 (超圈掉点)", padL, 13);
      c2.fillStyle = COL_ACCENT; c2.fillText("● 每圈深监督 (步进)", padL + 126, 13);
      c2.fillStyle = COL_DIM; c2.font = "9.5px ui-monospace, monospace"; c2.textAlign = "center";
      [1, 4, 8, 12].forEach(function (k) { c2.fillText("K=" + k, xK(k), h2 - 7); });
    }

    function renderAll() {
      if (!data) return;
      drawGraph(); drawProbsAndTable(); drawBench();
    }

    q("slider").addEventListener("input", function (e) { stopPlay(); st.K = parseInt(e.target.value, 10) || 1; renderAll(); });
    q("play").addEventListener("click", function () { if (st.playing) stopPlay(); else startPlay(); });

    fetch("assets/loop-gpu-trace.json").then(function (r) { return r.json(); }).then(function (d) {
      data = d;
      var m = d.meta, abh = d.acc_by_hop;
      q("kpis").innerHTML =
        '<div class="gpu-lab__kpi"><div class="gpu-lab__kpi-k">1层普通 (1× 参数)</div><div class="gpu-lab__kpi-v" style="color:var(--danger)">' + (abh.std_1l[7] * 100).toFixed(1) + '%</div></div>' +
        '<div class="gpu-lab__kpi"><div class="gpu-lab__kpi-k">4层普通 (3.4× 参数)</div><div class="gpu-lab__kpi-v" style="color:var(--primary)">' + (abh.std_4l[7] * 100).toFixed(1) + '%</div></div>' +
        '<div class="gpu-lab__kpi"><div class="gpu-lab__kpi-k">1层 Loop (H=8)</div><div class="gpu-lab__kpi-v" style="color:var(--accent)">' + (abh.loop_deep[7] * 100).toFixed(1) + '%</div></div>' +
        '<div class="gpu-lab__kpi"><div class="gpu-lab__kpi-k">1层 Loop 外推 H=12</div><div class="gpu-lab__kpi-v" style="color:var(--warn)">' + (abh.loop_deep[11] * 100).toFixed(1) + '%</div></div>';

      var exWrap = q("ex-btns");
      d.examples.forEach(function (ex, idx) {
        var b = document.createElement("button");
        b.type = "button"; b.className = "button button--ghost" + (idx === 0 ? " is-active" : "");
        b.textContent = "#" + ex.id;
        b.addEventListener("click", function () {
          st.exIdx = idx;
          exWrap.querySelectorAll("button").forEach(function (x) { x.classList.remove("is-active"); });
          b.classList.add("is-active"); renderAll();
        });
        exWrap.appendChild(b);
      });
      renderAll();
      window.addEventListener("resize", renderAll);
    }).catch(function (err) {
      q("narr").textContent = "加载 GPU 数据失败: " + err.message;
    });
  }

  function mountGpuLabs() {
    document.querySelectorAll('[data-lab="grokking-gpu-microscope"]').forEach(function (el) {
      if (!el.dataset.gpuMounted) { el.dataset.gpuMounted = "1"; initGrokkingGpuMicroscope(el); }
    });
    document.querySelectorAll('[data-lab="loop-gpu-theater"]').forEach(function (el) {
      if (!el.dataset.gpuMounted) { el.dataset.gpuMounted = "1"; initLoopGpuTheater(el); }
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mountGpuLabs);
  else mountGpuLabs();
})();
