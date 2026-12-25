/*
 * labs.js — 书里的可交互"实验台"。
 * 用法: 在章节里放一个占位容器, 例如 <div data-lab="neuron"></div>,
 * 本脚本会自动往里塞入完整结构并接好交互逻辑。
 * 支持的 data-lab: neuron | propagation | attention | multihead | real-attention
 *   | activation-curve | gradient-descent | optimizer-race | corpus-clean
 *   | mnist-demo | tictactoe-demo | sanguo-mini-lm | alphazero-gomoku
 *   | gradient-flow | regularization-fit | metric-threshold
 *   | positional-encoding | sampling-decode | gpu-memory-calc
 * 迁移自 docs/attention-guide/script.js, 改为容器作用域 (各组件互不干扰)。
 */
(function () {
  "use strict";

  var USE_CN_MODELS = typeof location !== "undefined" &&
    (/(^|\.)androidftp\.top$/i.test(location.hostname) || /\.edgeone\.cool$/i.test(location.hostname));
  var AZ_MODEL_BASE = USE_CN_MODELS ? "https://models.androidftp.top/azgomoku" : "https://azgomoku.011203.xyz";
  var SANGUO_WEIGHTS_BASE = USE_CN_MODELS ? "https://models.androidftp.top/sanguo-mini-lm" : "https://minilm.011203.xyz";

  /* ===================== 共享数据 ===================== */
  var attentionTokens = ["The", "curious", "robot", "studied", "attention"];
  var tokenVectors = {
    The: [0.1, 0.2, 0.1],
    curious: [0.9, 0.3, 0.2],
    robot: [0.8, 0.9, 0.4],
    studied: [0.3, 0.8, 0.9],
    attention: [0.4, 0.7, 1.0]
  };
  var multiHeadPatterns = [
    {
      name: "Head 0 / 语义主体",
      summary: "这个头更像在找“句子里谁是当前动作的主要参与者”。它会更偏向 robot、attention 这样语义更重的词。",
      weight: [
        [0.42, 0.18, 0.14, 0.14, 0.12],
        [0.12, 0.33, 0.29, 0.15, 0.11],
        [0.08, 0.13, 0.44, 0.21, 0.14],
        [0.07, 0.09, 0.31, 0.35, 0.18],
        [0.04, 0.08, 0.25, 0.18, 0.45]
      ]
    },
    {
      name: "Head 1 / 动作关系",
      summary: "这个头更像在找“谁和谁发生了动作关系”。它会让 studied 更明显地看向 robot 和 attention。",
      weight: [
        [0.35, 0.2, 0.18, 0.14, 0.13],
        [0.1, 0.25, 0.23, 0.22, 0.2],
        [0.07, 0.11, 0.29, 0.32, 0.21],
        [0.05, 0.06, 0.34, 0.19, 0.36],
        [0.04, 0.06, 0.18, 0.28, 0.44]
      ]
    },
    {
      name: "Head 2 / 局部位置",
      summary: "这个头更像在学局部邻近关系。它通常会更关注自己和相邻 token,类似一种软性的局部窗口。",
      weight: [
        [0.65, 0.2, 0.1, 0.03, 0.02],
        [0.22, 0.4, 0.25, 0.08, 0.05],
        [0.08, 0.24, 0.36, 0.23, 0.09],
        [0.04, 0.08, 0.28, 0.38, 0.22],
        [0.03, 0.05, 0.12, 0.28, 0.52]
      ]
    }
  ];

  function dot(a, b) {
    return a.reduce(function (sum, value, idx) { return sum + value * b[idx]; }, 0);
  }
  function softmax(values) {
    var maxValue = Math.max.apply(null, values);
    var exps = values.map(function (v) { return Math.exp(v - maxValue); });
    var sum = exps.reduce(function (a, b) { return a + b; }, 0);
    return exps.map(function (v) { return v / sum; });
  }

  function loadDemoJsonWithFallback(relativePath) {
    var bases = [".", "https://chenxuan520.github.io/deeplearning"];
    var lastError = null;
    function tryIndex(index) {
      if (index >= bases.length) {
        return Promise.reject(lastError || new Error("demo asset unavailable"));
      }
      var base = bases[index];
      var url = (base === "." ? "" : base) + "/" + relativePath;
      return fetch(url + "?cb=" + Date.now(), { cache: "no-store" })
        .then(function (r) {
          if (!r.ok) {
            throw new Error("HTTP " + r.status);
          }
          var type = r.headers.get("content-type") || "";
          if (type.indexOf("application/json") === -1) {
            throw new Error("non-json response");
          }
          return r.json();
        })
        .catch(function (err) {
          lastError = err;
          return tryIndex(index + 1);
        });
    }
    return tryIndex(0);
  }

  /* ===================== 1. 神经元实验台 ===================== */
  var NEURON_TPL =
    '<div class="lab">' +
    '  <div class="lab__controls">' +
    '    <label>输入 x1<input type="range" min="-2" max="2" step="0.1" value="1.0" data-neuron="x1" /><span class="lab__value" data-neuron-read="x1"></span></label>' +
    '    <label>输入 x2<input type="range" min="-2" max="2" step="0.1" value="0.5" data-neuron="x2" /><span class="lab__value" data-neuron-read="x2"></span></label>' +
    '    <label>权重 w1<input type="range" min="-3" max="3" step="0.1" value="1.2" data-neuron="w1" /><span class="lab__value" data-neuron-read="w1"></span></label>' +
    '    <label>权重 w2<input type="range" min="-3" max="3" step="0.1" value="-0.8" data-neuron="w2" /><span class="lab__value" data-neuron-read="w2"></span></label>' +
    '    <label>偏置 b<input type="range" min="-3" max="3" step="0.1" value="0.4" data-neuron="b" /><span class="lab__value" data-neuron-read="b"></span></label>' +
    '    <label>激活函数' +
    '      <select data-neuron="activation">' +
    '        <option value="sigmoid">Sigmoid</option>' +
    '        <option value="relu">ReLU</option>' +
    '        <option value="tanh">Tanh</option>' +
    '        <option value="leaky_relu">LeakyReLU (slope 0.01)</option>' +
    '        <option value="gelu">GELU (Transformer 常用)</option>' +
    '      </select>' +
    '    </label>' +
    '  </div>' +
    '  <div class="lab__viz">' +
    '    <div class="formula-card">' +
    '      <h3>当前计算</h3>' +
    '      <p class="formula" data-neuron-formula></p>' +
    '      <div class="meter"><div class="meter__bar" data-neuron-bar></div></div>' +
    '      <p class="explain" data-neuron-explain></p>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function initNeuron(root) {
    root.innerHTML = NEURON_TPL;
    var state = { x1: 1, x2: 0.5, w1: 1.2, w2: -0.8, b: 0.4, activation: "sigmoid" };

    function activate(value, name) {
      if (name === "relu") return Math.max(0, value);
      if (name === "tanh") return Math.tanh(value);
      if (name === "leaky_relu") return value > 0 ? value : 0.01 * value;
      if (name === "gelu") {
        var sign = value < 0 ? -1 : 1;
        var ax = Math.abs(value / Math.SQRT2);
        var t = 1 / (1 + 0.3275911 * ax);
        var erfApprox =
          sign *
          (1 -
            ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
              0.254829592) * t * Math.exp(-ax * ax));
        return 0.5 * value * (1 + erfApprox);
      }
      return 1 / (1 + Math.exp(-value));
    }

    function render() {
      Object.keys(state).forEach(function (key) {
        var out = root.querySelector('[data-neuron-read="' + key + '"]');
        if (out) out.textContent = typeof state[key] === "number" ? state[key].toFixed(2) : state[key];
      });
      var sum = state.x1 * state.w1 + state.x2 * state.w2 + state.b;
      var out = activate(sum, state.activation);
      var formula =
        state.x1.toFixed(2) + " × " + state.w1.toFixed(2) + " + " +
        state.x2.toFixed(2) + " × " + state.w2.toFixed(2) + " + " +
        state.b.toFixed(2) + " = " + sum.toFixed(3) + " → " + state.activation + " → " + out.toFixed(3);
      root.querySelector("[data-neuron-formula]").textContent = formula;
      root.querySelector("[data-neuron-bar]").style.width =
        Math.max(6, Math.min(100, ((out + 1) / 2) * 100)) + "%";
      root.querySelector("[data-neuron-explain]").textContent =
        "先把输入按权重放大或缩小,再加上偏置;非线性激活函数让网络不只是做一层线性变换。现在输出 " +
        out.toFixed(3) + ",这就是这个神经元对当前输入的“判断结果”。";
    }

    root.querySelectorAll("[data-neuron]").forEach(function (control) {
      control.addEventListener("input", function () {
        var key = control.dataset.neuron;
        state[key] = control.tagName === "SELECT" ? control.value : Number(control.value);
        render();
      });
    });
    render();
  }

  /* ===================== 2. 前向 / 反向传播动画 ===================== */
  var PROP_TPL =
    '<div class="propagation">' +
    '  <div class="propagation__controls">' +
    '    <button class="button button--primary" type="button" data-prop-action="set-forward">切到前向传播</button>' +
    '    <button class="button button--ghost" type="button" data-prop-action="set-backward">切到反向传播</button>' +
    '    <button class="button button--ghost" type="button" data-prop-action="prev">上一步</button>' +
    '    <button class="button button--ghost" type="button" data-prop-action="next">下一步</button>' +
    '    <button class="button button--ghost" type="button" data-prop-action="reset">重置</button>' +
    '    <label class="propagation__lr">Learning Rate' +
    '      <input type="range" min="0.02" max="1.00" step="0.01" value="0.20" data-prop-control="lr" />' +
    '      <span class="lab__value" data-prop-read="lr"></span>' +
    '    </label>' +
    '    <div class="propagation__status" data-prop-status>当前模式:前向传播 / Step 0</div>' +
    '  </div>' +
    '  <div class="propagation__stage">' +
    '    <div class="propagation__left">' +
    '      <div class="network" data-network-stage>' +
    '        <svg class="network__svg" aria-hidden="true">' +
    '          <defs>' +
    '            <marker id="prop-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">' +
    '              <path d="M0,0 L8,4 L0,8 Z" fill="rgba(225,233,255,0.9)"></path>' +
    '            </marker>' +
    '            <marker id="prop-arrow-forward" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">' +
    '              <path d="M0,0 L8,4 L0,8 Z" fill="#8ef0d1"></path>' +
    '            </marker>' +
    '            <marker id="prop-arrow-backward" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">' +
    '              <path d="M0,0 L8,4 L0,8 Z" fill="#ff9a8f"></path>' +
    '            </marker>' +
    '          </defs>' +
    '          <g data-network-edges></g>' +
    '        </svg>' +
    '        <div class="network__layers">' +
    '          <div class="network__layer">' +
    '            <div class="network__title">输入层</div>' +
    '            <div class="network__node-wrap"><div class="network__node" data-node="input-0">x1</div><div class="network__meta">input0 = 1.00</div></div>' +
    '            <div class="network__node-wrap"><div class="network__node" data-node="input-1">x2</div><div class="network__meta">input1 = 0.50</div></div>' +
    '          </div>' +
    '          <div class="network__layer">' +
    '            <div class="network__title">隐藏层</div>' +
    '            <div class="network__node-wrap"><div class="network__node" data-node="hidden-0">h1</div><div class="network__meta">b10 = 0.10</div></div>' +
    '            <div class="network__node-wrap"><div class="network__node" data-node="hidden-1">h2</div><div class="network__meta">b11 = -0.05</div></div>' +
    '            <div class="network__node-wrap"><div class="network__node" data-node="hidden-2">h3</div><div class="network__meta">b12 = 0.08</div></div>' +
    '          </div>' +
    '          <div class="network__layer">' +
    '            <div class="network__title">输出层</div>' +
    '            <div class="network__node-wrap"><div class="network__node" data-node="output-0">y</div><div class="network__meta">b20 = 0.20</div></div>' +
    '          </div>' +
    '        </div>' +
    '        <div class="network__pulse" data-network-pulse></div>' +
    '      </div>' +
    '      <div class="propagation-formula">' +
    '        <div class="formula-card">' +
    '          <h3>当前公式</h3>' +
    '          <p class="formula" data-prop-formula-main>z = Wx + b</p>' +
    '          <p class="formula formula--sub" data-prop-formula-sub>a = σ(z)</p>' +
    '          <p class="explain" data-prop-formula-explain>前向传播时,先做线性变换,再过激活函数;反向传播时切到梯度链式法则。</p>' +
    '        </div>' +
    '        <div class="formula-card">' +
    '          <h3>链式法则拆解</h3>' +
    '          <p class="formula" data-prop-chain-main>dL/dW = dL/dy · dy/dz · dz/dW</p>' +
    '          <p class="formula formula--sub" data-prop-chain-sub>还没进入反向传播时,这里显示“当前没有梯度拆解”。</p>' +
    '          <p class="explain" data-prop-chain-explain>链式法则把“总误差对某个参数的影响”拆成一段段局部影响再连乘起来。</p>' +
    '        </div>' +
    '      </div>' +
    '      <div class="propagation-flow">' +
    '        <div class="flow-box"><h4>数值流动</h4><p class="flow-box__line" data-prop-values>x = [1.00, 0.50] → h = [0.69, 0.73, 0.18] → y = [0.81]</p></div>' +
    '        <div class="flow-box"><h4>梯度流动</h4><p class="flow-box__line" data-prop-grads>dL/dy = [-0.19] → dL/dh = [-0.08, 0.03, 0.11] → dL/dx = [0.04, -0.02]</p></div>' +
    '      </div>' +
    '    </div>' +
    '    <div class="propagation__notes">' +
    '      <div class="formula-card">' +
    '        <h3>当前阶段</h3>' +
    '        <p class="formula" data-prop-title>还没有播放动画</p>' +
    '        <p class="explain" data-prop-explain>点击上面的按钮,观察“数值”如何向前流动,以及“误差信号”如何向后流动。</p>' +
    '      </div>' +
    '      <div class="propagation-change">' +
    '        <h3>参数如何变化</h3>' +
    '        <p class="explain" data-prop-lr-note>学习率越大,每一步改参数的幅度越大;太小学得慢,太大又可能来回震荡。</p>' +
    '        <div class="change-list" data-prop-params></div>' +
    '      </div>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function initPropagation(root) {
    root.innerHTML = PROP_TPL;
    var $ = function (s) { return root.querySelector(s); };
    var $$ = function (s) { return root.querySelectorAll(s); };
    var SVG_NS = "http://www.w3.org/2000/svg";
    var NETWORK_EDGES = [
      { id: "w100", from: "input-0", to: "hidden-0", label: "w100", t: 0.35, side: 1 },
      { id: "w101", from: "input-1", to: "hidden-0", label: "w101", t: 0.55, side: -1 },
      { id: "w110", from: "input-0", to: "hidden-1", label: "w110", t: 0.50, side: -1 },
      { id: "w111", from: "input-1", to: "hidden-1", label: "w111", t: 0.70, side: 1 },
      { id: "w120", from: "input-0", to: "hidden-2", label: "w120", t: 0.62, side: -1 },
      { id: "w121", from: "input-1", to: "hidden-2", label: "w121", t: 0.60, side: 1 },
      { id: "w200", from: "hidden-0", to: "output-0", label: "w200" },
      { id: "w210", from: "hidden-1", to: "output-0", label: "w210" },
      { id: "w220", from: "hidden-2", to: "output-0", label: "w220" }
    ];
    var layoutTimer = null;

    function buildNetworkEdges() {
      var edgesGroup = $("[data-network-edges]");
      if (!edgesGroup) return;
      edgesGroup.innerHTML = "";
      NETWORK_EDGES.forEach(function (def) {
        var g = document.createElementNS(SVG_NS, "g");
        g.setAttribute("class", "network__edge");
        g.setAttribute("data-edge", def.id);
        var line = document.createElementNS(SVG_NS, "line");
        line.setAttribute("class", "network__edge-line");
        line.setAttribute("marker-end", "url(#prop-arrow)");
        var label = document.createElementNS(SVG_NS, "text");
        label.setAttribute("class", "network__edge-label");
        label.textContent = def.label;
        g.appendChild(line);
        g.appendChild(label);
        edgesGroup.appendChild(g);
      });
    }

    function layoutNetworkEdges() {
      var stage = $("[data-network-stage]");
      var svg = stage && stage.querySelector(".network__svg");
      var edgesGroup = $("[data-network-edges]");
      if (!stage || !svg || !edgesGroup) return;
      var width = stage.clientWidth;
      var height = stage.clientHeight;
      if (width < 1 || height < 1) return;
      svg.setAttribute("viewBox", "0 0 " + width + " " + height);
      svg.setAttribute("width", String(width));
      svg.setAttribute("height", String(height));

      function center(nodeId) {
        var node = stage.querySelector('[data-node="' + nodeId + '"]');
        if (!node) return null;
        var stageRect = stage.getBoundingClientRect();
        var nodeRect = node.getBoundingClientRect();
        return {
          x: nodeRect.left - stageRect.left + nodeRect.width / 2,
          y: nodeRect.top - stageRect.top + nodeRect.height / 2,
          r: nodeRect.width / 2
        };
      }

      NETWORK_EDGES.forEach(function (def) {
        var group = edgesGroup.querySelector('[data-edge="' + def.id + '"]');
        var from = center(def.from);
        var to = center(def.to);
        if (!group || !from || !to) return;
        var dx = to.x - from.x;
        var dy = to.y - from.y;
        var len = Math.hypot(dx, dy) || 1;
        var ux = dx / len;
        var uy = dy / len;
        var x1 = from.x + ux * from.r;
        var y1 = from.y + uy * from.r;
        var x2 = to.x - ux * to.r;
        var y2 = to.y - uy * to.r;
        var t = def.t || 0.5;
        var side = def.side || 1;
        var mx = x1 + (x2 - x1) * t + uy * 14 * side;
        var my = y1 + (y2 - y1) * t - ux * 14 * side;
        var line = group.querySelector(".network__edge-line");
        var label = group.querySelector(".network__edge-label");
        if (line) {
          line.setAttribute("x1", String(x1));
          line.setAttribute("y1", String(y1));
          line.setAttribute("x2", String(x2));
          line.setAttribute("y2", String(y2));
        }
        if (label) {
          label.setAttribute("x", String(mx));
          label.setAttribute("y", String(my));
          label.textContent = def.label;
        }
      });
    }

    function scheduleLayout() {
      if (layoutTimer) clearTimeout(layoutTimer);
      layoutTimer = setTimeout(function () {
        layoutTimer = null;
        requestAnimationFrame(layoutNetworkEdges);
      }, 16);
    }

    buildNetworkEdges();
    scheduleLayout();
    window.addEventListener("resize", scheduleLayout);

    var state = { learningRate: 0.2 };
    var paramDefs = {
      hidden0: { label: "w(hidden,0)", old: 0.8, grad: 0.2 },
      hidden1: { label: "w(hidden,1)", old: -0.2, grad: -0.1 },
      out0: { label: "w(out,0)", old: 1.1, grad: 0.2 },
      bout: { label: "b(out)", old: 0.2, grad: -0.2 }
    };
    function formatUpdate(oldValue, grad, lr) {
      var nextValue = oldValue - lr * grad;
      return oldValue.toFixed(2) + " → " + nextValue.toFixed(2) + " (grad " + (grad >= 0 ? "+" : "") + grad.toFixed(2) + ")";
    }
    function link(text, targets) {
      return '<span class="formula-link" data-link-targets="' + targets.join(",") + '">' + text + "</span>";
    }

    var steps = {
      forward: [
        {
          node: ["input-0", "input-1"], secondaryNode: ["hidden-0", "hidden-1", "hidden-2"],
          edge: ["w100", "w101", "w110", "w111", "w120", "w121"], title: "前向传播:输入层接收原始特征",
          explain: "这一步传的不是误差,而是原始输入值。图片像素、表格特征或 token embedding 都先进入输入层。",
          pulse: { x: 12, y: 55 },
          formulaMain: link("x", ["input-0", "input-1"]) + " = [x1, x2]",
          formulaSub: "输入层本身通常不做复杂运算,它负责把原始特征送进网络。",
          formulaExplain: "把输入层想成“数据入口”。真正的参数化变换通常从下一层开始。",
          chainMain: "当前还没有进入链式法则", chainSub: "前向传播关注数值怎么往前算,不是梯度怎么往回传。",
          chainExplain: "所以这里先看输入值和参数如何组合成下一层的净输入。",
          values: "x = [1.00, 0.50] → h = [?, ?, ?] → y = [?]",
          grads: "梯度还没有开始传播,当前阶段重点是把输入送进网络。",
          params: function () { return [["w(hidden,0)", "0.80 (等待更新)"], ["w(out,0)", "1.10 (等待更新)"]]; }
        },
        {
          node: ["hidden-0", "hidden-1", "hidden-2"], secondaryNode: ["input-0", "input-1", "output-0"],
          edge: ["w100", "w101", "w110", "w111", "w120", "w121", "w200", "w210", "w220"], title: "前向传播:隐藏层做加权求和和激活",
          explain: "隐藏层把上一层输出乘权重、加偏置,再过激活函数,逐步形成更抽象的特征表示。",
          pulse: { x: 48, y: 48 },
          formulaMain: link("z", ["hidden-0", "hidden-1", "hidden-2"]) + " = " + link("W", ["w100", "w101", "w110", "w111", "w120", "w121"]) + " " + link("x", ["input-0", "input-1"]) + " + " + link("b", ["hidden-0", "hidden-1", "hidden-2"]),
          formulaSub: link("a", ["hidden-0", "hidden-1", "hidden-2"]) + " = σ(" + link("z", ["hidden-0", "hidden-1", "hidden-2"]) + ")",
          formulaExplain: "最经典的一层神经元公式:先线性变换,再经过激活函数,得到新的中间表示。",
          chainMain: "z_j = Σ_i " + link("w_ji", ["w100", "w101", "w110", "w111", "w120", "w121"]) + " " + link("x_i", ["input-0", "input-1"]) + " + " + link("b_j", ["hidden-0", "hidden-1", "hidden-2"]),
          chainSub: link("a_j", ["hidden-0", "hidden-1", "hidden-2"]) + " = σ(" + link("z_j", ["hidden-0", "hidden-1", "hidden-2"]) + ")",
          chainExplain: "这一层每个节点都在重复同一个模式:收输入、乘权重、加偏置、过激活。",
          values: "x = [1.00, 0.50] → h = [0.69, 0.73, 0.18] → y = [?]",
          grads: "这里仍然是数值流,不是误差信号。隐藏层的输出会作为下一层输入。",
          params: function () { return [["z(hidden,0)", "1.00×0.80 + 0.50×-0.20 + 0.10 → 0.80"], ["a(hidden,0)", "sigmoid(0.80) → 0.69"]]; }
        },
        {
          node: ["output-0"], secondaryNode: ["hidden-0", "hidden-1", "hidden-2"],
          edge: ["w200", "w210", "w220"], title: "前向传播:输出层给出预测",
          explain: "最后一层把隐藏特征压缩成预测。分类里可能是各类别得分,语言模型里则是下一个 token 的 logits。",
          pulse: { x: 84, y: 52 },
          formulaMain: link("y", ["output-0"]) + " = " + link("W_out", ["w200", "w210", "w220"]) + " " + link("h", ["hidden-0", "hidden-1", "hidden-2"]) + " + " + link("b_out", ["output-0"]),
          formulaSub: link("loss", ["output-0"]) + " = L(" + link("y", ["output-0"]) + ", target)",
          formulaExplain: "输出层先得到预测,再和真实目标比较,才能知道模型错了多少。",
          chainMain: "L = ½ (target − " + link("y", ["output-0"]) + ")²", chainSub: "先有预测,再谈误差",
          chainExplain: "你只有先得到输出,才能把预测和目标作比较,形成 loss。",
          values: "x = [1.00, 0.50] → h = [0.69, 0.73, 0.18] → y = [0.81]",
          grads: "前向阶段结束,模型得到一个输出。接下来用 loss 判断它偏了多少。",
          params: function () { return [["y_pred", "[0.81]"], ["loss 前状态", "预测已得到,等待与目标比较"]]; }
        }
      ],
      backward: [
        {
          node: ["output-0"], secondaryNode: ["hidden-0", "hidden-1", "hidden-2"],
          edge: ["w200", "w210", "w220"], title: "反向传播:先从输出误差开始",
          explain: "反向传播不是把原始输入往回传,而是把“模型错了多少”变成梯度,从输出层往回走。",
          pulse: { x: 84, y: 52 },
          formulaMain: link("dL/dy", ["output-0"]) + " = ∂L / ∂y", formulaSub: "输出层先知道自己错了多少",
          formulaExplain: "反向传播的起点不是输入,而是损失函数。只有先知道损失,才知道往哪个方向改。",
          chainMain: link("dL/dw200", ["w200"]) + " = " + link("dL/dy", ["output-0"]) + " · " + link("dy/dnet", ["output-0"]) + " · " + link("dnet/dw200", ["w200", "hidden-0"]),
          chainSub: "= δ_out · " + link("h0", ["hidden-0"]),
          chainExplain: "链式法则第一次展开:总误差对输出层权重的影响被拆成三段局部影响相乘。",
          values: "预测 y = [0.81],真实目标 t = [1.00]",
          grads: "dL/dy = y − t = −0.19 → 输出偏低,相关权重要朝增大输出的方向更新。",
          params: function (lr) { return [[paramDefs.out0.label, formatUpdate(paramDefs.out0.old, paramDefs.out0.grad, lr)], [paramDefs.bout.label, formatUpdate(paramDefs.bout.old, paramDefs.bout.grad, lr)]]; }
        },
        {
          node: ["hidden-0", "hidden-1", "hidden-2"], secondaryNode: ["input-0", "input-1", "output-0"],
          edge: ["w100", "w101", "w110", "w111", "w120", "w121", "w200", "w210", "w220"], title: "反向传播:隐藏层接收梯度信号",
          explain: "每个隐藏节点会收到来自后面层的梯度,知道自己对最终错误贡献了多少,再继续往前传。",
          pulse: { x: 48, y: 48 },
          formulaMain: link("δ_l", ["hidden-0", "hidden-1", "hidden-2"]) + " = (" + link("Wᵀ", ["w200", "w210", "w220"]) + " " + link("δ_(l+1)", ["output-0"]) + ") ⊙ σ'(" + link("z_l", ["hidden-0", "hidden-1", "hidden-2"]) + ")",
          formulaSub: "链式法则把后层误差信号传回当前层",
          formulaExplain: "反向传播最核心的精神:后一层的误差,经过当前层的局部导数修正后,继续往前流。",
          chainMain: link("dL/dw100", ["w100"]) + " = " + link("dL/dout", ["output-0"]) + " · " + link("dout/dnet10", ["hidden-0"]) + " · " + link("dnet10/dw100", ["w100", "input-0"]),
          chainSub: "= " + link("δ_10", ["hidden-0"]) + " · " + link("x0", ["input-0"]),
          chainExplain: "对隐藏层权重,梯度不再只看输出误差,而要先把输出误差一路传回当前隐藏节点。",
          values: "隐藏表示 h = [0.69, 0.73, 0.18] 不变,但它们现在各自收到了梯度。",
          grads: "dL/dh = [-0.08, 0.03, 0.11] → 不同隐藏节点对最终误差的责任大小不一样。",
          params: function (lr) { return [[paramDefs.hidden0.label, formatUpdate(paramDefs.hidden0.old, paramDefs.hidden0.grad, lr)], [paramDefs.hidden1.label, formatUpdate(paramDefs.hidden1.old, paramDefs.hidden1.grad, lr)]]; }
        },
        {
          node: ["input-0", "input-1"], secondaryNode: ["hidden-0", "hidden-1", "hidden-2"],
          edge: ["w100", "w101", "w110", "w111", "w120", "w121"], title: "反向传播:更早层据此调整参数",
          explain: "真正更新的是层间权重和偏置。越靠前的层,需要等梯度一路传回来,才能知道自己该怎么改。",
          pulse: { x: 12, y: 55 },
          formulaMain: link("W_new", ["w100", "w101", "w110", "w111", "w120", "w121", "w200", "w210", "w220"]) + " = " + link("W_old", ["w100", "w101", "w110", "w111", "w120", "w121", "w200", "w210", "w220"]) + " − " + link("η", []) + " · " + link("dL/dW", ["w100", "w101", "w110", "w111", "w120", "w121", "w200", "w210", "w220"]),
          formulaSub: link("b_new", ["hidden-0", "hidden-1", "hidden-2", "output-0"]) + " = " + link("b_old", ["hidden-0", "hidden-1", "hidden-2", "output-0"]) + " − " + link("η", []) + " · " + link("dL/db", ["hidden-0", "hidden-1", "hidden-2", "output-0"]),
          formulaExplain: "最后落到参数更新规则:η 就是 learning rate,它直接决定一次更新走多远。",
          chainMain: "η 越大,W_new 变化越大", chainSub: "η 越小,训练更稳但更慢",
          chainExplain: "这也是为什么学习率是训练里最关键的超参数之一:它直接决定你每一步迈多大。",
          values: "输入本身通常不更新,但与输入相连的早期权重会更新。",
          grads: "dL/dx = [0.04, -0.02] → 不是为了改输入,而是继续把责任链条往更早层推。",
          params: function (lr) { return [["w(input→hidden)", "学习率 = " + lr.toFixed(2) + ",每次更新幅度 = lr × gradient"], ["更新规则", "new_w = old_w − learning_rate × gradient"]]; }
        }
      ]
    };

    var refs = {
      title: $("[data-prop-title]"), explain: $("[data-prop-explain]"), values: $("[data-prop-values]"),
      grads: $("[data-prop-grads]"), params: $("[data-prop-params]"),
      fMain: $("[data-prop-formula-main]"), fSub: $("[data-prop-formula-sub]"), fExp: $("[data-prop-formula-explain]"),
      cMain: $("[data-prop-chain-main]"), cSub: $("[data-prop-chain-sub]"), cExp: $("[data-prop-chain-explain]"),
      lrRead: $('[data-prop-read="lr"]'), lrNote: $("[data-prop-lr-note]"), status: $("[data-prop-status]"),
      pulse: $("[data-network-pulse]"),
      modeForwardBtn: $('[data-prop-action="set-forward"]'), modeBackwardBtn: $('[data-prop-action="set-backward"]')
    };
    var timer = null, edgeTimers = [], mode = "forward", stepIndex = -1;

    function clearFormulaLinks() {
      $$(".formula-link").forEach(function (n) { n.classList.remove("is-hovered"); });
      $$("[data-node]").forEach(function (n) { n.classList.remove("is-linked"); });
      $$("[data-edge]").forEach(function (n) { n.classList.remove("is-linked"); });
    }
    function bindFormulaLinks() {
      clearFormulaLinks();
      $$(".formula-link").forEach(function (linkNode) {
        var apply = function (active) {
          var targets = (linkNode.dataset.linkTargets || "").split(",").map(function (s) { return s.trim(); }).filter(Boolean);
          linkNode.classList.toggle("is-hovered", active);
          targets.forEach(function (target) {
            var node = root.querySelector('[data-node="' + target + '"]');
            if (node) node.classList.toggle("is-linked", active);
            var edge = root.querySelector('[data-edge="' + target + '"]');
            if (edge) edge.classList.toggle("is-linked", active);
          });
        };
        linkNode.onmouseenter = function () { apply(true); };
        linkNode.onmouseleave = function () { apply(false); };
      });
    }
    function clearEdgePulses() {
      edgeTimers.forEach(function (t) { clearTimeout(t); });
      edgeTimers = [];
      $$("[data-edge]").forEach(function (e) { e.classList.remove("is-pulse"); });
    }
    function pulseEdges(edgeNames) {
      clearEdgePulses();
      edgeNames.forEach(function (name, index) {
        var startTimer = setTimeout(function () {
          var edge = root.querySelector('[data-edge="' + name + '"]');
          if (!edge) return;
          edge.classList.remove("is-pulse");
          void edge.offsetWidth;
          edge.classList.add("is-pulse");
          var endTimer = setTimeout(function () { edge.classList.remove("is-pulse"); }, 720);
          edgeTimers.push(endTimer);
        }, index * 180);
        edgeTimers.push(startTimer);
      });
    }
    function renderStatic() {
      refs.lrRead.textContent = state.learningRate.toFixed(2);
      refs.lrNote.textContent = "当前 learning rate = " + state.learningRate.toFixed(2) + "。它决定每一步参数改多少:越大改得越猛,越小改得越保守。";
    }
    function updateModeButtons() {
      if (refs.modeForwardBtn) {
        refs.modeForwardBtn.classList.toggle("button--primary", mode === "forward");
        refs.modeForwardBtn.classList.toggle("button--ghost", mode !== "forward");
      }
      if (refs.modeBackwardBtn) {
        refs.modeBackwardBtn.classList.toggle("button--primary", mode === "backward");
        refs.modeBackwardBtn.classList.toggle("button--ghost", mode !== "backward");
      }
    }
    function clearActive() {
      $$("[data-node]").forEach(function (n) { n.classList.remove("is-active-forward", "is-active-backward", "is-secondary-forward", "is-secondary-backward"); });
      $$("[data-edge]").forEach(function (e) { e.classList.remove("is-active-forward", "is-active-backward"); });
    }
    function reset() {
      if (timer) { clearTimeout(timer); timer = null; }
      clearEdgePulses();
      clearActive();
      refs.pulse.classList.remove("is-visible", "is-backward");
      refs.title.textContent = "还没有播放动画";
      refs.explain.textContent = "点击上面的按钮,观察“数值”如何向前流动,以及“误差信号”如何向后流动。";
      refs.fMain.innerHTML = "z = W x + b"; refs.fSub.innerHTML = "a = σ(z)";
      refs.fExp.textContent = "前向传播时,先做线性变换,再过激活函数;反向传播时切到梯度链式法则。";
      refs.cMain.innerHTML = "dL/dW = dL/dy · dy/dz · dz/dW";
      refs.cSub.innerHTML = "还没进入反向传播时,这里显示“当前没有梯度拆解”。";
      refs.cExp.textContent = "链式法则把“总误差对某个参数的影响”拆成一段段局部影响再连乘起来。";
      refs.values.textContent = "x = [1.00, 0.50] → h = [0.69, 0.73, 0.18] → y = [0.81]";
      refs.grads.textContent = "dL/dy = [-0.19] → dL/dh = [-0.08, 0.03, 0.11] → dL/dx = [0.04, -0.02]";
      refs.params.innerHTML =
        '<div class="change-item"><strong>w(hidden,0)</strong><span>0.80 → 0.76</span></div>' +
        '<div class="change-item"><strong>w(out,0)</strong><span>1.10 → 1.06</span></div>';
      refs.status.textContent = "当前模式:" + (mode === "forward" ? "前向传播" : "反向传播") + " / Step " + Math.max(0, stepIndex + 1);
      renderStatic();
      updateModeButtons();
      bindFormulaLinks();
    }
    function show() {
      var list = steps[mode];
      refs.status.textContent = "当前模式:" + (mode === "forward" ? "前向传播" : "反向传播") + " / Step " + Math.max(0, stepIndex + 1);
      if (stepIndex < 0 || stepIndex >= list.length) { clearEdgePulses(); clearActive(); refs.pulse.classList.remove("is-visible", "is-backward"); bindFormulaLinks(); return; }
      var step = list[stepIndex];
      var activeClass = mode === "forward" ? "is-active-forward" : "is-active-backward";
      clearEdgePulses(); clearActive();
      step.node.forEach(function (name) { var n = root.querySelector('[data-node="' + name + '"]'); if (n) n.classList.add(activeClass); });
      step.secondaryNode.forEach(function (name) { var n = root.querySelector('[data-node="' + name + '"]'); if (n) n.classList.add(mode === "forward" ? "is-secondary-forward" : "is-secondary-backward"); });
      step.edge.forEach(function (name) { var e = root.querySelector('[data-edge="' + name + '"]'); if (e) e.classList.add(activeClass); });
      pulseEdges(step.edge);
      refs.pulse.classList.add("is-visible");
      refs.pulse.classList.toggle("is-backward", mode === "backward");
      refs.pulse.style.transform = "translate(" + step.pulse.x + "%, " + step.pulse.y + "%)";
      scheduleLayout();
      refs.title.textContent = step.title; refs.explain.textContent = step.explain;
      refs.fMain.innerHTML = step.formulaMain; refs.fSub.innerHTML = step.formulaSub; refs.fExp.textContent = step.formulaExplain;
      refs.cMain.innerHTML = step.chainMain; refs.cSub.innerHTML = step.chainSub; refs.cExp.textContent = step.chainExplain;
      refs.values.textContent = step.values; refs.grads.textContent = step.grads;
      refs.params.innerHTML = step.params(state.learningRate).map(function (pair) { return '<div class="change-item"><strong>' + pair[0] + "</strong><span>" + pair[1] + "</span></div>"; }).join("");
      bindFormulaLinks();
    }

    $$("[data-prop-action]").forEach(function (button) {
      button.addEventListener("click", function () {
        var action = button.dataset.propAction;
        if (action === "reset") { stepIndex = -1; reset(); return; }
        if (action === "set-forward") { mode = "forward"; stepIndex = -1; reset(); return; }
        if (action === "set-backward") { mode = "backward"; stepIndex = -1; reset(); return; }
        var list = steps[mode];
        if (action === "next") { stepIndex = Math.min(list.length - 1, stepIndex + 1); show(); return; }
        if (action === "prev") { stepIndex = Math.max(-1, stepIndex - 1); if (stepIndex === -1) reset(); else show(); }
      });
    });
    $('[data-prop-control="lr"]').addEventListener("input", function (e) { state.learningRate = Number(e.target.value); renderStatic(); });
    reset();
  }

  /* ===================== 3. Attention 实验台 ===================== */
  // 示意用的三张 3×3 投影矩阵 (行向量左乘: q = x·W_Q, k = x·W_K, v = x·W_V)。
  // 数值是为了演示手挑的: 投影后 curious / studied / attention 都更集中地看向 robot,
  // 而不投影 (W = I) 时 5 个原始向量彼此很像, 权重几乎是平均分。
  var attentionProjections = {
    WQ: [[2, 0, 2], [-1, -1, 2], [1, 2, -1]],
    WK: [[2, 1, 2], [2, 2, 0], [1, 0, -1]],
    WV: [[1, 0, 0.5], [0, 1.5, 0], [0.5, 0, 1]]
  };
  var attentionIdentity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  function attProject(x, W) {
    return W[0].map(function (_, col) {
      return x.reduce(function (sum, value, row) { return sum + value * W[row][col]; }, 0);
    });
  }
  function attFmtVec(v, digits) {
    return "[" + v.map(function (n) { var s = n.toFixed(digits); return s === "-0.00" || s === "-0.0" ? s.slice(1) : s; }).join(", ") + "]";
  }
  function attFmtMat(W) {
    return "[" + W.map(function (row) { return "[" + row.join(", ") + "]"; }).join(", ") + "]";
  }
  // 纯计算: 返回当前 query 的 q、所有 token 的 q/k/v、打分、权重、加权结果
  function attCompute(queryIndex, temperature, causal, project) {
    var WQ = project ? attentionProjections.WQ : attentionIdentity;
    var WK = project ? attentionProjections.WK : attentionIdentity;
    var WV = project ? attentionProjections.WV : attentionIdentity;
    var rows = attentionTokens.map(function (token) {
      var x = tokenVectors[token];
      return { token: token, x: x, q: attProject(x, WQ), k: attProject(x, WK), v: attProject(x, WV) };
    });
    var q = rows[queryIndex].q;
    var scores = rows.map(function (row, keyIndex) {
      if (causal && keyIndex > queryIndex) return -1e9;
      return dot(q, row.k) / Math.sqrt(q.length);
    });
    var weights = softmax(scores.map(function (s) { return s / temperature; }));
    var result = [0, 0, 0];
    rows.forEach(function (row, index) {
      row.v.forEach(function (value, dim) { result[dim] += value * weights[index]; });
    });
    return { rows: rows, q: q, scores: scores, weights: weights, result: result };
  }

  var ATT_TPL =
    '<div class="attention-lab">' +
    '  <div class="attention-lab__toolbar">' +
    '    <div class="token-picker" data-token-picker></div>' +
    '    <label>Temperature<input type="range" min="0.4" max="2.0" step="0.1" value="1.0" data-attention="temperature" /><span class="lab__value" data-attention-read="temperature"></span></label>' +
    '    <label class="checkbox"><input type="checkbox" data-attention="project" checked />用 W<sub>Q</sub>/W<sub>K</sub>/W<sub>V</sub> 投影(取消 = 不投影,W = I)</label>' +
    '    <label class="checkbox"><input type="checkbox" data-attention="causal" />打开 causal mask(只能看自己和前文)</label>' +
    '  </div>' +
    '  <div class="attention-lab__body">' +
    '    <div class="sentence-strip" data-sentence-strip></div>' +
    '    <div class="attention-formula formula-card">' +
    '      <h3>Attention 公式映射</h3>' +
    '      <p class="formula" data-attention-formula-proj></p>' +
    '      <p class="formula" data-attention-formula-main>score = q · k / √d</p>' +
    '      <p class="formula formula--sub" data-attention-formula-sub>weight = softmax(score), output = Σ(weight × v)</p>' +
    '      <p class="explain">hover 公式里的关键项,观察下面 Q/K/V 表 / score / softmax 条 / 加权结果如何联动高亮。</p>' +
    '    </div>' +
    '    <div class="attention-panel" style="margin-bottom:1.2rem">' +
    '      <h3>第 0 步:每个词的 x 乘三张矩阵 → q / k / v</h3>' +
    '      <p class="explain" data-attention-mats style="font-family:var(--font-mono);font-size:0.86rem;line-height:1.7"></p>' +
    '      <div class="table-wrap" style="margin:0.6rem 0 0"><table class="calc-table" data-attention-qkv></table></div>' +
    '    </div>' +
    '    <div class="attention-grid">' +
    '      <div class="attention-panel"><h3>打分(q · k / √d)</h3><div class="matrix" data-score-matrix></div></div>' +
    '      <div class="attention-panel"><h3>归一化后权重(Softmax)</h3><div class="bars" data-softmax-bars></div></div>' +
    '      <div class="attention-panel"><h3>加权结果(Σ weight × v)</h3><div class="vector-box" data-attention-result></div><p class="explain" data-attention-explain></p></div>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function initAttention(root) {
    root.innerHTML = ATT_TPL;
    var $ = function (s) { return root.querySelector(s); };
    var $$ = function (s) { return root.querySelectorAll(s); };
    var state = { queryIndex: 4, temperature: 1, causal: false, project: true };

    var tokenPicker = $("[data-token-picker]"), sentenceStrip = $("[data-sentence-strip]");
    var scoreMatrix = $("[data-score-matrix]"), softmaxBars = $("[data-softmax-bars]");
    var attResult = $("[data-attention-result]"), attExplain = $("[data-attention-explain]");
    var fProj = $("[data-attention-formula-proj]"), fMain = $("[data-attention-formula-main]"), fSub = $("[data-attention-formula-sub]");
    var matsBox = $("[data-attention-mats]"), qkvTable = $("[data-attention-qkv]");

    function linkA(text, targets) { return '<span class="formula-link" data-att-link-targets="' + targets.join(",") + '">' + text + "</span>"; }
    function clearLinks() {
      $$(".formula-link[data-att-link-targets]").forEach(function (n) { n.classList.remove("is-hovered"); });
      $$(".token-chip, .matrix__cell, .bars__item, .vector-box, [data-att-link]").forEach(function (n) { n.classList.remove("is-linked"); });
    }
    function bindLinks() {
      clearLinks();
      $$(".formula-link[data-att-link-targets]").forEach(function (node) {
        var apply = function (active) {
          var targets = (node.dataset.attLinkTargets || "").split(",").map(function (s) { return s.trim(); }).filter(Boolean);
          node.classList.toggle("is-hovered", active);
          targets.forEach(function (target) {
            root.querySelectorAll('[data-att-link="' + target + '"]').forEach(function (elx) {
              elx.classList.toggle("is-linked", active);
              if (elx.tagName === "TD") elx.style.background = active ? "rgba(106, 195, 255, 0.16)" : "";
            });
          });
        };
        node.onmouseenter = function () { apply(true); };
        node.onmouseleave = function () { apply(false); };
      });
    }
    function idxTargets(prefix) { return attentionTokens.map(function (_, i) { return prefix + i; }); }
    function render() {
      tokenPicker.innerHTML = ""; sentenceStrip.innerHTML = ""; scoreMatrix.innerHTML = ""; softmaxBars.innerHTML = "";
      attentionTokens.forEach(function (token, index) {
        var button = document.createElement("button");
        button.type = "button"; button.textContent = index + ": " + token;
        button.className = index === state.queryIndex ? "is-active" : "";
        button.addEventListener("click", function () { state.queryIndex = index; render(); });
        tokenPicker.appendChild(button);
        var chip = document.createElement("div");
        chip.className = "token-chip " + (index === state.queryIndex ? "is-focus" : "");
        chip.textContent = token; chip.dataset.attLink = "token-" + index;
        sentenceStrip.appendChild(chip);
      });
      var out = attCompute(state.queryIndex, state.temperature, state.causal, state.project);
      var queryToken = attentionTokens[state.queryIndex];

      // 第 0 步: 投影矩阵 + Q/K/V 表
      matsBox.innerHTML = state.project
        ? "W<sub>Q</sub> = " + attFmtMat(attentionProjections.WQ) + "<br />W<sub>K</sub> = " + attFmtMat(attentionProjections.WK) + "<br />W<sub>V</sub> = " + attFmtMat(attentionProjections.WV) +
          '<br /><span style="font-family:var(--font-sans)">(示意数值,3×3;真实模型里这三张表是训练出来的)</span>'
        : 'W<sub>Q</sub> = W<sub>K</sub> = W<sub>V</sub> = I(单位矩阵)<br /><span style="font-family:var(--font-sans)">不投影:q、k、v 都等于原始向量 x,“问什么 / 挂什么标签 / 交什么内容”被迫是同一个东西。</span>';
      var html = "<thead><tr><th>token</th><th>x</th><th>q = x·W<sub>Q</sub></th><th>k = x·W<sub>K</sub></th><th>v = x·W<sub>V</sub></th></tr></thead><tbody>";
      out.rows.forEach(function (row, index) {
        var masked = out.scores[index] < -1e8;
        var isQuery = index === state.queryIndex;
        html += '<tr' + (masked ? ' style="opacity:0.45"' : "") + '><td data-att-link="row-' + index + '">' + row.token + (isQuery ? " ★" : "") + "</td>" +
          "<td>" + attFmtVec(row.x, 1) + "</td>" +
          '<td data-att-link="q-' + index + '"' + (isQuery ? ' class="is-hot"' : ' class="is-cold"') + ">" + attFmtVec(row.q, 2) + "</td>" +
          '<td data-att-link="k-' + index + '">' + attFmtVec(row.k, 2) + "</td>" +
          '<td data-att-link="v-' + index + '">' + attFmtVec(row.v, 2) + "</td></tr>";
      });
      qkvTable.innerHTML = html + "</tbody>";

      attentionTokens.forEach(function (token, index) {
        var scoreCell = document.createElement("div");
        scoreCell.className = "matrix__cell"; scoreCell.dataset.attLink = "score-" + index;
        scoreCell.innerHTML = "<strong>" + token + "</strong><span>" + (out.scores[index] < -1e8 ? "masked" : out.scores[index].toFixed(3)) + "</span>";
        scoreMatrix.appendChild(scoreCell);
        var bar = document.createElement("div");
        bar.className = "bars__item"; bar.dataset.attLink = "weight-" + index;
        bar.innerHTML = "<strong>" + token + "</strong><div>" + out.weights[index].toFixed(3) + '</div><div class="bars__track"><div class="bars__fill" style="width:' + out.weights[index] * 100 + '%"></div></div>';
        softmaxBars.appendChild(bar);
      });
      attResult.innerHTML = attFmtVec(out.result, 3) + '<div style="margin-top:0.5rem;font-size:0.82rem;color:var(--text-dim)">q(' + queryToken + ') = ' + attFmtVec(out.q, 2) + "</div>";
      attResult.dataset.attLink = "result";

      var bestIndex = 0;
      out.weights.forEach(function (w, i) { if (w > out.weights[bestIndex]) bestIndex = i; });
      attExplain.textContent = "当前 query 是 “" + queryToken + "”" + (state.project ? "(已投影)" : "(不投影,W = I)") +
        "。它的 q 和每个 k 做点积再除以 √3 得到 score,softmax 后权重最大的是 “" + attentionTokens[bestIndex] + "”(" + out.weights[bestIndex].toFixed(2) + ")。" +
        (state.project
          ? "取消上面的投影勾选,对比原始向量直接互点时权重有多平均。"
          : "原始向量彼此很像,权重几乎平均分;勾回投影,看 W 怎样把“想找什么”和“挂什么标签”拆开。");

      fProj.innerHTML = state.project
        ? linkA("q = x·W<sub>Q</sub>", ["q-" + state.queryIndex]) + ",  " + linkA("k = x·W<sub>K</sub>", idxTargets("k-")) + ",  " + linkA("v = x·W<sub>V</sub>", idxTargets("v-"))
        : linkA("W = I:q = k = v = x", idxTargets("row-"));
      fMain.innerHTML = linkA("q", ["token-" + state.queryIndex, "q-" + state.queryIndex]) + " · " + linkA("k", idxTargets("k-")) + " / √d → " + linkA("score", idxTargets("score-"));
      fSub.innerHTML = linkA("weight = softmax(score / T)", idxTargets("weight-")) + ", " + linkA("output = Σ(weight × v)", idxTargets("weight-").concat(idxTargets("v-")).concat(["result"]));
      bindLinks();
      $('[data-attention-read="temperature"]').textContent = state.temperature.toFixed(1);
    }
    $('[data-attention="temperature"]').addEventListener("input", function (e) { state.temperature = Number(e.target.value); render(); });
    $('[data-attention="causal"]').addEventListener("change", function (e) { state.causal = e.target.checked; render(); });
    $('[data-attention="project"]').addEventListener("change", function (e) { state.project = e.target.checked; render(); });
    render();
  }

  /* ===================== 4. 多头热力图 ===================== */
  var MULTI_TPL =
    '<div class="multihead">' +
    '  <div class="multihead__intro"><h3>为什么要多头(Multi-Head)</h3>' +
    '    <p>单头 attention 只有一种“关注视角”。多头的想法是:同一个 token,在不同子空间里学不同关系——一个头偏向“谁是主语”,一个头偏向“动作和宾语”,还有一个头更关注“位置或局部结构”。</p></div>' +
    '  <div class="multihead-flow" aria-label="多头注意力把同一输入分到多个 head">' +
    '    <svg viewBox="0 0 680 230" role="img">' +
    '      <defs>' +
    '        <marker id="mh-arrow" markerWidth="9" markerHeight="9" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#c4b7ff" /></marker>' +
    '        <marker id="mh-main-arrow" markerWidth="9" markerHeight="9" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#8499bd" /></marker>' +
    '      </defs>' +
    '      <rect x="36" y="92" width="150" height="44" rx="10" />' +
    '      <text x="111" y="111" text-anchor="middle">同一输入 X</text>' +
    '      <text x="111" y="127" text-anchor="middle" class="multihead-flow__sub">完整 token 表示</text>' +
    '      <line class="multihead-flow__main" x1="186" y1="114" x2="250" y2="114" marker-end="url(#mh-main-arrow)" />' +
    '      <line class="multihead-flow__split" x1="250" y1="54" x2="250" y2="174" />' +
    '      <line class="multihead-flow__head" x1="250" y1="54" x2="330" y2="54" marker-end="url(#mh-arrow)" />' +
    '      <line class="multihead-flow__head" x1="250" y1="114" x2="330" y2="114" marker-end="url(#mh-arrow)" />' +
    '      <line class="multihead-flow__head" x1="250" y1="174" x2="330" y2="174" marker-end="url(#mh-arrow)" />' +
    '      <g class="multihead-flow__heads">' +
    '        <rect x="330" y="32" width="120" height="44" rx="10" />' +
    '        <text x="390" y="50" text-anchor="middle">Head 1</text>' +
    '        <text x="390" y="66" text-anchor="middle">Q1/K1/V1</text>' +
    '        <rect x="330" y="92" width="120" height="44" rx="10" />' +
    '        <text x="390" y="110" text-anchor="middle">Head 2</text>' +
    '        <text x="390" y="126" text-anchor="middle">Q2/K2/V2</text>' +
    '        <rect x="330" y="152" width="120" height="44" rx="10" />' +
    '        <text x="390" y="170" text-anchor="middle">Head 3</text>' +
    '        <text x="390" y="186" text-anchor="middle">Q3/K3/V3</text>' +
    '      </g>' +
    '      <line class="multihead-flow__main" x1="450" y1="54" x2="530" y2="114" marker-end="url(#mh-main-arrow)" />' +
    '      <line class="multihead-flow__main" x1="450" y1="114" x2="530" y2="114" marker-end="url(#mh-main-arrow)" />' +
    '      <line class="multihead-flow__main" x1="450" y1="174" x2="530" y2="114" marker-end="url(#mh-main-arrow)" />' +
    '      <rect x="530" y="92" width="120" height="44" rx="10" />' +
    '      <text x="590" y="110" text-anchor="middle">Concat + W<tspan baseline-shift="sub">O</tspan></text>' +
    '      <text x="590" y="126" text-anchor="middle" class="multihead-flow__sub">拼接再融合</text>' +
    '    </svg>' +
    '  </div>' +
    '  <div class="multihead__grid">' +
    '    <div class="multihead__panel"><h3>头选择</h3><div class="token-picker" data-head-picker></div><p class="explain" data-head-summary></p></div>' +
    '    <div class="multihead__panel"><h3>每个头的注意力热度</h3><div class="head-heatmaps" data-head-heatmaps></div></div>' +
    '  </div>' +
    '</div>';

  function initMultihead(root) {
    root.innerHTML = MULTI_TPL;
    var headPicker = root.querySelector("[data-head-picker]");
    var headHeatmaps = root.querySelector("[data-head-heatmaps]");
    var headSummary = root.querySelector("[data-head-summary]");
    var state = { headIndex: 0 };
    function render() {
      headPicker.innerHTML = ""; headHeatmaps.innerHTML = "";
      multiHeadPatterns.forEach(function (head, index) {
        var button = document.createElement("button");
        button.type = "button"; button.textContent = head.name;
        button.className = index === state.headIndex ? "is-active" : "";
        button.addEventListener("click", function () { state.headIndex = index; render(); });
        headPicker.appendChild(button);
      });
      multiHeadPatterns.forEach(function (head) {
        var panel = document.createElement("article");
        panel.className = "heatmap"; panel.innerHTML = "<h4>" + head.name + "</h4>";
        var grid = document.createElement("div"); grid.className = "heatmap__grid";
        head.weight.forEach(function (row, rowIndex) {
          var rowNode = document.createElement("div"); rowNode.className = "heatmap__row";
          var label = document.createElement("div"); label.className = "heatmap__label"; label.textContent = attentionTokens[rowIndex];
          rowNode.appendChild(label);
          row.forEach(function (value) {
            var cell = document.createElement("div"); cell.className = "heatmap__cell";
            var alpha = 0.14 + value * 0.86;
            cell.style.background = "rgba(106, 195, 255, " + alpha + ")";
            cell.style.color = value > 0.55 ? "#04111c" : "#f5fbff";
            cell.textContent = value.toFixed(2);
            rowNode.appendChild(cell);
          });
          grid.appendChild(rowNode);
        });
        panel.appendChild(grid); headHeatmaps.appendChild(panel);
      });
      var focusHead = multiHeadPatterns[state.headIndex];
      headSummary.textContent = focusHead.name + ": " + focusHead.summary;
    }
    render();
  }

  /* ===================== 5. 真实 attention 权重回放 ===================== */
  var REAL_TPL =
    '<div class="real-attention">' +
    '  <div class="real-attention__toolbar">' +
    '    <label>选择 attention JSON<input type="file" accept=".json,application/json" data-real-attention-file /></label>' +
    '    <button class="button button--ghost" type="button" data-real-attention-load>读取内置样例</button>' +
    '    <button class="button button--ghost" type="button" data-real-attention-prev>上一步</button>' +
    '    <button class="button button--ghost" type="button" data-real-attention-next>下一步</button>' +
    '    <div class="propagation__status" data-real-attention-step>当前还没有生成步骤</div>' +
    '  </div>' +
    '  <p class="explain" data-real-attention-status>还没有加载真实权重。你可以选择一个导出的 JSON 文件,或尝试读取内置样例。</p>' +
    '  <div class="real-attention__content" data-real-attention-content></div>' +
    '</div>';

  function initRealAttention(root) {
    root.innerHTML = REAL_TPL;
    var $ = function (s) { return root.querySelector(s); };
    var fileInput = $("[data-real-attention-file]");
    var loadBtn = $("[data-real-attention-load]");
    var prevBtn = $("[data-real-attention-prev]");
    var nextBtn = $("[data-real-attention-next]");
    var stepLabel = $("[data-real-attention-step]");
    var statusLabel = $("[data-real-attention-status]");
    var content = $("[data-real-attention-content]");
    var state = { data: null, stepIndex: 0 };

    function render(data) {
      content.innerHTML = "";
      if (!data || !Array.isArray(data.tokens) || !Array.isArray(data.layers)) { statusLabel.textContent = "attention JSON 结构不正确。"; return; }
      var stepData = Array.isArray(data.steps) && data.steps.length > 0 ? data.steps[state.stepIndex] : null;
      var tokens = stepData ? stepData.context_tokens : data.tokens;
      var layers = stepData ? stepData.layers : data.layers;
      statusLabel.textContent = "已加载真实样例:backbone = " + (data.backbone || "unknown") + ",token 数 = " + tokens.length;
      if (stepData) stepLabel.textContent = "当前步骤:" + (state.stepIndex + 1) + " / " + data.steps.length + ",预测下一个 token = " + stepData.predicted_token;
      else stepLabel.textContent = "当前展示最终整段 attention 权重";
      layers.forEach(function (layer) {
        var layerNode = document.createElement("section"); layerNode.className = "real-attention__layer";
        layerNode.innerHTML = "<h3>Layer " + layer.layer_index + "</h3>";
        var heatmaps = document.createElement("div"); heatmaps.className = "head-heatmaps";
        layer.heads.forEach(function (head, headIndex) {
          var panel = document.createElement("article"); panel.className = "heatmap"; panel.innerHTML = "<h4>Head " + headIndex + "</h4>";
          var grid = document.createElement("div"); grid.className = "heatmap__grid";
          head.forEach(function (row, rowIndex) {
            var rowNode = document.createElement("div"); rowNode.className = "heatmap__row";
            var label = document.createElement("div"); label.className = "heatmap__label"; label.textContent = tokens[rowIndex];
            rowNode.appendChild(label);
            row.forEach(function (value) {
              var cell = document.createElement("div"); cell.className = "heatmap__cell";
              var alpha = 0.14 + Number(value) * 0.86;
              cell.style.background = "rgba(106, 195, 255, " + alpha + ")";
              cell.style.color = Number(value) > 0.55 ? "#04111c" : "#f5fbff";
              cell.textContent = Number(value).toFixed(2);
              rowNode.appendChild(cell);
            });
            grid.appendChild(rowNode);
          });
          panel.appendChild(grid); heatmaps.appendChild(panel);
        });
        layerNode.appendChild(heatmaps); content.appendChild(layerNode);
      });
    }
    function apply(data) { state.data = data; state.stepIndex = 0; render(data); }

    fileInput.addEventListener("change", function (event) {
      var file = event.target.files && event.target.files[0];
      if (!file) return;
      file.text().then(function (text) { apply(JSON.parse(text)); }).catch(function (error) { statusLabel.textContent = "读取文件失败:" + error.message; });
    });
    loadBtn.addEventListener("click", function () {
      fetch("assets/attention-sample.json").then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); }).then(apply).catch(function (error) {
        statusLabel.textContent = "读取内置样例失败:" + error.message + "。如果你是直接 file:// 打开页面,请改用本地静态服务器,或手动选择 JSON 文件。";
      });
    });
    prevBtn.addEventListener("click", function () { if (!state.data || !Array.isArray(state.data.steps) || !state.data.steps.length) return; state.stepIndex = Math.max(0, state.stepIndex - 1); render(state.data); });
    nextBtn.addEventListener("click", function () { if (!state.data || !Array.isArray(state.data.steps) || !state.data.steps.length) return; state.stepIndex = Math.min(state.data.steps.length - 1, state.stepIndex + 1); render(state.data); });
  }

  /* ===================== 激活函数曲线实验台 ===================== */
  var ACTC_TPL =
    '<div class="lab">' +
    '  <div class="lab__controls">' +
    '    <label>激活函数' +
    '      <select data-actc="fn">' +
    '        <option value="sigmoid">Sigmoid</option>' +
    '        <option value="tanh">Tanh</option>' +
    '        <option value="relu">ReLU</option>' +
    '        <option value="leaky_relu">LeakyReLU</option>' +
    '        <option value="gelu">GELU</option>' +
    '      </select>' +
    '    </label>' +
    '    <label>取值点 x<input type="range" min="-4" max="4" step="0.1" value="1.0" data-actc="x" /><span class="lab__value" data-actc-read="x"></span></label>' +
    '  </div>' +
    '  <div class="lab__viz">' +
    '    <div class="formula-card">' +
    '      <div data-actc-plot></div>' +
    '      <p class="formula" data-actc-formula></p>' +
    '      <p class="explain" data-actc-explain></p>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function actFn(x, name) {
    if (name === "relu") return Math.max(0, x);
    if (name === "tanh") return Math.tanh(x);
    if (name === "leaky_relu") return x > 0 ? x : 0.01 * x;
    if (name === "gelu") {
      var s = x < 0 ? -1 : 1, ax = Math.abs(x / Math.SQRT2), t = 1 / (1 + 0.3275911 * ax);
      var erf = s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax));
      return 0.5 * x * (1 + erf);
    }
    return 1 / (1 + Math.exp(-x));
  }

  function initActivationCurve(root) {
    root.innerHTML = ACTC_TPL;
    var state = { fn: "sigmoid", x: 1.0 };
    var W = 520, H = 250, padL = 34, padR = 14, padT = 14, padB = 24;
    var xMin = -4, xMax = 4, yMin = -1.5, yMax = 4.2;
    function PX(x) { return padL + (x - xMin) / (xMax - xMin) * (W - padL - padR); }
    function PY(y) { return padT + (yMax - y) / (yMax - yMin) * (H - padT - padB); }
    function clampY(y) { return Math.max(yMin, Math.min(yMax, y)); }
    function render() {
      root.querySelector('[data-actc-read="x"]').textContent = state.x.toFixed(2);
      var pts = [];
      for (var i = 0; i <= 120; i++) {
        var xx = xMin + (xMax - xMin) * i / 120;
        pts.push(PX(xx).toFixed(1) + "," + PY(clampY(actFn(xx, state.fn))).toFixed(1));
      }
      var fx = actFn(state.x, state.fn);
      var h = 1e-3, d = (actFn(state.x + h, state.fn) - actFn(state.x - h, state.fn)) / (2 * h);
      var tx1 = state.x - 0.9, tx2 = state.x + 0.9;
      var ty1 = fx + d * (tx1 - state.x), ty2 = fx + d * (tx2 - state.x);
      var svg =
        '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="激活函数曲线" style="width:100%;height:auto;display:block">' +
        '<line x1="' + PX(xMin) + '" y1="' + PY(0) + '" x2="' + PX(xMax) + '" y2="' + PY(0) + '" stroke="#46587a" stroke-width="1"/>' +
        '<line x1="' + PX(0) + '" y1="' + padT + '" x2="' + PX(0) + '" y2="' + (H - padB) + '" stroke="#46587a" stroke-width="1"/>' +
        '<polyline points="' + pts.join(" ") + '" fill="none" stroke="#6ac3ff" stroke-width="2.5"/>' +
        '<line x1="' + PX(tx1) + '" y1="' + PY(clampY(ty1)) + '" x2="' + PX(tx2) + '" y2="' + PY(clampY(ty2)) + '" stroke="#8ef0d1" stroke-width="2" stroke-dasharray="4 3"/>' +
        '<circle cx="' + PX(state.x) + '" cy="' + PY(clampY(fx)) + '" r="5" fill="#ffcf72"/>' +
        "</svg>";
      root.querySelector("[data-actc-plot]").innerHTML = svg;
      root.querySelector("[data-actc-formula]").textContent =
        "f(" + state.x.toFixed(2) + ") = " + fx.toFixed(3) + "    f′(" + state.x.toFixed(2) + ") = " + d.toFixed(3) + " (切线斜率)";
      root.querySelector("[data-actc-explain]").textContent = Math.abs(d) < 0.05
        ? "此处曲线几乎是平的、导数≈0 → 反向传播的梯度会在这里“断流”(梯度消失)。拖到中间试试。"
        : "此处曲线有明显斜率、导数≠0 → 梯度能顺畅地传回去。拖到两端(尤其 Sigmoid/Tanh)看它怎么变平。";
    }
    root.querySelectorAll("[data-actc]").forEach(function (c) {
      c.addEventListener("input", function () {
        var k = c.getAttribute("data-actc");
        state[k] = k === "x" ? parseFloat(c.value) : c.value;
        render();
      });
    });
    render();
  }

  /* ===================== 梯度下降实验台 ===================== */
  var GD_TPL =
    '<div class="lab">' +
    '  <div class="lab__controls">' +
    '    <label>学习率 η<input type="range" min="0.2" max="12" step="0.2" value="1.0" data-gd="lr" /><span class="lab__value" data-gd-read="lr"></span></label>' +
    '    <div class="lab__btns">' +
    '      <button type="button" class="button button--primary" data-gd-act="step">走一步</button>' +
    '      <button type="button" class="button button--ghost" data-gd-act="run">自动跑</button>' +
    '      <button type="button" class="button button--ghost" data-gd-act="reset">重置</button>' +
    '    </div>' +
    '  </div>' +
    '  <div class="lab__viz">' +
    '    <div class="formula-card">' +
    '      <div data-gd-plot></div>' +
    '      <p class="explain" data-gd-explain></p>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function initGradientDescent(root) {
    root.innerHTML = GD_TPL;
    var START = -4.4;
    var state = { lr: 1.0, w: START, hist: [START], diverged: false };
    function f(w) { return 0.1 * w * w; }
    function df(w) { return 0.2 * w; }
    var W = 520, H = 250, padL = 30, padR = 14, padT = 14, padB = 24;
    var xMin = -5, xMax = 5, yMin = 0, yMax = 2.7;
    function PX(x) { return padL + (x - xMin) / (xMax - xMin) * (W - padL - padR); }
    function PY(y) { return padT + (yMax - y) / (yMax - yMin) * (H - padT - padB); }
    function cx(x) { return Math.max(xMin, Math.min(xMax, x)); }
    function render() {
      root.querySelector('[data-gd-read="lr"]').textContent = state.lr.toFixed(1);
      var pts = [];
      for (var i = 0; i <= 120; i++) {
        var xx = xMin + (xMax - xMin) * i / 120;
        pts.push(PX(xx).toFixed(1) + "," + PY(Math.min(yMax, f(xx))).toFixed(1));
      }
      var dots = "", path = "";
      state.hist.forEach(function (w, i) {
        var X = PX(cx(w)), Y = PY(Math.min(yMax, f(cx(w))));
        path += (i === 0 ? "M" : "L") + X.toFixed(1) + "," + Y.toFixed(1) + " ";
        dots += '<circle cx="' + X.toFixed(1) + '" cy="' + Y.toFixed(1) + '" r="3" fill="#8ef0d1" opacity="0.7"/>';
      });
      var cw = state.hist[state.hist.length - 1];
      var svg =
        '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="梯度下降" style="width:100%;height:auto;display:block">' +
        '<polyline points="' + pts.join(" ") + '" fill="none" stroke="#6ac3ff" stroke-width="2.5"/>' +
        '<path d="' + path + '" fill="none" stroke="#8ef0d1" stroke-width="1.4" stroke-dasharray="3 3"/>' +
        dots +
        '<circle cx="' + PX(cx(cw)).toFixed(1) + '" cy="' + PY(Math.min(yMax, f(cx(cw)))).toFixed(1) + '" r="6" fill="#ffcf72"/>' +
        "</svg>";
      root.querySelector("[data-gd-plot]").innerHTML = svg;
      var msg;
      if (state.diverged) msg = "学习率太大,球冲出了谷底、损失反而越来越大 → 发散了!调小 η 再重置试试。";
      else if (Math.abs(df(cw)) < 0.05) msg = "梯度≈0,已经滑到谷底附近,基本收敛。step = " + (state.hist.length - 1) + "。";
      else msg = "还在下坡:step = " + (state.hist.length - 1) + ",w = " + cw.toFixed(2) + ",loss = " + f(cw).toFixed(3) + "。";
      root.querySelector("[data-gd-explain]").textContent = msg;
    }
    function step() {
      if (state.diverged) return;
      var g = df(state.w);
      state.w = state.w - state.lr * g;
      state.hist.push(state.w);
      if (Math.abs(state.w) > 30) state.diverged = true;
      render();
    }
    function reset() { state.w = START; state.hist = [START]; state.diverged = false; render(); }
    root.querySelector('[data-gd="lr"]').addEventListener("input", function () {
      state.lr = parseFloat(this.value); render();
    });
    root.querySelectorAll("[data-gd-act]").forEach(function (b) {
      b.addEventListener("click", function () {
        var act = b.getAttribute("data-gd-act");
        if (act === "step") step();
        else if (act === "reset") reset();
        else if (act === "run") {
          var n = 0;
          (function loop() {
            if (n++ >= 20 || state.diverged) return;
            step();
            setTimeout(loop, 140);
          })();
        }
      });
    });
    render();
  }

  /* ===================== 语料清洗(第 20 章) ===================== */
  var CLEAN_TPL =
    '<div class="lab">' +
    '  <div class="lab__controls">' +
    '    <p class="explain">下面是 8 条「刚爬下来」的原始文本。逐个打开过滤器,看脏数据<strong>按什么方法、什么判据</strong>被剥掉:</p>' +
    '    <label class="checkbox"><input type="checkbox" data-clean="nav" />抽正文 · 去网页模板/导航</label>' +
    '    <label class="checkbox"><input type="checkbox" data-clean="lowq" />质量过滤 · 规则+分类器</label>' +
    '    <label class="checkbox"><input type="checkbox" data-clean="dedup" />精确去重 · 哈希</label>' +
    '    <label class="checkbox"><input type="checkbox" data-clean="neardup" />近似去重 · MinHash/Jaccard</label>' +
    '    <label class="checkbox"><input type="checkbox" data-clean="pii" />隐私过滤 · 正则+NER</label>' +
    '  </div>' +
    '  <div class="lab__viz">' +
    '    <div class="formula-card">' +
    '      <h3>清洗结果</h3>' +
    '      <p class="explain" data-clean-stat></p>' +
    '      <div class="clean-list" data-clean-out></div>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function initCorpusClean(root) {
    root.innerHTML = CLEAN_TPL;
    // method: 触发它的过滤器; how: 这条“凭什么被判掉”的白箱说明
    var RAW = [
      { kind: "keep", text: "反向传播通过链式法则,把输出层的误差一层层传回每一个参数。" },
      { kind: "nav", method: "nav", text: "首页 > 教程 > 深度学习    登录 | 注册 | 关于我们 | 联系我们",
        how: "正文抽取:文本块太短、链接/符号占比过高,判为模板碎块" },
      { kind: "lowq", method: "lowq", text: "【劲爆】三天学会 AI!点击领取内部绝密资料,加微信限时免费领!!!",
        how: "质量过滤:命中脏词表(领取/限时/免费)+ 感叹号密度过高,分类器判低质" },
      { kind: "keep", text: "梯度下降沿损失下降最快的方向更新权重,学习率决定每一步走多远。" },
      { kind: "dedup", method: "dedup", text: "反向传播通过链式法则,把输出层的误差一层层传回每一个参数。",
        how: "精确去重:哈希值与第 1 条完全相同(逐字一致)" },
      { kind: "lowq", method: "lowq", text: "这个文章是非常好的关于神经网络,你应该去阅读它因为对学习很有帮助的。",
        how: "质量过滤:机器翻译腔,语言模型困惑度偏高,信息密度低" },
      { kind: "neardup", method: "neardup", text: "反向传播利用链式法则,将输出层误差逐层回传到每个参数。(某站转载)",
        how: "近似去重:与第 1 条 n-gram Jaccard ≈ 0.82 > 0.8 阈值,判为改写转载" },
      { kind: "pii", method: "pii", text: "作者微信 lei_1990,手机 138-0013-8000,家住北京市海淀区中关村。",
        how: "隐私过滤:正则命中手机号,NER 识别到人名/地址" }
    ];
    var LABELS = {
      keep: "正文", nav: "网页模板", lowq: "广告/低质",
      dedup: "完全重复", neardup: "近似重复", pii: "隐私信息"
    };
    var state = { nav: false, lowq: false, dedup: false, neardup: false, pii: false };
    var out = root.querySelector("[data-clean-out]");
    var stat = root.querySelector("[data-clean-stat]");

    function render() {
      var kept = 0, html = "";
      RAW.forEach(function (row) {
        var dropped = !!row.method && state[row.method];
        if (!dropped) kept++;
        html +=
          '<div class="clean-row ' + (dropped ? "clean-row--drop" : "clean-row--keep") + '">' +
          '<span class="clean-row__tag">' + LABELS[row.kind] + "</span>" +
          '<span class="clean-row__text">' + row.text + "</span>" +
          (dropped ? '<span class="clean-row__how">✕ ' + row.how + "</span>" : "") +
          "</div>";
      });
      out.innerHTML = html;
      var pct = Math.round((kept / RAW.length) * 100);
      stat.innerHTML =
        "原始 " + RAW.length + " 条 → 保留 <strong>" + kept + "</strong> 条(保留率 " + pct + "%)。" +
        (kept === 2
          ? "五道过滤器全开后只剩两条真正的正文——每条被丢的下面都写清了「按什么方法、什么判据」丢的。"
          : "勾选左侧过滤器,被丢的行会显示它<strong>凭什么被判掉</strong>(哈希 / Jaccard / 规则 / 正则)。");
    }

    root.querySelectorAll("[data-clean]").forEach(function (control) {
      control.addEventListener("change", function () {
        state[control.dataset.clean] = control.checked;
        render();
      });
    });
    render();
  }

  /* ===================== 书页 Demo: MNIST ===================== */
  var MNIST_TPL =
    '<div class="lab lab--demo">' +
    '  <div class="lab__controls lab__controls--demo">' +
    '    <div class="demo-toolbar">' +
    '      <button type="button" class="button button--ghost" data-mnist-act="clear">清除重写</button>' +
    '    </div>' +
    '    <p class="explain" data-mnist-status>正在加载模型…</p>' +
    '  </div>' +
    '  <div class="lab__viz lab__viz--demo-grid">' +
    '    <div class="formula-card">' +
    '      <h3>手写输入</h3>' +
    '      <div class="mnist-demo__canvas-wrap">' +
    '        <canvas class="mnist-demo__canvas" width="280" height="280" data-mnist-canvas></canvas>' +
    '        <span class="mnist-demo__hint" data-mnist-hint>在这里写一个 0-9 的数字</span>' +
    '      </div>' +
    '      <div class="mnist-demo__preview-row">' +
    '        <canvas class="mnist-demo__preview" width="28" height="28" data-mnist-preview></canvas>' +
    '        <p class="explain" data-mnist-meta>右侧会显示当前画板下采样到 28x28 后的模型输入。</p>' +
    '      </div>' +
    '    </div>' +
    '    <div class="formula-card">' +
    '      <h3>预测结果</h3>' +
    '      <p class="formula" data-mnist-prediction>—</p>' +
    '      <div class="mnist-demo__bars" data-mnist-bars></div>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function initMnistDemo(root) {
    root.innerHTML = MNIST_TPL;
    var modelPath = "assets/demos/mnist/model.json";
    var SIZE = 280;
    var state = {
      model: null,
      drawing: false,
      hasInk: false,
      lastPoint: null
    };
    var canvas = root.querySelector("[data-mnist-canvas]");
    var ctx = canvas.getContext("2d");
    var preview = root.querySelector("[data-mnist-preview]");
    var previewCtx = preview.getContext("2d");
    var hint = root.querySelector("[data-mnist-hint]");

    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = 18;
    ctx.strokeStyle = "#f8fbff";
    ctx.fillStyle = ctx.strokeStyle;

    function activateValue(x) {
      var name = state.model && state.model.config && state.model.config.activation;
      if (name === "relu") return x > 0 ? x : 0;
      if (name === "tanh") return Math.tanh(x);
      if (name === "leaky_relu") return x > 0 ? x : 0.01 * x;
      if (name === "gelu") {
        var sign = x < 0 ? -1 : 1;
        var ax = Math.abs(x / Math.SQRT2);
        var t = 1 / (1 + 0.3275911 * ax);
        var erfApprox =
          sign *
          (1 -
            ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
              0.254829592) * t * Math.exp(-ax * ax));
        return 0.5 * x * (1 + erfApprox);
      }
      return 1 / (1 + Math.exp(-x));
    }

    function softmax(values) {
      var maxValue = Math.max.apply(null, values);
      var exps = values.map(function (v) { return Math.exp(v - maxValue); });
      var sum = exps.reduce(function (a, b) { return a + b; }, 0);
      return exps.map(function (v) { return v / sum; });
    }

    function forward(pixels) {
      var layers = [];
      layers.push(pixels);
      for (var layer = 1; layer < state.model.weights.length; layer++) {
        var weight = state.model.weights[layer];
        var bias = state.model.biases[layer];
        var input = layers[layer - 1];
        var output = new Array(weight.length).fill(0);
        var isLastLayer = layer + 1 === state.model.weights.length;
        for (var row = 0; row < weight.length; row++) {
          var sum = bias[row];
          for (var col = 0; col < weight[row].length; col++) {
            sum += weight[row][col] * input[col];
          }
          if (isLastLayer) {
            output[row] = state.model.config && state.model.config.softmax === "none"
              ? activateValue(sum)
              : sum;
          } else {
            output[row] = activateValue(sum);
          }
        }
        layers.push(output);
      }
      var logits = layers[layers.length - 1];
      return state.model.config && state.model.config.softmax === "none" ? logits : softmax(logits);
    }

    function normalizeOutput(values) {
      if (state.model && state.model.config && state.model.config.softmax === "none") {
        var clipped = values.map(function (value) { return Math.max(0, value); });
        var total = clipped.reduce(function (acc, value) { return acc + value; }, 0);
        if (total > 0) {
          return clipped.map(function (value) { return value / total; });
        }
      }
      var sum = values.reduce(function (acc, value) { return acc + value; }, 0);
      var minValue = Math.min.apply(null, values);
      if (minValue >= 0 && sum > 0.99 && sum < 1.01) {
        return values;
      }
      return softmax(values);
    }

    function eventPoint(event) {
      var rect = canvas.getBoundingClientRect();
      var point = event.touches ? event.touches[0] : event;
      return {
        x: (point.clientX - rect.left) * (SIZE / rect.width),
        y: (point.clientY - rect.top) * (SIZE / rect.height)
      };
    }

    function startDrawing(event) {
      event.preventDefault();
      if (!state.model) return;
      state.drawing = true;
      state.hasInk = true;
      state.lastPoint = eventPoint(event);
      hint.classList.add("is-hidden");
      ctx.beginPath();
      ctx.arc(state.lastPoint.x, state.lastPoint.y, ctx.lineWidth / 2, 0, Math.PI * 2);
      ctx.fill();
    }

    function moveDrawing(event) {
      if (!state.drawing) return;
      event.preventDefault();
      var point = eventPoint(event);
      ctx.beginPath();
      ctx.moveTo(state.lastPoint.x, state.lastPoint.y);
      ctx.lineTo(point.x, point.y);
      ctx.stroke();
      state.lastPoint = point;
    }

    function endDrawing(event) {
      if (!state.drawing) return;
      event.preventDefault();
      state.drawing = false;
      predictCurrentInput();
    }

    function clearAll() {
      ctx.clearRect(0, 0, SIZE, SIZE);
      previewCtx.clearRect(0, 0, 28, 28);
      state.hasInk = false;
      state.lastPoint = null;
      hint.classList.remove("is-hidden");
      renderBars(new Array(10).fill(0), -1);
      root.querySelector("[data-mnist-prediction]").textContent = "等待输入";
      root.querySelector("[data-mnist-meta]").textContent =
        "右侧会显示当前画板下采样到 28x28 后的模型输入。";
      if (state.model) {
        root.querySelector("[data-mnist-status]").textContent =
          "模型已加载。直接在画板上写数字，松手后会在浏览器里完成一次前向推理。";
      }
    }

    function extractPixels() {
      var img = ctx.getImageData(0, 0, SIZE, SIZE).data;
      var minX = SIZE;
      var minY = SIZE;
      var maxX = -1;
      var maxY = -1;
      for (var y = 0; y < SIZE; y++) {
        for (var x = 0; x < SIZE; x++) {
          if (img[(y * SIZE + x) * 4 + 3] > 32) {
            if (x < minX) minX = x;
            if (y < minY) minY = y;
            if (x > maxX) maxX = x;
            if (y > maxY) maxY = y;
          }
        }
      }
      var pixels = new Array(28 * 28).fill(0);
      if (maxX < 0) return pixels;

      var bw = maxX - minX + 1;
      var bh = maxY - minY + 1;
      var scale = 20 / Math.max(bw, bh);
      var dw = Math.max(1, Math.round(bw * scale));
      var dh = Math.max(1, Math.round(bh * scale));
      var tmp = document.createElement("canvas");
      tmp.width = 28;
      tmp.height = 28;
      var tmpCtx = tmp.getContext("2d");
      tmpCtx.imageSmoothingEnabled = true;
      var dx = Math.floor((28 - dw) / 2);
      var dy = Math.floor((28 - dh) / 2);
      tmpCtx.drawImage(canvas, minX, minY, bw, bh, dx, dy, dw, dh);

      var data = tmpCtx.getImageData(0, 0, 28, 28).data;
      var dense = new Array(28 * 28).fill(0);
      var sx = 0;
      var sy = 0;
      var mass = 0;
      for (var py = 0; py < 28; py++) {
        for (var px = 0; px < 28; px++) {
          var value = data[(py * 28 + px) * 4 + 3] / 255;
          if (value <= 0.08) continue;
          dense[py * 28 + px] = value;
          sx += px * value;
          sy += py * value;
          mass += value;
        }
      }
      if (mass <= 0) return pixels;

      var shiftX = Math.round(14 - sx / mass);
      var shiftY = Math.round(14 - sy / mass);
      for (var row = 0; row < 28; row++) {
        for (var col = 0; col < 28; col++) {
          var source = dense[row * 28 + col];
          if (source <= 0) continue;
          var ny = row + shiftY;
          var nx = col + shiftX;
          if (ny >= 0 && ny < 28 && nx >= 0 && nx < 28) {
            pixels[ny * 28 + nx] = Math.max(pixels[ny * 28 + nx], source);
          }
        }
      }
      return pixels;
    }

    function renderPreview(pixels) {
      var im = previewCtx.createImageData(28, 28);
      for (var y = 0; y < 28; y++) {
        for (var x = 0; x < 28; x++) {
          var value = pixels[y * 28 + x];
          var shade = Math.round(value * 255);
          var idx = (y * 28 + x) * 4;
          im.data[idx] = shade;
          im.data[idx + 1] = shade;
          im.data[idx + 2] = shade;
          im.data[idx + 3] = 255;
        }
      }
      previewCtx.putImageData(im, 0, 0);
    }

    function renderBars(probs, prediction) {
      var bars = root.querySelector("[data-mnist-bars]");
      bars.innerHTML = probs.map(function (p, idx) {
        var active = idx === prediction ? " mnist-demo__bar--top" : "";
        return '<div class="mnist-demo__bar-row"><span class="mnist-demo__bar-label">' + idx +
          '</span><div class="mnist-demo__bar-track"><div class="mnist-demo__bar' + active +
          '" style="width:' + (p * 100).toFixed(2) + '%"></div></div><span class="mnist-demo__bar-value">' +
          (p * 100).toFixed(1) + '%</span></div>';
      }).join("");
    }

    function predictCurrentInput() {
      if (!state.model) {
        return;
      }
      if (!state.hasInk) {
        root.querySelector("[data-mnist-status]").textContent = "请先在画板上写一个数字。";
        return;
      }
      var pixels = extractPixels();
      renderPreview(pixels);
      var outputs = forward(pixels);
      var probs = normalizeOutput(outputs);
      var prediction = 0;
      for (var i = 1; i < outputs.length; i++) {
        if (outputs[i] > outputs[prediction]) prediction = i;
      }
      renderBars(probs, prediction);
      root.querySelector("[data-mnist-status]").textContent =
        "已用当前手写输入完成一次前向推理。继续补笔或清除重写都可以。";
      root.querySelector("[data-mnist-meta]").textContent =
        "当前笔迹已裁剪、缩放并居中到 28x28，和 C++ MNIST demo 的输入维度一致。";
      root.querySelector("[data-mnist-prediction]").textContent =
        (state.model.config && state.model.config.softmax === "none"
          ? "预测 " + prediction + " · 相对分数 " + (probs[prediction] * 100).toFixed(1) + "%"
          : "预测 " + prediction + " · 置信度 " + (probs[prediction] * 100).toFixed(1) + "%");
    }

    function loadModel() {
      loadDemoJsonWithFallback(modelPath)
        .then(function (data) {
          state.model = data;
          root.querySelector("[data-mnist-status]").textContent =
            "模型已加载。直接在画板上写数字，松手后会在浏览器里完成一次前向推理。";
          clearAll();
        })
        .catch(function (err) {
          root.querySelector("[data-mnist-status]").textContent =
            "演示资源未就绪: " + err.message + "。Pages workflow 发布成功后这里会自动可用。";
        });
    }

    canvas.addEventListener("mousedown", startDrawing);
    canvas.addEventListener("mousemove", moveDrawing);
    window.addEventListener("mouseup", endDrawing);
    canvas.addEventListener("touchstart", startDrawing, { passive: false });
    canvas.addEventListener("touchmove", moveDrawing, { passive: false });
    canvas.addEventListener("touchend", endDrawing, { passive: false });
    canvas.addEventListener("touchcancel", endDrawing, { passive: false });

    root.addEventListener("click", function (event) {
      var actionButton = event.target.closest("[data-mnist-act]");
      if (!actionButton) return;
      var action = actionButton.getAttribute("data-mnist-act");
      if (action === "clear") {
        clearAll();
      }
    });

    renderBars(new Array(10).fill(0), -1);
    loadModel();
  }

  /* ===================== 书页 Demo: TicTacToe ===================== */
  var TICTACTOE_TPL =
    '<div class="lab lab--demo">' +
    '  <div class="lab__controls lab__controls--demo">' +
    '    <div class="demo-toolbar">' +
    '      <button type="button" class="button button--primary" data-ttt-act="reset">重新开局</button>' +
    '      <button type="button" class="button button--ghost" data-ttt-act="show-values">切换 Q 值显示</button>' +
    '    </div>' +
    '    <p class="explain" data-ttt-status>正在加载 Q 表…</p>' +
    '  </div>' +
    '  <div class="lab__viz lab__viz--demo-grid">' +
    '    <div class="formula-card">' +
    '      <h3>对局棋盘</h3>' +
    '      <div class="ttt-demo__board" data-ttt-board></div>' +
    '      <p class="explain" data-ttt-meta></p>' +
    '    </div>' +
    '    <div class="formula-card">' +
    '      <h3>当前状态 Q 值</h3>' +
    '      <div class="ttt-demo__values" data-ttt-values></div>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function initTictactoeDemo(root) {
    root.innerHTML = TICTACTOE_TPL;
    var dataPath = "assets/demos/tictactoe/q_table.json";
    var WIN_LINES = [
      [0, 1, 2], [3, 4, 5], [6, 7, 8],
      [0, 3, 6], [1, 4, 7], [2, 5, 8],
      [0, 4, 8], [2, 4, 6]
    ];
    var state = {
      data: null,
      board: new Array(9).fill(0),
      showValues: true,
      message: "",
      agentViewBoard: null
    };

    function legalActions(board) {
      var out = [];
      for (var i = 0; i < 9; i++) if (board[i] === 0) out.push(i);
      return out;
    }

    function encodeBoard(board) {
      var key = 0;
      var base = 1;
      for (var i = 0; i < 9; i++) {
        key += board[i] * base;
        base *= 3;
      }
      return String(key);
    }

    function result(board) {
      for (var i = 0; i < WIN_LINES.length; i++) {
        var line = WIN_LINES[i];
        var a = board[line[0]];
        if (a !== 0 && a === board[line[1]] && a === board[line[2]]) return a;
      }
      return legalActions(board).length ? 0 : 3;
    }

    function rowForBoard(board) {
      var key = encodeBoard(board);
      return (state.data.qTable && state.data.qTable[key]) || [];
    }

    function bestAction(board) {
      var row = rowForBoard(board);
      var actions = legalActions(board);
      if (!actions.length) return -1;
      var best = actions[0];
      var bestValue = row[best] || 0;
      for (var i = 1; i < actions.length; i++) {
        var action = actions[i];
        var value = row[action] || 0;
        if (value > bestValue) {
          bestValue = value;
          best = action;
        }
      }
      return best;
    }

    function renderValues() {
      var el = root.querySelector("[data-ttt-values]");
      var boardForValues = state.agentViewBoard || state.board;
      var row = rowForBoard(boardForValues);
      var actions = legalActions(boardForValues);
      if (!actions.length) {
        el.innerHTML = '<p class="muted">终局状态没有可选动作。</p>';
        return;
      }
      el.innerHTML = actions.map(function (action) {
        var value = row[action] || 0;
        return '<div class="ttt-demo__value-row"><span>落子 ' + action +
          '</span><span>' + value.toFixed(4) + '</span></div>';
      }).join("");
    }

    function renderBoard() {
      var boardEl = root.querySelector("[data-ttt-board]");
      var overlayBoard = state.agentViewBoard || state.board;
      var overlayRow = rowForBoard(overlayBoard);
      boardEl.innerHTML = state.board.map(function (cell, idx) {
        var text = cell === 1 ? "X" : cell === 2 ? "O" : "";
        var disabled = cell !== 0 || result(state.board) !== 0 ? " disabled" : "";
        return '<button type="button" class="ttt-demo__cell" data-ttt-cell="' + idx + '"' + disabled + '>' +
          '<span>' + text + '</span>' +
          (state.showValues && overlayBoard[idx] === 0 && state.data && state.data.qTable ? '<small>' +
            ((overlayRow[idx] || 0).toFixed(2)) + '</small>' : '') +
          '</button>';
      }).join("");
      renderValues();
      var res = result(state.board);
      var meta = "";
      if (res === 1) meta = "X 获胜。";
      else if (res === 2) meta = "你执 O，这局输了。";
      else if (res === 3) meta = "这局和棋。";
      else if (state.board.some(function (cell) { return cell === 2; })) {
        meta = "棋盘显示的是当前局面；格子旁和右侧列表展示的是 X 上一步决策时评估过的动作值。";
      } else {
        meta = "你执 O，点击空格落子；X 会按训练好的 Q 表选择动作。";
      }
      root.querySelector("[data-ttt-meta]").textContent = meta;
    }

    function reset() {
      state.board = new Array(9).fill(0);
      state.agentViewBoard = state.board.slice();
      if (state.data) {
        var action = bestAction(state.board);
        if (action >= 0) state.board[action] = 1;
      }
      renderBoard();
    }

    function onPlayerMove(action) {
      if (state.board[action] !== 0 || result(state.board) !== 0) return;
      state.board[action] = 2;
      if (result(state.board) !== 0) {
        state.agentViewBoard = state.board.slice();
        renderBoard();
        return;
      }
      state.agentViewBoard = state.board.slice();
      var reply = bestAction(state.board);
      if (reply >= 0) state.board[reply] = 1;
      renderBoard();
    }

    root.addEventListener("click", function (event) {
      var cell = event.target.closest("[data-ttt-cell]");
      if (cell) {
        onPlayerMove(Number(cell.getAttribute("data-ttt-cell")));
        return;
      }
      var actionButton = event.target.closest("[data-ttt-act]");
      if (!actionButton) return;
      var action = actionButton.getAttribute("data-ttt-act");
      if (action === "reset") {
        reset();
      } else if (action === "show-values") {
        state.showValues = !state.showValues;
        renderBoard();
      }
    });

    loadDemoJsonWithFallback(dataPath)
      .then(function (data) {
        state.data = data;
        root.querySelector("[data-ttt-status]").textContent =
          "Q 表已加载。这里展示的是导出的真实评估结果和当前局面各动作的 Q 值。";
        reset();
      })
      .catch(function (err) {
        root.querySelector("[data-ttt-status]").textContent =
          "演示资源未就绪: " + err.message + "。Pages workflow 发布成功后这里会自动可用。";
      });
  }

  /* ===================== 三国演义迷你 LM(第 24 章) ===================== */
  /* 与 mnist-demo / tictactoe-demo 同款原生实验台。
     推理优先走 Cloudflare 上的 OpenAI 兼容接口(流式 SSE);失败时降级为
     浏览器本地推理(从同一部署拉 manifest.json + weights.bin ~7.3MB)。 */

  var SANGUO_TPL =
    '<div class="lab lab--demo">' +
    '  <div class="lab__controls lab__controls--demo">' +
    '    <div class="demo-toolbar">' +
    '      <div class="sanguo-lm__modes" role="tablist" aria-label="模型模式">' +
    '        <button type="button" class="sanguo-lm__mode is-active" data-sanguo-mode="continue">续写</button>' +
    '        <button type="button" class="sanguo-lm__mode" data-sanguo-mode="qa">问答 SFT</button>' +
    '      </div>' +
    '      <div class="sanguo-lm__params">' +
    '        <label>字数 <input type="number" min="1" max="500" value="60" data-sanguo="num" /></label>' +
    '        <label>温度 <input type="number" min="0.1" max="2" step="0.1" value="0.8" data-sanguo="temperature" /></label>' +
    '        <label>top-k <input type="number" min="0" max="50" value="10" data-sanguo="topk" /></label>' +
    '        <label class="sanguo-lm__check"><input type="checkbox" data-sanguo="greedy" /> 贪心</label>' +
    '      </div>' +
    '      <div class="sanguo-lm__actions">' +
    '        <button type="button" class="button button--primary" data-sanguo-act="go">生成</button>' +
    '        <button type="button" class="button button--ghost" data-sanguo-act="stop" disabled>停止</button>' +
    '        <a class="button button--ghost" href="https://minilm.011203.xyz" target="_blank" rel="noopener">独立页面 ↗</a>' +
    '      </div>' +
    '    </div>' +
    '    <p class="explain" data-sanguo-status>输入开头点生成;首次生成会下载约 7MB 权重,之后留在你浏览器里本地计算。</p>' +
    '  </div>' +
    '  <div class="lab__viz lab__viz--demo-grid">' +
    '    <div class="formula-card">' +
    '      <h3>开头(prompt)</h3>' +
    '      <textarea class="sanguo-lm__prompt" data-sanguo="prompt" rows="3">却说曹操</textarea>' +
    '      <p class="explain">建议“话说天下大势”“孔明曰”这类三国味儿开头;词表只含汉字与逗号句号。</p>' +
    '    </div>' +
    '    <div class="formula-card">' +
    '      <h3 data-sanguo-outtitle>模型续写</h3>' +
    '      <div class="sanguo-lm__output" data-sanguo-output><span class="sanguo-lm__placeholder">(生成结果逐字显示在这里)</span></div>' +
    '      <p class="explain" data-sanguo-meta></p>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function initSanguoMiniLm(root) {
    root.innerHTML = SANGUO_TPL;

    var API = "https://minilm.011203.xyz";
    var ui = {
      prompt: root.querySelector('[data-sanguo="prompt"]'),
      num: root.querySelector('[data-sanguo="num"]'),
      temperature: root.querySelector('[data-sanguo="temperature"]'),
      topk: root.querySelector('[data-sanguo="topk"]'),
      greedy: root.querySelector('[data-sanguo="greedy"]'),
      go: root.querySelector('[data-sanguo-act="go"]'),
      stop: root.querySelector('[data-sanguo-act="stop"]'),
      status: root.querySelector("[data-sanguo-status]"),
      out: root.querySelector("[data-sanguo-output]"),
      meta: root.querySelector("[data-sanguo-meta]"),
      modeBtns: root.querySelectorAll("[data-sanguo-mode]"),
      outTitle: root.querySelector("[data-sanguo-outtitle]")
    };
    var abort = null;       // AbortController(在线流)/旗标(本地)
    var localModels = {};     // 本地推理的懒加载模型,按变体缓存('' 基座 / 'sft' 问答)
    var loadingPromises = {};
    var mode = "continue";   // continue 续写 / qa 问答(SFT)

    function setBusy(busy) {
      ui.go.disabled = busy;
      ui.stop.disabled = !busy;
    }
    function appendText(text) {
      var ph = ui.out.querySelector(".sanguo-lm__placeholder");
      if (ph) ph.remove();
      ui.out.appendChild(document.createTextNode(text));
    }
    function clampNum() {
      var n = parseInt(ui.num.value, 10);
      if (!(n >= 1)) n = 60;
      if (n > 500) {
        ui.meta.textContent = "字数上限 500,已按 500 字生成。";
        return 500;
      }
      return Math.max(1, n);
    }

    /* ---- 路径一:CF 接口流式推理 ---- */
    function tryApiGenerate(done) {
      var body = {
        model: "sanguo-mini-lm",
        messages: [{ role: "user", content: ui.prompt.value }],
        max_tokens: clampNum(),
        stream: true
      };
      if (!ui.greedy.checked) {
        body.temperature = parseFloat(ui.temperature.value) || 0.8;
        var tk = parseInt(ui.topk.value, 10);
        if (tk > 0) body.topK = tk;
      } else {
        body.temperature = 0;
      }
      abort = new AbortController();
      ui.status.textContent = "在线推理中(Cloudflare Workers)…";
      fetch(API + (mode === "qa" ? "/sft" : "") + "/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
        signal: abort.signal
      }).then(function (resp) {
        if (!resp.ok || !resp.body) throw new Error("HTTP " + resp.status);
        var reader = resp.body.getReader();
        var decoder = new TextDecoder();
        var buf = "";
        function pump() {
          return reader.read().then(function (r) {
            if (r.done) return true;
            buf += decoder.decode(r.value, { stream: true });
            var parts = buf.split("\n\n");
            buf = parts.pop();
            for (var i = 0; i < parts.length; i++) {
              var line = parts[i].trim();
              if (line.indexOf("data: ") !== 0) continue;
              var payload = line.slice(6);
              if (payload === "[DONE]") continue;
              try {
                var chunk = JSON.parse(payload);
                var piece = chunk.choices && chunk.choices[0] &&
                            chunk.choices[0].delta && chunk.choices[0].delta.content;
                if (piece) appendText(piece);
              } catch (e) { /* 半包等下轮拼齐再解析,忽略 */ }
            }
            return pump();
          });
        }
        return pump();
      }).then(function () {
        ui.status.textContent = "完成(在线推理)。";
        done(true);
      }).catch(function (err) {
        if (err && err.name === "AbortError") {
          ui.status.textContent = "已手动停止。";
          done(true);
          return;
        }
        ui.status.textContent =
          "在线推理失败(" + (err && err.message || err) + "),改为你浏览器本地推理:首次需下载 7.3MB 权重…";
        localGenerate(done);
      });
    }

    /* ---- 路径二:浏览器本地推理(懒加载权重) ---- */
    function loadLocal(variant, progress) {
      if (localModels[variant]) return Promise.resolve(localModels[variant]);
      if (loadingPromises[variant]) return loadingPromises[variant];
      var basePath = variant === "sft" ? "/sft" : "";
      loadingPromises[variant] = Promise.all([
        fetch(SANGUO_WEIGHTS_BASE + basePath + "/manifest.json").then(function (r) {
          if (!r.ok) throw new Error("HTTP " + r.status);
          return r.json();
        }),
        fetch(SANGUO_WEIGHTS_BASE + basePath + "/weights.bin").then(function (r) {
          if (!r.ok || !r.body) throw new Error("HTTP " + r.status);
          var total = +r.headers.get("content-length") || 0;
          var reader = r.body.getReader();
          var chunks = [], got = 0;
          function pump() {
            return reader.read().then(function (rd) {
              if (rd.done) return;
              chunks.push(rd.value);
              got += rd.value.length;
              if (total) progress(got / total);
              return pump();
            });
          }
          return pump().then(function () {
            var buf = new Uint8Array(got);
            var off = 0;
            for (var i = 0; i < chunks.length; i++) { buf.set(chunks[i], off); off += chunks[i].length; }
            return buf.buffer;
          });
        })
      ]).then(function (rs) {
        var manifest = rs[0];
        var all = new Float32Array(rs[1]);
        var tensors = {};
        manifest.entries.forEach(function (e) {
          tensors[e.name] = all.subarray(e.offset, e.offset + e.size);
        });
        var charToId = new Map();
        manifest.vocabulary.forEach(function (ch, i) { charToId.set(ch, i); });
        localModels[variant] = { cfg: manifest.config, vocab: manifest.vocabulary, charToId: charToId, t: tensors };
        return localModels[variant];
      });
      return loadingPromises[variant];
    }

    function lnRow(x, out, s, b, eps) {
      var dim = x.length, mean = 0, i;
      for (i = 0; i < dim; i++) mean += x[i];
      mean /= dim;
      var variance = 0;
      for (i = 0; i < dim; i++) { var d = x[i] - mean; variance += d * d; }
      variance /= dim;
      var denom = Math.sqrt(variance + eps);
      for (i = 0; i < dim; i++) out[i] = ((x[i] - mean) / denom) * s[i] + b[i];
    }
    function matvec(out, w, x, bias) {
      var dim = x.length, rows = out.length;
      for (var o = 0; o < rows; o++) {
        var acc = bias[o], base = o * dim;
        for (var i = 0; i < dim; i++) acc += w[base + i] * x[i];
        out[o] = acc;
      }
    }
    function forwardLocal(model, ids) {
      var cfg = model.cfg, t = model.t;
      var D = cfg.modelDim, H = cfg.headNum, HD = D / H, CTX = cfg.maxContextSize;
      if (ids.length > CTX) ids = ids.slice(ids.length - CTX);
      var n = ids.length, sqrtD = Math.sqrt(D), pos, i;
      var x = new Float32Array(n * D);
      for (pos = 0; pos < n; pos++) {
        var eBase = ids[pos] * D;
        for (i = 0; i < D; i++) {
          var val = t.embedding[eBase + i] * sqrtD;
          if (cfg.usePositionalEncoding) {
            var angle = pos / Math.pow(10000, (i - (i % 2)) / D);
            val += (i % 2 === 0) ? Math.sin(angle) : Math.cos(angle);
          }
          x[pos * D + i] = val;
        }
      }
      var q = new Float32Array(n * D), k = new Float32Array(n * D),
          v = new Float32Array(n * D), att = new Float32Array(n * D),
          attnOut = new Float32Array(n * D), r1 = new Float32Array(n * D),
          n1 = new Float32Array(n * D), ff1 = new Float32Array(cfg.feedForwardDim),
          xo = new Float32Array(D), noBiasD = new Float32Array(D),
          scores = new Float32Array(n);
      for (var blk = 0; blk < cfg.blockNum; blk++) {
        var Wq = t["b" + blk + ".q"], Wk = t["b" + blk + ".k"],
            Wv = t["b" + blk + ".v"], Wo = t["b" + blk + ".o"];
        for (var p = 0; p < n; p++) {
          var row = x.subarray(p * D, (p + 1) * D);
          matvec(q.subarray(p * D, (p + 1) * D), Wq, row, noBiasD);
          matvec(k.subarray(p * D, (p + 1) * D), Wk, row, noBiasD);
          matvec(v.subarray(p * D, (p + 1) * D), Wv, row, noBiasD);
        }
        att.fill(0);
        var invSqrtHD = 1 / Math.sqrt(HD);
        for (var h = 0; h < H; h++) {
          var hs = h * HD;
          for (var r = 0; r < n; r++) {
            var maxScore = -Infinity, col;
            for (col = 0; col <= r; col++) {
              var dot = 0;
              for (i = 0; i < HD; i++) dot += q[r * D + hs + i] * k[col * D + hs + i];
              scores[col] = dot * invSqrtHD;
              if (scores[col] > maxScore) maxScore = scores[col];
            }
            var sum = 0;
            for (col = 0; col <= r; col++) { scores[col] = Math.exp(scores[col] - maxScore); sum += scores[col]; }
            for (col = 0; col <= r; col++) {
              var wgt = scores[col] / sum;
              for (i = 0; i < HD; i++) att[r * D + hs + i] += wgt * v[col * D + hs + i];
            }
          }
        }
        for (p = 0; p < n; p++) {
          matvec(attnOut.subarray(p * D, (p + 1) * D), Wo, att.subarray(p * D, (p + 1) * D), noBiasD);
        }
        for (i = 0; i < n * D; i++) r1[i] = x[i] + attnOut[i];
        var n1s = t["b" + blk + ".n1s"], n1b = t["b" + blk + ".n1b"],
            n2s = t["b" + blk + ".n2s"], n2b = t["b" + blk + ".n2b"],
            W1 = t["b" + blk + ".w1"], B1 = t["b" + blk + ".b1"],
            W2 = t["b" + blk + ".w2"], B2 = t["b" + blk + ".b2"];
        for (p = 0; p < n; p++) {
          var n1row = n1.subarray(p * D, (p + 1) * D);
          lnRow(r1.subarray(p * D, (p + 1) * D), n1row, n1s, n1b, 1e-6);
          matvec(ff1, W1, n1row, B1);
          for (i = 0; i < ff1.length; i++) if (ff1[i] < 0) ff1[i] = 0;
          matvec(xo, W2, ff1, B2);
          var xRow = p * D;
          for (i = 0; i < D; i++) x[xRow + i] = n1row[i] + xo[i];
          lnRow(x.subarray(xRow, xRow + D), x.subarray(xRow, xRow + D), n2s, n2b, 1e-6);
        }
      }
      var last = x.subarray((n - 1) * D, n * D);
      var V = cfg.vocabSize;
      var logits = new Float32Array(V);
      for (var o = 0; o < V; o++) {
        var acc2 = t.outputBias[o], base2 = o * D;
        for (i = 0; i < D; i++) acc2 += t.outputWeight[base2 + i] * last[i];
        logits[o] = acc2;
      }
      return logits;
    }
    function greedyLocal(logits) {
      var best = 0;
      for (var i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
      return best;
    }
    function sampleLocal(logits, temperature, topK) {
      var V = logits.length;
      var probs = new Float64Array(V), max = -Infinity, i;
      for (i = 0; i < V; i++) { probs[i] = logits[i] / temperature; if (probs[i] > max) max = probs[i]; }
      var sum = 0;
      for (i = 0; i < V; i++) { probs[i] = Math.exp(probs[i] - max); sum += probs[i]; }
      for (i = 0; i < V; i++) probs[i] /= sum;
      var order = [];
      for (i = 0; i < V; i++) order.push(i);
      order.sort(function (a, b) { return probs[b] - probs[a]; });
      var keep = (topK > 0 && topK < V) ? topK : V;
      var fsum = 0;
      for (i = 0; i < keep; i++) fsum += probs[order[i]];
      var rng = Math.random() * fsum;
      for (i = 0; i < keep; i++) { rng -= probs[order[i]]; if (rng <= 0) return order[i]; }
      return order[0];
    }
    function encodeLocal(model, text) {
      var ids = [];
      for (var i = 0; i < text.length; i++) {
        var id = model.charToId.get(text[i]);
        if (id !== undefined) ids.push(id);
      }
      return ids;
    }

    function localGenerate(done) {
      var variant = mode === "qa" ? "sft" : "";
      loadLocal(variant, function (p) {
        ui.status.textContent = (variant === "sft" ? "SFT " : "") + "权重下载中 " + Math.round(p * 100) + "%…";
      }).then(function (model) {
        ui.status.textContent = "本地推理中(约 0.2-0.6 秒/字)…";
        var promptText = ui.prompt.value;
        if (mode === "qa") promptText = "问" + promptText + "\n答";
        var cur = encodeLocal(model, promptText);
        if (cur.length === 0) {
          ui.status.textContent = "开头里没有词表内的字(模型只识汉字与逗号句号)。";
          done(true);
          return;
        }
        var total = clampNum();
        var greedy = ui.greedy.checked;
        var temperature = parseFloat(ui.temperature.value) || 0.8;
        var topk = parseInt(ui.topk.value, 10) || 0;
        abort = { aborted: false };
        var i = 0;
        function step() {
          if (abort.aborted) { ui.status.textContent = "已手动停止。"; done(true); return; }
          if (i >= total) { ui.status.textContent = "完成(浏览器本地推理)。"; done(true); return; }
          var logits = forwardLocal(model, cur);
          var next = greedy ? greedyLocal(logits) : sampleLocal(logits, temperature, topk);
          if (mode === "qa" && model.vocab[next] === "\n") {
            ui.status.textContent = "完成(浏览器本地推理,问答到换行即停)。";
            done(true);
            return;
          }
          cur.push(next);
          appendText(model.vocab[next]);
          i++;
          setTimeout(step, 0);
        }
        step();
      }).catch(function (err) {
        // 本地推理兜底都失败:最后才尝试在线接口(免费层 CPU 会被长流掐断,随缘)
        ui.status.textContent =
          "权重下载失败(" + (err && err.message || err) + "),尝试在线接口…";
        tryApiGenerate(done);
      });
    }

    ui.go.addEventListener("click", function () {
      if (!ui.prompt.value.trim()) { ui.status.textContent = "先写个开头。"; return; }
      ui.out.innerHTML = '<span class="sanguo-lm__placeholder"></span>';
      ui.out.firstChild.remove();
      ui.meta.textContent = "";
      setBusy(true);
      // 权重还没下完先用在线接口,下完之后固定走本地;国内镜像站直接走本地权重避免连 CF 超时
      var variant = mode === "qa" ? "sft" : "";
      if (localModels[variant] || USE_CN_MODELS) {
        localGenerate(function () { setBusy(false); abort = null; });
      } else {
        tryApiGenerate(function () { setBusy(false); abort = null; });
      }
    });
    ui.stop.addEventListener("click", function () {
      if (abort && abort.abort) abort.abort();         // fetch 流
      else if (abort) abort.aborted = true;            // 本地循环
    });

    // 模式切换:续写 <-> 问答(SFT)
    Array.prototype.forEach.call(ui.modeBtns, function (btn) {
      btn.addEventListener("click", function () {
        var next = btn.getAttribute("data-sanguo-mode");
        if (next === mode) return;
        mode = next;
        Array.prototype.forEach.call(ui.modeBtns, function (b) {
          b.classList.toggle("is-active", b === btn);
        });
        ui.outTitle.textContent = mode === "qa" ? "模型作答" : "模型续写";
        if (!ui.prompt.value.trim()) ui.prompt.value = mode === "qa" ? "孔明字何" : "却说曹操";
        ui.status.textContent = mode === "qa"
          ? "问答模式:用 221 条三国问答 SFT 微调过的同款小模型,回答到换行即停。"
          : "续写模式:原版基座模型,接给你的开头往下写。";
      });
    });

    // 后台预下载基座权重:页面一打开就开始,下完自动切本地(SFT 权重懒加载)
    ui.status.textContent = "权重后台下载中(约 7MB);就绪前点生成会临时走在线接口。";
    setTimeout(function () {
      loadLocal("", function () {}).then(function () {
        if (!abort) ui.status.textContent = "权重已就绪,后续生成都在你本机进行。";
      }).catch(function () {
        if (!abort) ui.status.textContent = "权重暂时没下来,生成会走在线接口。";
      });
    }, 0);
  }

  /* ===================== 优化器赛跑(第 8 章) ===================== */
  var OPT_TPL =
    '<div class="lab">' +
    '  <div class="lab__controls">' +
    '    <p class="explain">同一条起跑线上,四个优化器用<strong>同一个学习率</strong>下山。看 SGD 怎么在陡壁间来回弹、Momentum 怎么用惯性抚平横跳、RMSProp/Adam 又怎么靠自适应步长各走各的节奏。</p>' +
    '    <label>损失面<select data-opt="surface">' +
    '      <option value="ravine">狭长峡谷(一个方向陡、一个方向平)</option>' +
    '      <option value="bend">抛物线弯谷(谷底盘着弯)</option>' +
    '    </select></label>' +
    '    <label>学习率 η<input type="range" min="0.01" max="0.4" step="0.01" value="0.15" data-opt="lr" /><span class="lab__value" data-opt-read="lr"></span></label>' +
    '    <label>惯性 β<input type="range" min="0" max="0.95" step="0.05" value="0.9" data-opt="beta" /><span class="lab__value" data-opt-read="beta"></span></label>' +
    '    <label class="checkbox"><input type="checkbox" data-opt-run="sgd" checked /><span style="color:#ffcf72">●</span> SGD</label>' +
    '    <label class="checkbox"><input type="checkbox" data-opt-run="momentum" checked /><span style="color:#6ac3ff">●</span> Momentum</label>' +
    '    <label class="checkbox"><input type="checkbox" data-opt-run="rmsprop" checked /><span style="color:#8ef0d1">●</span> RMSProp</label>' +
    '    <label class="checkbox"><input type="checkbox" data-opt-run="adam" checked /><span style="color:#ff8fa3">●</span> Adam</label>' +
    '    <div class="lab__btns">' +
    '      <button type="button" class="button button--primary" data-opt-act="run">开始赛跑</button>' +
    '      <button type="button" class="button button--ghost" data-opt-act="reset">重置</button>' +
    '    </div>' +
    '    <p class="explain">RMSProp 的衰减取 0.9(和仓库 <code>RMSPropOptimizer</code> 默认一致);Adam 的 β₂=0.999、ε=1e-8(和正文一致);β 滑杆控制 Momentum 和 Adam 的一阶惯性 β₁。把 η 调大,看谁先发散。</p>' +
    '  </div>' +
    '  <div class="lab__viz">' +
    '    <div class="formula-card">' +
    '      <div data-opt-plot></div>' +
    '      <p class="explain" data-opt-explain>点「开始赛跑」,四个优化器从 ★ 同时出发,各走 60 步。</p>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function initOptimizerRace(root) {
    root.innerHTML = OPT_TPL;

    var SURFACES = {
      ravine: {
        loss: function (x, y) { return 0.5 * x * x + 6 * y * y; },
        grad: function (x, y) { return [x, 12 * y]; },
        start: [-3.4, 2.3],
        view: { xMin: -4, xMax: 4, yMin: -3, yMax: 3 },
        lrDef: 0.15, lrMax: 0.4,
        minAt: [0, 0],
        hint: "峡谷:y 方向比 x 方向陡 12 倍。SGD 在陡壁间来回弹跳、横向前进缓慢;惯性把纵向的震荡相互抵消,自适应步长则直接给 y 方向换了小步。还有个细节:RMSProp 头几步偏大——它没有偏差校正,二阶估计从 0 冷启动,第一步步幅 ≈ η/√(1−0.9) ≈ 3.16η(仓库 RMSPropOptimizer 的默认衰减就是 0.9);Adam 的偏差校正(正文 §5)把起步压回 ≈η,走得最稳。把 η 调到 0.2 以上,SGD 会先发散。"
      },
      bend: {
        loss: function (x, y) { var d = y - 0.3 * x * x; return x * x + 8 * d * d; },
        grad: function (x, y) { var d = y - 0.3 * x * x; return [2 * x - 9.6 * x * d, 16 * d]; },
        start: [-2.6, 2.6],
        view: { xMin: -3.2, xMax: 3.2, yMin: -1.2, yMax: 3.2 },
        lrDef: 0.05, lrMax: 0.2,
        minAt: [0, 0],
        hint: "弯谷:谷底本身是一条抛物线,方向一直在变。固定步长容易被甩出谷,带惯性和自适应步长的更能贴着谷底走。"
      }
    };
    var OPT_DEFS = [
      { key: "sgd", name: "SGD", color: "#ffcf72" },
      { key: "momentum", name: "Momentum", color: "#6ac3ff" },
      { key: "rmsprop", name: "RMSProp", color: "#8ef0d1" },
      { key: "adam", name: "Adam", color: "#ff8fa3" }
    ];
    var STEPS = 60;

    var state = {
      surface: "ravine",
      lr: 0.15,
      beta: 0.9,
      runners: [],
      running: false
    };
    var W = 520, H = 320;
    var canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    canvas.style.width = "100%";
    canvas.style.height = "auto";
    canvas.style.display = "block";
    root.querySelector("[data-opt-plot]").appendChild(canvas);
    var ctx = canvas.getContext("2d");
    var heatCache = {};

    function surf() { return SURFACES[state.surface]; }
    function PX(x) { var v = surf().view; return (x - v.xMin) / (v.xMax - v.xMin) * W; }
    function PY(y) { var v = surf().view; return (v.yMax - y) / (v.yMax - v.yMin) * H; }

    function heatCanvas() {
      if (heatCache[state.surface]) return heatCache[state.surface];
      var v = surf().view;
      var cols = 104, rows = 64;
      var off = document.createElement("canvas");
      off.width = cols;
      off.height = rows;
      var octx = off.getContext("2d");
      var img = octx.createImageData(cols, rows);
      var lmax = 0, grid = [];
      for (var r = 0; r < rows; r++) {
        grid.push([]);
        for (var c = 0; c < cols; c++) {
          var x = v.xMin + (v.xMax - v.xMin) * (c + 0.5) / cols;
          var y = v.yMax - (v.yMax - v.yMin) * (r + 0.5) / rows;
          var l = surf().loss(x, y);
          grid[r].push(l);
          if (l > lmax) lmax = l;
        }
      }
      var denom = Math.log(1 + lmax);
      for (var rr = 0; rr < rows; rr++) {
        for (var cc = 0; cc < cols; cc++) {
          var t = Math.log(1 + grid[rr][cc]) / denom;
          // 低处亮(teal) → 高处暗(深蓝背景)
          var R = Math.round(127 + (14 - 127) * t);
          var G = Math.round(231 + (26 - 231) * t);
          var B = Math.round(196 + (74 - 196) * t);
          var idx = (rr * cols + cc) * 4;
          img.data[idx] = R;
          img.data[idx + 1] = G;
          img.data[idx + 2] = B;
          img.data[idx + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      var scaled = document.createElement("canvas");
      scaled.width = W;
      scaled.height = H;
      var sctx = scaled.getContext("2d");
      sctx.imageSmoothingEnabled = true;
      sctx.drawImage(off, 0, 0, W, H);
      heatCache[state.surface] = scaled;
      return scaled;
    }

    function makeRunners() {
      return OPT_DEFS.map(function (def) {
        return {
          def: def,
          enabled: root.querySelector('[data-opt-run="' + def.key + '"]').checked,
          p: surf().start.slice(),
          v: [0, 0],
          s: [0, 0],
          t: 0,
          hist: [surf().start.slice()],
          diverged: false,
          convergedAt: 0
        };
      });
    }

    function stepRunner(r) {
      if (r.diverged || r.convergedAt) return;
      var g = surf().grad(r.p[0], r.p[1]);
      var lr = state.lr, beta = state.beta, b2 = 0.999, eps = 1e-8;
      var k = r.def.key;
      if (k === "sgd") {
        r.p[0] -= lr * g[0];
        r.p[1] -= lr * g[1];
      } else if (k === "momentum") {
        r.v[0] = beta * r.v[0] + g[0];
        r.v[1] = beta * r.v[1] + g[1];
        r.p[0] -= lr * r.v[0];
        r.p[1] -= lr * r.v[1];
      } else if (k === "rmsprop") {
        // 衰减 0.9: 与仓库 RMSPropOptimizer 默认值一致
        var rmsDecay = 0.9;
        r.s[0] = rmsDecay * r.s[0] + (1 - rmsDecay) * g[0] * g[0];
        r.s[1] = rmsDecay * r.s[1] + (1 - rmsDecay) * g[1] * g[1];
        r.p[0] -= lr * g[0] / (Math.sqrt(r.s[0]) + eps);
        r.p[1] -= lr * g[1] / (Math.sqrt(r.s[1]) + eps);
      } else {
        r.t += 1;
        r.v[0] = beta * r.v[0] + (1 - beta) * g[0];
        r.v[1] = beta * r.v[1] + (1 - beta) * g[1];
        r.s[0] = b2 * r.s[0] + (1 - b2) * g[0] * g[0];
        r.s[1] = b2 * r.s[1] + (1 - b2) * g[1] * g[1];
        var mh0 = r.v[0] / (1 - Math.pow(beta, r.t));
        var mh1 = r.v[1] / (1 - Math.pow(beta, r.t));
        var vh0 = r.s[0] / (1 - Math.pow(b2, r.t));
        var vh1 = r.s[1] / (1 - Math.pow(b2, r.t));
        r.p[0] -= lr * mh0 / (Math.sqrt(vh0) + eps);
        r.p[1] -= lr * mh1 / (Math.sqrt(vh1) + eps);
      }
      var v = surf().view;
      var l = surf().loss(r.p[0], r.p[1]);
      if (!isFinite(l) || l > 1e6 ||
          r.p[0] < v.xMin * 3 || r.p[0] > v.xMax * 3 ||
          r.p[1] < v.yMin * 3 || r.p[1] > v.yMax * 3) {
        r.diverged = true;
        return;
      }
      r.hist.push(r.p.slice());
      if (l < 0.02) r.convergedAt = r.hist.length - 1;
    }

    function draw() {
      ctx.drawImage(heatCanvas(), 0, 0);
      var m = surf().minAt;
      // 谷底标记
      ctx.fillStyle = "#ffffff";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("谷", PX(m[0]), PY(m[1]) - 6);
      // 起点标记
      var st = surf().start;
      ctx.fillStyle = "#ffcf72";
      ctx.beginPath();
      ctx.arc(PX(st[0]), PY(st[1]), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#0e1a30";
      ctx.font = "11px sans-serif";
      ctx.fillText("★", PX(st[0]), PY(st[1]) + 4);
      state.runners.forEach(function (r) {
        if (!r.enabled) return;
        ctx.strokeStyle = r.def.color;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        r.hist.forEach(function (p, i) {
          var X = PX(p[0]), Y = PY(p[1]);
          if (i === 0) ctx.moveTo(X, Y);
          else ctx.lineTo(X, Y);
        });
        ctx.stroke();
        var cur = r.hist[r.hist.length - 1];
        ctx.fillStyle = r.def.color;
        ctx.beginPath();
        ctx.arc(PX(cur[0]), PY(cur[1]), 4.5, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    function report() {
      var parts = [];
      state.runners.forEach(function (r) {
        if (!r.enabled) return;
        var l = surf().loss(r.p[0], r.p[1]);
        var ltxt = "L=" + (l < 0.01 ? l.toExponential(1) : l.toFixed(3));
        var status;
        if (r.diverged) status = "发散了 ✗";
        else if (r.convergedAt) status = r.convergedAt + " 步到谷 ✓ (" + ltxt + ")";
        else status = STEPS + " 步后 " + ltxt;
        parts.push('<span style="color:' + r.def.color + '">● ' + r.def.name + "</span> " + status);
      });
      var el = root.querySelector("[data-opt-explain]");
      el.innerHTML = parts.length
        ? parts.join(" · ") + "<br>" + surf().hint
        : surf().hint;
    }

    function reset() {
      state.runners = makeRunners();
      state.running = false;
      draw();
      root.querySelector("[data-opt-explain]").textContent =
        "点「开始赛跑」,四个优化器从 ★ 同时出发,各走 " + STEPS + " 步。" + surf().hint;
    }

    root.querySelector('[data-opt="surface"]').addEventListener("change", function () {
      state.surface = this.value;
      var s = surf();
      state.lr = s.lrDef;
      var slider = root.querySelector('[data-opt="lr"]');
      slider.max = s.lrMax;
      slider.value = s.lrDef;
      root.querySelector('[data-opt-read="lr"]').textContent = s.lrDef.toFixed(2);
      reset();
    });
    root.querySelector('[data-opt="lr"]').addEventListener("input", function () {
      state.lr = parseFloat(this.value);
      root.querySelector('[data-opt-read="lr"]').textContent = state.lr.toFixed(2);
    });
    root.querySelector('[data-opt="beta"]').addEventListener("input", function () {
      state.beta = parseFloat(this.value);
      root.querySelector('[data-opt-read="beta"]').textContent = state.beta.toFixed(2);
    });
    root.querySelectorAll("[data-opt-run]").forEach(function (c) {
      c.addEventListener("change", reset);
    });
    root.querySelectorAll("[data-opt-act]").forEach(function (b) {
      b.addEventListener("click", function () {
        if (b.getAttribute("data-opt-act") === "reset") {
          reset();
          return;
        }
        if (state.running) return;
        state.runners = makeRunners();
        state.running = true;
        var n = 0;
        (function loop() {
          if (n++ >= STEPS) {
            state.running = false;
            report();
            return;
          }
          state.runners.forEach(stepRunner);
          draw();
          setTimeout(loop, 70);
        })();
      });
    });
    root.querySelector('[data-opt-read="lr"]').textContent = state.lr.toFixed(2);
    root.querySelector('[data-opt-read="beta"]').textContent = state.beta.toFixed(2);
    reset();
  }

  /* ===================== AlphaZero 五子棋(第 25 章) ===================== */

  var AZ_GOMOKU_TPL =
    '<div class="lab lab--demo lab--no-glossary azg-demo">' +
    '  <div class="lab__controls lab__controls--demo">' +
    '    <div class="demo-toolbar">' +
    '      <button type="button" class="button button--primary" data-azg-act="reset">重新开局</button>' +
    '      <label>你执 <select data-azg="human"><option value="-1">白棋(后手)</option><option value="1">黑棋(先手)</option></select></label>' +
    '      <label>MCTS <select data-azg="sims"><option value="12">12(极速)</option><option value="24">24(试玩)</option><option value="48" selected>48(默认)</option><option value="96">96(高预算)</option><option value="120">120(更深)</option><option value="custom">自定义</option></select></label>' +
    '      <label data-azg-custom-wrap hidden>次数 <input type="number" min="1" max="800" step="1" value="48" data-azg="sims-custom" /></label>' +
    '      <a class="button button--ghost" href="https://github.com/chenxuan520/deeplearning-model/tree/master/models/alphazero-gomoku" target="_blank" rel="noopener">模型档案 ↗</a>' +
    '    </div>' +
    '    <p class="explain" data-azg-status role="status" aria-live="polite">正在加载 770KB 策略价值网络…</p>' +
    '  </div>' +
    '  <div class="lab__viz lab__viz--demo-grid">' +
    '    <div class="formula-card azg-demo__board-card">' +
    '      <h3>15×15 棋盘</h3>' +
    '      <div class="azg-demo__board-scroll" tabindex="0" aria-label="可横向滚动的五子棋棋盘">' +
    '        <div class="azg-demo__board-shell">' +
    '          <canvas class="azg-demo__canvas" data-azg-canvas width="600" height="600" aria-hidden="true"></canvas>' +
    '          <div class="azg-demo__board" data-azg-board aria-label="AlphaZero 五子棋棋盘"></div>' +
    '        </div>' +
    '      </div>' +
    '      <p class="explain" data-azg-meta>黑棋先行,五连或长连获胜,无禁手。</p>' +
    '    </div>' +
    '    <div class="formula-card">' +
    '      <h3>搜索现场</h3>' +
    '      <p class="formula" data-azg-value>V(s) = —</p>' +
    '      <div class="azg-demo__stats" data-azg-stats>模型加载后显示 MCTS 根节点访问数。</div>' +
    '      <p class="explain">参数从 Cloudflare 静态下载;Conv/BN/残差前向和 PUCT MCTS 全在你的浏览器执行。</p>' +
    '    </div>' +
    '    <div class="formula-card azg-demo__model-card">' +
    '      <h3>模型信息</h3>' +
    '      <div class="azg-demo__modelinfo" data-azg-model hidden></div>' +
    '      <p class="explain">当前通道 / 权重指纹 / 引擎模式,全部来自线上 manifest,随晋升自动更新。</p>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  var AZ_GOMOKU_ENGINES = [
    {
      src: AZ_MODEL_BASE + "/alphazero-gomoku-v2-8ec18530.js",
      integrity: "sha256-jsGFMNbdfMBKRCQY/pdz2wCqF/CKyDLLZnyjaSkI1A4="
    },
    {
      src: AZ_MODEL_BASE + "/alphazero-gomoku-3412a43b.js",
      integrity: "sha256-NBKkOwGw0Dp9+pEkULwVtZtrndCIF8ygbg8Hqhl5MjY="
    }
  ];
  var azGomokuEnginePromise = null;
  var azGomokuEngineUrl = null;
  function loadAzGomokuEngine() {
    if (window.AlphaZeroGomoku) return Promise.resolve(window.AlphaZeroGomoku);
    if (azGomokuEnginePromise) return azGomokuEnginePromise;
    azGomokuEnginePromise = new Promise(function (resolve, reject) {
      var index = 0;
      function tryNext() {
        if (window.AlphaZeroGomoku) {
          resolve(window.AlphaZeroGomoku);
          return;
        }
        if (index >= AZ_GOMOKU_ENGINES.length) {
          reject(new Error("AlphaZero engine download failed"));
          return;
        }
        var entry = AZ_GOMOKU_ENGINES[index++];
        var script = document.createElement("script");
        script.src = entry.src;
        script.crossOrigin = "anonymous";
        script.integrity = entry.integrity;
        script.onload = function () {
          if (window.AlphaZeroGomoku) {
            azGomokuEngineUrl = entry.src;
            resolve(window.AlphaZeroGomoku);
          } else tryNext();
        };
        script.onerror = function () { tryNext(); };
        document.head.appendChild(script);
      }
      tryNext();
    });
    return azGomokuEnginePromise;
  }

  // v2 engines can evaluate MCTS leaves on dedicated workers (virtual-loss
  // batching). Build the pool in the background; search falls back to the
  // main-thread path until the pool reports ready.
  var azGomokuPool = null;
  function buildSearchPool(AZ, model, onReady) {
    if (!AZ.createSearchPool || !azGomokuEngineUrl) return;
    if (typeof Worker === "undefined" || typeof Blob === "undefined" ||
        !window.URL || !URL.createObjectURL) return;
    var cores = navigator.hardwareConcurrency || 4;
    var count = Math.min(7, Math.max(1, cores - 1));
    if (count < 2) return;
    fetch(model.manifest.file)
      .then(function (r) { return r.arrayBuffer(); })
      .then(function (bytes) {
        var blobUrl = URL.createObjectURL(new Blob(
          ["importScripts(" + JSON.stringify(azGomokuEngineUrl) + ");"],
          { type: "application/javascript" }));
        var pool = AZ.createSearchPool(bytes, count, function () {
          var w = new Worker(blobUrl);
          return {
            post: function (m) { w.postMessage(m); },
            onMessage: function (f) { w.onmessage = function (e) { f(e.data); }; },
            terminate: function () { w.terminate(); }
          };
        });
        var ready = false;
        var timeout = new Promise(function (_, rej) {
          setTimeout(function () { rej(new Error("pool init timeout")); }, 20000);
        });
        return Promise.race([pool.ready(), timeout]).then(function () {
          ready = true;
          azGomokuPool = pool;
          if (onReady) onReady(count);
        }).catch(function () { pool.terminate(); });
      })
      .catch(function () { /* network hiccup: keep serial search */ });
  }

  function initAlphaZeroGomoku(root) {
    root.innerHTML = AZ_GOMOKU_TPL;
    var ui = {
      board: root.querySelector("[data-azg-board]"),
      canvas: root.querySelector("[data-azg-canvas]"),
      boardScroll: root.querySelector(".azg-demo__board-scroll"),
      status: root.querySelector("[data-azg-status]"),
      meta: root.querySelector("[data-azg-meta]"),
      model: root.querySelector("[data-azg-model]"),
      value: root.querySelector("[data-azg-value]"),
      stats: root.querySelector("[data-azg-stats]"),
      human: root.querySelector('[data-azg="human"]'),
      sims: root.querySelector('[data-azg="sims"]'),
      simsCustom: root.querySelector('[data-azg="sims-custom"]'),
      simsCustomWrap: root.querySelector('[data-azg-custom-wrap]'),
      reset: root.querySelector('[data-azg-act="reset"]')
    };
    var AZ = null;
    var model = null;
    var state = null;
    var searchSession = null;
    var busy = false;
    var gameVersion = 0;
    function renderAzModelInfo() {
      if (!ui.model || !model || !model.manifest) return;
      var m = model.manifest;
      var engineTag = ui.model.dataset.engine || "v2 并行引擎(搜索池就绪中)";
      var file = (m.file || "").split("/").pop();
      ui.model.hidden = false;
      ui.model.innerHTML =
        '<div class="azg-demo__modelinfo-row"><span>通道</span><b>' + (m.channel || "stable") + " · " + (m.release || "") + "</b></div>" +
        '<div class="azg-demo__modelinfo-row"><span>模型</span><b title="' + file + '">' + file + "</b></div>" +
        '<div class="azg-demo__modelinfo-row"><span>规模</span><b>' + (m.parameter_count || 191853).toLocaleString() + " 参数 · " + (m.size_bytes ? (m.size_bytes / 1024).toFixed(0) + " KB" : "") + "</b></div>" +
        '<div class="azg-demo__modelinfo-row"><span>SHA-256</span><b><code>' + (m.sha256 ? m.sha256.slice(0, 12) + "…" : "—") + "</code></b></div>" +
        '<div class="azg-demo__modelinfo-row"><span>引擎</span><b>' + engineTag + "</b></div>";
    }
    var focusAction = 112;
    var keyboardMode = false;
    var cells = [];
    var ctx = ui.canvas.getContext("2d");
    var boardOffset = 20;
    var cellSize = 40;

    for (var action = 0; action < 225; action++) {
      var button = document.createElement("button");
      button.type = "button";
      button.className = "azg-demo__cell";
      button.setAttribute("data-action", String(action));
      button.setAttribute("aria-label", "第 " + (Math.floor(action / 15) + 1) + " 行第 " + (action % 15 + 1) + " 列");
      button.tabIndex = -1;
      button.style.left = (boardOffset + (action % 15) * cellSize - cellSize / 2) + "px";
      button.style.top = (boardOffset + Math.floor(action / 15) * cellSize - cellSize / 2) + "px";
      button.addEventListener("click", onHumanMove);
      button.addEventListener("keydown", onBoardKey);
      button.addEventListener("mouseenter", onCellHover);
      button.addEventListener("mouseleave", function () { drawCanvas(-1); });
      ui.board.appendChild(button);
      cells.push(button);
    }

    function humanPlayer() { return parseInt(ui.human.value, 10); }

    function simulationCount() {
      if (ui.sims.value !== "custom") return parseInt(ui.sims.value, 10);
      var value = parseInt(ui.simsCustom.value, 10);
      if (!Number.isFinite(value)) value = 60;
      value = Math.min(800, Math.max(1, value));
      ui.simsCustom.value = String(value);
      return value;
    }

    function ensureFocusAction() {
      if (state && state.board[focusAction] === 0) return;
      var best = -1, bestDistance = Infinity;
      for (var i = 0; i < 225; i++) {
        if (state.board[i] !== 0) continue;
        var distance = Math.abs(Math.floor(i / 15) - 7) + Math.abs(i % 15 - 7);
        if (distance < bestDistance) { bestDistance = distance; best = i; }
      }
      focusAction = best;
    }

    function centerAction(action, smooth) {
      var cell = cells[action];
      if (!cell || !ui.boardScroll) return;
      var left = cell.offsetLeft + cell.offsetWidth / 2 - ui.boardScroll.clientWidth / 2;
      ui.boardScroll.scrollTo({ left: Math.max(0, left), behavior: smooth ? "smooth" : "auto" });
    }

    function resultText() {
      if (!state || state.result === 0) return "";
      if (state.result === 2) return "和棋";
      return state.result === humanPlayer() ? "你赢了" : "AlphaZero 赢了";
    }

    function render() {
      if (!state) return;
      ensureFocusAction();
      drawCanvas(-1);
      for (var i = 0; i < 225; i++) {
        var value = state.board[i];
        var button = cells[i];
        button.className = "azg-demo__cell" + (state.lastAction === i ? " is-last" : "");
        button.textContent = "";
        button.disabled = busy || state.result !== 0 || state.currentPlayer !== humanPlayer() || value !== 0;
        button.tabIndex = !button.disabled && i === focusAction ? 0 : -1;
        button.setAttribute("aria-label", "第 " + (Math.floor(i / 15) + 1) + " 行第 " + (i % 15 + 1) + " 列," +
          (value === 1 ? "黑棋" : value === -1 ? "白棋" : "空位") + (state.lastAction === i ? ",上一手" : ""));
      }
      if (state.result !== 0) ui.status.textContent = resultText() + "。点“重新开局”再来。";
      else if (!busy) ui.status.textContent = state.currentPlayer === humanPlayer() ? "轮到你落子。" : "AlphaZero 思考中…";
      ui.meta.textContent = "已下 " + state.moveCount + " 手; " +
        (state.currentPlayer === 1 ? "黑棋" : "白棋") + (state.result === 0 ? "待行" : "终局");
    }

    function drawCanvas(hoverAction) {
      ctx.clearRect(0, 0, 600, 600);
      var boardGradient = ctx.createLinearGradient(0, 0, 600, 600);
      boardGradient.addColorStop(0, "#24344d");
      boardGradient.addColorStop(0.52, "#1d2b42");
      boardGradient.addColorStop(1, "#172337");
      ctx.fillStyle = boardGradient;
      ctx.fillRect(0, 0, 600, 600);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.58)";
      ctx.lineWidth = 1;
      for (var i = 0; i < 15; i++) {
        var p = boardOffset + i * cellSize;
        ctx.beginPath(); ctx.moveTo(p, boardOffset); ctx.lineTo(p, boardOffset + 14 * cellSize); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(boardOffset, p); ctx.lineTo(boardOffset + 14 * cellSize, p); ctx.stroke();
      }
      [3, 7, 11].forEach(function (row) {
        [3, 7, 11].forEach(function (column) {
          ctx.beginPath();
          ctx.arc(boardOffset + column * cellSize, boardOffset + row * cellSize, 3, 0, Math.PI * 2);
          ctx.fillStyle = "#b8c7dc";
          ctx.fill();
        });
      });
      if (!state) return;
      for (var action = 0; action < 225; action++) {
        if (state.board[action] !== 0) drawStone(action, state.board[action]);
      }
      if (state.lastAction >= 0) {
        var lx = boardOffset + (state.lastAction % 15) * cellSize;
        var ly = boardOffset + Math.floor(state.lastAction / 15) * cellSize;
        ctx.strokeStyle = "#fb7185";
        ctx.lineWidth = 3;
        ctx.strokeRect(lx - 9, ly - 9, 18, 18);
      }
      if (hoverAction >= 0 && state.board[hoverAction] === 0 && !busy &&
          state.result === 0 && state.currentPlayer === humanPlayer()) {
        var hx = boardOffset + (hoverAction % 15) * cellSize;
        var hy = boardOffset + Math.floor(hoverAction / 15) * cellSize;
        ctx.beginPath(); ctx.arc(hx, hy, cellSize / 3, 0, Math.PI * 2);
        ctx.fillStyle = humanPlayer() === 1 ? "rgba(0,0,0,.3)" : "rgba(255,255,255,.5)";
        ctx.fill();
      }
    }

    function drawStone(action, color) {
      var centerX = boardOffset + (action % 15) * cellSize;
      var centerY = boardOffset + Math.floor(action / 15) * cellSize;
      var radius = cellSize / 2 - 2;
      ctx.beginPath(); ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
      var gradient;
      if (color === 1) {
        gradient = ctx.createRadialGradient(centerX - radius / 3, centerY - radius / 3, 1, centerX, centerY, radius);
        gradient.addColorStop(0, "#555"); gradient.addColorStop(1, "#000");
      } else {
        gradient = ctx.createRadialGradient(centerX - radius / 4, centerY - radius / 4, 1, centerX, centerY, radius);
        gradient.addColorStop(0, "#fff"); gradient.addColorStop(1, "#aaa");
      }
      ctx.fillStyle = gradient; ctx.fill();
      ctx.strokeStyle = "#000"; ctx.lineWidth = 1; ctx.stroke();
      if (color === -1) {
        ctx.beginPath();
        ctx.arc(centerX - radius / 4, centerY - radius / 4, radius / 3, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255,255,255,.7)";
        ctx.fill();
      }
    }

    function onCellHover(event) {
      if (!state) return;
      drawCanvas(parseInt(event.currentTarget.getAttribute("data-action"), 10));
    }

    function topVisits(visits) {
      return visits.slice().sort(function (a, b) { return b.n - a.n; }).slice(0, 8).map(function (edge) {
        var row = Math.floor(edge.action / 15) + 1;
        var column = edge.action % 15 + 1;
        return '<div class="azg-demo__stat"><code>(' + row + ',' + column + ')</code><span>N=' + edge.n + '</span><span>Q=' + edge.q.toFixed(2) + '</span><span>P=' + (edge.p * 100).toFixed(1) + '%</span></div>';
      }).join("");
    }

    function onHumanMove(event) {
      if (!AZ || !model || !state || busy || state.result !== 0 || state.currentPlayer !== humanPlayer()) return;
      if (event.detail > 0) {
        keyboardMode = false;
        root.classList.remove("is-keyboard");
        event.currentTarget.blur();
      }
      var action = parseInt(event.currentTarget.getAttribute("data-action"), 10);
      if (!AZ.applyMove(state, action)) return;
      if (searchSession) searchSession.advance(action);
      focusAction = action;
      ui.stats.textContent = "你落在 (" + (Math.floor(action / 15) + 1) + "," + (action % 15 + 1) + ")。";
      render();
      if (state.result === 0) setTimeout(aiMove, 0);
    }

    function onBoardKey(event) {
      var delta = event.key === "ArrowLeft" ? [0, -1] :
        event.key === "ArrowRight" ? [0, 1] :
        event.key === "ArrowUp" ? [-1, 0] :
        event.key === "ArrowDown" ? [1, 0] : null;
      if (!delta || !state || busy || state.currentPlayer !== humanPlayer()) return;
      keyboardMode = true;
      root.classList.add("is-keyboard");
      event.preventDefault();
      event.stopPropagation();
      var start = parseInt(event.currentTarget.getAttribute("data-action"), 10);
      var row = Math.floor(start / 15), column = start % 15;
      while (true) {
        row += delta[0]; column += delta[1];
        if (row < 0 || row >= 15 || column < 0 || column >= 15) return;
        var next = row * 15 + column;
        if (state.board[next] === 0) {
          focusAction = next;
          render();
          cells[next].focus();
          return;
        }
      }
    }

    function aiMove() {
      if (!AZ || !model || !state || state.result !== 0 || state.currentPlayer === humanPlayer()) return;
      busy = true;
      var version = gameVersion;
      render();
      var simulations = simulationCount();
      var begin = performance.now();
      // Empty-board candidate generation has exactly one action (center).
      // Avoid spending N identical simulations before the human has moved.
      if (state.moveCount === 0) {
        AZ.applyMove(state, 112);
        if (searchSession) searchSession.reset();
        var openingEvaluation = AZ.forward(model, state.board, state.currentPlayer, state.lastAction);
        ui.value.textContent = "V(s) = " + openingEvaluation.value.toFixed(3);
        ui.stats.innerHTML = '<div class="azg-demo__stat"><code>(8,8)</code><span>唯一候选</span><span>天元</span><span>P=100%</span></div>';
        busy = false;
        render();
        ui.status.textContent = "天元开局 · 轮到你落子";
        centerAction(112, true);
        cells[focusAction].focus({ preventScroll: true });
        return;
      }
      var searchOptions = {
        simulations: simulations,
        cPuct: 1.5,
        yieldEvery: 1,
        session: searchSession,
        shouldStop: function () { return version !== gameVersion; }
      };
      var searchRun = azGomokuPool
        ? AZ.searchPooled(azGomokuPool, state, searchOptions)
        : AZ.search(model, state, searchOptions);
      searchRun.then(function (result) {
        if (version !== gameVersion || result.cancelled) return;
        var elapsed = performance.now() - begin;
        AZ.applyMove(state, result.action);
        if (searchSession) searchSession.advance(result.action);
        var evaluation = AZ.forward(model, state.board, state.currentPlayer, state.lastAction);
        ui.value.textContent = "V(s) = " + evaluation.value.toFixed(3);
        ui.stats.innerHTML = topVisits(result.visits);
        busy = false;
        render();
        ui.status.textContent = (state.result !== 0 ? resultText() : "轮到你落子") +
          " · " + simulations + " sims · " + (elapsed / 1000).toFixed(2) + "s" +
          (result.reused && result.inheritedVisits > 0
            ? " · 复用 " + result.inheritedVisits + " visits"
            : " · fresh");
        centerAction(state.lastAction, true);
        if (keyboardMode && state.result === 0 && cells[focusAction]) cells[focusAction].focus({ preventScroll: true });
      }).catch(function (error) {
        if (version !== gameVersion) return;
        busy = false;
        render();
        ui.status.textContent = "搜索失败:" + error.message + "。请重试或重新开局。";
        if (keyboardMode && cells[focusAction]) cells[focusAction].focus({ preventScroll: true });
      });
    }

    function reset() {
      if (!AZ || !model) return;
      state = AZ.createState();
      gameVersion++;
      if (searchSession) searchSession.reset();
      focusAction = 112;
      busy = false;
      ui.value.textContent = "V(s) = —";
      ui.stats.textContent = "模型已加载;等待第一步搜索。";
      render();
      setTimeout(function () {
        centerAction(112, false);
        if (keyboardMode && humanPlayer() === 1 && cells[focusAction]) cells[focusAction].focus({ preventScroll: true });
      }, 0);
      if (humanPlayer() === -1) setTimeout(aiMove, 0);
    }

    ui.reset.addEventListener("click", reset);
    ui.human.addEventListener("change", reset);
    ui.sims.addEventListener("change", function () {
      ui.simsCustomWrap.hidden = ui.sims.value !== "custom";
      if (!ui.simsCustomWrap.hidden) ui.simsCustom.focus();
    });

    loadAzGomokuEngine().then(function (engine) {
      AZ = engine;
      ui.status.textContent = "解析 C++ 权重并初始化网络…";
      // Manifest is intentionally mutable: it selects the currently deployed
      // champion.  Bust its short HTTP cache so a newly published model is
      // picked up immediately; the referenced weight itself is content-
      // addressed and remains safely immutable.
      return AZ.load(AZ_MODEL_BASE + "/channels/stable.json?cb=" + Date.now());
    }).then(function (loaded) {
      model = loaded;
      searchSession = new AZ.SearchSession({ maxNodes: 12000, maxEdges: 250000 });
      renderAzModelInfo();
      ui.status.textContent = "模型就绪。";
      buildSearchPool(AZ, model, function (workers) {
        ui.meta.textContent = "黑棋先行,五连或长连获胜,无禁手。多核并行搜索 × " + workers + " workers。";
        if (ui.model) {
          ui.model.dataset.engine = "v2 × " + workers + " workers";
          renderAzModelInfo();
        }
      });
      reset();
    }).catch(function (error) {
      ui.status.textContent = "模型资源未就绪:" + error.message;
    });
  }

  /* ===================== 顿悟现象实验台 (第 30 章) ===================== */
  function initGrokkingDemo(root) {
    var P = 17, H = 64, SPLIT = 0.55, LR = 0.008, MAX_STEPS = 2000, CHUNK = 25;
    root.innerHTML =
      '<div class="lab">' +
      '  <div class="lab__controls">' +
      '    <label>weight decay (权重衰减 λ)<input type="range" min="0" max="2.0" step="0.2" value="1.2" data-gk="wd" /><span class="lab__value" data-gk-read="wd">1.2</span></label>' +
      '    <div class="lab__btns">' +
      '      <button type="button" class="button button--primary" data-gk-act="toggle">开始训练</button>' +
      '      <button type="button" class="button button--ghost" data-gk-act="finish">直接跑完</button>' +
      '      <button type="button" class="button button--ghost" data-gk-act="ungrok" title="把训练集砍到 14% 并加大权重衰减继续训,演示 DeepMind 反顿悟">砍题续训(反顿悟)</button>' +
      '      <button type="button" class="button button--ghost" data-gk-act="reset">重置</button>' +
      '    </div>' +
      '    <p class="explain" data-gk-status></p>' +
      '    <hr style="border:none;border-top:1px solid var(--line);margin:0.8rem 0" />' +
      '    <p class="explain" style="margin-bottom:0.45rem"><strong>抽查一道题: (a + b) mod 17</strong></p>' +
      '    <div style="display:flex;gap:0.5rem;align-items:center;flex-wrap:wrap">' +
      '      <label style="flex:1;min-width:4.5rem">a<input type="number" min="0" max="16" value="5" data-gk="a" style="width:100%;padding:0.35rem 0.5rem;border-radius:8px;border:1px solid var(--line-strong);background:rgba(255,255,255,0.06);color:var(--text);font:inherit" /></label>' +
      '      <label style="flex:1;min-width:4.5rem">b<input type="number" min="0" max="16" value="14" data-gk="b" style="width:100%;padding:0.35rem 0.5rem;border-radius:8px;border:1px solid var(--line-strong);background:rgba(255,255,255,0.06);color:var(--text);font:inherit" /></label>' +
      '    </div>' +
      '    <p class="explain" data-gk-probe style="margin-top:0.45rem"></p>' +
      '    <label style="margin-top:0.6rem">查看隐藏神经元 #<span data-gk-read="neuron">0</span><input type="range" min="0" max="63" step="1" value="0" data-gk="neuron" /></label>' +
      '  </div>' +
      '  <div class="lab__viz">' +
      '    <div class="formula-card">' +
      '      <h3 style="margin-top:0">训练 / 测试准确率与权重范数 (a + b mod 17)</h3>' +
      '      <div data-gk-curve></div>' +
      '      <p class="explain" data-gk-wave-cap style="margin-top:0.75rem"></p>' +
      '      <div data-gk-wave></div>' +
      '    </div>' +
      '  </div>' +
      '</div>';

    var pairs = [];
    for (var a = 0; a < P; a++) {
      for (var b = 0; b < P; b++) pairs.push([a, b, (a + b) % P]);
    }
    var seed = 7;
    function rnd() {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    }
    for (var i = pairs.length - 1; i > 0; i--) {
      var j = Math.floor(rnd() * (i + 1));
      var tmp = pairs[i]; pairs[i] = pairs[j]; pairs[j] = tmp;
    }
    var nTrain = Math.floor(pairs.length * SPLIT);
    var fullTrainSet = pairs.slice(0, nTrain);
    var fullTestSet = pairs.slice(nTrain);
    var trainSet = fullTrainSet;
    var testSet = fullTestSet;
    var trainLookup = {};
    function rebuildLookup(ds) {
      trainLookup = {};
      for (var ti = 0; ti < ds.length; ti++) {
        trainLookup[ds[ti][0] + "," + ds[ti][1]] = true;
      }
    }
    rebuildLookup(trainSet);

    var state = {
      wd: 1.2,
      a: 5,
      b: 14,
      neuron: 0,
      step: 0,
      maxSteps: MAX_STEPS,
      ungrokked: false,
      running: false,
      rafId: 0,
      history: []
    };

    var W_a, W_b, W_out, mA, vA, mB, vB, mO, vO, gA, gB, gO;
    var zBuf = new Float64Array(H);
    var hBuf = new Float64Array(H);
    var logits = new Float64Array(P);

    function resetModel() {
      if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = 0; }
      state.running = false;
      state.step = 0;
      state.maxSteps = MAX_STEPS;
      state.ungrokked = false;
      trainSet = fullTrainSet;
      testSet = fullTestSet;
      rebuildLookup(trainSet);
      state.history = [];
      var s = 7;
      function rInit() {
        s = (s * 1664525 + 1013904223) >>> 0;
        return (s / 4294967296) * 2 - 1;
      }
      W_a = new Float64Array(P * H);
      W_b = new Float64Array(P * H);
      W_out = new Float64Array(H * P);
      for (var k = 0; k < W_a.length; k++) W_a[k] = rInit() * 0.3;
      for (var k2 = 0; k2 < W_b.length; k2++) W_b[k2] = rInit() * 0.3;
      for (var k3 = 0; k3 < W_out.length; k3++) W_out[k3] = rInit() * 0.15;
      mA = new Float64Array(W_a.length); vA = new Float64Array(W_a.length);
      mB = new Float64Array(W_b.length); vB = new Float64Array(W_b.length);
      mO = new Float64Array(W_out.length); vO = new Float64Array(W_out.length);
      gA = new Float64Array(W_a.length); gB = new Float64Array(W_b.length); gO = new Float64Array(W_out.length);
      recordPoint();
      render();
    }

    function evalAcc(ds) {
      var ok = 0;
      for (var n = 0; n < ds.length; n++) {
        var pa = ds[n][0], pb = ds[n][1], py = ds[n][2];
        var ao = pa * H, bo = pb * H;
        for (var h = 0; h < H; h++) {
          var z = W_a[ao + h] + W_b[bo + h];
          hBuf[h] = z * z;
        }
        var bestC = 0, bestV = -1e9;
        for (var c = 0; c < P; c++) {
          var sum = 0, co = c * H;
          for (var h2 = 0; h2 < H; h2++) sum += W_out[co + h2] * hBuf[h2];
          if (sum > bestV) { bestV = sum; bestC = c; }
        }
        if (bestC === py) ok++;
      }
      return ok / ds.length;
    }

    function calcL2() {
      var n2 = 0;
      for (var i = 0; i < W_a.length; i++) n2 += W_a[i] * W_a[i];
      for (var i2 = 0; i2 < W_b.length; i2++) n2 += W_b[i2] * W_b[i2];
      for (var i3 = 0; i3 < W_out.length; i3++) n2 += W_out[i3] * W_out[i3];
      return Math.sqrt(n2);
    }

    function recordPoint() {
      state.history.push({
        step: state.step,
        tr: evalAcc(trainSet),
        te: evalAcc(testSet),
        l2: calcL2()
      });
    }

    function trainOneStep(wdOverride) {
      state.step += 1;
      var dsLen = trainSet.length;
      gA.fill(0); gB.fill(0); gO.fill(0);
      for (var n = 0; n < dsLen; n++) {
        var pa = trainSet[n][0], pb = trainSet[n][1], py = trainSet[n][2];
        var ao = pa * H, bo = pb * H;
        for (var h = 0; h < H; h++) {
          var z = W_a[ao + h] + W_b[bo + h];
          zBuf[h] = z;
          hBuf[h] = z * z;
        }
        var mx = -1e9;
        for (var c = 0; c < P; c++) {
          var s = 0, co = c * H;
          for (var h2 = 0; h2 < H; h2++) s += W_out[co + h2] * hBuf[h2];
          logits[c] = s;
          if (s > mx) mx = s;
        }
        var sum = 0;
        for (var c2 = 0; c2 < P; c2++) { logits[c2] = Math.exp(logits[c2] - mx); sum += logits[c2]; }
        for (var c3 = 0; c3 < P; c3++) logits[c3] /= sum;
        logits[py] -= 1;
        for (var h3 = 0; h3 < H; h3++) {
          var dh = 0, hv = hBuf[h3], zv = zBuf[h3];
          for (var c4 = 0; c4 < P; c4++) {
            var dl = logits[c4] / dsLen;
            gO[c4 * H + h3] += dl * hv;
            dh += dl * W_out[c4 * H + h3];
          }
          var dz = dh * 2 * zv;
          gA[ao + h3] += dz;
          gB[bo + h3] += dz;
        }
      }
      var bc1 = 1 - Math.pow(0.9, state.step);
      var bc2 = 1 - Math.pow(0.98, state.step);
      var wdUse = wdOverride != null ? wdOverride : state.wd;
      var decay = 1 - LR * wdUse;
      var mats = [[W_a, gA, mA, vA], [W_b, gB, mB, vB], [W_out, gO, mO, vO]];
      for (var m = 0; m < mats.length; m++) {
        var W = mats[m][0], G = mats[m][1], M = mats[m][2], V = mats[m][3];
        for (var k = 0; k < W.length; k++) {
          var g = G[k];
          M[k] = 0.9 * M[k] + 0.1 * g;
          V[k] = 0.98 * V[k] + 0.02 * g * g;
          W[k] = W[k] * decay - LR * (M[k] / bc1) / (Math.sqrt(V[k] / bc2) + 1e-8);
        }
      }
    }

    function topFreqOf(h) {
      var bestK = 1, bestMag = 0, secondMag = 0;
      for (var k = 1; k <= (P - 1) / 2; k++) {
        var re = 0, im = 0;
        for (var x = 0; x < P; x++) {
          var th = (2 * Math.PI * k * x) / P;
          var val = W_a[x * H + h];
          re += val * Math.cos(th);
          im += val * Math.sin(th);
        }
        var mag = Math.sqrt(re * re + im * im);
        if (mag > bestMag) { secondMag = bestMag; bestMag = mag; bestK = k; }
        else if (mag > secondMag) { secondMag = mag; }
      }
      return { k: bestK, ratio: secondMag > 1e-6 ? bestMag / secondMag : 1 };
    }

    function predictPair(pa, pb) {
      var ao = pa * H, bo = pb * H;
      for (var h = 0; h < H; h++) {
        var z = W_a[ao + h] + W_b[bo + h];
        hBuf[h] = z * z;
      }
      var mx = -1e9;
      for (var c = 0; c < P; c++) {
        var s = 0, co = c * H;
        for (var h2 = 0; h2 < H; h2++) s += W_out[co + h2] * hBuf[h2];
        logits[c] = s;
        if (s > mx) mx = s;
      }
      var sum = 0, bestC = 0, bestV = -1e9;
      for (var c2 = 0; c2 < P; c2++) {
        logits[c2] = Math.exp(logits[c2] - mx);
        sum += logits[c2];
        if (logits[c2] > bestV) { bestV = logits[c2]; bestC = c2; }
      }
      return { pred: bestC, prob: bestV / sum };
    }

    function render() {
      root.querySelector('[data-gk-read="wd"]').textContent = state.wd.toFixed(1);
      root.querySelector('[data-gk-read="neuron"]').textContent = String(state.neuron);
      var toggleBtn = root.querySelector('[data-gk-act="toggle"]');
      toggleBtn.textContent = state.running ? "暂停" : (state.step >= state.maxSteps ? "已跑完" : (state.step > 0 ? "继续训练" : "开始训练"));

      var last = state.history[state.history.length - 1] || { step: 0, tr: 0, te: 0, l2: 0 };
      root.querySelector("[data-gk-status]").textContent =
        "step " + last.step + " / " + state.maxSteps +
        " · 训练 " + Math.round(last.tr * 100) + "% · 测试 " + Math.round(last.te * 100) +
        "% · 权重 L2 = " + last.l2.toFixed(1) + (state.ungrokked ? " (已砍题至 14%)" : "");

      var ans = (state.a + state.b) % P;
      var inTrain = !!trainLookup[state.a + "," + state.b];
      var res = predictPair(state.a, state.b);
      root.querySelector("[data-gk-probe]").innerHTML =
        "(" + state.a + " + " + state.b + ") mod 17 = <strong>" + ans + "</strong> · " +
        (inTrain ? "属于训练集" : "属于<strong>未见测试集</strong>") + "<br />模型预测: <strong>" +
        res.pred + "</strong> (概率 " + Math.round(res.prob * 100) + "%) " +
        (res.pred === ans ? "✓ 答对" : "✕ 答错");

      // Plot training / test curves + normalized L2
      var W = 520, CH = 224, padL = 36, padR = 16, padT = 30, padB = 26;
      function PX(s) { return padL + (s / state.maxSteps) * (W - padL - padR); }
      function PY(y) { return padT + (1 - y) * (CH - padT - padB); }
      var maxL2 = 35;
      for (var i = 0; i < state.history.length; i++) {
        if (state.history[i].l2 > maxL2) maxL2 = state.history[i].l2;
      }
      var ptsTr = [], ptsTe = [], ptsL2 = [];
      for (var i2 = 0; i2 < state.history.length; i2++) {
        var pt = state.history[i2];
        var xx = PX(pt.step).toFixed(1);
        ptsTr.push(xx + "," + PY(pt.tr).toFixed(1));
        ptsTe.push(xx + "," + PY(pt.te).toFixed(1));
        ptsL2.push(xx + "," + PY(Math.min(1, pt.l2 / (maxL2 * 1.05))).toFixed(1));
      }
      var curveSvg =
        '<svg viewBox="0 0 ' + W + ' ' + CH + '" role="img" aria-label="顿悟训练曲线" style="width:100%;height:auto;display:block">' +
        '<text x="' + padL + '" y="14" fill="#8ef0d1" font-size="10">■ 训练准确率</text>' +
        '<text x="' + (padL + 92) + '" y="14" fill="#ffcf72" font-size="10">■ 测试准确率</text>' +
        '<text x="' + (padL + 184) + '" y="14" fill="#8b7bff" font-size="10">┈ 权重 L2 范数</text>' +
        '<line x1="' + padL + '" y1="' + PY(0) + '" x2="' + (W - padR) + '" y2="' + PY(0) + '" stroke="#46587a" stroke-width="1"/>' +
        '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + PY(0) + '" stroke="#46587a" stroke-width="1"/>' +
        '<text x="' + (padL - 4) + '" y="' + (padT + 4) + '" text-anchor="end" fill="#8499bd" font-size="9">100%</text>' +
        '<text x="' + (padL - 4) + '" y="' + PY(0) + '" text-anchor="end" fill="#8499bd" font-size="9">0%</text>' +
        '<text x="' + (W - padR) + '" y="' + (CH - 6) + '" text-anchor="end" fill="#8499bd" font-size="9">步数 → ' + state.maxSteps + '</text>' +
        (state.ungrokked ? '<line x1="' + PX(MAX_STEPS).toFixed(1) + '" y1="' + padT + '" x2="' + PX(MAX_STEPS).toFixed(1) + '" y2="' + PY(0) + '" stroke="#ff8fa3" stroke-width="1.2" stroke-dasharray="3 3"/><text x="' + (PX(MAX_STEPS) + 4).toFixed(1) + '" y="' + (padT + 12) + '" fill="#ff8fa3" font-size="9">砍小训练集</text>' : '') +
        '<polyline points="' + ptsL2.join(" ") + '" fill="none" stroke="#8b7bff" stroke-width="1.8" stroke-dasharray="4 3" opacity="0.9"/>' +
        '<polyline points="' + ptsTr.join(" ") + '" fill="none" stroke="#8ef0d1" stroke-width="2.4"/>' +
        '<polyline points="' + ptsTe.join(" ") + '" fill="none" stroke="#ffcf72" stroke-width="2.6"/>' +
        '</svg>';
      root.querySelector("[data-gk-curve]").innerHTML = curveSvg;

      // Plot hidden neuron weights across inputs 0..16
      var nh = state.neuron;
      var spec = topFreqOf(nh);
      root.querySelector("[data-gk-wave-cap]").innerHTML =
        "神经元 #" + nh + " 对输入 0~16 的权重曲线 · 主频率 k=" + spec.k +
        " (纯度比 " + spec.ratio.toFixed(1) + "×)" +
        (spec.ratio >= 2.2 ? " — <strong>已长出正弦波电路!</strong>" : " — 尚接近随机/记忆态");

      var WH = 128, wPadL = 32, wPadR = 14, wPadT = 12, wPadB = 22;
      var maxAbs = 0.4;
      for (var x = 0; x < P; x++) {
        maxAbs = Math.max(maxAbs, Math.abs(W_a[x * H + nh]), Math.abs(W_b[x * H + nh]));
      }
      function WX(x) { return wPadL + (x / (P - 1)) * (W - wPadL - wPadR); }
      function WY(v) { return wPadT + ((maxAbs - v) / (2 * maxAbs)) * (WH - wPadT - wPadB); }
      var ptsWa = [], ptsWb = [], dotsWa = "";
      for (var x2 = 0; x2 < P; x2++) {
        var va = W_a[x2 * H + nh], vb = W_b[x2 * H + nh];
        var xx2 = WX(x2).toFixed(1), ya = WY(va).toFixed(1), yb = WY(vb).toFixed(1);
        ptsWa.push(xx2 + "," + ya);
        ptsWb.push(xx2 + "," + yb);
        dotsWa += '<circle cx="' + xx2 + '" cy="' + ya + '" r="2.8" fill="#6ac3ff"/>';
      }
      var waveSvg =
        '<svg viewBox="0 0 ' + W + ' ' + WH + '" role="img" aria-label="隐藏神经元权重波形" style="width:100%;height:auto;display:block">' +
        '<line x1="' + wPadL + '" y1="' + WY(0).toFixed(1) + '" x2="' + (W - wPadR) + '" y2="' + WY(0).toFixed(1) + '" stroke="#46587a" stroke-width="1"/>' +
        '<polyline points="' + ptsWb.join(" ") + '" fill="none" stroke="#8ef0d1" stroke-width="1.6" stroke-dasharray="3 3" opacity="0.75"/>' +
        '<polyline points="' + ptsWa.join(" ") + '" fill="none" stroke="#6ac3ff" stroke-width="2.2"/>' +
        dotsWa +
        '<text x="' + wPadL + '" y="' + (WH - 5) + '" fill="#8499bd" font-size="9">输入数字 0 … 16 (实线 W_a / 虚线 W_b)</text>' +
        '</svg>';
      root.querySelector("[data-gk-wave]").innerHTML = waveSvg;
    }

    function tick() {
      if (!state.running) return;
      for (var c = 0; c < CHUNK && state.step < state.maxSteps; c++) {
        trainOneStep(state.ungrokked ? Math.max(2.0, state.wd) : null);
      }
      recordPoint();
      if (state.step >= state.maxSteps) {
        state.running = false;
        state.rafId = 0;
        if (!state.ungrokked && state.neuron === 0) {
          var bestH = 0, bestR = 0;
          for (var h = 0; h < H; h++) {
            var sp = topFreqOf(h);
            if (sp.ratio > bestR) { bestR = sp.ratio; bestH = h; }
          }
          state.neuron = bestH;
          root.querySelector('[data-gk="neuron"]').value = String(bestH);
        }
        render();
        return;
      }
      render();
      state.rafId = requestAnimationFrame(tick);
    }

    root.querySelector('[data-gk="wd"]').addEventListener("input", function () {
      state.wd = parseFloat(this.value);
      root.querySelector('[data-gk-read="wd"]').textContent = state.wd.toFixed(1);
    });
    root.querySelector('[data-gk="neuron"]').addEventListener("input", function () {
      state.neuron = parseInt(this.value, 10) || 0;
      render();
    });
    ['a', 'b'].forEach(function (k) {
      root.querySelector('[data-gk="' + k + '"]').addEventListener("input", function () {
        var v = parseInt(this.value, 10);
        if (isNaN(v)) v = 0;
        state[k] = Math.max(0, Math.min(P - 1, v));
        render();
      });
    });
    root.querySelectorAll("[data-gk-act]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var act = btn.getAttribute("data-gk-act");
        if (act === "reset") {
          resetModel();
        } else if (act === "toggle") {
          if (state.step >= state.maxSteps) return;
          state.running = !state.running;
          render();
          if (state.running) state.rafId = requestAnimationFrame(tick);
        } else if (act === "finish") {
          if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = 0; }
          state.running = false;
          while (state.step < state.maxSteps) {
            for (var c = 0; c < 50 && state.step < state.maxSteps; c++) {
              trainOneStep(state.ungrokked ? Math.max(2.0, state.wd) : null);
            }
            recordPoint();
          }
          var bestH = 0, bestR = 0;
          for (var h = 0; h < H; h++) {
            var sp = topFreqOf(h);
            if (sp.ratio > bestR) { bestR = sp.ratio; bestH = h; }
          }
          state.neuron = bestH;
          root.querySelector('[data-gk="neuron"]').value = String(bestH);
          render();
        } else if (act === "ungrok") {
          if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = 0; }
          state.running = false;
          // Ensure grokked to 2000 first if not yet there
          while (state.step < MAX_STEPS) {
            for (var c2 = 0; c2 < 50 && state.step < MAX_STEPS; c2++) trainOneStep();
            recordPoint();
          }
          state.ungrokked = true;
          state.maxSteps = MAX_STEPS + 1600;
          trainSet = pairs.slice(0, 40);
          testSet = pairs.slice(40);
          rebuildLookup(trainSet);
          while (state.step < state.maxSteps) {
            for (var c3 = 0; c3 < 40 && state.step < state.maxSteps; c3++) trainOneStep(Math.max(2.0, state.wd));
            recordPoint();
          }
          render();
        }
      });
    });

    resetModel();
  }

  /* ===================== 15. 第 27 章 K-means 聚类实验台 ===================== */
  function initKmeansDemo(root) {
    var COLORS = ["#6ac3ff", "#8ef0d1", "#ffcf72", "#ff8fa3", "#8b7bff"];
    var W = 480, H = 310, PAD = 22;
    root.innerHTML =
      '<div class="lab">' +
      '  <div class="lab__controls">' +
      '    <label>预设数据' +
      '      <select data-km="preset" style="width:100%;margin-top:0.25rem;padding:0.35rem 0.5rem;border-radius:8px;border:1px solid var(--line-strong);background:var(--panel-2,#131d33);color:var(--text);font:inherit">' +
      '        <option value="blobs">三团高斯(经典)</option>' +
      '        <option value="moons">双月形(演示 K-means 局限)</option>' +
      '        <option value="random">均匀随机散布</option>' +
      '      </select>' +
      '    </label>' +
      '    <label>群数 K<input type="range" min="2" max="5" step="1" value="3" data-km="k" /><span class="lab__value" data-km-read="k">3</span></label>' +
      '    <div class="lab__btns">' +
      '      <button type="button" class="button button--primary" data-km-act="step">单步执行</button>' +
      '      <button type="button" class="button button--ghost" data-km-act="run">跑完收敛</button>' +
      '      <button type="button" class="button button--ghost" data-km-act="reinit">换初始中心</button>' +
      '      <button type="button" class="button button--ghost" data-km-act="clear">清空画布</button>' +
      '    </div>' +
      '    <p class="explain" data-km-status></p>' +
      '    <p class="explain" style="opacity:0.82">提示:直接<strong>点击右侧画布</strong>可随时添加新样本点,再按「单步执行」观察 ①分配 → ②挪中心 的交替过程。</p>' +
      '  </div>' +
      '  <div class="lab__viz">' +
      '    <div class="formula-card">' +
      '      <h3 style="margin-top:0">K-means 二维散点聚类 (点击画布可加点)</h3>' +
      '      <div data-km-canvas></div>' +
      '    </div>' +
      '  </div>' +
      '</div>';

    var seed = 42;
    function rnd() {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    }
    function gauss() {
      var u = Math.max(1e-6, rnd()), v = rnd();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }

    var state = {
      preset: "blobs",
      k: 3,
      points: [],
      centroids: [],
      assign: [],
      phase: "assign", // "assign" -> "update"
      iter: 0,
      converged: false
    };

    function makePreset(name) {
      seed = name === "blobs" ? 42 : (name === "moons" ? 77 : 109);
      var pts = [];
      if (name === "blobs") {
        var centers = [[0.24, 0.28], [0.74, 0.30], [0.50, 0.74]];
        for (var c = 0; c < centers.length; c++) {
          for (var i = 0; i < 18; i++) {
            var x = Math.max(0.06, Math.min(0.94, centers[c][0] + gauss() * 0.085));
            var y = Math.max(0.08, Math.min(0.92, centers[c][1] + gauss() * 0.095));
            pts.push([x, y]);
          }
        }
      } else if (name === "moons") {
        for (var m = 0; m < 28; m++) {
          var t = (m / 27) * Math.PI;
          pts.push([
            Math.max(0.06, Math.min(0.94, 0.38 + 0.26 * Math.cos(t) + gauss() * 0.025)),
            Math.max(0.08, Math.min(0.92, 0.56 - 0.28 * Math.sin(t) + gauss() * 0.025))
          ]);
          pts.push([
            Math.max(0.06, Math.min(0.94, 0.62 - 0.26 * Math.cos(t) + gauss() * 0.025)),
            Math.max(0.08, Math.min(0.92, 0.44 + 0.28 * Math.sin(t) + gauss() * 0.025))
          ]);
        }
      } else {
        for (var r = 0; r < 54; r++) {
          pts.push([0.08 + rnd() * 0.84, 0.10 + rnd() * 0.80]);
        }
      }
      state.points = pts;
      initCentroids();
    }

    function initCentroids() {
      var cents = [];
      var used = {};
      var n = state.points.length;
      for (var c = 0; c < state.k; c++) {
        if (n >= state.k) {
          var idx = Math.floor(rnd() * n);
          var guard = 0;
          while (used[idx] && guard++ < 50) idx = (idx + 1) % n;
          used[idx] = true;
          cents.push([state.points[idx][0], state.points[idx][1]]);
        } else {
          cents.push([0.2 + rnd() * 0.6, 0.2 + rnd() * 0.6]);
        }
      }
      state.centroids = cents;
      state.assign = new Array(state.points.length).fill(-1);
      state.phase = "assign";
      state.iter = 0;
      state.converged = false;
      render();
    }

    function calcInertia() {
      var sum = 0, assigned = 0;
      for (var i = 0; i < state.points.length; i++) {
        var a = state.assign[i];
        if (a >= 0 && a < state.centroids.length) {
          var dx = state.points[i][0] - state.centroids[a][0];
          var dy = state.points[i][1] - state.centroids[a][1];
          sum += dx * dx + dy * dy;
          assigned++;
        }
      }
      return assigned ? sum : null;
    }

    function doStep() {
      if (!state.points.length || state.converged) return false;
      if (state.phase === "assign") {
        var changed = false;
        for (var i = 0; i < state.points.length; i++) {
          var best = 0, bestD = 1e9;
          for (var c = 0; c < state.centroids.length; c++) {
            var dx = state.points[i][0] - state.centroids[c][0];
            var dy = state.points[i][1] - state.centroids[c][1];
            var d = dx * dx + dy * dy;
            if (d < bestD) { bestD = d; best = c; }
          }
          if (state.assign[i] !== best) { state.assign[i] = best; changed = true; }
        }
        state.phase = "update";
        if (!changed && state.iter > 0) state.converged = true;
        return true;
      } else {
        var sx = new Array(state.k).fill(0), sy = new Array(state.k).fill(0), cnt = new Array(state.k).fill(0);
        for (var i2 = 0; i2 < state.points.length; i2++) {
          var a = state.assign[i2];
          if (a >= 0) { sx[a] += state.points[i2][0]; sy[a] += state.points[i2][1]; cnt[a]++; }
        }
        var maxMove = 0;
        for (var c2 = 0; c2 < state.k; c2++) {
          if (cnt[c2] > 0) {
            var nx = sx[c2] / cnt[c2], ny = sy[c2] / cnt[c2];
            maxMove = Math.max(maxMove, Math.hypot(nx - state.centroids[c2][0], ny - state.centroids[c2][1]));
            state.centroids[c2] = [nx, ny];
          }
        }
        state.iter += 1;
        state.phase = "assign";
        if (maxMove < 1e-4) state.converged = true;
        return true;
      }
    }

    function sx(x) { return PAD + x * (W - 2 * PAD); }
    function sy(y) { return PAD + y * (H - 2 * PAD); }

    function render() {
      root.querySelector('[data-km-read="k"]').textContent = String(state.k);
      var inertia = calcInertia();
      var phaseText = state.converged
        ? "<strong>已收敛</strong>(中心不再移动)"
        : (state.phase === "assign" ? "下一步: <strong>① 分配到最近中心</strong>" : "下一步: <strong>② 中心移到群均值</strong>");
      root.querySelector("[data-km-status]").innerHTML =
        "样本 " + state.points.length + " 个 · 第 " + state.iter + " 轮 · " + phaseText +
        (inertia !== null ? "<br />当前惯性(距离平方和): <strong>" + inertia.toFixed(3) + "</strong>" : "<br />点击「单步执行」开始第一次分配");

      var lines = "", dots = "", cents = "";
      for (var i = 0; i < state.points.length; i++) {
        var px = sx(state.points[i][0]).toFixed(1), py = sy(state.points[i][1]).toFixed(1);
        var a = state.assign[i];
        var col = a >= 0 ? COLORS[a % COLORS.length] : "#9fb2d4";
        if (a >= 0 && a < state.centroids.length) {
          lines += '<line x1="' + px + '" y1="' + py + '" x2="' + sx(state.centroids[a][0]).toFixed(1) + '" y2="' + sy(state.centroids[a][1]).toFixed(1) + '" stroke="' + col + '" stroke-width="1" opacity="0.22" />';
        }
        dots += '<circle cx="' + px + '" cy="' + py + '" r="4.8" fill="' + col + '" opacity="0.92" />';
      }
      for (var c = 0; c < state.centroids.length; c++) {
        var cx = sx(state.centroids[c][0]).toFixed(1), cy = sy(state.centroids[c][1]).toFixed(1);
        var cc = COLORS[c % COLORS.length];
        cents +=
          '<circle cx="' + cx + '" cy="' + cy + '" r="10.5" fill="rgba(10,16,30,0.82)" stroke="' + cc + '" stroke-width="2.2" />' +
          '<text x="' + cx + '" y="' + (parseFloat(cy) + 4.5).toFixed(1) + '" text-anchor="middle" fill="' + cc + '" font-size="13" font-weight="700">✕</text>';
      }

      var host = root.querySelector("[data-km-canvas]");
      host.innerHTML =
        '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="K-means 聚类画布" style="width:100%;height:auto;display:block;cursor:crosshair;border-radius:10px;background:rgba(8,14,28,0.55);border:1px solid var(--line)">' +
        '  <g stroke="#2a3958" stroke-width="0.8" opacity="0.5">' +
        '    <line x1="' + PAD + '" y1="' + (H / 2) + '" x2="' + (W - PAD) + '" y2="' + (H / 2) + '" />' +
        '    <line x1="' + (W / 2) + '" y1="' + PAD + '" x2="' + (W / 2) + '" y2="' + (H - PAD) + '" />' +
        '  </g>' +
        lines + dots + cents +
        '</svg>';
      var svgEl = host.querySelector("svg");
      svgEl.addEventListener("click", function (ev) {
        var rect = svgEl.getBoundingClientRect();
        var nx = ((ev.clientX - rect.left) / rect.width * W - PAD) / (W - 2 * PAD);
        var ny = ((ev.clientY - rect.top) / rect.height * H - PAD) / (H - 2 * PAD);
        nx = Math.max(0.03, Math.min(0.97, nx));
        ny = Math.max(0.04, Math.min(0.96, ny));
        state.points.push([nx, ny]);
        state.assign.push(-1);
        state.converged = false;
        state.phase = "assign";
        render();
      });
    }

    root.querySelector('[data-km="preset"]').addEventListener("change", function () {
      state.preset = this.value;
      if (state.preset === "moons") {
        state.k = 2;
        root.querySelector('[data-km="k"]').value = "2";
      } else if (state.preset === "blobs") {
        state.k = 3;
        root.querySelector('[data-km="k"]').value = "3";
      }
      makePreset(state.preset);
    });
    root.querySelector('[data-km="k"]').addEventListener("input", function () {
      state.k = parseInt(this.value, 10) || 3;
      initCentroids();
    });
    root.querySelectorAll("[data-km-act]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var act = btn.getAttribute("data-km-act");
        if (act === "step") {
          doStep();
          render();
        } else if (act === "run") {
          for (var s = 0; s < 40 && !state.converged; s++) doStep();
          render();
        } else if (act === "reinit") {
          seed = (seed + 137) >>> 0;
          initCentroids();
        } else if (act === "clear") {
          state.points = [];
          state.assign = [];
          state.iter = 0;
          state.converged = false;
          state.phase = "assign";
          render();
        }
      });
    });

    makePreset("blobs");
  }

  /* ===================== 16. 第 27 章 PCA 主方向投影实验台 ===================== */
  function initPcaDemo(root) {
    var W = 480, H = 290, PAD = 26;
    root.innerHTML =
      '<div class="lab">' +
      '  <div class="lab__controls">' +
      '    <label>数据形状' +
      '      <select data-pca="preset" style="width:100%;margin-top:0.25rem;padding:0.35rem 0.5rem;border-radius:8px;border:1px solid var(--line-strong);background:var(--panel-2,#131d33);color:var(--text);font:inherit">' +
      '        <option value="ellipse">斜椭圆(相关性强)</option>' +
      '        <option value="steep">细长斜条(几乎一维)</option>' +
      '        <option value="round">近圆形(降维损失大)</option>' +
      '      </select>' +
      '    </label>' +
      '    <label>投影线角度 θ<input type="range" min="0" max="180" step="1" value="15" data-pca="angle" /><span class="lab__value" data-pca-read="angle">15°</span></label>' +
      '    <div class="lab__btns">' +
      '      <button type="button" class="button button--primary" data-pca-act="snap">对齐 PCA 主方向 (PC1)</button>' +
      '      <button type="button" class="button button--ghost" data-pca-act="reset">重置数据</button>' +
      '    </div>' +
      '    <p class="explain" data-pca-status></p>' +
      '    <p class="explain" style="opacity:0.82">拖动角度滑块观察:当你把绿线转到<strong>投影点铺得最开</strong>的位置时,红色垂线(丢掉的重建误差)恰好也缩到<strong>最短</strong>。</p>' +
      '  </div>' +
      '  <div class="lab__viz">' +
      '    <div class="formula-card">' +
      '      <h3 style="margin-top:0">把 2 维点投影到 1 条直线上 (点击画布可加点)</h3>' +
      '      <div data-pca-canvas></div>' +
      '    </div>' +
      '  </div>' +
      '</div>';

    var seed = 19;
    function rnd() {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    }
    function gauss() {
      var u = Math.max(1e-6, rnd()), v = rnd();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }

    var state = { preset: "ellipse", angle: 15, points: [] };

    function makePoints(preset) {
      seed = preset === "ellipse" ? 19 : (preset === "steep" ? 53 : 89);
      var pts = [];
      var deg = preset === "ellipse" ? 32 : (preset === "steep" ? 128 : 25);
      var rad = deg * Math.PI / 180;
      var s1 = preset === "ellipse" ? 0.24 : (preset === "steep" ? 0.28 : 0.17);
      var s2 = preset === "ellipse" ? 0.065 : (preset === "steep" ? 0.028 : 0.14);
      var ca = Math.cos(rad), sa = Math.sin(rad);
      for (var i = 0; i < 36; i++) {
        var u = gauss() * s1, v = gauss() * s2;
        var x = 0.5 + u * ca - v * sa;
        var y = 0.5 + u * sa + v * ca;
        pts.push([Math.max(0.08, Math.min(0.92, x)), Math.max(0.10, Math.min(0.90, y))]);
      }
      state.points = pts;
      render();
    }

    function computeStats() {
      var n = state.points.length || 1;
      var mx = 0, my = 0;
      for (var i = 0; i < state.points.length; i++) { mx += state.points[i][0]; my += state.points[i][1]; }
      mx /= n; my /= n;
      var sxx = 0, syy = 0, sxy = 0;
      for (var i2 = 0; i2 < state.points.length; i2++) {
        var dx = state.points[i2][0] - mx, dy = state.points[i2][1] - my;
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
      }
      sxx /= n; syy /= n; sxy /= n;
      var totalVar = sxx + syy + 1e-9;
      var pcRad = 0.5 * Math.atan2(2 * sxy, sxx - syy);
      var pcDeg = ((pcRad * 180 / Math.PI) % 180 + 180) % 180;
      var ux = Math.cos(pcRad), uy = Math.sin(pcRad);
      var pcVar = ux * ux * sxx + 2 * ux * uy * sxy + uy * uy * syy;
      var aRad = state.angle * Math.PI / 180;
      var vx = Math.cos(aRad), vy = Math.sin(aRad);
      var curVar = vx * vx * sxx + 2 * vx * vy * sxy + vy * vy * syy;
      var errVar = Math.max(0, totalVar - curVar);
      return { mx: mx, my: my, pcDeg: pcDeg, pcRad: pcRad, totalVar: totalVar, pcRatio: pcVar / totalVar, curRatio: curVar / totalVar, errVar: errVar };
    }

    function px(x) { return PAD + x * (W - 2 * PAD); }
    function py(y) { return H - PAD - y * (H - 2 * PAD); }

    function render() {
      root.querySelector('[data-pca-read="angle"]').textContent = state.angle + "°";
      var st = computeStats();
      var diff = Math.min(Math.abs(state.angle - st.pcDeg), 180 - Math.abs(state.angle - st.pcDeg));
      var aligned = diff < 2.5;
      root.querySelector("[data-pca-status]").innerHTML =
        "保留方差占比: <strong>" + (st.curRatio * 100).toFixed(1) + "%</strong>" +
        " (PC1 上限 " + (st.pcRatio * 100).toFixed(1) + "% · 最优角 " + Math.round(st.pcDeg) + "°)<br />" +
        "投影重建误差(红线均方): <strong>" + (st.errVar * 100).toFixed(2) + "</strong>" +
        (aligned ? " — <strong style='color:#8ef0d1'>已对齐第一主成分 PC1!</strong>" : "");

      var rad = state.angle * Math.PI / 180;
      var vx = Math.cos(rad), vy = Math.sin(rad);
      var L = 0.52;
      var x1 = px(st.mx - vx * L).toFixed(1), y1 = py(st.my - vy * L).toFixed(1);
      var x2 = px(st.mx + vx * L).toFixed(1), y2 = py(st.my + vy * L).toFixed(1);
      // Perpendicular PC2 visual hint when aligned
      var nx = -vy, ny = vx, L2 = 0.20;
      var pc2Line = aligned
        ? '<line x1="' + px(st.mx - nx * L2).toFixed(1) + '" y1="' + py(st.my - ny * L2).toFixed(1) + '" x2="' + px(st.mx + nx * L2).toFixed(1) + '" y2="' + py(st.my + ny * L2).toFixed(1) + '" stroke="#ff8fa3" stroke-width="1.5" stroke-dasharray="4 4" opacity="0.7" />'
        : "";

      var drops = "", origDots = "", projDots = "";
      for (var i = 0; i < state.points.length; i++) {
        var ox = state.points[i][0], oy = state.points[i][1];
        var t = (ox - st.mx) * vx + (oy - st.my) * vy;
        var qx = st.mx + t * vx, qy = st.my + t * vy;
        drops += '<line x1="' + px(ox).toFixed(1) + '" y1="' + py(oy).toFixed(1) + '" x2="' + px(qx).toFixed(1) + '" y2="' + py(qy).toFixed(1) + '" stroke="#ff8fa3" stroke-width="1.1" opacity="0.45" />';
        origDots += '<circle cx="' + px(ox).toFixed(1) + '" cy="' + py(oy).toFixed(1) + '" r="4.2" fill="#6ac3ff" opacity="0.9" />';
        projDots += '<circle cx="' + px(qx).toFixed(1) + '" cy="' + py(qy).toFixed(1) + '" r="3.1" fill="#8ef0d1" />';
      }

      var host = root.querySelector("[data-pca-canvas]");
      host.innerHTML =
        '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="PCA 主方向投影画布" style="width:100%;height:auto;display:block;cursor:crosshair;border-radius:10px;background:rgba(8,14,28,0.55);border:1px solid var(--line)">' +
        '  <line x1="' + PAD + '" y1="' + (H - PAD) + '" x2="' + (W - PAD) + '" y2="' + (H - PAD) + '" stroke="#36486b" stroke-width="1" />' +
        '  <line x1="' + PAD + '" y1="' + PAD + '" x2="' + PAD + '" y2="' + (H - PAD) + '" stroke="#36486b" stroke-width="1" />' +
        pc2Line +
        '  <line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '" stroke="#8ef0d1" stroke-width="2.2" />' +
        drops + origDots + projDots +
        '  <circle cx="' + px(st.mx).toFixed(1) + '" cy="' + py(st.my).toFixed(1) + '" r="4.5" fill="#ffcf72" />' +
        '  <text x="' + (W - PAD) + '" y="' + (PAD + 6) + '" text-anchor="end" fill="#8499bd" font-size="10">蓝点=原数据 · 绿点=1D投影 · 红线=丢掉的误差</text>' +
        '</svg>';
      var svgEl = host.querySelector("svg");
      svgEl.addEventListener("click", function (ev) {
        var rect = svgEl.getBoundingClientRect();
        var nx2 = ((ev.clientX - rect.left) / rect.width * W - PAD) / (W - 2 * PAD);
        var ny2 = (H - PAD - (ev.clientY - rect.top) / rect.height * H) / (H - 2 * PAD);
        state.points.push([Math.max(0.05, Math.min(0.95, nx2)), Math.max(0.05, Math.min(0.95, ny2))]);
        render();
      });
    }

    root.querySelector('[data-pca="preset"]').addEventListener("change", function () {
      state.preset = this.value;
      makePoints(state.preset);
    });
    root.querySelector('[data-pca="angle"]').addEventListener("input", function () {
      state.angle = parseInt(this.value, 10) || 0;
      render();
    });
    root.querySelector('[data-pca-act="snap"]').addEventListener("click", function () {
      var st = computeStats();
      state.angle = Math.round(st.pcDeg) % 180;
      root.querySelector('[data-pca="angle"]').value = String(state.angle);
      render();
    });
    root.querySelector('[data-pca-act="reset"]').addEventListener("click", function () {
      makePoints(state.preset);
    });

    makePoints("ellipse");
  }

  /* ===================== 17. 第 28 章 决策树 & 随机森林切分实验台 ===================== */
  function initDecisionTreeDemo(root) {
    var W = 480, H = 310, PAD = 22;
    root.innerHTML =
      '<div class="lab">' +
      '  <div class="lab__controls">' +
      '    <label>预设数据' +
      '      <select data-dt="preset" style="width:100%;margin-top:0.25rem;padding:0.35rem 0.5rem;border-radius:8px;border:1px solid var(--line-strong);background:var(--panel-2,#131d33);color:var(--text);font:inherit">' +
      '        <option value="noisy">两团 + 噪声点(看剪枝与过拟合)</option>' +
      '        <option value="xor">异或棋盘 XOR(看多层切分)</option>' +
      '        <option value="diag">斜向分界(看树的“阶梯边界”)</option>' +
      '      </select>' +
      '    </label>' +
      '    <label>模型模式' +
      '      <select data-dt="mode" style="width:100%;margin-top:0.25rem;padding:0.35rem 0.5rem;border-radius:8px;border:1px solid var(--line-strong);background:var(--panel-2,#131d33);color:var(--text);font:inherit">' +
      '        <option value="tree">单棵决策树 (CART · Gini)</option>' +
      '        <option value="forest">随机森林 (15 棵树自助采样投票)</option>' +
      '      </select>' +
      '    </label>' +
      '    <label>最大深度 max_depth<input type="range" min="1" max="7" step="1" value="3" data-dt="depth" /><span class="lab__value" data-dt-read="depth">3</span></label>' +
      '    <div class="lab__btns">' +
      '      <button type="button" class="button button--primary" data-dt-brush="0">画蓝点 (A类)</button>' +
      '      <button type="button" class="button button--ghost" data-dt-brush="1">画橙点 (B类)</button>' +
      '      <button type="button" class="button button--ghost" data-dt-act="reset">重置样本</button>' +
      '    </div>' +
      '    <p class="explain" data-dt-status></p>' +
      '    <p class="explain" style="opacity:0.82">试试把深度拉到 <strong>6–7</strong> 看单棵树如何为噪声点切出孤岛,再切到<strong>随机森林</strong>对比边界有多平滑。</p>' +
      '  </div>' +
      '  <div class="lab__viz">' +
      '    <div class="formula-card">' +
      '      <h3 style="margin-top:0">二维特征空间切分 (点击画布可添样本)</h3>' +
      '      <div data-dt-canvas></div>' +
      '    </div>' +
      '  </div>' +
      '</div>';

    var seed = 31;
    function rnd() {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    }
    function gauss() {
      var u = Math.max(1e-6, rnd()), v = rnd();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }

    var state = { preset: "noisy", mode: "tree", depth: 3, brush: 0, points: [] };

    function makePreset(name) {
      seed = name === "noisy" ? 31 : (name === "xor" ? 61 : 97);
      var pts = [];
      if (name === "noisy") {
        for (var i = 0; i < 24; i++) {
          pts.push({ x: Math.max(0.06, Math.min(0.94, 0.28 + gauss() * 0.13)), y: Math.max(0.08, Math.min(0.92, 0.36 + gauss() * 0.18)), c: 0 });
          pts.push({ x: Math.max(0.06, Math.min(0.94, 0.72 + gauss() * 0.13)), y: Math.max(0.08, Math.min(0.92, 0.64 + gauss() * 0.18)), c: 1 });
        }
        // Intentional outliers so overfitting at high depth is vivid
        pts.push({ x: 0.22, y: 0.26, c: 1 });
        pts.push({ x: 0.78, y: 0.72, c: 0 });
        pts.push({ x: 0.34, y: 0.52, c: 1 });
      } else if (name === "xor") {
        var qs = [[0.25, 0.27, 0], [0.75, 0.73, 0], [0.25, 0.73, 1], [0.75, 0.27, 1]];
        for (var q = 0; q < qs.length; q++) {
          for (var j = 0; j < 13; j++) {
            pts.push({
              x: Math.max(0.06, Math.min(0.94, qs[q][0] + gauss() * 0.10)),
              y: Math.max(0.08, Math.min(0.92, qs[q][1] + gauss() * 0.10)),
              c: qs[q][2]
            });
          }
        }
      } else {
        for (var d = 0; d < 56; d++) {
          var x = 0.08 + rnd() * 0.84, y = 0.08 + rnd() * 0.84;
          if (Math.abs(x - y) < 0.05) continue;
          pts.push({ x: x, y: y, c: x > y ? 1 : 0 });
        }
      }
      state.points = pts;
      render();
    }

    function gini(c0, c1) {
      var n = c0 + c1;
      if (n === 0) return 0;
      var p0 = c0 / n, p1 = c1 / n;
      return 1 - p0 * p0 - p1 * p1;
    }

    function buildTree(data, depth, maxDepth, rngFn, featureSubsample) {
      var c0 = 0, c1 = 0;
      for (var i = 0; i < data.length; i++) { if (data[i].c === 0) c0++; else c1++; }
      var prob1 = data.length ? c1 / data.length : 0.5;
      var curGini = gini(c0, c1);
      if (depth >= maxDepth || curGini < 1e-6 || data.length < 2) {
        return { leaf: true, pred: c1 >= c0 ? 1 : 0, prob1: prob1, n: data.length };
      }
      var bestGain = 0, bestFeat = -1, bestThr = 0;
      var feats = featureSubsample ? [rngFn() < 0.5 ? 0 : 1] : [0, 1];
      for (var fi = 0; fi < feats.length; fi++) {
        var f = feats[fi];
        var sorted = data.slice().sort(function (a, b) { return (f === 0 ? a.x - b.x : a.y - b.y); });
        var l0 = 0, l1 = 0;
        for (var s = 0; s < sorted.length - 1; s++) {
          if (sorted[s].c === 0) l0++; else l1++;
          var v1 = f === 0 ? sorted[s].x : sorted[s].y;
          var v2 = f === 0 ? sorted[s + 1].x : sorted[s + 1].y;
          if (v2 - v1 < 1e-6) continue;
          var r0 = c0 - l0, r1 = c1 - l1;
          var wGini = ((l0 + l1) * gini(l0, l1) + (r0 + r1) * gini(r0, r1)) / data.length;
          var gain = curGini - wGini;
          if (gain > bestGain) {
            bestGain = gain;
            bestFeat = f;
            bestThr = 0.5 * (v1 + v2);
          }
        }
      }
      if (bestFeat === -1 || bestGain < 1e-6) {
        return { leaf: true, pred: c1 >= c0 ? 1 : 0, prob1: prob1, n: data.length };
      }
      var left = [], right = [];
      for (var k = 0; k < data.length; k++) {
        var val = bestFeat === 0 ? data[k].x : data[k].y;
        if (val <= bestThr) left.push(data[k]); else right.push(data[k]);
      }
      return {
        leaf: false,
        feat: bestFeat,
        thr: bestThr,
        gain: bestGain,
        left: buildTree(left, depth + 1, maxDepth, rngFn, featureSubsample),
        right: buildTree(right, depth + 1, maxDepth, rngFn, featureSubsample)
      };
    }

    function predictTree(node, x, y) {
      while (!node.leaf) {
        var v = node.feat === 0 ? x : y;
        node = v <= node.thr ? node.left : node.right;
      }
      return node;
    }

    function countLeaves(node) {
      return node.leaf ? 1 : countLeaves(node.left) + countLeaves(node.right);
    }

    function sx(x) { return PAD + x * (W - 2 * PAD); }
    function sy(y) { return H - PAD - y * (H - 2 * PAD); }

    function collectRegions(node, x0, x1, y0, y1, regs, lines) {
      if (node.leaf) {
        regs.push({ x0: x0, x1: x1, y0: y0, y1: y1, pred: node.pred });
        return;
      }
      if (node.feat === 0) {
        lines.push({ x0: node.thr, y0: y0, x1: node.thr, y1: y1 });
        collectRegions(node.left, x0, node.thr, y0, y1, regs, lines);
        collectRegions(node.right, node.thr, x1, y0, y1, regs, lines);
      } else {
        lines.push({ x0: x0, y0: node.thr, x1: x1, y1: node.thr });
        collectRegions(node.left, x0, x1, y0, node.thr, regs, lines);
        collectRegions(node.right, x0, x1, node.thr, y1, regs, lines);
      }
    }

    function render() {
      root.querySelector('[data-dt-read="depth"]').textContent = String(state.depth);
      root.querySelectorAll("[data-dt-brush]").forEach(function (b) {
        var isCur = parseInt(b.getAttribute("data-dt-brush"), 10) === state.brush;
        b.className = "button " + (isCur ? "button--primary" : "button--ghost");
      });

      var bgSvg = "", splitSvg = "", statusHtml = "";
      if (state.mode === "tree") {
        var tree = buildTree(state.points, 0, state.depth, null, false);
        var regs = [], lines = [];
        collectRegions(tree, 0, 1, 0, 1, regs, lines);
        for (var r = 0; r < regs.length; r++) {
          var rg = regs[r];
          var rx = sx(rg.x0), ry = sy(rg.y1), rw = sx(rg.x1) - sx(rg.x0), rh = sy(rg.y0) - sy(rg.y1);
          bgSvg += '<rect x="' + rx.toFixed(1) + '" y="' + ry.toFixed(1) + '" width="' + rw.toFixed(1) + '" height="' + rh.toFixed(1) + '" fill="' + (rg.pred === 0 ? 'rgba(106,195,255,0.16)' : 'rgba(255,207,114,0.16)') + '" />';
        }
        for (var l = 0; l < lines.length; l++) {
          var ln = lines[l];
          splitSvg += '<line x1="' + sx(ln.x0).toFixed(1) + '" y1="' + sy(ln.y0).toFixed(1) + '" x2="' + sx(ln.x1).toFixed(1) + '" y2="' + sy(ln.y1).toFixed(1) + '" stroke="#eef4ff" stroke-width="1.3" stroke-dasharray="4 3" opacity="0.65" />';
        }
        var ok = 0;
        for (var i = 0; i < state.points.length; i++) {
          if (predictTree(tree, state.points[i].x, state.points[i].y).pred === state.points[i].c) ok++;
        }
        var acc = state.points.length ? Math.round((ok / state.points.length) * 100) : 0;
        var rootInfo = tree.leaf
          ? "已纯/单叶"
          : ("根节点第一刀: <code>" + (tree.feat === 0 ? "x₁" : "x₂") + " ≤ " + tree.thr.toFixed(2) + "</code> (Gini 下降 " + tree.gain.toFixed(3) + ")");
        statusHtml =
          "单棵决策树 · 叶子数 <strong>" + countLeaves(tree) + "</strong> · 训练准确率 <strong>" + acc + "%</strong><br />" + rootInfo;
      } else {
        var nTrees = 15, trees = [];
        var fSeed = 2026;
        function fRnd() {
          fSeed = (fSeed * 1664525 + 1013904223) >>> 0;
          return fSeed / 4294967296;
        }
        for (var t = 0; t < nTrees; t++) {
          var boot = [];
          for (var b = 0; b < state.points.length; b++) {
            boot.push(state.points[Math.floor(fRnd() * state.points.length)]);
          }
          trees.push(buildTree(boot, 0, state.depth, fRnd, true));
        }
        var gx = 32, gy = 22;
        var cw = (W - 2 * PAD) / gx, ch = (H - 2 * PAD) / gy;
        bgSvg += '<g shape-rendering="crispEdges">';
        for (var ix = 0; ix < gx; ix++) {
          for (var iy = 0; iy < gy; iy++) {
            var cx = (ix + 0.5) / gx, cy = (iy + 0.5) / gy;
            var votes1 = 0;
            for (var t2 = 0; t2 < nTrees; t2++) votes1 += predictTree(trees[t2], cx, cy).pred;
            var p1 = votes1 / nTrees;
            var col = p1 >= 0.5
              ? "rgba(255,207,114," + (0.06 + (p1 - 0.5) * 0.42).toFixed(2) + ")"
              : "rgba(106,195,255," + (0.06 + (0.5 - p1) * 0.42).toFixed(2) + ")";
            bgSvg += '<rect x="' + (PAD + ix * cw).toFixed(2) + '" y="' + (H - PAD - (iy + 1) * ch).toFixed(2) + '" width="' + cw.toFixed(2) + '" height="' + ch.toFixed(2) + '" fill="' + col + '" />';
          }
        }
        bgSvg += "</g>";
        var okF = 0;
        for (var i2 = 0; i2 < state.points.length; i2++) {
          var v1 = 0;
          for (var t3 = 0; t3 < nTrees; t3++) v1 += predictTree(trees[t3], state.points[i2].x, state.points[i2].y).pred;
          var predF = v1 * 2 >= nTrees ? 1 : 0;
          if (predF === state.points[i2].c) okF++;
        }
        var accF = state.points.length ? Math.round((okF / state.points.length) * 100) : 0;
        statusHtml =
          "随机森林 (<strong>15 棵树</strong>投票 · 每棵最大深度 " + state.depth + ") · 训练准确率 <strong>" + accF + "%</strong><br />颜色深浅表示 15 棵树投票的一致程度(越浅越接近 50/50 边界)";
      }

      root.querySelector("[data-dt-status]").innerHTML = statusHtml;

      var ptsSvg = "";
      for (var p = 0; p < state.points.length; p++) {
        var pt = state.points[p];
        ptsSvg += '<circle cx="' + sx(pt.x).toFixed(1) + '" cy="' + sy(pt.y).toFixed(1) + '" r="5" fill="' + (pt.c === 0 ? "#6ac3ff" : "#ffcf72") + '" stroke="#0b1222" stroke-width="1.4" />';
      }

      var host = root.querySelector("[data-dt-canvas]");
      host.innerHTML =
        '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="决策树二维切分画布" style="width:100%;height:auto;display:block;cursor:crosshair;border-radius:10px;background:rgba(8,14,28,0.55);border:1px solid var(--line)">' +
        bgSvg + splitSvg +
        '  <rect x="' + PAD + '" y="' + PAD + '" width="' + (W - 2 * PAD) + '" height="' + (H - 2 * PAD) + '" fill="none" stroke="#36486b" stroke-width="1" />' +
        ptsSvg +
        '  <text x="' + (W - PAD) + '" y="' + (H - 6) + '" text-anchor="end" fill="#8499bd" font-size="10">特征 x₁ →</text>' +
        '  <text x="' + (PAD + 4) + '" y="' + (PAD - 6) + '" fill="#8499bd" font-size="10">特征 x₂ ↑</text>' +
        '</svg>';
      var svgEl = host.querySelector("svg");
      svgEl.addEventListener("click", function (ev) {
        var rect = svgEl.getBoundingClientRect();
        var nx = ((ev.clientX - rect.left) / rect.width * W - PAD) / (W - 2 * PAD);
        var ny = (H - PAD - (ev.clientY - rect.top) / rect.height * H) / (H - 2 * PAD);
        state.points.push({ x: Math.max(0.03, Math.min(0.97, nx)), y: Math.max(0.04, Math.min(0.96, ny)), c: state.brush });
        render();
      });
    }

    root.querySelector('[data-dt="preset"]').addEventListener("change", function () {
      state.preset = this.value;
      makePreset(state.preset);
    });
    root.querySelector('[data-dt="mode"]').addEventListener("change", function () {
      state.mode = this.value;
      render();
    });
    root.querySelector('[data-dt="depth"]').addEventListener("input", function () {
      state.depth = parseInt(this.value, 10) || 3;
      render();
    });
    root.querySelectorAll("[data-dt-brush]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.brush = parseInt(btn.getAttribute("data-dt-brush"), 10) || 0;
        render();
      });
    });
    root.querySelector('[data-dt-act="reset"]').addEventListener("click", function () {
      makePreset(state.preset);
    });

    makePreset("noisy");
  }

  /* ===================== 深度折纸 & ReLU 通用近似实验台(第 7 章 §1) ===================== */
  function initDepthFoldingDemo(root) {
    root.innerHTML =
      '<div class="lab">' +
      '  <div class="lab__controls">' +
      '    <div class="lab__btns" style="margin-top:0;margin-bottom:0.75rem" role="tablist" aria-label="逼近与折纸模式">' +
      '      <button type="button" class="button button--primary" data-df-tab="fold">① 深度折纸</button>' +
      '      <button type="button" class="button button--ghost" data-df-tab="uat">② 单层折铁丝</button>' +
      '    </div>' +
      '    <div data-df-panel="fold">' +
      '      <label>网络深度 L (每层仅 2 颗 ReLU)<input type="range" min="1" max="6" step="1" value="3" data-df="depth" /><span class="lab__value" data-df-read="depth">3</span></label>' +
      '      <label>末尾分类切线阈值 τ<input type="range" min="0.1" max="0.9" step="0.05" value="0.5" data-df="tau" /><span class="lab__value" data-df-read="tau">0.50</span></label>' +
      '      <p class="explain" data-df-fold-status></p>' +
      '      <p class="explain" style="opacity:0.82">把 <code>L</code> 从 <strong>1</strong> 拖到 <strong>6</strong>:深层只从 2 颗涨到 12 颗 ReLU,底部蓝黄分类区间却从 2 段一路翻倍到 <strong>64 段</strong>。</p>' +
      '    </div>' +
      '    <div data-df-panel="uat" style="display:none">' +
      '      <label>目标曲线<select data-df="fn">' +
      '        <option value="wave">复合波浪 (正弦叠加)</option>' +
      '        <option value="bimodal">不对称双峰</option>' +
      '        <option value="square">尖锐方波 (跳变)</option>' +
      '      </select></label>' +
      '      <label>单层 ReLU 神经元数 N<input type="range" min="2" max="32" step="2" value="10" data-df="n" /><span class="lab__value" data-df-read="n">10</span></label>' +
      '      <p class="explain" data-df-uat-status></p>' +
      '      <p class="explain" style="opacity:0.82">每多加 1 颗 ReLU 就在铁丝上多添 1 个关节;把 <code>N</code> 拉满到 <strong>32</strong>,分段折线几乎与目标曲线重合。</p>' +
      '    </div>' +
      '  </div>' +
      '  <div class="lab__viz">' +
      '    <div class="formula-card">' +
      '      <h3 style="margin-top:0" data-df-title>深度 L=3:6 颗 ReLU 折出 4 个尖峰</h3>' +
      '      <div data-df-canvas></div>' +
      '    </div>' +
      '  </div>' +
      '</div>';

    var state = { tab: "fold", depth: 3, tau: 0.5, fn: "wave", n: 10 };

    function targetFn(name, x) {
      if (name === "bimodal") {
        return 0.85 * Math.exp(-Math.pow((x - 0.28) / 0.13, 2)) + 0.58 * Math.exp(-Math.pow((x - 0.74) / 0.17, 2)) + 0.06;
      }
      if (name === "square") {
        return (x >= 0.22 && x <= 0.52) || x >= 0.78 ? 0.84 : 0.16;
      }
      return 0.5 + 0.30 * Math.sin(2 * Math.PI * x * 1.6) + 0.16 * Math.cos(2 * Math.PI * x * 3.2);
    }

    function renderFold() {
      var L = state.depth, tau = state.tau;
      var segs = Math.pow(2, L);
      var peaks = segs / 2;
      var deepN = 2 * L, shallowN = segs - 1;
      root.querySelector('[data-df-read="depth"]').textContent = String(L);
      root.querySelector('[data-df-read="tau"]').textContent = tau.toFixed(2);
      root.querySelector("[data-df-title]").textContent =
        "深度 L=" + L + ":" + deepN + " 颗 ReLU 折出 " + peaks + " 个尖峰";
      root.querySelector("[data-df-fold-status]").innerHTML =
        "锯齿尖峰 <strong>" + peaks + "</strong> 个 · 折线段 <strong>" + segs + "</strong> 条<br />" +
        "深层仅需 <code>" + deepN + " 颗</code> ReLU · 单层硬铺至少 <code>" + shallowN + " 颗</code> · 一刀切出 <strong>" + segs + "</strong> 段交替区间";

      var W = 460, H = 282, PL = 40, PR = 18, PT = 30, PB = 52;
      var pw = W - PL - PR, ph = H - PT - PB;
      function sx(x) { return PL + x * pw; }
      function sy(y) { return H - PB - y * ph; }

      var grid = "";
      var yT = [0, 0.5, 1];
      for (var i = 0; i < yT.length; i++) {
        var yy = sy(yT[i]);
        grid += '<line x1="' + PL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - PR) + '" y2="' + yy.toFixed(1) + '" stroke="rgba(70,88,122,0.35)" stroke-width="1" />';
        grid += '<text x="' + (PL - 6) + '" y="' + (yy + 3.5).toFixed(1) + '" text-anchor="end" fill="#8499bd" font-size="10">' + yT[i] + '</text>';
      }

      // Sawtooth vertices
      var pts = [];
      for (var k = 0; k <= segs; k++) {
        var xk = k / segs;
        var yk = (k % 2 === 1) ? 1 : 0;
        pts.push(sx(xk).toFixed(2) + "," + sy(yk).toFixed(2));
      }

      // Classification ribbon along bottom showing the 2^L alternating bands sliced by y = tau
      var ribbonY = H - PB + 10, ribbonH = 14, bands = "";
      var halfPeriod = 1 / segs;
      for (var p = 0; p < peaks; p++) {
        var left0 = p * 2 * halfPeriod;
        var midPeak = left0 + halfPeriod;
        var right0 = left0 + 2 * halfPeriod;
        var xCrossL = left0 + tau * halfPeriod;
        var xCrossR = right0 - tau * halfPeriod;
        // Below tau (left)
        bands += '<rect x="' + sx(left0).toFixed(2) + '" y="' + ribbonY + '" width="' + Math.max(0.5, sx(xCrossL) - sx(left0)).toFixed(2) + '" height="' + ribbonH + '" fill="rgba(255,207,114,0.55)" />';
        // Above tau (middle around peak)
        bands += '<rect x="' + sx(xCrossL).toFixed(2) + '" y="' + ribbonY + '" width="' + Math.max(0.5, sx(xCrossR) - sx(xCrossL)).toFixed(2) + '" height="' + ribbonH + '" fill="rgba(106,195,255,0.68)" />';
        // Below tau (right)
        bands += '<rect x="' + sx(xCrossR).toFixed(2) + '" y="' + ribbonY + '" width="' + Math.max(0.5, sx(right0) - sx(xCrossR)).toFixed(2) + '" height="' + ribbonH + '" fill="rgba(255,207,114,0.55)" />';
      }

      var cutY = sy(tau);
      root.querySelector("[data-df-canvas]").innerHTML =
        '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Telgarsky 帐篷函数多层嵌套折出指数级锯齿并被水平切线切出交替分类区间" style="width:100%;height:auto;display:block;border-radius:10px;background:rgba(8,14,28,0.55);border:1px solid var(--line)">' +
        grid +
        '  <polyline points="' + pts.join(" ") + '" fill="none" stroke="#8ef0d1" stroke-width="' + (L >= 5 ? "1.6" : "2.3") + '" />' +
        '  <line x1="' + PL + '" y1="' + cutY.toFixed(1) + '" x2="' + (W - PR) + '" y2="' + cutY.toFixed(1) + '" stroke="#ffcf72" stroke-width="1.8" stroke-dasharray="5 3" />' +
        '  <text x="' + (W - PR - 4) + '" y="' + (cutY - 5).toFixed(1) + '" text-anchor="end" fill="#ffcf72" font-size="10.5" font-weight="700">一刀切线 τ = ' + tau.toFixed(2) + '</text>' +
        '  <g shape-rendering="crispEdges">' + bands + '</g>' +
        '  <rect x="' + PL + '" y="' + ribbonY + '" width="' + pw + '" height="' + ribbonH + '" fill="none" stroke="#46587a" stroke-width="1" />' +
        '  <text x="' + (W / 2) + '" y="' + (H - 8) + '" text-anchor="middle" fill="#8499bd" font-size="10.5">展开回输入轴 x ∈ [0, 1]: 蓝(f&gt;τ) / 黄(f≤τ) 交替区间</text>' +
        '  <g transform="translate(' + PL + ' 16)" font-size="10.5">' +
        '    <line x1="0" y1="-3" x2="18" y2="-3" stroke="#8ef0d1" stroke-width="2.2" /><text x="23" y="0" fill="#8ef0d1" font-weight="700">g⁽ᴸ⁾(x) 叠 ' + L + ' 层</text>' +
        '    <line x1="130" y1="-3" x2="148" y2="-3" stroke="#ffcf72" stroke-width="1.8" stroke-dasharray="4 2" /><text x="153" y="0" fill="#eef4ff">末尾单条切线</text>' +
        '  </g>' +
        '</svg>';
    }

    function renderUat() {
      var fn = state.fn, N = state.n;
      root.querySelector('[data-df-read="n"]').textContent = String(N);
      root.querySelector("[data-df-title]").textContent = "单层 " + N + " 颗 ReLU 折线逼近目标函数";

      var W = 460, H = 282, PL = 40, PR = 18, PT = 30, PB = 34;
      var pw = W - PL - PR, ph = H - PT - PB;
      function sx(x) { return PL + x * pw; }
      function sy(y) { return H - PB - y * ph; }

      var grid = "";
      var yT = [0, 0.5, 1];
      for (var i = 0; i < yT.length; i++) {
        var yy = sy(yT[i]);
        grid += '<line x1="' + PL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - PR) + '" y2="' + yy.toFixed(1) + '" stroke="rgba(70,88,122,0.35)" stroke-width="1" />';
        grid += '<text x="' + (PL - 6) + '" y="' + (yy + 3.5).toFixed(1) + '" text-anchor="end" fill="#8499bd" font-size="10">' + yT[i] + '</text>';
      }

      // Compute piecewise-linear ReLU knots on [0, 1] with N segments (N ReLU hinges)
      var knotsX = [], knotsY = [];
      for (var k = 0; k <= N; k++) {
        var xk = k / N;
        knotsX.push(xk);
        knotsY.push(targetFn(fn, xk));
      }
      function evalReluNet(x) {
        var idx = Math.min(N - 1, Math.max(0, Math.floor(x * N)));
        var t = (x - knotsX[idx]) * N;
        return knotsY[idx] + t * (knotsY[idx + 1] - knotsY[idx]);
      }

      var truePts = [], maxErr = 0, mse = 0, samples = 200;
      for (var s = 0; s <= samples; s++) {
        var xs = s / samples;
        var yt = targetFn(fn, xs);
        var ya = evalReluNet(xs);
        var e = Math.abs(yt - ya);
        if (e > maxErr) maxErr = e;
        mse += e * e;
        truePts.push(sx(xs).toFixed(1) + "," + sy(yt).toFixed(1));
      }
      var rmse = Math.sqrt(mse / (samples + 1));

      var approxPts = [], knotDots = "";
      for (var ki = 0; ki <= N; ki++) {
        approxPts.push(sx(knotsX[ki]).toFixed(1) + "," + sy(knotsY[ki]).toFixed(1));
        if (ki > 0 && ki < N) {
          knotDots += '<circle cx="' + sx(knotsX[ki]).toFixed(1) + '" cy="' + sy(knotsY[ki]).toFixed(1) + '" r="2.6" fill="#ffcf72" />';
        }
      }

      root.querySelector("[data-df-uat-status]").innerHTML =
        "单层 <code>" + N + " 颗</code> ReLU 关节 · 均方根误差 RMSE = <strong>" + rmse.toFixed(3) + "</strong> · 最大误差 " + maxErr.toFixed(3);

      root.querySelector("[data-df-canvas]").innerHTML =
        '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="单层 ReLU 神经网络用分段折线逼近目标曲线" style="width:100%;height:auto;display:block;border-radius:10px;background:rgba(8,14,28,0.55);border:1px solid var(--line)">' +
        grid +
        '  <polyline points="' + truePts.join(" ") + '" fill="none" stroke="#6ac3ff" stroke-width="2" stroke-dasharray="5 3" opacity="0.85" />' +
        '  <polyline points="' + approxPts.join(" ") + '" fill="none" stroke="#8ef0d1" stroke-width="2.4" />' +
        knotDots +
        '  <text x="' + (W / 2) + '" y="' + (H - 8) + '" text-anchor="middle" fill="#8499bd" font-size="10.5">输入 x ∈ [0, 1] (黄点为每颗 ReLU 提供的折弯关节)</text>' +
        '  <g transform="translate(' + PL + ' 16)" font-size="10.5">' +
        '    <line x1="0" y1="-3" x2="18" y2="-3" stroke="#6ac3ff" stroke-width="2" stroke-dasharray="4 2" /><text x="23" y="0" fill="#eef4ff">目标曲线 f(x)</text>' +
        '    <line x1="126" y1="-3" x2="144" y2="-3" stroke="#8ef0d1" stroke-width="2.4" /><text x="149" y="0" fill="#8ef0d1" font-weight="700">' + N + ' 颗 ReLU 折线 f̂(x)</text>' +
        '  </g>' +
        '</svg>';
    }

    function render() {
      root.querySelectorAll("[data-df-tab]").forEach(function (btn) {
        var active = btn.getAttribute("data-df-tab") === state.tab;
        btn.className = "button " + (active ? "button--primary" : "button--ghost");
      });
      root.querySelector('[data-df-panel="fold"]').style.display = state.tab === "fold" ? "" : "none";
      root.querySelector('[data-df-panel="uat"]').style.display = state.tab === "uat" ? "" : "none";
      if (state.tab === "fold") renderFold(); else renderUat();
    }

    root.querySelectorAll("[data-df-tab]").forEach(function (btn) {
      btn.addEventListener("click", function () { state.tab = btn.getAttribute("data-df-tab"); render(); });
    });
    root.querySelector('[data-df="depth"]').addEventListener("input", function () { state.depth = parseInt(this.value, 10) || 3; render(); });
    root.querySelector('[data-df="tau"]').addEventListener("input", function () { state.tau = parseFloat(this.value) || 0.5; render(); });
    root.querySelector('[data-df="fn"]').addEventListener("change", function () { state.fn = this.value; render(); });
    root.querySelector('[data-df="n"]').addEventListener("input", function () { state.n = parseInt(this.value, 10) || 10; render(); });

    render();
  }

  /* ===================== ReLU 算术积木实验台(第 30 章 §3.1) ===================== */
  function initReluArithmeticDemo(root) {
    root.innerHTML =
      '<div class="lab">' +
      '  <div class="lab__controls">' +
      '    <div class="lab__btns" style="margin-top:0;margin-bottom:0.75rem" role="tablist" aria-label="ReLU 算术模式">' +
      '      <button type="button" class="button button--primary" data-ra-tab="carry">① 2 颗 ReLU 拼进位</button>' +
      '      <button type="button" class="button button--ghost" data-ra-tab="mul">② ReLU 折线算乘法</button>' +
      '    </div>' +
      '    <div data-ra-panel="carry">' +
      '      <label>个位数 a<input type="range" min="0" max="9" step="1" value="7" data-ra="a" /><span class="lab__value" data-ra-read="a">7</span></label>' +
      '      <label>个位数 b<input type="range" min="0" max="9" step="1" value="5" data-ra="b" /><span class="lab__value" data-ra-read="b">5</span></label>' +
      '      <p class="explain" data-ra-carry-status></p>' +
      '      <p class="explain" style="opacity:0.82">试着来回拖动 <code>a</code>、<code>b</code> 跨过 <code>a + b = 10</code>:两条斜坡一升一消,差值永远钉死在 <code>0</code> 或 <code>1</code>。</p>' +
      '    </div>' +
      '    <div data-ra-panel="mul" style="display:none">' +
      '      <label>乘数 x<input type="range" min="-2" max="2" step="0.1" value="1.4" data-ra="x" /><span class="lab__value" data-ra-read="x">1.4</span></label>' +
      '      <label>乘数 y<input type="range" min="-2" max="2" step="0.1" value="1.3" data-ra="y" /><span class="lab__value" data-ra-read="y">1.3</span></label>' +
      '      <label>ReLU 颗数 N<input type="range" min="4" max="16" step="2" value="8" data-ra="n" /><span class="lab__value" data-ra-read="n">8</span></label>' +
      '      <p class="explain" data-ra-mul-status></p>' +
      '      <p class="explain" style="opacity:0.82">把 <code>N</code> 从 <strong>4</strong> 拖到 <strong>16</strong>:只靠线性加减和拐点折弯,折线迅速贴紧抛物线 <code>z²</code>,乘积误差骤降。</p>' +
      '    </div>' +
      '  </div>' +
      '  <div class="lab__viz">' +
      '    <div class="formula-card">' +
      '      <h3 style="margin-top:0" data-ra-title>2 颗 ReLU 锁死“满 10 进 1”开关</h3>' +
      '      <div data-ra-canvas></div>' +
      '    </div>' +
      '  </div>' +
      '</div>';

    var state = { tab: "carry", a: 7, b: 5, x: 1.4, y: 1.3, n: 8 };
    function relu(v) { return v > 0 ? v : 0; }

    function approxSquare(z, n) {
      var m = Math.max(2, Math.floor(n / 2));
      var delta = 4 / m;
      var val = delta * (relu(z) + relu(-z));
      for (var i = 1; i < m; i++) {
        var knot = i * delta;
        val += 2 * delta * (relu(z - knot) + relu(-z - knot));
      }
      return val;
    }

    function renderCarry() {
      var a = state.a, b = state.b, s = a + b;
      var h1 = relu(s - 9), h2 = relu(s - 10), carry = h1 - h2, ones = s - 10 * carry;
      root.querySelector('[data-ra-read="a"]').textContent = String(a);
      root.querySelector('[data-ra-read="b"]').textContent = String(b);
      root.querySelector("[data-ra-title]").textContent = "2 颗 ReLU 锁死“满 10 进 1”开关";
      root.querySelector("[data-ra-carry-status]").innerHTML =
        "<code>a + b = " + s + "</code> → " +
        "<code>h₁ = " + h1 + "</code>, <code>h₂ = " + h2 + "</code><br />" +
        "进位 <code>Carry = h₁ − h₂ = <strong>" + carry + "</strong></code> · " +
        "本位 <code>Ones = " + ones + "</code> (合起来 = <strong>" + s + "</strong>)";

      var W = 460, H = 274, PL = 42, PR = 20, PT = 36, PB = 34;
      var pw = W - PL - PR, ph = H - PT - PB;
      function sx(v) { return PL + (v / 18) * pw; }
      function sy(v) { return H - PB - (v / 9.5) * ph; }

      var xTicks = [0, 5, 9, 10, 15, 18];
      var yTicks = [0, 1, 3, 6, 9];
      var grid = "";
      for (var i = 0; i < yTicks.length; i++) {
        var yv = yTicks[i], yy = sy(yv);
        grid += '<line x1="' + PL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - PR) + '" y2="' + yy.toFixed(1) + '" stroke="' + (yv === 1 ? "rgba(142,240,209,0.28)" : "rgba(70,88,122,0.35)") + '" stroke-width="1" ' + (yv === 1 ? 'stroke-dasharray="4 3"' : '') + ' />';
        grid += '<text x="' + (PL - 6) + '" y="' + (yy + 3.5).toFixed(1) + '" text-anchor="end" fill="' + (yv === 1 ? "#8ef0d1" : "#8499bd") + '" font-size="10">' + yv + '</text>';
      }
      for (var j = 0; j < xTicks.length; j++) {
        var xv = xTicks[j], xx = sx(xv);
        grid += '<line x1="' + xx.toFixed(1) + '" y1="' + PT + '" x2="' + xx.toFixed(1) + '" y2="' + (H - PB) + '" stroke="rgba(70,88,122,0.25)" stroke-width="1" />';
        grid += '<text x="' + xx.toFixed(1) + '" y="' + (H - PB + 14) + '" text-anchor="middle" fill="' + (xv === 9 || xv === 10 ? "#eef4ff" : "#8499bd") + '" font-size="10">' + xv + '</text>';
      }

      var pH1 = sx(0).toFixed(1) + "," + sy(0).toFixed(1) + " " + sx(9).toFixed(1) + "," + sy(0).toFixed(1) + " " + sx(18).toFixed(1) + "," + sy(9).toFixed(1);
      var pH2 = sx(0).toFixed(1) + "," + sy(0).toFixed(1) + " " + sx(10).toFixed(1) + "," + sy(0).toFixed(1) + " " + sx(18).toFixed(1) + "," + sy(8).toFixed(1);
      var pC = sx(0).toFixed(1) + "," + sy(0).toFixed(1) + " " + sx(9).toFixed(1) + "," + sy(0).toFixed(1) + " " + sx(10).toFixed(1) + "," + sy(1).toFixed(1) + " " + sx(18).toFixed(1) + "," + sy(1).toFixed(1);
      var curX = sx(s);
      var gapMark = s >= 10
        ? '<line x1="' + (curX + 6).toFixed(1) + '" y1="' + sy(h1).toFixed(1) + '" x2="' + (curX + 6).toFixed(1) + '" y2="' + sy(h2).toFixed(1) + '" stroke="#ffcf72" stroke-width="2" />' +
          '<text x="' + Math.min(W - PR - 4, curX + 11).toFixed(1) + '" y="' + ((sy(h1) + sy(h2)) / 2 + 4).toFixed(1) + '" text-anchor="' + (curX > W - 75 ? "end" : "start") + '" fill="#ffcf72" font-size="10.5" font-weight="700">差 = 1</text>'
        : "";

      root.querySelector("[data-ra-canvas]").innerHTML =
        '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="2 颗 ReLU 神经元相减构成满 10 进 1 阶跃开关曲线" style="width:100%;height:auto;display:block;border-radius:10px;background:rgba(8,14,28,0.55);border:1px solid var(--line)">' +
        grid +
        '  <polyline points="' + pH1 + '" fill="none" stroke="#6ac3ff" stroke-width="1.8" stroke-dasharray="5 3" />' +
        '  <polyline points="' + pH2 + '" fill="none" stroke="#8b7bff" stroke-width="1.8" stroke-dasharray="5 3" />' +
        '  <polyline points="' + pC + '" fill="none" stroke="#8ef0d1" stroke-width="2.8" />' +
        '  <line x1="' + curX.toFixed(1) + '" y1="' + PT + '" x2="' + curX.toFixed(1) + '" y2="' + (H - PB) + '" stroke="#ffcf72" stroke-width="1.4" stroke-dasharray="3 3" />' +
        gapMark +
        '  <circle cx="' + curX.toFixed(1) + '" cy="' + sy(h1).toFixed(1) + '" r="4" fill="#6ac3ff" stroke="#0b1222" stroke-width="1.2" />' +
        '  <circle cx="' + curX.toFixed(1) + '" cy="' + sy(h2).toFixed(1) + '" r="4" fill="#8b7bff" stroke="#0b1222" stroke-width="1.2" />' +
        '  <circle cx="' + curX.toFixed(1) + '" cy="' + sy(carry).toFixed(1) + '" r="5" fill="#8ef0d1" stroke="#0b1222" stroke-width="1.5" />' +
        '  <text x="' + (W / 2) + '" y="' + (H - 6) + '" text-anchor="middle" fill="#8499bd" font-size="10.5">输入和 s = a + b (当前 s = ' + s + ')</text>' +
        '  <g transform="translate(' + PL + ' 18)" font-size="10.5">' +
        '    <line x1="0" y1="-3" x2="18" y2="-3" stroke="#6ac3ff" stroke-width="1.8" stroke-dasharray="4 2" /><text x="23" y="0" fill="#eef4ff">h₁=ReLU(s−9)</text>' +
        '    <line x1="118" y1="-3" x2="136" y2="-3" stroke="#8b7bff" stroke-width="1.8" stroke-dasharray="4 2" /><text x="141" y="0" fill="#eef4ff">h₂=ReLU(s−10)</text>' +
        '    <line x1="246" y1="-3" x2="264" y2="-3" stroke="#8ef0d1" stroke-width="2.6" /><text x="269" y="0" fill="#8ef0d1" font-weight="700">Carry = h₁−h₂</text>' +
        '  </g>' +
        '</svg>';
    }

    function renderMul() {
      var x = state.x, y = state.y, n = state.n;
      var u = x + y, v = x - y;
      var su = approxSquare(u, n), sv = approxSquare(v, n);
      var approx = 0.25 * (su - sv), exact = x * y, err = Math.abs(approx - exact);
      root.querySelector('[data-ra-read="x"]').textContent = x.toFixed(1);
      root.querySelector('[data-ra-read="y"]').textContent = y.toFixed(1);
      root.querySelector('[data-ra-read="n"]').textContent = String(n);
      root.querySelector("[data-ra-title]").textContent = n + " 颗 ReLU 折线拼出 z² 算乘法";
      root.querySelector("[data-ra-mul-status]").innerHTML =
        "<code>u = x + y = " + u.toFixed(2) + "</code> (f̂ ≈ " + su.toFixed(2) + ") · " +
        "<code>v = x − y = " + v.toFixed(2) + "</code> (f̂ ≈ " + sv.toFixed(2) + ")<br />" +
        "ReLU 估算 <code>¼(f̂(u)−f̂(v)) = <strong>" + approx.toFixed(3) + "</strong></code> · " +
        "真实 <code>x·y = <strong>" + exact.toFixed(3) + "</strong></code> (误差 " + err.toFixed(3) + ")";

      var W = 460, H = 274, PL = 42, PR = 20, PT = 36, PB = 34;
      var pw = W - PL - PR, ph = H - PT - PB;
      function sx(z) { return PL + ((z + 4) / 8) * pw; }
      function sy(val) { return H - PB - (val / 16.8) * ph; }

      var xTicks = [-4, -2, 0, 2, 4];
      var yTicks = [0, 4, 8, 12, 16];
      var grid = "";
      for (var i = 0; i < yTicks.length; i++) {
        var yv = yTicks[i], yy = sy(yv);
        grid += '<line x1="' + PL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - PR) + '" y2="' + yy.toFixed(1) + '" stroke="rgba(70,88,122,0.35)" stroke-width="1" />';
        grid += '<text x="' + (PL - 6) + '" y="' + (yy + 3.5).toFixed(1) + '" text-anchor="end" fill="#8499bd" font-size="10">' + yv + '</text>';
      }
      for (var j = 0; j < xTicks.length; j++) {
        var xv = xTicks[j], xx = sx(xv);
        grid += '<line x1="' + xx.toFixed(1) + '" y1="' + PT + '" x2="' + xx.toFixed(1) + '" y2="' + (H - PB) + '" stroke="' + (xv === 0 ? "rgba(132,153,189,0.48)" : "rgba(70,88,122,0.25)") + '" stroke-width="1" />';
        grid += '<text x="' + xx.toFixed(1) + '" y="' + (H - PB + 14) + '" text-anchor="middle" fill="#8499bd" font-size="10">' + xv + '</text>';
      }

      var truePts = [];
      for (var k = -40; k <= 40; k++) {
        var z = k * 0.1;
        truePts.push(sx(z).toFixed(1) + "," + sy(z * z).toFixed(1));
      }
      var m = Math.max(2, Math.floor(n / 2)), delta = 4 / m;
      var approxPts = [], knotDots = "";
      for (var ki = -m; ki <= m; ki++) {
        var kz = ki * delta, ky = approxSquare(kz, n);
        approxPts.push(sx(kz).toFixed(1) + "," + sy(ky).toFixed(1));
        if (Math.abs(ki) < m) {
          knotDots += '<circle cx="' + sx(kz).toFixed(1) + '" cy="' + sy(ky).toFixed(1) + '" r="2.6" fill="#8ef0d1" opacity="0.85" />';
        }
      }

      root.querySelector("[data-ra-canvas]").innerHTML =
        '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="N 颗 ReLU 神经元分段线性折线逼近抛物线 z 平方" style="width:100%;height:auto;display:block;border-radius:10px;background:rgba(8,14,28,0.55);border:1px solid var(--line)">' +
        grid +
        '  <polyline points="' + truePts.join(" ") + '" fill="none" stroke="#6ac3ff" stroke-width="1.8" stroke-dasharray="5 3" opacity="0.85" />' +
        '  <polyline points="' + approxPts.join(" ") + '" fill="none" stroke="#8ef0d1" stroke-width="2.4" />' +
        knotDots +
        '  <line x1="' + sx(u).toFixed(1) + '" y1="' + sy(su).toFixed(1) + '" x2="' + sx(u).toFixed(1) + '" y2="' + (H - PB) + '" stroke="#ffcf72" stroke-width="1.3" stroke-dasharray="3 3" />' +
        '  <circle cx="' + sx(u).toFixed(1) + '" cy="' + sy(su).toFixed(1) + '" r="5" fill="#ffcf72" stroke="#0b1222" stroke-width="1.4" />' +
        '  <text x="' + (sx(u) + (u >= 0 ? -9 : 9)).toFixed(1) + '" y="' + Math.max(PT + 14, sy(su) - 6).toFixed(1) + '" text-anchor="' + (u >= 0 ? "end" : "start") + '" fill="#ffcf72" font-size="10.5" font-weight="700">u=x+y</text>' +
        '  <line x1="' + sx(v).toFixed(1) + '" y1="' + sy(sv).toFixed(1) + '" x2="' + sx(v).toFixed(1) + '" y2="' + (H - PB) + '" stroke="#8b7bff" stroke-width="1.3" stroke-dasharray="3 3" />' +
        '  <circle cx="' + sx(v).toFixed(1) + '" cy="' + sy(sv).toFixed(1) + '" r="5" fill="#8b7bff" stroke="#0b1222" stroke-width="1.4" />' +
        '  <text x="' + (sx(v) + (v >= 0 ? -9 : 9)).toFixed(1) + '" y="' + Math.max(PT + 14, sy(sv) - 8).toFixed(1) + '" text-anchor="' + (v >= 0 ? "end" : "start") + '" fill="#b7adff" font-size="10.5" font-weight="700">v=x−y</text>' +
        '  <text x="' + (W / 2) + '" y="' + (H - 6) + '" text-anchor="middle" fill="#8499bd" font-size="10.5">输入 z (绿点为 ' + n + ' 颗对称 ReLU 的拐点)</text>' +
        '  <g transform="translate(' + PL + ' 18)" font-size="10.5">' +
        '    <line x1="0" y1="-3" x2="18" y2="-3" stroke="#6ac3ff" stroke-width="1.8" stroke-dasharray="4 2" /><text x="23" y="0" fill="#eef4ff">真实 z²</text>' +
        '    <line x1="88" y1="-3" x2="106" y2="-3" stroke="#8ef0d1" stroke-width="2.4" /><text x="111" y="0" fill="#8ef0d1" font-weight="700">' + n + ' 颗 ReLU 折线 f̂(z)</text>' +
        '  </g>' +
        '</svg>';
    }

    function render() {
      root.querySelectorAll("[data-ra-tab]").forEach(function (btn) {
        var active = btn.getAttribute("data-ra-tab") === state.tab;
        btn.className = "button " + (active ? "button--primary" : "button--ghost");
      });
      root.querySelector('[data-ra-panel="carry"]').style.display = state.tab === "carry" ? "" : "none";
      root.querySelector('[data-ra-panel="mul"]').style.display = state.tab === "mul" ? "" : "none";
      if (state.tab === "carry") renderCarry(); else renderMul();
    }

    root.querySelectorAll("[data-ra-tab]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.tab = btn.getAttribute("data-ra-tab");
        render();
      });
    });
    root.querySelector('[data-ra="a"]').addEventListener("input", function () { state.a = parseInt(this.value, 10) || 0; render(); });
    root.querySelector('[data-ra="b"]').addEventListener("input", function () { state.b = parseInt(this.value, 10) || 0; render(); });
    root.querySelector('[data-ra="x"]').addEventListener("input", function () { state.x = parseFloat(this.value) || 0; render(); });
    root.querySelector('[data-ra="y"]').addEventListener("input", function () { state.y = parseFloat(this.value) || 0; render(); });
    root.querySelector('[data-ra="n"]').addEventListener("input", function () { state.n = parseInt(this.value, 10) || 8; render(); });

    render();
  }

  /* ===================== 梯度消失/爆炸实验台(第 9 章) ===================== */
    var GFLOW_TPL =
      '<div class="lab">' +
      '  <div class="lab__controls">' +
      '    <label>层数 L<input type="range" min="2" max="50" step="1" value="10" data-gflow="layers" /><span class="lab__value" data-gflow-read="layers"></span></label>' +
      '    <label>激活函数' +
      '      <select data-gflow="act">' +
      '        <option value="sigmoid">Sigmoid(导数最大 0.25)</option>' +
      '        <option value="tanh">Tanh(导数最大 1)</option>' +
      '        <option value="relu">ReLU(一半导数 1、一半 0)</option>' +
      '      </select>' +
      '    </label>' +
      '    <label>权重初始化(每层 128 个神经元)' +
      '      <select data-gflow="init">' +
      '        <option value="xavier">Xavier:U(±√(6/(fan_in+fan_out)))</option>' +
      '        <option value="he">He:U(±√(6/fan_in))</option>' +
      '        <option value="small">过小:U(−0.01, 0.01)</option>' +
      '        <option value="uniform">普通均匀:U(−0.5, 0.5)</option>' +
      '      </select>' +
      '    </label>' +
      '    <label>权重尺度微调 ×<input type="range" min="0.25" max="2" step="0.05" value="1" data-gflow="scale" /><span class="lab__value" data-gflow-read="scale"></span></label>' +
      '    <label class="checkbox"><input type="checkbox" data-gflow="clip" /> 梯度裁剪(按全局范数,阈值 c = 10)</label>' +
      '    <p class="explain">示意模型:每往回穿过一层,梯度乘一次 <strong>r = 激活导数典型值 × 权重增益</strong>。权重增益 = √(fan_in·Var(w)):Xavier ≈ 1、He ≈ √2。试试 <strong>Sigmoid + Xavier</strong>、<strong>ReLU + He</strong>、<strong>Tanh + He</strong> 三种组合。</p>' +
      '  </div>' +
      '  <div class="lab__viz">' +
      '    <div class="formula-card">' +
      '      <div data-gflow-plot></div>' +
      '      <p class="formula" data-gflow-formula></p>' +
      '      <p class="explain" data-gflow-clipinfo></p>' +
      '      <p class="explain" data-gflow-explain></p>' +
      '    </div>' +
      '  </div>' +
      '</div>';

    var GFLOW_WIDTH = 128;
    var GFLOW_CLIP = 10;
    var GFLOW_ACT_DERIV = { sigmoid: 0.25, tanh: 1.0, relu: Math.SQRT1_2 };
    var GFLOW_INIT_GAIN = {
      xavier: 1.0,
      he: Math.SQRT2,
      small: 0.01 * Math.sqrt(GFLOW_WIDTH / 3),
      uniform: 0.5 * Math.sqrt(GFLOW_WIDTH / 3)
    };

    // 每层因子 r = 激活导数典型值 × 权重增益 × 微调倍率
    function gflowFactor(act, init, scale) {
      return GFLOW_ACT_DERIV[act] * GFLOW_INIT_GAIN[init] * scale;
    }

    // 返回第 1..L 层的相对梯度(输出端误差 = 1):第 l 层 = r^(L-l+1),第 1 层 = r^L
    function gflowGrads(r, L) {
      var g = [];
      for (var l = 1; l <= L; l++) g.push(Math.pow(r, L - l + 1));
      return g;
    }

    // 按全局 L2 范数裁剪:norm > c 时所有层乘同一个 c / norm
    function gflowClip(grads, c) {
      var sq = 0;
      for (var i = 0; i < grads.length; i++) sq += grads[i] * grads[i];
      var norm = Math.sqrt(sq);
      var scale = norm > c && norm > 0 ? c / norm : 1;
      return { norm: norm, scale: scale, clipped: scale < 1, grads: grads.map(function (v) { return v * scale; }) };
    }

    // 按“第 1 层梯度 / 输出端误差”分档
    function gflowLevel(g1) {
      if (g1 < 1e-3) return "vanish";
      if (g1 < 0.1) return "weak";
      if (g1 <= 10) return "healthy";
      if (g1 <= 1e3) return "strong";
      return "explode";
    }

    function gflowFmt(x) {
      if (x === 0) return "0";
      if (!isFinite(x)) return "∞";
      var ax = Math.abs(x);
      if (ax >= 1e-3 && ax < 1e4) return String(Number(x.toPrecision(3)));
      var e = Math.floor(Math.log(ax) / Math.LN10);
      var m = x / Math.pow(10, e);
      if (Math.abs(m) >= 9.95) { m /= 10; e += 1; }
      return m.toFixed(1).replace(/\.0$/, "") + "e" + (e < 0 ? "−" + (-e) : String(e));
    }

    function initGradientFlow(root) {
      root.innerHTML = GFLOW_TPL;
      var state = { layers: 10, act: "sigmoid", init: "xavier", scale: 1, clip: false };
      var COLORS = { vanish: "#6ac3ff", weak: "#ffcf72", healthy: "#8ef0d1", strong: "#ffcf72", explode: "#ff8fa3" };
      var W = 520, H = 280, padL = 50, padR = 12, padT = 16, padB = 46;
      var LOG_MIN = -16, LOG_MAX = 16;
      function PY(lg) {
        var v = Math.max(LOG_MIN, Math.min(LOG_MAX, lg));
        return padT + (LOG_MAX - v) / (LOG_MAX - LOG_MIN) * (H - padT - padB);
      }
      function lg10(v) { return v > 0 ? Math.log(v) / Math.LN10 : LOG_MIN - 1; }
      function tickLabel(e) { return e === 0 ? "1" : "1e" + (e < 0 ? "−" + (-e) : "+" + e); }

      function render() {
        var L = state.layers;
        root.querySelector('[data-gflow-read="layers"]').textContent = String(L);
        root.querySelector('[data-gflow-read="scale"]').textContent = state.scale.toFixed(2);
        var deriv = GFLOW_ACT_DERIV[state.act];
        var gain = GFLOW_INIT_GAIN[state.init];
        var r = gflowFactor(state.act, state.init, state.scale);
        var raw = gflowGrads(r, L);
        var clip = gflowClip(raw, GFLOW_CLIP);
        var shown = state.clip ? clip.grads : raw;
        var g1 = raw[0];
        var level = gflowLevel(g1);

        var plotW = W - padL - padR;
        var slot = plotW / L;
        var bw = Math.max(1.5, slot * 0.72);
        var y0 = PY(0);
        var svg =
          '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="每一层梯度大小(对数刻度)" style="width:100%;height:auto;display:block">' +
          '<rect x="' + padL + '" y="' + PY(1).toFixed(1) + '" width="' + plotW + '" height="' + (PY(-1) - PY(1)).toFixed(1) + '" fill="rgba(142,240,209,0.08)"/>' +
          '<text x="' + (W - padR - 4) + '" y="' + (PY(1) + 11).toFixed(1) + '" text-anchor="end" fill="#8ef0d1" font-size="10" opacity="0.8">健康带 0.1 ~ 10</text>';
        for (var e = LOG_MIN; e <= LOG_MAX; e += 4) {
          svg +=
            '<line x1="' + padL + '" y1="' + PY(e).toFixed(1) + '" x2="' + (W - padR) + '" y2="' + PY(e).toFixed(1) + '" stroke="#46587a" stroke-width="' + (e === 0 ? 1.4 : 0.6) + '"' + (e === 0 ? "" : ' stroke-dasharray="2 4"') + '/>' +
            '<text x="' + (padL - 6) + '" y="' + (PY(e) + 4).toFixed(1) + '" text-anchor="end" fill="#8499bd" font-size="10">' + tickLabel(e) + '</text>';
        }
        for (var i = 0; i < L; i++) {
          var cx = padL + slot * (i + 0.5);
          var x = (cx - bw / 2).toFixed(1);
          if (state.clip && clip.clipped) {
            var yr = PY(lg10(raw[i]));
            svg += '<rect x="' + x + '" y="' + Math.min(yr, y0).toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(0.8, Math.abs(yr - y0)).toFixed(1) + '" fill="none" stroke="#8499bd" stroke-width="0.8" stroke-dasharray="2 2" opacity="0.7"/>';
          }
          var lv = lg10(shown[i]);
          var yv = PY(lv);
          var color = COLORS[gflowLevel(raw[i])];
          svg += '<rect x="' + x + '" y="' + Math.min(yv, y0).toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(0.8, Math.abs(yv - y0)).toFixed(1) + '" rx="1.5" fill="' + color + '" opacity="0.85"/>';
          if (lv > LOG_MAX) svg += '<text x="' + cx.toFixed(1) + '" y="' + (padT - 3) + '" text-anchor="middle" fill="#ff8fa3" font-size="9">▲</text>';
          if (lv < LOG_MIN) svg += '<text x="' + cx.toFixed(1) + '" y="' + (H - padB + 9) + '" text-anchor="middle" fill="#6ac3ff" font-size="9">▼</text>';
        }
        var labelIdx = [0, Math.floor((L - 1) / 2), L - 1];
        labelIdx.forEach(function (idx, k) {
          if (k === 1 && (idx === 0 || idx === L - 1)) return;
          svg += '<text x="' + (padL + slot * (idx + 0.5)).toFixed(1) + '" y="' + (H - padB + 20) + '" text-anchor="middle" fill="#8499bd" font-size="10">' + (idx + 1) + '</text>';
        });
        svg +=
          '<text x="' + padL + '" y="' + (H - 6) + '" fill="#8499bd" font-size="10">第 1 层(靠输入)</text>' +
          '<text x="' + (W - padR) + '" y="' + (H - 6) + '" text-anchor="end" fill="#8499bd" font-size="10">第 L 层(靠输出)</text>' +
          '<text x="' + (padL + plotW / 2) + '" y="' + (H - 6) + '" text-anchor="middle" fill="#ff8fa3" font-size="10">← 反向传播方向</text>' +
          '<text x="' + (padL + 4) + '" y="' + (y0 - 4).toFixed(1) + '" fill="#eef4ff" font-size="10" opacity="0.75">输出端误差 = 1</text>' +
          '</svg>';
        root.querySelector("[data-gflow-plot]").innerHTML = svg;

        root.querySelector("[data-gflow-formula]").textContent =
          "r = " + gflowFmt(deriv) + "(激活导数) × " + gflowFmt(gain) + "(权重增益) × " + state.scale.toFixed(2) +
          " = " + gflowFmt(r) + ";第 1 层梯度 ≈ r^L = " + gflowFmt(r) + "^" + L + " ≈ " + gflowFmt(g1);

        var clipText;
        if (!state.clip) clipText = "梯度裁剪:关。全局范数 ‖g‖ = " + gflowFmt(clip.norm) + "(打开后超过 c = " + GFLOW_CLIP + " 就整体等比缩小)。";
        else if (clip.clipped) clipText = "梯度裁剪:‖g‖ = " + gflowFmt(clip.norm) + " > " + GFLOW_CLIP + " → 所有层都乘 " + gflowFmt(clip.scale) + "(虚线框是裁剪前)。";
        else clipText = "梯度裁剪:‖g‖ = " + gflowFmt(clip.norm) + " ≤ " + GFLOW_CLIP + ",不触发,原样不动。";
        root.querySelector("[data-gflow-clipinfo]").textContent = clipText;

        var msg;
        if (level === "vanish") {
          msg = "诊断:梯度消失。第 1 层拿到的梯度只有输出端的 " + gflowFmt(g1) + ",前面几层几乎学不动。试试 ReLU + He 或 Tanh + Xavier,把 r 拉回 ≈ 1。";
          if (state.clip) msg += "(裁剪只管“太大”,对消失毫无帮助。)";
        } else if (level === "weak") {
          msg = "诊断:偏弱。梯度在慢慢衰减(第 1 层 ≈ " + gflowFmt(g1) + "),层数再加深就会滑向消失。";
        } else if (level === "healthy") {
          msg = "诊断:健康。r ≈ " + gflowFmt(r) + ",梯度能稳稳穿过 " + L + " 层——这就是好初始化想维持的状态。";
        } else if (level === "strong") {
          msg = "诊断:偏强。梯度在放大(第 1 层 ≈ 输出端的 " + gflowFmt(g1) + " 倍),再加深就会爆炸。";
        } else {
          msg = "诊断:梯度爆炸。第 1 层梯度是输出端的 " + gflowFmt(g1) + " 倍,一步就可能把参数推飞成 NaN。";
        }
        if ((level === "strong" || level === "explode") && state.clip && clip.clipped) {
          msg += "裁剪已生效:总长度被压回 " + GFLOW_CLIP + ",不会一步冲飞;但第 1 层与第 L 层之比仍是 r^(L−1),层间失衡没变——裁剪是急救,治本还得调初始化/激活。";
        } else if (level === "explode") {
          msg += "打开“梯度裁剪”看看急救效果,或换小一点的初始化。";
        }
        root.querySelector("[data-gflow-explain]").textContent = msg;
      }

      root.querySelectorAll("[data-gflow]").forEach(function (c) {
        var evt = c.tagName === "SELECT" || c.type === "checkbox" ? "change" : "input";
        c.addEventListener(evt, function () {
          var k = c.getAttribute("data-gflow");
          if (k === "layers") state.layers = parseInt(c.value, 10) || 2;
          else if (k === "scale") state.scale = parseFloat(c.value) || 1;
          else if (k === "clip") state.clip = c.checked;
          else state[k] = c.value;
          render();
        });
      });
      render();
    }

  /* ===================== 过拟合与正则化 · 多项式拟合(第 10 章) ===================== */
  var REGFIT_TPL =
    '<div class="lab">' +
    '  <div class="lab__controls">' +
    '    <p class="explain">真规律是 <strong style="color:#8ef0d1">y = sin(πx)</strong>,训练点在它上面加了噪声(σ = 0.25)。用 <strong>d 阶多项式</strong>去拟合训练点,目标是 <code>MSE + λ·Σw²</code>(常数项相当于 bias,不惩罚)。</p>' +
    '    <label>多项式阶数 d(模型复杂度)<input type="range" min="1" max="15" step="1" value="12" data-rgf="deg" /><span class="lab__value" data-rgf-read="deg"></span></label>' +
    '    <label>L2 系数 λ(对数刻度,最左 = 不正则)<input type="range" min="0" max="17" step="1" value="0" data-rgf="lam" /><span class="lab__value" data-rgf-read="lam"></span></label>' +
    '    <label>训练点数量 N<input type="range" min="6" max="30" step="1" value="12" data-rgf="n" /><span class="lab__value" data-rgf-read="n"></span></label>' +
    '    <label class="checkbox"><input type="checkbox" data-rgf="showTest" checked /><span style="color:#ff8fa3">○</span> 显示测试点(拟合时“看不见”)</label>' +
    '    <div class="lab__btns">' +
    '      <button type="button" class="button button--ghost" data-rgf-preset="under">欠拟合</button>' +
    '      <button type="button" class="button button--ghost" data-rgf-preset="good">刚刚好</button>' +
    '      <button type="button" class="button button--ghost" data-rgf-preset="over">过拟合</button>' +
    '      <button type="button" class="button button--primary" data-rgf-preset="l2">加 L2 救场</button>' +
    '      <button type="button" class="button button--ghost" data-rgf-preset="data">多给数据</button>' +
    '      <button type="button" class="button button--ghost" data-rgf-act="reseed">换一批噪声</button>' +
    '    </div>' +
    '    <p class="explain" data-rgf-stats></p>' +
    '  </div>' +
    '  <div class="lab__viz">' +
    '    <div class="formula-card">' +
    '      <div data-rgf-plot></div>' +
    '      <p class="explain" data-rgf-diag style="margin:0.6rem 0"></p>' +
    '      <div data-rgf-curve></div>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  var RGF_NOISE = 0.25;
  var RGF_TEST = 80;
  var RGF_SEED = 20240611;
  var rgfClipCounter = 0;

  function rgfMakeRng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function rgfGauss(rnd) {
    var u = Math.max(1e-9, rnd()), v = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function rgfTrue(x) { return Math.sin(Math.PI * x); }

  // 固定种子造数据: 训练点按 N 等分 [-1,1] 后在每格里随机抖一下(分层采样, 不会扎堆、两端也有点);
  // 第 i 个训练点的抖动和噪声只取决于 i, 所以拖动 N 时前面那些点的“运气”不变。测试集用另一条随机流
  function rgfMakeData(seed, n) {
    var rnd = rgfMakeRng(seed);
    var trainX = [], trainY = [], testX = [], testY = [];
    for (var i = 0; i < n; i++) {
      var x = -1 + 2 * (i + 0.15 + 0.7 * rnd()) / n;
      trainX.push(x);
      trainY.push(rgfTrue(x) + RGF_NOISE * rgfGauss(rnd));
    }
    var rnd2 = rgfMakeRng(seed * 7919 + 17);
    for (var j = 0; j < RGF_TEST; j++) {
      var tx = -1 + 2 * (j + rnd2()) / RGF_TEST;
      testX.push(tx);
      testY.push(rgfTrue(tx) + RGF_NOISE * rgfGauss(rnd2));
    }
    return { trainX: trainX, trainY: trainY, testX: testX, testY: testY };
  }

  function rgfFeatures(x, deg) {
    var row = [], p = 1;
    for (var k = 0; k <= deg; k++) {
      row.push(p);
      p *= x;
    }
    return row;
  }

  // 岭回归: 最小化 (1/N)·Σ(ŷ−y)² + λ·Σ_{k≥1} w_k²(w_0 是常数项/bias, 不惩罚)
  // 等价于最小二乘 [Φ; √(Nλ)·I'] w ≈ [y; 0], 用 Householder QR 解(不走 ΦᵀΦ, 条件数不会被平方)
  function rgfFit(xs, ys, deg, lambda) {
    var n = deg + 1, N = xs.length;
    var lam = Math.max(lambda, 1e-10); // 极小的兜底, 保证 N < d+1 时也有唯一解(≈最小范数插值)
    var s = Math.sqrt(N * lam);
    var A = [], b = [], i, j, k;
    for (i = 0; i < N; i++) {
      A.push(rgfFeatures(xs[i], deg));
      b.push(ys[i]);
    }
    for (k = 1; k < n; k++) {
      var r = [];
      for (j = 0; j < n; j++) r.push(j === k ? s : 0);
      A.push(r);
      b.push(0);
    }
    var m = A.length;
    for (k = 0; k < n; k++) {
      var norm = 0;
      for (i = k; i < m; i++) norm += A[i][k] * A[i][k];
      norm = Math.sqrt(norm);
      if (norm < 1e-300) continue;
      var alpha = A[k][k] > 0 ? -norm : norm;
      var v = [];
      for (i = k; i < m; i++) v.push(A[i][k]);
      v[0] -= alpha;
      var vv = 0;
      for (i = 0; i < v.length; i++) vv += v[i] * v[i];
      if (vv < 1e-300) continue;
      for (j = k; j < n; j++) {
        var dot = 0;
        for (i = 0; i < v.length; i++) dot += v[i] * A[k + i][j];
        var f = 2 * dot / vv;
        for (i = 0; i < v.length; i++) A[k + i][j] -= f * v[i];
      }
      var db = 0;
      for (i = 0; i < v.length; i++) db += v[i] * b[k + i];
      var fb = 2 * db / vv;
      for (i = 0; i < v.length; i++) b[k + i] -= fb * v[i];
    }
    var w = new Array(n);
    for (i = n - 1; i >= 0; i--) {
      var acc = b[i];
      for (j = i + 1; j < n; j++) acc -= A[i][j] * w[j];
      w[i] = Math.abs(A[i][i]) < 1e-14 ? 0 : acc / A[i][i];
    }
    return w;
  }

  function rgfPredict(w, x) {
    var y = 0;
    for (var k = w.length - 1; k >= 0; k--) y = y * x + w[k];
    return y;
  }

  function rgfMse(w, xs, ys) {
    var s = 0;
    for (var i = 0; i < xs.length; i++) {
      var e = rgfPredict(w, xs[i]) - ys[i];
      s += e * e;
    }
    return s / xs.length;
  }

  function rgfWeightSq(w) {
    var s = 0;
    for (var k = 1; k < w.length; k++) s += w[k] * w[k];
    return s;
  }

  // 滑块位置 → λ: 0 → 0(不正则), 1..17 → 1e-7 .. 1e1, 每格 ×√10
  function rgfLambdaFromSlider(v) {
    v = parseInt(v, 10) || 0;
    return v <= 0 ? 0 : Math.pow(10, -7 + (v - 1) * 0.5);
  }

  function rgfFormatLambda(l) {
    if (l === 0) return "0(不正则)";
    var e = Math.floor(Math.log(l) / Math.LN10 + 1e-9);
    var mant = l / Math.pow(10, e);
    return (Math.abs(mant - 1) < 1e-6 ? "1" : mant.toFixed(1)) + "e" + e;
  }

  // 诊断(经验阈值, 示意用): 噪声底线是 σ² = 0.0625, 再好的模型测试 MSE 也压不到它下面。
  // 训练、测试误差都明显高于底线 → 连训练集都没学好 = 欠拟合; 训练误差低但测试误差远高于底线 → 过拟合
  function rgfDiagnose(trainMse, testMse) {
    var floor = RGF_NOISE * RGF_NOISE;
    if (trainMse > 1.6 * floor && testMse > 2.4 * floor) return "under";
    if (testMse > 4.8 * floor) return "over";
    if (testMse > 2.4 * floor) return "mild";
    return "good";
  }

  function rgfEvaluate(data, deg, lambda) {
    var w = rgfFit(data.trainX, data.trainY, deg, lambda);
    return { w: w, train: rgfMse(w, data.trainX, data.trainY), test: rgfMse(w, data.testX, data.testY) };
  }

  function initRegularizationFit(root) {
    root.innerHTML = REGFIT_TPL;
    var clipId = "rgf-clip-" + (++rgfClipCounter);
    var state = { deg: 12, lamPos: 0, n: 12, showTest: true, seed: RGF_SEED };
    var data = rgfMakeData(state.seed, state.n);
    var PRESETS = {
      under: { deg: 1, lamPos: 0, n: 12 },
      good: { deg: 4, lamPos: 0, n: 12 },
      over: { deg: 12, lamPos: 0, n: 12 },
      l2: { deg: 12, lamPos: 9, n: 12 },
      data: { deg: 12, lamPos: 0, n: 30 }
    };
    var W = 520, H = 290, padL = 34, padR = 12, padT = 12, padB = 26;
    var xMin = -1.05, xMax = 1.05, yMin = -2, yMax = 2;
    function PX(x) { return padL + (x - xMin) / (xMax - xMin) * (W - padL - padR); }
    function PY(y) { return padT + (yMax - y) / (yMax - yMin) * (H - padT - padB); }
    function q(sel) { return root.querySelector(sel); }

    function curvePath(fn) {
      var d = "", pen = false;
      for (var i = 0; i <= 240; i++) {
        var x = -1 + 2 * i / 240;
        var y = fn(x);
        if (!isFinite(y) || y > yMax + 3 || y < yMin - 3) { pen = false; continue; }
        d += (pen ? "L" : "M") + PX(x).toFixed(1) + "," + PY(y).toFixed(1) + " ";
        pen = true;
      }
      return d;
    }

    function renderMain(res) {
      var xs = data.trainX, ys = data.trainY;
      var grid = "", t;
      for (t = -2; t <= 2; t++) {
        grid += '<line x1="' + padL + '" y1="' + PY(t).toFixed(1) + '" x2="' + (W - padR) + '" y2="' + PY(t).toFixed(1) + '" stroke="' + (t === 0 ? "#46587a" : "#24324d") + '" stroke-width="1"/>';
        grid += '<text x="' + (padL - 6) + '" y="' + (PY(t) + 4).toFixed(1) + '" text-anchor="end" fill="#8499bd" font-size="11">' + t + "</text>";
      }
      var xt = [-1, -0.5, 0, 0.5, 1];
      for (t = 0; t < xt.length; t++) {
        grid += '<line x1="' + PX(xt[t]).toFixed(1) + '" y1="' + padT + '" x2="' + PX(xt[t]).toFixed(1) + '" y2="' + (H - padB) + '" stroke="' + (xt[t] === 0 ? "#46587a" : "#24324d") + '" stroke-width="1"/>';
        grid += '<text x="' + PX(xt[t]).toFixed(1) + '" y="' + (H - padB + 16) + '" text-anchor="middle" fill="#8499bd" font-size="11">' + xt[t] + "</text>";
      }
      var testDots = "";
      if (state.showTest) {
        for (var j = 0; j < data.testX.length; j++) {
          testDots += '<circle cx="' + PX(data.testX[j]).toFixed(1) + '" cy="' + PY(Math.max(yMin, Math.min(yMax, data.testY[j]))).toFixed(1) + '" r="2.6" fill="none" stroke="#ff8fa3" stroke-width="1.2" opacity="0.75"/>';
        }
      }
      var trainDots = "";
      for (var i = 0; i < xs.length; i++) {
        trainDots += '<circle cx="' + PX(xs[i]).toFixed(1) + '" cy="' + PY(Math.max(yMin, Math.min(yMax, ys[i]))).toFixed(1) + '" r="4.2" fill="#6ac3ff" stroke="#08111f" stroke-width="1"/>';
      }
      var legend =
        '<g font-size="11">' +
        '<line x1="' + (padL + 8) + '" y1="' + (padT + 10) + '" x2="' + (padL + 28) + '" y2="' + (padT + 10) + '" stroke="#8ef0d1" stroke-width="2" stroke-dasharray="5 4"/>' +
        '<text x="' + (padL + 32) + '" y="' + (padT + 14) + '" fill="#8ef0d1">真函数 sin(πx)</text>' +
        '<line x1="' + (padL + 8) + '" y1="' + (padT + 26) + '" x2="' + (padL + 28) + '" y2="' + (padT + 26) + '" stroke="#ffcf72" stroke-width="2.5"/>' +
        '<text x="' + (padL + 32) + '" y="' + (padT + 30) + '" fill="#ffcf72">' + state.deg + ' 阶拟合</text>' +
        '<circle cx="' + (padL + 138) + '" cy="' + (padT + 10) + '" r="4" fill="#6ac3ff"/>' +
        '<text x="' + (padL + 146) + '" y="' + (padT + 14) + '" fill="#6ac3ff">训练点 ×' + state.n + "</text>" +
        '<circle cx="' + (padL + 138) + '" cy="' + (padT + 26) + '" r="3" fill="none" stroke="#ff8fa3" stroke-width="1.2"/>' +
        '<text x="' + (padL + 146) + '" y="' + (padT + 30) + '" fill="#ff8fa3">测试点 ×' + data.testX.length + "</text>" +
        "</g>";
      var svg =
        '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="多项式拟合:真函数、拟合曲线、训练点与测试点" style="width:100%;height:auto;display:block">' +
        '<defs><clipPath id="' + clipId + '"><rect x="' + padL + '" y="' + padT + '" width="' + (W - padL - padR) + '" height="' + (H - padT - padB) + '"/></clipPath></defs>' +
        grid +
        '<g clip-path="url(#' + clipId + ')">' +
        testDots +
        '<path d="' + curvePath(rgfTrue) + '" fill="none" stroke="#8ef0d1" stroke-width="2" stroke-dasharray="6 5" opacity="0.9"/>' +
        '<path d="' + curvePath(function (x) { return rgfPredict(res.w, x); }) + '" fill="none" stroke="#ffcf72" stroke-width="2.6"/>' +
        trainDots +
        "</g>" +
        legend +
        "</svg>";
      q("[data-rgf-plot]").innerHTML = svg;
    }

    function renderCurve(lambda) {
      var CW = 520, CH = 170, cl = 46, cr = 12, ct = 22, cb = 28;
      var lo = Math.log(0.01), hi = Math.log(10);
      function CX(d) { return cl + (d - 1) / 14 * (CW - cl - cr); }
      function CY(v) {
        var lv = Math.log(Math.max(0.01, Math.min(10, v)));
        return ct + (hi - lv) / (hi - lo) * (CH - ct - cb);
      }
      var trPts = [], tePts = [], d;
      for (d = 1; d <= 15; d++) {
        var r = rgfEvaluate(data, d, lambda);
        trPts.push(CX(d).toFixed(1) + "," + CY(r.train).toFixed(1));
        tePts.push(CX(d).toFixed(1) + "," + CY(r.test).toFixed(1));
      }
      var g = "";
      var ticks = [0.01, 0.1, 1, 10];
      for (var i = 0; i < ticks.length; i++) {
        g += '<line x1="' + cl + '" y1="' + CY(ticks[i]).toFixed(1) + '" x2="' + (CW - cr) + '" y2="' + CY(ticks[i]).toFixed(1) + '" stroke="#24324d" stroke-width="1"/>';
        g += '<text x="' + (cl - 6) + '" y="' + (CY(ticks[i]) + 4).toFixed(1) + '" text-anchor="end" fill="#8499bd" font-size="10">' + ticks[i] + "</text>";
      }
      for (d = 1; d <= 15; d += 2) {
        g += '<text x="' + CX(d).toFixed(1) + '" y="' + (CH - cb + 14) + '" text-anchor="middle" fill="#8499bd" font-size="10">' + d + "</text>";
      }
      var floorY = CY(RGF_NOISE * RGF_NOISE);
      var svg =
        '<svg viewBox="0 0 ' + CW + " " + CH + '" role="img" aria-label="训练误差与测试误差随多项式阶数变化" style="width:100%;height:auto;display:block">' +
        g +
        '<line x1="' + cl + '" y1="' + floorY.toFixed(1) + '" x2="' + (CW - cr) + '" y2="' + floorY.toFixed(1) + '" stroke="#8ef0d1" stroke-width="1" stroke-dasharray="4 4" opacity="0.7"/>' +
        '<text x="' + (CW - cr - 4) + '" y="' + (floorY - 4).toFixed(1) + '" text-anchor="end" fill="#8ef0d1" font-size="10">噪声底线 σ² = 0.0625</text>' +
        '<line x1="' + CX(state.deg).toFixed(1) + '" y1="' + ct + '" x2="' + CX(state.deg).toFixed(1) + '" y2="' + (CH - cb) + '" stroke="#ffcf72" stroke-width="1.4" stroke-dasharray="3 3"/>' +
        '<polyline points="' + trPts.join(" ") + '" fill="none" stroke="#6ac3ff" stroke-width="2.2"/>' +
        '<polyline points="' + tePts.join(" ") + '" fill="none" stroke="#ff8fa3" stroke-width="2.2"/>' +
        '<text x="' + cl + '" y="14" fill="#8499bd" font-size="11">误差 MSE(对数轴;当前 λ、N 下把阶数扫一遍)<tspan fill="#6ac3ff"> 训练</tspan> /<tspan fill="#ff8fa3"> 测试</tspan></text>' +
        '<text x="' + (CW - cr) + '" y="' + (CH - 4) + '" text-anchor="end" fill="#8499bd" font-size="10">多项式阶数 d →</text>' +
        "</svg>";
      q("[data-rgf-curve]").innerHTML = svg;
    }

    function render() {
      var lambda = rgfLambdaFromSlider(state.lamPos);
      q('[data-rgf="deg"]').value = state.deg;
      q('[data-rgf="lam"]').value = state.lamPos;
      q('[data-rgf="n"]').value = state.n;
      q('[data-rgf-read="deg"]').textContent = state.deg + " 阶(" + (state.deg + 1) + " 个参数)";
      q('[data-rgf-read="lam"]').textContent = rgfFormatLambda(lambda);
      q('[data-rgf-read="n"]').textContent = state.n + " 个";
      if (data.trainX.length !== state.n) data = rgfMakeData(state.seed, state.n);
      var res = rgfEvaluate(data, state.deg, lambda);
      renderMain(res);
      renderCurve(lambda);
      var wsq = rgfWeightSq(res.w);
      q("[data-rgf-stats]").innerHTML =
        '训练误差 <strong style="color:#6ac3ff">' + res.train.toFixed(4) + "</strong> · " +
        '测试误差 <strong style="color:#ff8fa3">' + res.test.toFixed(4) + "</strong><br />" +
        "裂口(测试 − 训练)<strong>" + (res.test - res.train).toFixed(4) + "</strong> · " +
        "权重平方和 Σw² <strong>" + (wsq < 1e4 ? wsq.toFixed(2) : wsq.toExponential(1)) + "</strong>";
      var kind = rgfDiagnose(res.train, res.test);
      var msg;
      if (kind === "under") {
        msg = '<strong style="color:#6ac3ff">诊断:欠拟合(高偏差)</strong>——训练误差和测试误差<strong>都高</strong>,曲线太死板,连训练点的大趋势都没跟上。' +
          (lambda >= 0.01 ? "λ 太大,把权重压得太扁了,试着把 λ 往左拖。" : "试着提高阶数。");
      } else if (kind === "over") {
        msg = '<strong style="color:#ff8fa3">诊断:过拟合(高方差)</strong>——训练误差很低,测试误差却高出一截:曲线在拼命穿过每个带噪声的训练点,点与点之间乱甩。' +
          (state.n <= state.deg + 1 ? "现在参数(" + (state.deg + 1) + " 个)不比数据点(" + state.n + " 个)少,足以把每个点都穿过去。" : "") +
          "试试把 λ 往右拖,或多给些训练点。";
      } else if (kind === "mild") {
        msg = '<strong style="color:#ffcf72">诊断:有点过拟合</strong>——训练误差已经压到噪声底线以下,测试误差却开始往上走,裂口正在张开。再加一点 λ 或多给几个点,通常就能收回来。';
      } else {
        msg = '<strong style="color:#8ef0d1">诊断:刚刚好</strong>——测试误差离噪声底线 0.0625 不远,训练/测试之间只有一道小缝:学到的是 sin 的形状,而不是噪声。';
      }
      q("[data-rgf-diag]").innerHTML = msg;
    }

    q('[data-rgf="deg"]').addEventListener("input", function () {
      state.deg = parseInt(this.value, 10) || 1; render();
    });
    q('[data-rgf="lam"]').addEventListener("input", function () {
      state.lamPos = parseInt(this.value, 10) || 0; render();
    });
    q('[data-rgf="n"]').addEventListener("input", function () {
      state.n = parseInt(this.value, 10) || 12; render();
    });
    q('[data-rgf="showTest"]').addEventListener("change", function () {
      state.showTest = this.checked; render();
    });
    root.querySelectorAll("[data-rgf-preset]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var p = PRESETS[btn.getAttribute("data-rgf-preset")];
        state.deg = p.deg; state.lamPos = p.lamPos; state.n = p.n;
        render();
      });
    });
    q('[data-rgf-act="reseed"]').addEventListener("click", function () {
      state.seed += 1;
      data = rgfMakeData(state.seed, state.n);
      render();
    });
    render();
  }

  /* ===================== 评估指标与判定门槛实验台(第 11 章) ===================== */
    var MTHR_TPL =
      '<div class="lab">' +
      '  <div class="lab__controls">' +
      '    <p class="explain">1000 笔交易,模型给每笔打一个“欺诈概率”分数,<strong>分数 ≥ 门槛就报警</strong>。拖动三个滑块,看混淆矩阵和各项指标怎么变。</p>' +
      '    <label>正例(欺诈)比例<input type="range" min="1" max="50" step="1" value="1" data-mthr="ratio" /><span class="lab__value" data-mthr-read="ratio"></span></label>' +
      '    <label>模型区分能力 d(两类分数分得多开)<input type="range" min="0" max="4" step="0.05" value="2.95" data-mthr="sep" /><span class="lab__value" data-mthr-read="sep"></span></label>' +
      '    <label>判定门槛<input type="range" min="0" max="1" step="0.01" value="0.64" data-mthr="thr" /><span class="lab__value" data-mthr-read="thr"></span></label>' +
      '    <label class="checkbox"><input type="checkbox" data-mthr="count" /> 曲线按真实样本数缩放</label>' +
      '    <div class="lab__btns">' +
      '      <button type="button" class="button button--primary" data-mthr-act="book">正文欺诈例子</button>' +
      '      <button type="button" class="button button--ghost" data-mthr-act="lazy">全猜正常</button>' +
      '    </div>' +
      '    <p class="explain" style="opacity:0.82">示意模型:两类样本的分数各自服从一个钟形分布(在 logit 空间是方差 1 的正态,均值相差 d),四个格子按期望人数四舍五入。</p>' +
      '  </div>' +
      '  <div class="lab__viz">' +
      '    <div class="formula-card">' +
      '      <div data-mthr-plot></div>' +
      '      <div data-mthr-matrix></div>' +
      '      <div data-mthr-metrics></div>' +
      '      <p class="explain" data-mthr-explain></p>' +
      '    </div>' +
      '  </div>' +
      '</div>';

    var MTHR_TOTAL = 1000;

    function mthrErf(x) {
      var s = x < 0 ? -1 : 1, ax = Math.abs(x), t = 1 / (1 + 0.3275911 * ax);
      return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax));
    }
    function mthrPhi(z) {
      if (z === Infinity) return 1;
      if (z === -Infinity) return 0;
      return 0.5 * (1 + mthrErf(z / Math.SQRT2));
    }
    function mthrLogit(p) {
      if (p <= 0) return -Infinity;
      if (p >= 1) return Infinity;
      return Math.log(p / (1 - p));
    }

    // 正例分数 = sigmoid(z),z ~ N(+d/2, 1);负例 z ~ N(−d/2, 1)。分数 ≥ 门槛 → 预测为正例
    function mthrCounts(ratio, sep, thr, total) {
      var P = Math.round(total * ratio);
      var Nn = total - P;
      var a = mthrLogit(thr);
      var TP = Math.round(P * (1 - mthrPhi(a - sep / 2)));
      var FP = Math.round(Nn * (1 - mthrPhi(a + sep / 2)));
      return { P: P, Nn: Nn, TP: TP, FN: P - TP, FP: FP, TN: Nn - FP, total: total };
    }

    // 定义与第 11 章正文一致:精确率 TP/(TP+FP),召回 TP/(TP+FN),F1 = 2PR/(P+R)
    function mthrMetrics(c) {
      var acc = (c.TP + c.TN) / c.total;
      var prec = c.TP + c.FP > 0 ? c.TP / (c.TP + c.FP) : null;
      var rec = c.TP + c.FN > 0 ? c.TP / (c.TP + c.FN) : 0;
      var f1 = prec !== null && prec + rec > 0 ? 2 * prec * rec / (prec + rec) : 0;
      var baseline = c.Nn / c.total;
      return { acc: acc, prec: prec, rec: rec, f1: f1, baseline: baseline };
    }

    // 等方差双正态模型的 ROC AUC = Φ(d/√2),与门槛、正例比例都无关
    function mthrAuc(sep) {
      return mthrPhi(sep / Math.SQRT2);
    }

    function mthrPct(x) { return (x * 100).toFixed(1) + "%"; }

    function initMetricThreshold(root) {
      root.innerHTML = MTHR_TPL;
      var BOOK = { ratio: 0.01, sep: 2.95, thr: 0.64 };
      var state = { ratio: BOOK.ratio, sep: BOOK.sep, thr: BOOK.thr, count: false };
      var W = 520, H = 220, padL = 14, padR = 14, padT = 22, padB = 30;
      function PX(s) { return padL + s * (W - padL - padR); }

      function density(s, mean) {
        var z = mthrLogit(s) - mean;
        return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI) / (s * (1 - s));
      }

      function syncInputs() {
        root.querySelector('[data-mthr="ratio"]').value = String(Math.round(state.ratio * 100));
        root.querySelector('[data-mthr="sep"]').value = String(state.sep);
        root.querySelector('[data-mthr="thr"]').value = String(state.thr);
      }

      function renderPlot(c) {
        var n = 200, xs = [], pos = [], neg = [], ymax = 0;
        var wPos = state.count ? c.P : 1, wNeg = state.count ? c.Nn : 1;
        for (var i = 0; i <= n; i++) {
          var s = 0.0025 + 0.995 * i / n;
          xs.push(s);
          var dp = density(s, state.sep / 2) * wPos, dn = density(s, -state.sep / 2) * wNeg;
          pos.push(dp);
          neg.push(dn);
          if (dp > ymax) ymax = dp;
          if (dn > ymax) ymax = dn;
        }
        var base = H - padB, top = padT;
        function PY(v) { return base - v / ymax * (base - top); }
        function area(ys, fromS, toS) {
          var d = "", started = false, last = 0;
          for (var k = 0; k < xs.length; k++) {
            if (xs[k] < fromS || xs[k] > toS) continue;
            var X = PX(xs[k]).toFixed(1);
            if (!started) { d += "M" + X + "," + base + " "; started = true; }
            d += "L" + X + "," + PY(ys[k]).toFixed(1) + " ";
            last = X;
          }
          return started ? d + "L" + last + "," + base + " Z" : "";
        }
        function line(ys) {
          return ys.map(function (v, k) { return PX(xs[k]).toFixed(1) + "," + PY(v).toFixed(1); }).join(" ");
        }
        var tx = PX(state.thr);
        var lx = Math.max(44, Math.min(W - 44, tx));
        var svg =
          '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="两类样本的分数分布与判定门槛" style="width:100%;height:auto;display:block">' +
          '<path d="' + area(neg, 0, state.thr) + '" fill="rgba(106,195,255,0.10)"/>' +
          '<path d="' + area(neg, state.thr, 1) + '" fill="rgba(106,195,255,0.38)"/>' +
          '<path d="' + area(pos, 0, state.thr) + '" fill="rgba(255,143,163,0.10)"/>' +
          '<path d="' + area(pos, state.thr, 1) + '" fill="rgba(255,143,163,0.42)"/>' +
          '<polyline points="' + line(neg) + '" fill="none" stroke="#6ac3ff" stroke-width="2"/>' +
          '<polyline points="' + line(pos) + '" fill="none" stroke="#ff8fa3" stroke-width="2"/>' +
          '<line x1="' + PX(0) + '" y1="' + base + '" x2="' + PX(1) + '" y2="' + base + '" stroke="#46587a" stroke-width="1"/>' +
          '<line x1="' + tx.toFixed(1) + '" y1="' + (top - 6) + '" x2="' + tx.toFixed(1) + '" y2="' + base + '" stroke="#ffcf72" stroke-width="2" stroke-dasharray="5 3"/>' +
          '<text x="' + lx.toFixed(1) + '" y="' + (top - 9) + '" text-anchor="middle" fill="#ffcf72" font-size="11">门槛 ' + state.thr.toFixed(2) + '</text>' +
          (tx > PX(0) + 60 ? '<text x="' + (tx - 6).toFixed(1) + '" y="' + (top + 12) + '" text-anchor="end" fill="#8499bd" font-size="10">← 判正常</text>' : '') +
          (tx < PX(1) - 60 ? '<text x="' + (tx + 6).toFixed(1) + '" y="' + (top + 12) + '" fill="#8499bd" font-size="10">报警 →</text>' : '') +
          '<text x="' + PX(0) + '" y="' + (H - 10) + '" fill="#8499bd" font-size="10">分数 0</text>' +
          '<text x="' + PX(1) + '" y="' + (H - 10) + '" text-anchor="end" fill="#8499bd" font-size="10">1</text>' +
          '<text x="' + PX(0.5) + '" y="' + (H - 10) + '" text-anchor="middle" fill="#8499bd" font-size="10">' +
          '<tspan fill="#6ac3ff">— 正常(' + c.Nn + ' 笔)</tspan>   <tspan fill="#ff8fa3">— 欺诈(' + c.P + ' 笔)</tspan></text>' +
          '</svg>';
        root.querySelector("[data-mthr-plot]").innerHTML = svg;
      }

      function render() {
        root.querySelector('[data-mthr-read="ratio"]').textContent = Math.round(state.ratio * 100) + "%";
        root.querySelector('[data-mthr-read="sep"]').textContent = state.sep.toFixed(2);
        root.querySelector('[data-mthr-read="thr"]').textContent = state.thr.toFixed(2);
        var c = mthrCounts(state.ratio, state.sep, state.thr, MTHR_TOTAL);
        var m = mthrMetrics(c);
        renderPlot(c);

        root.querySelector("[data-mthr-matrix]").innerHTML =
          '<table class="calc-table calc-table--wrap" style="margin:0.6rem 0">' +
          '<thead><tr><th></th><th>预测:欺诈</th><th>预测:正常</th></tr></thead>' +
          '<tbody>' +
          '<tr><td>实际:欺诈</td><td class="is-hot">TP ' + c.TP + '</td><td class="is-cold">FN ' + c.FN + '</td></tr>' +
          '<tr><td>实际:正常</td><td class="is-cold">FP ' + c.FP + '</td><td class="is-hot">TN ' + c.TN + '</td></tr>' +
          '</tbody></table>';

        var precText = m.prec === null ? "0/0 → 未定义" : c.TP + "/(" + c.TP + "+" + c.FP + ") = " + m.prec.toFixed(2);
        var f1Text = m.prec === null || m.prec + m.rec === 0 ? "0" : "2·P·R/(P+R) = " + m.f1.toFixed(2);
        root.querySelector("[data-mthr-metrics]").innerHTML =
          '<table class="calc-table calc-table--wrap" style="margin:0 0 0.6rem">' +
          '<tbody>' +
          '<tr><td>准确率</td><td>(' + c.TP + '+' + c.TN + ')/' + c.total + ' = <strong>' + mthrPct(m.acc) + '</strong></td></tr>' +
          '<tr><td>笨基线(全猜正常)</td><td>' + c.Nn + '/' + c.total + ' = <strong>' + mthrPct(m.baseline) + '</strong></td></tr>' +
          '<tr><td>精确率 P</td><td>' + precText + '</td></tr>' +
          '<tr><td>召回率 R</td><td>' + c.TP + '/(' + c.TP + '+' + c.FN + ') = ' + m.rec.toFixed(2) + '</td></tr>' +
          '<tr><td>F1</td><td>' + f1Text + '</td></tr>' +
          '<tr><td>ROC AUC</td><td>' + mthrAuc(state.sep).toFixed(3) + '(扫遍所有门槛;不随门槛和正例比例变)</td></tr>' +
          '</tbody></table>';

        var msg;
        if (c.TP + c.FP === 0) {
          msg = "一笔都没报:精确率 0/0 未定义、召回 0、F1 0——准确率却有 " + mthrPct(m.acc) + ",和“全猜正常”的笨基线一模一样。这就是正文那个“99% 准确率的废物模型”。";
        } else if (m.acc <= m.baseline) {
          msg = "准确率 " + mthrPct(m.acc) + " 竟然不如笨基线 " + mthrPct(m.baseline) + ",可它抓到了 " + c.P + " 个欺诈里的 " + c.TP + " 个(召回 " + m.rec.toFixed(2) + ")。正例越少,准确率越被“正常样本太多”稀释——只看准确率就会选错。";
        } else if (state.ratio >= 0.3) {
          msg = "正例占 " + Math.round(state.ratio * 100) + "%,类别比较均衡,笨基线只有 " + mthrPct(m.baseline) + ",准确率 " + mthrPct(m.acc) + " 才有参考价值。把正例比例拖回 1% 再看准确率怎么“变好看”。";
        } else {
          msg = "准确率 " + mthrPct(m.acc) + " 只比笨基线 " + mthrPct(m.baseline) + " 高 " + ((m.acc - m.baseline) * 100).toFixed(1) + " 个百分点,看着差不多;真正拉开差距的是召回 " + m.rec.toFixed(2) + " 和精确率 " + (m.prec === null ? "—" : m.prec.toFixed(2)) + "。门槛往高拖:精确率↑、召回↓;往低拖则相反。";
        }
        root.querySelector("[data-mthr-explain]").textContent = msg;
      }

      root.querySelectorAll("[data-mthr]").forEach(function (el) {
        var evt = el.type === "checkbox" ? "change" : "input";
        el.addEventListener(evt, function () {
          var k = el.getAttribute("data-mthr");
          if (k === "ratio") state.ratio = (parseInt(el.value, 10) || 1) / 100;
          else if (k === "sep") state.sep = parseFloat(el.value) || 0;
          else if (k === "thr") state.thr = parseFloat(el.value);
          else if (k === "count") state.count = el.checked;
          render();
        });
      });
      root.querySelectorAll("[data-mthr-act]").forEach(function (b) {
        b.addEventListener("click", function () {
          var act = b.getAttribute("data-mthr-act");
          if (act === "book") {
            state.ratio = BOOK.ratio;
            state.sep = BOOK.sep;
            state.thr = BOOK.thr;
          } else if (act === "lazy") {
            state.thr = 1;
          }
          syncInputs();
          render();
        });
      });
      render();
    }

  /* ===================== 位置编码热力图(第 18 章) ===================== */
  var PE_TPL =
    '<div class="lab">' +
    '  <div class="lab__controls">' +
    '    <label>序列长度 L<input type="range" min="4" max="64" step="1" value="32" data-pe="len" /><span class="lab__value" data-pe-read="len"></span></label>' +
    '    <label>model_dim d<input type="range" min="4" max="64" step="2" value="16" data-pe="dim" /><span class="lab__value" data-pe-read="dim"></span></label>' +
    '    <label>位置 A(黄框)<input type="range" min="0" max="31" step="1" value="3" data-pe="a" /><span class="lab__value" data-pe-read="a"></span></label>' +
    '    <label>位置 B(绿框)<input type="range" min="0" max="31" step="1" value="7" data-pe="b" /><span class="lab__value" data-pe-read="b"></span></label>' +
    '    <p class="explain" style="opacity:0.82;margin:0">也可以直接<strong>点热力图的某一行</strong>:点击轮流设置 A、B。</p>' +
    '    <div class="formula-card" style="padding:0.9rem 1rem">' +
    '      <p class="formula" style="font-size:0.95rem;margin:0" data-pe-stats></p>' +
    '    </div>' +
    '  </div>' +
    '  <div class="lab__viz" style="gap:1rem">' +
    '    <div class="formula-card">' +
    '      <h3 style="margin-top:0">PE[pos][i]:行 = 位置,列 = 维度</h3>' +
    '      <div data-pe-heat></div>' +
    '      <p class="explain" style="margin-bottom:0;font-size:0.88rem">蓝 = 正、红 = 负,越亮绝对值越大。偶数列 sin、奇数列 cos,同一对 (i, i+1) 共用频率 1/10000<sup>i/d</sup>:左边的列转得快(高频),右边的列几乎不动(低频)。</p>' +
    '    </div>' +
    '    <div class="formula-card">' +
    '      <h3 style="margin-top:0">以 A 为参照:每个位置和 A 的余弦相似度</h3>' +
    '      <div data-pe-curve></div>' +
    '      <p class="explain" style="margin-bottom:0" data-pe-explain></p>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  // 与 src/deeplearning/transformer/positional_encoding.cpp 的 Create() 完全一致:
  // angle = pos / 10000^(i/d), i 取偶数; PE[pos][i] = sin(angle), PE[pos][i+1] = cos(angle)
  function peCreate(len, dim) {
    var enc = [];
    for (var pos = 0; pos < len; pos++) {
      var row = [];
      for (var k = 0; k < dim; k++) row.push(0);
      for (var i = 0; i < dim; i += 2) {
        var angle = pos / Math.pow(10000, i / dim);
        row[i] = Math.sin(angle);
        if (i + 1 < dim) row[i + 1] = Math.cos(angle);
      }
      enc.push(row);
    }
    return enc;
  }
  function peDot(a, b) {
    var s = 0;
    for (var i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }
  function peCos(a, b) {
    return peDot(a, b) / (Math.sqrt(peDot(a, a)) * Math.sqrt(peDot(b, b)));
  }
  // 相对位置的线性变换: 对每一对 (sin, cos) 维做一个只依赖偏移 k 的 2×2 旋转,
  // 就能把 PE(p) 变成 PE(p + k), 和 p 本身无关。
  function peShift(vec, k, dim) {
    var out = vec.slice();
    for (var i = 0; i + 1 < dim; i += 2) {
      var w = k / Math.pow(10000, i / dim);
      var c = Math.cos(w), s = Math.sin(w);
      out[i] = vec[i] * c + vec[i + 1] * s;
      out[i + 1] = vec[i + 1] * c - vec[i] * s;
    }
    return out;
  }

  function initPositionalEncoding(root) {
    root.innerHTML = PE_TPL;
    var state = { len: 32, dim: 16, a: 3, b: 7, nextPick: "a" };
    var W = 520, H = 280;

    function q(sel) { return root.querySelector(sel); }
    function heatColor(v) {
      var alpha = Math.min(1, Math.abs(v));
      return v >= 0 ? "rgba(106,195,255," + (0.06 + 0.94 * alpha).toFixed(3) + ")" : "rgba(255,143,163," + (0.06 + 0.94 * alpha).toFixed(3) + ")";
    }
    function fmtSmall(v) {
      if (Math.abs(v) < 1e-12) return "≈ 0";
      return v.toExponential(1);
    }

    function renderHeat(enc) {
      var padL = 34, padT = 18, padR = 8, padB = 8;
      var cw = (W - padL - padR) / state.dim, ch = (H - padT - padB) / state.len;
      var cells = "";
      for (var p = 0; p < state.len; p++) {
        for (var i = 0; i < state.dim; i++) {
          cells += '<rect x="' + (padL + i * cw).toFixed(2) + '" y="' + (padT + p * ch).toFixed(2) + '" width="' + (cw + 0.3).toFixed(2) + '" height="' + (ch + 0.3).toFixed(2) + '" fill="' + heatColor(enc[p][i]) + '" />';
        }
      }
      var labels = "";
      var stepY = state.len > 32 ? 8 : (state.len > 16 ? 4 : 2);
      for (var r = 0; r < state.len; r += stepY) {
        labels += '<text x="' + (padL - 5) + '" y="' + (padT + (r + 0.5) * ch + 3).toFixed(1) + '" text-anchor="end" fill="#8499bd" font-size="9">' + r + "</text>";
      }
      var stepX = state.dim > 32 ? 8 : (state.dim > 16 ? 4 : 2);
      for (var c = 0; c < state.dim; c += stepX) {
        labels += '<text x="' + (padL + (c + 0.5) * cw).toFixed(1) + '" y="' + (padT - 5) + '" text-anchor="middle" fill="#8499bd" font-size="9">' + c + "</text>";
      }
      function rowBox(p, color) {
        return '<rect x="' + (padL - 1) + '" y="' + (padT + p * ch - 1).toFixed(2) + '" width="' + (W - padL - padR + 2) + '" height="' + (ch + 2).toFixed(2) + '" fill="none" stroke="' + color + '" stroke-width="2" />';
      }
      var svg =
        '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="位置编码热力图" style="width:100%;height:auto;display:block;cursor:pointer">' +
        cells + labels + rowBox(state.a, "#ffcf72") + rowBox(state.b, "#8ef0d1") +
        '<text x="' + (W - padR) + '" y="10" text-anchor="end" fill="#8499bd" font-size="9">维度 i →</text>' +
        '<text x="2" y="10" fill="#8499bd" font-size="9">pos ↓</text>' +
        "</svg>";
      var host = q("[data-pe-heat]");
      host.innerHTML = svg;
      var svgEl = host.querySelector("svg");
      svgEl.addEventListener("click", function (ev) {
        var rect = svgEl.getBoundingClientRect();
        var y = (ev.clientY - rect.top) / rect.height * H;
        var p = Math.floor((y - padT) / ch);
        if (p < 0 || p >= state.len) return;
        state[state.nextPick] = p;
        state.nextPick = state.nextPick === "a" ? "b" : "a";
        syncSliders();
        render();
      });
    }

    function renderCurve(enc) {
      var CW = 520, CH = 200, padL = 36, padR = 10, padT = 12, padB = 26;
      var n = state.len;
      function px(j) { return padL + (n === 1 ? 0 : j / (n - 1)) * (CW - padL - padR); }
      function py(v) { return padT + (1 - v) / 2 * (CH - padT - padB); }
      var pts = [];
      for (var j = 0; j < n; j++) pts.push(px(j).toFixed(1) + "," + py(peCos(enc[state.a], enc[j])).toFixed(1));
      var grid = "";
      [-1, 0, 1].forEach(function (v) {
        grid += '<line x1="' + padL + '" y1="' + py(v).toFixed(1) + '" x2="' + (CW - padR) + '" y2="' + py(v).toFixed(1) + '" stroke="#36486b" stroke-width="1"' + (v === 0 ? ' stroke-dasharray="3 3"' : "") + " />";
        grid += '<text x="' + (padL - 5) + '" y="' + (py(v) + 3).toFixed(1) + '" text-anchor="end" fill="#8499bd" font-size="9">' + v + "</text>";
      });
      var stepX = n > 32 ? 8 : (n > 16 ? 4 : 2);
      for (var t = 0; t < n; t += stepX) {
        grid += '<text x="' + px(t).toFixed(1) + '" y="' + (CH - 10) + '" text-anchor="middle" fill="#8499bd" font-size="9">' + t + "</text>";
      }
      var simB = peCos(enc[state.a], enc[state.b]);
      var svg =
        '<svg viewBox="0 0 ' + CW + " " + CH + '" role="img" aria-label="与位置 A 的余弦相似度" style="width:100%;height:auto;display:block">' +
        grid +
        '<line x1="' + px(state.a).toFixed(1) + '" y1="' + padT + '" x2="' + px(state.a).toFixed(1) + '" y2="' + (CH - padB) + '" stroke="#ffcf72" stroke-width="1" stroke-dasharray="4 3" />' +
        '<polyline points="' + pts.join(" ") + '" fill="none" stroke="#6ac3ff" stroke-width="2.2" />' +
        '<circle cx="' + px(state.a).toFixed(1) + '" cy="' + py(1).toFixed(1) + '" r="5" fill="#ffcf72" />' +
        '<circle cx="' + px(state.b).toFixed(1) + '" cy="' + py(simB).toFixed(1) + '" r="5" fill="#8ef0d1" />' +
        '<text x="' + (CW - padR) + '" y="' + (CH - 1) + '" text-anchor="end" fill="#8499bd" font-size="9">位置 j →</text>' +
        "</svg>";
      q("[data-pe-curve]").innerHTML = svg;
    }

    function syncSliders() {
      var maxPos = state.len - 1;
      ["a", "b"].forEach(function (key) {
        var input = q('[data-pe="' + key + '"]');
        input.max = String(maxPos);
        if (state[key] > maxPos) state[key] = maxPos;
        input.value = String(state[key]);
      });
    }

    function render() {
      var enc = peCreate(state.len, state.dim);
      q('[data-pe-read="len"]').textContent = state.len;
      q('[data-pe-read="dim"]').textContent = state.dim;
      q('[data-pe-read="a"]').textContent = state.a;
      q('[data-pe-read="b"]').textContent = state.b;
      renderHeat(enc);
      renderCurve(enc);

      var A = enc[state.a], B = enc[state.b];
      var k = state.b - state.a;
      var dotAB = peDot(A, B), cosAB = peCos(A, B);
      // 同样的距离 k, 换一组起点 (整体平移 d 个位置), 点积应该不变
      var lo = Math.min(state.a, state.b), hi = Math.max(state.a, state.b);
      var shifts = [];
      [1, 5, -1, -3, 10].forEach(function (d) {
        if (lo + d >= 0 && hi + d < state.len && shifts.length < 2) shifts.push(d);
      });
      var shiftHtml = shifts.map(function (d) {
        var dv = peDot(enc[state.a + d], enc[state.b + d]);
        return "(" + (state.a + d) + ", " + (state.b + d) + ") → " + dv.toFixed(4);
      }).join("<br />");
      // 线性变换: 同一个只依赖 k 的旋转矩阵 M_k, 把 PE(A) 变成 PE(B)
      var shifted = peShift(A, k, state.dim);
      var err = 0;
      for (var s = 0; s < state.dim; s++) err = Math.max(err, Math.abs(shifted[s] - B[s]));

      q("[data-pe-stats]").innerHTML =
        "A = " + state.a + ",B = " + state.b + ",距离 k = B − A = " + k + "<br />" +
        '<span style="color:#ffcf72">PE(A)·PE(B) = ' + dotAB.toFixed(4) + "</span><br />" +
        '<span style="color:#8ef0d1">余弦相似度 = ' + cosAB.toFixed(4) + "</span>" +
        (shiftHtml ? '<br /><span style="color:var(--text-soft);font-size:0.86rem">整体平移、距离不变的点积:<br />' + shiftHtml + "</span>" : "") +
        '<br /><span style="color:var(--text-soft);font-size:0.86rem">用只依赖 k 的旋转 M<sub>k</sub> 作用于 PE(A),与 PE(B) 的最大误差 ' + fmtSmall(err) + "</span>";

      q("[data-pe-explain]").innerHTML =
        "曲线在 A 处最高(= 1),往两边按距离对称地起伏。因为 sin(a)sin(b) + cos(a)cos(b) = cos(a − b),每一对 (sin, cos) 维的点积只取决于<strong>位置差</strong>," +
        "所以 PE(p)·PE(p+k) 只和 k 有关、和 p 无关(左边“整体平移”的数字和原来完全相同);同理,存在一个只依赖 k 的矩阵 M<sub>k</sub>(每对维度各转一个角度),使 PE(p+k) = M<sub>k</sub>·PE(p)——" +
        "这就是“相对位置可以由线性变换得到”。把 d 调大,低频维度变多,远处位置的相似度掉得更慢。";
    }

    q('[data-pe="len"]').addEventListener("input", function () { state.len = parseInt(this.value, 10) || 32; syncSliders(); render(); });
    q('[data-pe="dim"]').addEventListener("input", function () { state.dim = parseInt(this.value, 10) || 16; render(); });
    q('[data-pe="a"]').addEventListener("input", function () { state.a = parseInt(this.value, 10) || 0; render(); });
    q('[data-pe="b"]').addEventListener("input", function () { state.b = parseInt(this.value, 10) || 0; render(); });
    syncSliders();
    render();
  }

  /* ===================== 采样解码 temperature / top-k / top-p(第 19 章) ===================== */
  var SD_CONTEXT = "床前明月";
  // 示意 logits(不是真实模型输出), 按从高到低排好
  var SD_CANDIDATES = [
    { ch: "光", logit: 5.0 },
    { ch: "夜", logit: 3.2 },
    { ch: "下", logit: 2.8 },
    { ch: "中", logit: 2.5 },
    { ch: "色", logit: 2.2 },
    { ch: "照", logit: 1.9 },
    { ch: "圆", logit: 1.6 },
    { ch: "亮", logit: 1.4 },
    { ch: "楼", logit: 1.0 },
    { ch: "如", logit: 0.6 },
    { ch: "的", logit: 0.2 },
    { ch: "啊", logit: -0.5 }
  ];

  var SD_TPL =
    '<div class="lab">' +
    '  <div class="lab__controls">' +
    '    <label>temperature T<input type="range" min="0.05" max="2" step="0.05" value="1" data-sd="temp" /><span class="lab__value" data-sd-read="temp"></span></label>' +
    '    <label>top-k(0 = 不限制)<input type="range" min="0" max="12" step="1" value="0" data-sd="topk" /><span class="lab__value" data-sd-read="topk"></span></label>' +
    '    <label>top-p<input type="range" min="0.05" max="1" step="0.05" value="1" data-sd="topp" /><span class="lab__value" data-sd-read="topp"></span></label>' +
    '    <div class="lab__btns">' +
    '      <button type="button" class="button button--primary" data-sd-act="sample">采样 20 次</button>' +
    '      <button type="button" class="button button--ghost" data-sd-act="reset">重置种子</button>' +
    '    </div>' +
    '    <p class="explain" data-sd-status style="margin:0"></p>' +
    '    <p class="explain" style="opacity:0.82;margin:0">顺序与 <code>SampleNextToken</code> 一致:logits ÷ T → softmax → 按概率排序 → top-k 截断 → 在剩下的里<strong>按原概率</strong>从高到低累加,累计 ≥ p 就停(至少留 1 个)→ 重新归一化 → 掷骰子。</p>' +
    '  </div>' +
    '  <div class="lab__viz" style="gap:1rem">' +
    '    <div class="formula-card">' +
    '      <h3 style="margin-top:0">上文“' + SD_CONTEXT + '”之后,下一个字的概率(示意 logits)</h3>' +
    '      <div data-sd-bars></div>' +
    '      <p class="explain" style="margin-bottom:0;font-size:0.86rem">蓝条 = softmax(logits / T) 的原始概率;绿条 = 截断后重新归一化、真正用来抽签的概率;灰色 = 被 top-k / top-p 截掉的候选。</p>' +
    '    </div>' +
    '    <div class="formula-card">' +
    '      <h3 style="margin-top:0">采样结果(固定种子伪随机)</h3>' +
    '      <p class="formula" data-sd-samples style="font-family:var(--font-mono);letter-spacing:0.12em;word-break:break-all;margin:0"></p>' +
    '      <p class="explain" data-sd-explain style="margin-bottom:0"></p>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  function sdSoftmaxT(logits, temperature) {
    var scaled = logits.map(function (v) { return v / temperature; });
    var maxValue = Math.max.apply(null, scaled);
    var exps = scaled.map(function (v) { return Math.exp(v - maxValue); });
    var sum = exps.reduce(function (a, b) { return a + b; }, 0);
    return exps.map(function (v) { return v / sum; });
  }
  // 与 src/deeplearning/transformer/mini_transformer_lm.cpp 的 SampleNextToken 同一套规则
  function sdFilter(logits, temperature, topK, topP) {
    var probs = sdSoftmaxT(logits, temperature);
    var order = probs.map(function (_, i) { return i; });
    order.sort(function (l, r) { return probs[r] - probs[l] || l - r; });
    var keepCount = order.length;
    if (topK > 0) keepCount = Math.min(keepCount, topK);
    var cumulative = 0, topPKeep = 0;
    for (var i = 0; i < keepCount; i++) {
      cumulative += probs[order[i]];
      topPKeep++;
      if (cumulative >= topP) break;
    }
    keepCount = Math.max(1, topPKeep);
    var filtered = probs.map(function () { return 0; });
    var kept = probs.map(function () { return false; });
    var filteredSum = 0;
    for (var j = 0; j < keepCount; j++) {
      filtered[order[j]] = probs[order[j]];
      kept[order[j]] = true;
      filteredSum += probs[order[j]];
    }
    filtered = filtered.map(function (v) { return v / filteredSum; });
    return { probs: probs, order: order, keepCount: keepCount, kept: kept, filtered: filtered };
  }
  // 按源码的抽签方式: 从下标 0 开始累加, 第一个满足 rand <= 累计概率 的就是结果
  function sdPick(filtered, order, randValue) {
    var sum = 0;
    for (var i = 0; i < filtered.length; i++) {
      sum += filtered[i];
      if (randValue <= sum) return i;
    }
    return order[0];
  }

  function initSamplingDecode(root) {
    root.innerHTML = SD_TPL;
    var SEED0 = 20240229;
    var state = { temp: 1, topK: 0, topP: 1, seed: SEED0, samples: [], round: 0 };
    var logits = SD_CANDIDATES.map(function (c) { return c.logit; });

    function q(sel) { return root.querySelector(sel); }
    function rand() {
      state.seed = (state.seed * 1664525 + 1013904223) >>> 0;
      return state.seed / 4294967296;
    }
    function pct(v) { return (v * 100).toFixed(1) + "%"; }

    function render() {
      q('[data-sd-read="temp"]').textContent = state.temp.toFixed(2);
      q('[data-sd-read="topk"]').textContent = state.topK === 0 ? "不限制" : String(state.topK);
      q('[data-sd-read="topp"]').textContent = state.topP.toFixed(2);
      var out = sdFilter(logits, state.temp, state.topK, state.topP);
      var counts = SD_CANDIDATES.map(function () { return 0; });
      state.samples.forEach(function (idx) { counts[idx]++; });

      var maxP = Math.max.apply(null, out.probs.concat(out.filtered));
      var cumulative = 0;
      var html = "";
      out.order.forEach(function (idx, rank) {
        cumulative += out.probs[idx];
        var kept = out.kept[idx];
        var p = out.probs[idx], f = out.filtered[idx];
        html +=
          '<div style="display:grid;grid-template-columns:1.8em minmax(0,1fr) auto;gap:0.55rem;align-items:center;margin:0.28rem 0;' + (kept ? "" : "opacity:0.38;") + '">' +
          '<strong style="font-size:1.05rem;text-align:center;color:' + (kept ? "var(--text)" : "var(--text-dim)") + '">' + SD_CANDIDATES[idx].ch + "</strong>" +
          '<div style="position:relative;height:18px;border-radius:999px;background:rgba(255,255,255,0.06);overflow:hidden">' +
          '<div style="position:absolute;left:0;top:0;height:10px;width:' + (p / maxP * 100).toFixed(2) + '%;background:' + (kept ? "#6ac3ff" : "#8499bd") + ';border-radius:999px"></div>' +
          (kept ? '<div style="position:absolute;left:0;bottom:0;height:6px;width:' + (f / maxP * 100).toFixed(2) + '%;background:#8ef0d1;border-radius:999px"></div>' : "") +
          "</div>" +
          '<span style="font-family:var(--font-mono);font-size:0.8rem;color:var(--text-soft);white-space:nowrap">' +
          pct(p) + (kept ? ' → <span style="color:#8ef0d1">' + pct(f) + "</span>" : " ✕") +
          '<span style="color:var(--text-dim)"> · 累计 ' + cumulative.toFixed(2) + "</span>" +
          (state.samples.length ? ' · <span style="color:#ffcf72">×' + counts[idx] + "</span>" : "") +
          "</span></div>";
      });
      q("[data-sd-bars]").innerHTML = html;

      var status;
      if (out.keepCount === 1 || out.filtered[out.order[0]] > 0.999) {
        status = (out.keepCount === 1 ? "现在只剩 1 个候选" : "其余候选的概率都已小到可以忽略,") + "“" + SD_CANDIDATES[out.order[0]].ch + "”≈ 100%:采样退化成 <strong>greedy</strong>(等价于 PredictNextToken 取 argmax),每次都抽到同一个字。";
      } else {
        status = "保留 " + out.keepCount + " / " + SD_CANDIDATES.length + " 个候选,它们原本占 " + pct(out.order.slice(0, out.keepCount).reduce(function (s, i) { return s + out.probs[i]; }, 0)) + " 的概率,重新归一化后加起来回到 100%。";
      }
      if (state.temp <= 0.15) {
        status += " T → 0 时 logits 被放大很多倍,softmax 几乎全压给最高分的字——这就是“temperature = 0 ≈ greedy”的由来(本仓库源码要求 T > 0,所以滑块最低 0.05)。";
      } else if (state.temp >= 1.5) {
        status += " T 调高后分布被压平,长尾的字也有机会被抽到,更“有创意”也更容易跑偏。";
      }
      q("[data-sd-status]").innerHTML = status;

      var samplesBox = q("[data-sd-samples]");
      if (!state.samples.length) {
        samplesBox.textContent = "(还没采样)";
        q("[data-sd-explain]").textContent = "点“采样 20 次”:每次都从绿条那组概率里掷一次骰子。种子固定,刷新页面后同样的操作会得到同样的结果;再点一次则接着往下抽 20 次并累计。";
      } else {
        samplesBox.textContent = state.samples.slice(-20).map(function (idx) { return SD_CANDIDATES[idx].ch; }).join("");
        var distinct = counts.filter(function (c) { return c > 0; }).length;
        q("[data-sd-explain]").textContent = "上面是第 " + state.round + " 轮的 20 个字;累计 " + state.samples.length + " 次抽签,抽到过 " + distinct + " 种不同的字(每行末尾 ×n 是累计次数)。参数不变时多点几次,频率会越来越接近绿条;一改参数就清空重来。";
      }
    }

    function clearSamples() { state.samples = []; state.round = 0; }
    q('[data-sd="temp"]').addEventListener("input", function () { state.temp = parseFloat(this.value) || 1; clearSamples(); render(); });
    q('[data-sd="topk"]').addEventListener("input", function () { state.topK = parseInt(this.value, 10) || 0; clearSamples(); render(); });
    q('[data-sd="topp"]').addEventListener("input", function () { state.topP = parseFloat(this.value) || 1; clearSamples(); render(); });
    root.querySelectorAll("[data-sd-act]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var act = btn.getAttribute("data-sd-act");
        if (act === "reset") {
          state.seed = SEED0;
          clearSamples();
        } else {
          var out = sdFilter(logits, state.temp, state.topK, state.topP);
          for (var i = 0; i < 20; i++) state.samples.push(sdPick(out.filtered, out.order, rand()));
          state.round++;
        }
        render();
      });
    });
    render();
  }

  /* ===================== 显存计算器(第 21 章) ===================== */
  var GMC_SELECT_STYLE = 'style="width:100%;margin-top:0.25rem;padding:0.35rem 0.5rem;border-radius:8px;border:1px solid var(--line-strong);background:var(--panel-2,#131d33);color:var(--text);font:inherit"';
  var GMC_NUM_STYLE = 'style="width:100%;padding:0.35rem 0.5rem;border-radius:8px;border:1px solid var(--line-strong);background:rgba(255,255,255,0.06);color:var(--text);font:inherit"';

  var GPU_MEM_CALC_TPL =
    '<div class="lab">' +
    '  <div class="lab__controls">' +
    '    <div class="lab__btns" style="margin-top:0;margin-bottom:0.25rem" role="tablist" aria-label="显存计算模式">' +
    '      <button type="button" class="button button--primary" data-gmc-tab="train">① 训练</button>' +
    '      <button type="button" class="button button--ghost" data-gmc-tab="infer">② 推理</button>' +
    '    </div>' +
    '    <label>预设模型(公开配置)' +
    '      <select data-gmc="preset" ' + GMC_SELECT_STYLE + '>' +
    '        <option value="llama2-7b">Llama 2 7B(6.74B · 32 层 · 32 头 · 无 GQA)</option>' +
    '        <option value="llama3-8b">Llama 3 8B(8.03B · 32 层 · 8 个 KV 头)</option>' +
    '        <option value="llama3-70b">Llama 3 70B(70.6B · 80 层 · 8 个 KV 头)</option>' +
    '        <option value="gpt3-175b">GPT-3 175B(96 层 · 96 头 · 无 GQA)</option>' +
    '        <option value="custom">自定义(改了下面任一数字就变成它)</option>' +
    '      </select>' +
    '    </label>' +
    '    <div style="display:flex;gap:0.6rem">' +
    '      <label style="flex:1;min-width:0">参数量(B,十亿)<input type="number" min="0.1" max="2000" step="0.1" value="6.74" data-gmc="params" ' + GMC_NUM_STYLE + ' /></label>' +
    '      <label style="flex:1;min-width:0">层数<input type="number" min="1" max="200" step="1" value="32" data-gmc="layers" ' + GMC_NUM_STYLE + ' /></label>' +
    '    </div>' +
    '    <div data-gmc-panel="train" style="display:grid;gap:1rem">' +
    '      <label>训练方式' +
    '        <select data-gmc="mode" ' + GMC_SELECT_STYLE + '>' +
    '          <option value="mixed-adam" selected>混合精度 + Adam/AdamW(2+2+4+8)</option>' +
    '          <option value="fp32-adam">FP32 全精度 + Adam(4+4+0+8)</option>' +
    '          <option value="mixed-momentum">混合精度 + SGD 带动量(2+2+4+4)</option>' +
    '          <option value="mixed-sgd">混合精度 + 纯 SGD(2+2+4+0)</option>' +
    '          <option value="fp32-sgd">FP32 全精度 + 纯 SGD(4+4+0+0)</option>' +
    '        </select>' +
    '      </label>' +
    '      <div style="display:flex;gap:0.6rem">' +
    '        <label style="flex:1;min-width:0">hidden 维度<input type="number" min="64" max="65536" step="64" value="4096" data-gmc="hidden" ' + GMC_NUM_STYLE + ' /></label>' +
    '        <label style="flex:1;min-width:0">序列长度' +
    '          <select data-gmc="seq" ' + GMC_SELECT_STYLE + '>' +
    '            <option value="1024">1K</option><option value="2048">2K</option><option value="4096" selected>4K</option>' +
    '            <option value="8192">8K</option><option value="16384">16K</option><option value="32768">32K</option>' +
    '          </select>' +
    '        </label>' +
    '      </div>' +
    '      <label>每卡 micro-batch<input type="range" min="1" max="32" step="1" value="1" data-gmc="tbatch" /><span class="lab__value" data-gmc-read="tbatch">1</span></label>' +
    '      <label class="checkbox"><input type="checkbox" data-gmc="recompute" />开激活重计算(只存每层输入,反向时重算)</label>' +
    '      <label>ZeRO 切分(数据并行时)' +
    '        <select data-gmc="zero" ' + GMC_SELECT_STYLE + '>' +
    '          <option value="0" selected>不切:每卡一份完整副本</option>' +
    '          <option value="1">ZeRO-1:切优化器状态 + 主权重</option>' +
    '          <option value="2">ZeRO-2:再切梯度</option>' +
    '          <option value="3">ZeRO-3 / FSDP:连权重也切</option>' +
    '        </select>' +
    '      </label>' +
    '      <label>数据并行卡数 N<input type="range" min="1" max="64" step="1" value="1" data-gmc="cards" /><span class="lab__value" data-gmc-read="cards">1</span></label>' +
    '    </div>' +
    '    <div data-gmc-panel="infer" style="display:none;gap:1rem">' +
    '      <div style="display:flex;gap:0.6rem">' +
    '        <label style="flex:1;min-width:0">权重精度' +
    '          <select data-gmc="wprec" ' + GMC_SELECT_STYLE + '>' +
    '            <option value="2" selected>FP16/BF16</option><option value="1">INT8</option><option value="0.5">INT4</option>' +
    '          </select>' +
    '        </label>' +
    '        <label style="flex:1;min-width:0">KV cache 精度' +
    '          <select data-gmc="kvprec" ' + GMC_SELECT_STYLE + '>' +
    '            <option value="2" selected>FP16/BF16</option><option value="1">FP8/INT8</option>' +
    '          </select>' +
    '        </label>' +
    '      </div>' +
    '      <div style="display:flex;gap:0.6rem">' +
    '        <label style="flex:1;min-width:0">注意力头数<input type="number" min="1" max="256" step="1" value="32" data-gmc="qheads" ' + GMC_NUM_STYLE + ' /></label>' +
    '        <label style="flex:1;min-width:0">KV 头数<input type="number" min="1" max="256" step="1" value="32" data-gmc="kvheads" ' + GMC_NUM_STYLE + ' /></label>' +
    '        <label style="flex:1;min-width:0">head_dim<input type="number" min="16" max="512" step="16" value="128" data-gmc="headdim" ' + GMC_NUM_STYLE + ' /></label>' +
    '      </div>' +
    '      <label>上下文长度(每个请求)<input type="range" min="9" max="17" step="1" value="12" data-gmc="ctxexp" /><span class="lab__value" data-gmc-read="ctxexp">4096</span></label>' +
    '      <label>并发 batch(同时服务几个请求)<input type="range" min="1" max="64" step="1" value="1" data-gmc="ibatch" /><span class="lab__value" data-gmc-read="ibatch">1</span></label>' +
    '    </div>' +
    '  </div>' +
    '  <div class="lab__viz">' +
    '    <div class="formula-card">' +
    '      <h3 style="margin-top:0" data-gmc-title></h3>' +
    '      <div data-gmc-chart></div>' +
    '      <p class="explain" data-gmc-formula></p>' +
    '      <p class="explain" data-gmc-extra></p>' +
    '      <p class="explain" data-gmc-verdict></p>' +
    '      <p class="explain" style="opacity:0.8;font-size:0.9rem" data-gmc-note></p>' +
    '    </div>' +
    '  </div>' +
    '</div>';

  /* 预设: 均取自公开 config(hidden = 头数 × head_dim) */
  var GMC_PRESETS = {
    "llama2-7b": { params: 6.74, layers: 32, hidden: 4096, qheads: 32, kvheads: 32, headdim: 128, ctx: 4096 },
    "llama3-8b": { params: 8.03, layers: 32, hidden: 4096, qheads: 32, kvheads: 8, headdim: 128, ctx: 8192 },
    "llama3-70b": { params: 70.6, layers: 80, hidden: 8192, qheads: 64, kvheads: 8, headdim: 128, ctx: 8192 },
    "gpt3-175b": { params: 175, layers: 96, hidden: 12288, qheads: 96, kvheads: 96, headdim: 128, ctx: 2048 }
  };

  /* 每参数字节: 权重 / 梯度 / 32 位主权重 / 优化器状态; act = 激活值每个数的字节 */
  var GMC_TRAIN_MODES = {
    "mixed-adam": { name: "混合精度 + Adam", w: 2, g: 2, m: 4, o: 8, act: 2 },
    "fp32-adam": { name: "FP32 全精度 + Adam", w: 4, g: 4, m: 0, o: 8, act: 4 },
    "mixed-momentum": { name: "混合精度 + SGD 带动量", w: 2, g: 2, m: 4, o: 4, act: 2 },
    "mixed-sgd": { name: "混合精度 + 纯 SGD", w: 2, g: 2, m: 4, o: 0, act: 2 },
    "fp32-sgd": { name: "FP32 全精度 + 纯 SGD", w: 4, g: 4, m: 0, o: 0, act: 4 }
  };

  /*
   * 训练显存(单位: 字节)。
   * cfg: { params(B), mode, layers, hidden, seq, batch, recompute, zero(0-3), cards }
   * 激活值粗估: 每层 ≈ 序列长度 × batch × hidden × 17 个数(16 位时即 34 字节,
   * 参考 Megatron 的估算、假设用了 FlashAttention 不存 s×s 注意力矩阵);
   * 开重计算只存每层输入 ≈ 1 个数。
   */
  function gmcTrainBreakdown(cfg) {
    var mode = GMC_TRAIN_MODES[cfg.mode] || GMC_TRAIN_MODES["mixed-adam"];
    var P = cfg.params * 1e9;
    var n = Math.max(1, cfg.cards | 0);
    var z = cfg.zero | 0;
    var full = { weights: P * mode.w, grads: P * mode.g, master: P * mode.m, optim: P * mode.o };
    var card = {
      weights: full.weights / (z >= 3 ? n : 1),
      grads: full.grads / (z >= 2 ? n : 1),
      master: full.master / (z >= 1 ? n : 1),
      optim: full.optim / (z >= 1 ? n : 1)
    };
    var perLayerNums = cfg.recompute ? 1 : 17;
    var act = cfg.layers * cfg.seq * cfg.batch * cfg.hidden * perLayerNums * mode.act;
    var stateFull = full.weights + full.grads + full.master + full.optim;
    var stateCard = card.weights + card.grads + card.master + card.optim;
    return {
      mode: mode,
      bytesPerParam: mode.w + mode.g + mode.m + mode.o,
      full: full,
      card: card,
      act: act,
      stateFull: stateFull,
      stateCard: stateCard,
      totalCard: stateCard + act
    };
  }

  /*
   * 推理显存(单位: 字节)。
   * KV cache = 2(K 和 V) × 层数 × KV 头数 × head_dim × 长度 × batch × 字节
   */
  function gmcInferBreakdown(cfg) {
    var weights = cfg.params * 1e9 * cfg.wbytes;
    var kvPerToken = 2 * cfg.layers * cfg.kvheads * cfg.headdim * cfg.kvbytes;
    var kv = kvPerToken * cfg.ctx * cfg.batch;
    var kvNoGqa = 2 * cfg.layers * cfg.qheads * cfg.headdim * cfg.kvbytes * cfg.ctx * cfg.batch;
    var total = weights + kv;
    return {
      weights: weights,
      kvPerToken: kvPerToken,
      kv: kv,
      kvNoGqa: kvNoGqa,
      total: total,
      cards24: Math.ceil(total / 24e9),
      cards80: Math.ceil(total / 80e9)
    };
  }

  /* 1 GB 按 10^9 字节算(和显卡标称容量同口径的粗算) */
  function gmcFmt(bytes) {
    var gb = bytes / 1e9;
    if (gb >= 1000) return (gb / 1000).toFixed(2) + " TB";
    if (gb >= 100) return gb.toFixed(0) + " GB";
    if (gb >= 10) return gb.toFixed(1) + " GB";
    if (gb >= 1) return gb.toFixed(2) + " GB";
    if (bytes >= 1e6) return (bytes / 1e6).toFixed(0) + " MB";
    return (bytes / 1e3).toFixed(0) + " KB";
  }

  function gmcNum(v) {
    return String(Math.round(v * 100) / 100);
  }

  /* 横向堆叠条形图 + 24 GB / 80 GB 容量线 */
  function gmcBarsSvg(rows, legend) {
    var W = 420, L = 8, R = 72, top = 40, rowH = 56, barH = 24;
    var H = top + rows.length * rowH + 26;
    var bw = W - L - R;
    var maxV = 80e9;
    rows.forEach(function (r) { if (r.total > maxV) maxV = r.total; });
    maxV *= 1.06;
    function X(v) { return L + v / maxV * bw; }
    var s = '<svg viewBox="0 0 ' + W + " " + H + '" style="width:100%;height:auto;display:block" role="img" aria-label="显存堆叠条形图">';
    rows.forEach(function (r, i) {
      var y0 = top + i * rowH;
      s += '<text x="' + L + '" y="' + (y0 + 10) + '" fill="#eef4ff" font-size="12">' + r.label + "</text>";
      s += '<rect x="' + L + '" y="' + (y0 + 16) + '" width="' + bw + '" height="' + barH + '" rx="5" fill="rgba(255,255,255,0.05)" />';
      var acc = 0;
      r.segs.forEach(function (seg) {
        if (seg.v <= 0) return;
        var x1 = X(acc), x2 = X(acc + seg.v);
        var w = Math.max(0.8, x2 - x1);
        s += '<rect x="' + x1.toFixed(1) + '" y="' + (y0 + 16) + '" width="' + w.toFixed(1) + '" height="' + barH + '" fill="' + seg.color + '"' + (r.ghost ? ' fill-opacity="0.35"' : "") + ' stroke="#0b1222" stroke-width="1" />';
        if (w > 52 && !r.ghost) {
          s += '<text x="' + ((x1 + x2) / 2).toFixed(1) + '" y="' + (y0 + 32) + '" text-anchor="middle" fill="#04111c" font-size="11" font-weight="700">' + gmcFmt(seg.v) + "</text>";
        }
        acc += seg.v;
      });
      s += '<text x="' + (X(r.total) + 6).toFixed(1) + '" y="' + (y0 + 32) + '" fill="#eef4ff" font-size="12" font-weight="700">' + gmcFmt(r.total) + "</text>";
    });
    [{ v: 24e9, t: "24 GB 卡", c: "#ffcf72", y: 14 }, { v: 80e9, t: "80 GB 卡", c: "#ff8fa3", y: 28 }].forEach(function (cap) {
      var x = X(cap.v);
      var anchor = x + 60 > W ? "end" : "start";
      var tx = anchor === "end" ? x - 4 : x + 4;
      s += '<line x1="' + x.toFixed(1) + '" y1="' + (cap.y + 4) + '" x2="' + x.toFixed(1) + '" y2="' + (top + rows.length * rowH - 10) + '" stroke="' + cap.c + '" stroke-width="1.5" stroke-dasharray="5 4" />';
      s += '<text x="' + tx.toFixed(1) + '" y="' + cap.y + '" text-anchor="' + anchor + '" fill="' + cap.c + '" font-size="11">' + cap.t + "</text>";
    });
    var lx = L, ly = H - 8;
    legend.forEach(function (it) {
      s += '<rect x="' + lx + '" y="' + (ly - 9) + '" width="10" height="10" rx="2" fill="' + it.color + '" />';
      s += '<text x="' + (lx + 14) + '" y="' + ly + '" fill="#8499bd" font-size="11">' + it.name + "</text>";
      lx += 14 + it.name.length * 11 + 14;
    });
    s += "</svg>";
    return s;
  }

  function initGpuMemCalc(root) {
    root.innerHTML = GPU_MEM_CALC_TPL;
    var C = { w: "#6ac3ff", g: "#8ef0d1", m: "#ffcf72", o: "#ff8fa3", a: "#8b7bff", kv: "#8ef0d1" };
    var state = { tab: "train" };

    function el(name) { return root.querySelector('[data-gmc="' + name + '"]'); }
    function num(name, def) {
      var v = parseFloat(el(name).value);
      return isFinite(v) && v > 0 ? v : def;
    }
    function intv(name, def) {
      return Math.max(1, Math.round(num(name, def)));
    }
    function setText(sel, html) { root.querySelector(sel).innerHTML = html; }

    function applyPreset(key) {
      var p = GMC_PRESETS[key];
      if (!p) return;
      el("params").value = p.params;
      el("layers").value = p.layers;
      el("hidden").value = p.hidden;
      el("qheads").value = p.qheads;
      el("kvheads").value = p.kvheads;
      el("headdim").value = p.headdim;
      el("ctxexp").value = Math.round(Math.log(p.ctx) / Math.LN2);
      el("seq").value = String(Math.min(p.ctx, 32768));
    }

    function renderTrain() {
      var cfg = {
        params: num("params", 6.74),
        mode: el("mode").value,
        layers: intv("layers", 32),
        hidden: intv("hidden", 4096),
        seq: parseInt(el("seq").value, 10) || 4096,
        batch: parseInt(el("tbatch").value, 10) || 1,
        recompute: el("recompute").checked,
        zero: parseInt(el("zero").value, 10) || 0,
        cards: parseInt(el("cards").value, 10) || 1
      };
      setText('[data-gmc-read="tbatch"]', cfg.batch);
      setText('[data-gmc-read="cards"]', cfg.cards);
      var r = gmcTrainBreakdown(cfg);
      var md = r.mode;
      var sharded = cfg.cards > 1 && cfg.zero > 0;
      var rows = [{
        label: "一张卡装下全部(不切分)",
        total: r.stateFull + r.act,
        segs: [
          { v: r.full.weights, color: C.w }, { v: r.full.grads, color: C.g },
          { v: r.full.master, color: C.m }, { v: r.full.optim, color: C.o }, { v: r.act, color: C.a }
        ]
      }];
      if (sharded) {
        rows.push({
          label: "ZeRO-" + cfg.zero + " 切到 " + cfg.cards + " 卡后:每张卡",
          total: r.totalCard,
          segs: [
            { v: r.card.weights, color: C.w }, { v: r.card.grads, color: C.g },
            { v: r.card.master, color: C.m }, { v: r.card.optim, color: C.o }, { v: r.act, color: C.a }
          ]
        });
      }
      setText("[data-gmc-title]", "训练:" + md.name + ",每参数 " + r.bytesPerParam + " 字节");
      setText("[data-gmc-chart]", gmcBarsSvg(rows, [
        { name: "权重", color: C.w }, { name: "梯度", color: C.g }, { name: "主权重", color: C.m },
        { name: "优化器状态", color: C.o }, { name: "激活(粗估)", color: C.a }
      ]));
      setText("[data-gmc-formula]",
        "模型状态 = 参数量 × 每参数字节 = " + gmcNum(cfg.params) + "B × (权重 " + md.w + " + 梯度 " + md.g +
        " + 主权重 " + md.m + " + 优化器状态 " + md.o + ") = " + gmcNum(cfg.params) + "B × <strong>" + r.bytesPerParam +
        " 字节</strong> = <strong>" + gmcFmt(r.stateFull) + "</strong>。" +
        (cfg.mode === "mixed-adam" ? "对比 FP32 + Adam 同样是 16 字节:混合精度并不让这部分减半。" : ""));
      setText("[data-gmc-extra]",
        "激活值<strong>粗估</strong> ≈ 层数 " + cfg.layers + " × 序列 " + cfg.seq + " × batch " + cfg.batch + " × hidden " + cfg.hidden +
        " × " + (cfg.recompute ? "1" : "17") + " 个数 × " + md.act + " 字节 = <strong>" + gmcFmt(r.act) + "</strong>" +
        (cfg.recompute ? "(开了重计算,只存每层输入)" : "(假设用了 FlashAttention、不重计算)") +
        "。它和 batch、序列长度、层数、是否重计算强相关,只当量级参考。");
      var verdict;
      if (cfg.cards > 1 && cfg.zero === 0) {
        verdict = "数据并行 " + cfg.cards + " 卡但不切分:每张卡仍各存一份完整模型状态,显存一点没省(省的是时间)。";
      } else if (sharded) {
        verdict = "ZeRO-" + cfg.zero + " 把" + (cfg.zero >= 3 ? "权重、梯度、" : cfg.zero >= 2 ? "梯度、" : "") +
          (md.m > 0 ? "主权重和" : "") + "优化器状态平均切给 " + cfg.cards + " 张卡:每卡模型状态 " + gmcFmt(r.stateCard) +
          ",加上自己那份激活共 <strong>" + gmcFmt(r.totalCard) + "</strong>(激活不会因 ZeRO 变少)。";
      } else {
        verdict = "单卡合计 <strong>" + gmcFmt(r.totalCard) + "</strong>。";
      }
      var fit24 = r.totalCard <= 24e9, fit80 = r.totalCard <= 80e9;
      verdict += fit24 ? " 一张 24 GB 卡就装得下。" : fit80 ? " 24 GB 卡装不下,80 GB 卡可以。" : " 连 80 GB 卡都装不下。";
      if (!fit80) {
        verdict += "光模型状态就要 " + gmcFmt(r.stateFull) + ",即使用 ZeRO-3 完全平均切开,也至少要 <strong>" +
          Math.ceil(r.stateFull / 80e9) + " 张 80 GB 卡</strong>(还没算激活)。";
      }
      setText("[data-gmc-verdict]", verdict);
      setText("[data-gmc-note]", "示意粗算:1 GB 按 10<sup>9</sup> 字节;未计入 CUDA 上下文、通信缓冲、显存碎片等开销,实际要再留余量。");
    }

    function renderInfer() {
      var ctx = Math.pow(2, parseInt(el("ctxexp").value, 10) || 12);
      var cfg = {
        params: num("params", 6.74),
        wbytes: parseFloat(el("wprec").value) || 2,
        kvbytes: parseFloat(el("kvprec").value) || 2,
        layers: intv("layers", 32),
        qheads: intv("qheads", 32),
        kvheads: intv("kvheads", 32),
        headdim: intv("headdim", 128),
        ctx: ctx,
        batch: parseInt(el("ibatch").value, 10) || 1
      };
      setText('[data-gmc-read="ctxexp"]', ctx + (ctx >= 1024 ? "(" + (ctx / 1024) + "K)" : ""));
      setText('[data-gmc-read="ibatch"]', cfg.batch);
      var r = gmcInferBreakdown(cfg);
      var wName = cfg.wbytes === 2 ? "FP16" : cfg.wbytes === 1 ? "INT8" : "INT4";
      var rows = [{ label: "当前配置", total: r.total, segs: [{ v: r.weights, color: C.w }, { v: r.kv, color: C.kv }] }];
      var gqa = cfg.kvheads < cfg.qheads;
      if (gqa) {
        rows.push({ label: "对照:不用 GQA(KV 头数 = 注意力头数 " + cfg.qheads + ")", total: r.weights + r.kvNoGqa, ghost: true,
          segs: [{ v: r.weights, color: C.w }, { v: r.kvNoGqa, color: C.kv }] });
      }
      setText("[data-gmc-title]", "推理:" + wName + " 权重 + KV cache");
      setText("[data-gmc-chart]", gmcBarsSvg(rows, [{ name: "权重", color: C.w }, { name: "KV cache", color: C.kv }]));
      setText("[data-gmc-formula]",
        "权重 = " + gmcNum(cfg.params) + "B × " + cfg.wbytes + " 字节 = <strong>" + gmcFmt(r.weights) + "</strong>;" +
        "KV cache = 2(K 和 V)× 层数 " + cfg.layers + " × KV 头数 " + cfg.kvheads + " × head_dim " + cfg.headdim +
        " × 长度 " + cfg.ctx + " × batch " + cfg.batch + " × " + cfg.kvbytes + " 字节 = <strong>" + gmcFmt(r.kv) + "</strong>" +
        "(每个 token 约 " + gmcFmt(r.kvPerToken) + ")。");
      setText("[data-gmc-extra]", gqa
        ? "这里用了 GQA:" + cfg.qheads + " 个注意力头共享 " + cfg.kvheads + " 组 K/V。要是每个头各存一份,KV cache 会是 " +
          gmcFmt(r.kvNoGqa) + ",是现在的 " + gmcNum(cfg.qheads / cfg.kvheads) + " 倍。"
        : "KV 头数 = 注意力头数(没用 GQA),每个头都各存一份 K/V。把 KV 头数改小(如 8)看看 KV cache 怎么缩。");
      setText("[data-gmc-verdict]",
        "合计 <strong>" + gmcFmt(r.total) + "</strong>:按标称容量粗算,需要 <strong>" + r.cards24 + " 张 24 GB 卡</strong>,或 <strong>" +
        r.cards80 + " 张 80 GB 卡</strong>。" +
        (r.kv > r.weights ? " 注意:KV cache 已经比权重本身还大了——长上下文、高并发吃的主要是它。" : ""));
      setText("[data-gmc-note]", "示意粗算:1 GB 按 10<sup>9</sup> 字节;未计入激活、CUDA 上下文、框架预留和多卡切分的额外开销,实际通常要再留 10–20% 余量。");
    }

    function render() {
      root.querySelectorAll("[data-gmc-tab]").forEach(function (btn) {
        var active = btn.getAttribute("data-gmc-tab") === state.tab;
        btn.className = "button " + (active ? "button--primary" : "button--ghost");
      });
      root.querySelector('[data-gmc-panel="train"]').style.display = state.tab === "train" ? "grid" : "none";
      root.querySelector('[data-gmc-panel="infer"]').style.display = state.tab === "infer" ? "grid" : "none";
      if (state.tab === "train") renderTrain(); else renderInfer();
    }

    root.querySelectorAll("[data-gmc-tab]").forEach(function (btn) {
      btn.addEventListener("click", function () { state.tab = btn.getAttribute("data-gmc-tab"); render(); });
    });
    el("preset").addEventListener("change", function () { applyPreset(this.value); render(); });
    ["params", "layers", "hidden", "qheads", "kvheads", "headdim"].forEach(function (name) {
      el(name).addEventListener("input", function () { el("preset").value = "custom"; render(); });
    });
    ["mode", "seq", "zero", "wprec", "kvprec", "recompute"].forEach(function (name) {
      el(name).addEventListener("change", render);
    });
    ["tbatch", "cards", "ctxexp", "ibatch"].forEach(function (name) {
      el(name).addEventListener("input", render);
    });

    applyPreset("llama2-7b");
    render();
  }

  /* ===================== 自动挂载 ===================== */
  var INITS = {
    neuron: initNeuron,
    propagation: initPropagation,
    attention: initAttention,
    multihead: initMultihead,
    "real-attention": initRealAttention,
    "activation-curve": initActivationCurve,
    "gradient-descent": initGradientDescent,
    "optimizer-race": initOptimizerRace,
    "corpus-clean": initCorpusClean,
    "mnist-demo": initMnistDemo,
    "tictactoe-demo": initTictactoeDemo,
    "sanguo-mini-lm": initSanguoMiniLm,
    "alphazero-gomoku": initAlphaZeroGomoku,
    "grokking-demo": initGrokkingDemo,
    "depth-folding-demo": initDepthFoldingDemo,
    "relu-arithmetic-demo": initReluArithmeticDemo,
    "kmeans-demo": initKmeansDemo,
    "pca-demo": initPcaDemo,
    "decision-tree-demo": initDecisionTreeDemo,
    "gradient-flow": initGradientFlow,
    "regularization-fit": initRegularizationFit,
    "metric-threshold": initMetricThreshold,
    "positional-encoding": initPositionalEncoding,
    "sampling-decode": initSamplingDecode,
    "gpu-memory-calc": initGpuMemCalc
  };

  function mountAll() {
    if (USE_CN_MODELS) {
      document.querySelectorAll('img[src^="https://azgomoku.011203.xyz/"]').forEach(function (img) {
        img.src = img.src.replace("https://azgomoku.011203.xyz", AZ_MODEL_BASE);
      });
    }
    document.querySelectorAll("[data-lab]").forEach(function (root) {
      var type = root.getAttribute("data-lab");
      if (INITS[type] && !root.dataset.labMounted) {
        root.dataset.labMounted = "1";
        INITS[type](root);
        // a11y: 给动态生成的表单控件补一个 name, 消除“缺少 id/name”告警
        root.querySelectorAll("input, select, textarea").forEach(function (el, i) {
          if (!el.name && !el.id) el.name = type + "-field-" + i;
        });
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountAll);
  } else {
    mountAll();
  }
})();
