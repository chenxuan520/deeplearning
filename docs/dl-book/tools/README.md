# 电子书维护脚本 (`docs/dl-book/tools/`)

改章节 HTML 后，可在 **`docs/dl-book/` 目录下**运行这些脚本。除 PDF 导出工具外，其余 Python 脚本仅依赖标准库。

```bash
cd docs/dl-book
```

## 脚本一览

| 脚本 | 作用 | CI |
|------|------|-----|
| `check_anchors.py` | 跨章/跨节 `#锚点` 是否指向存在的 h2/h3 | ✅ [dl-book-check.yml](../../../.github/workflows/dl-book-check.yml) |
| `check_structure.py` | HTML 标签配平 + 每章 h2 主编号是否连续 | ✅ 同上 |
| `count_chars.py` | 统计全书汉字与篇幅（本地自查用） | — |
| `build_demo_assets.sh` | 发布前生成 MNIST 演示 JSON，随 Pages artifact 发布但不进 git | ✅ [dl-book-pages.yml](../../../.github/workflows/dl-book-pages.yml) |
| `export_pdf.py` | 用 Playwright 导出浅色整书 PDF（不包含交互实验） | ✅ [release.yml](../../../.github/workflows/release.yml) |

---

## `check_anchors.py`

章节里大量 `<a href="chapter-xx.html#锚点">`；锚点 id 由 `assets/book.js` 的 `slugify()` **运行时**按 h2/h3 标题生成，改标题后引用容易失效。

```bash
python3 tools/check_anchors.py
```

- 全部有效 → 退出码 `0`
- 存在失效链接 → 打印清单，退出码 `1`

**注意：** 脚本里的 slugify 规则必须与 `assets/book.js` 一致，否则会误报。

---

## `check_structure.py`

```bash
python3 tools/check_structure.py
```

检查：

1. HTML 标签是否成对闭合（基于栈，忽略空元素 / 常见 SVG 标签）
2. 每章形如 `1. xxx` 的 **h2 主编号**是否 1、2、3… 连续（「小结」「动手与思考」等无编号 h2 不计）

任一不通过 → 退出码 `1`。

---

## `count_chars.py`

去掉 HTML 标签、`script`、`style`、注释后统计正文规模：

```bash
python3 tools/count_chars.py              # 汇总
python3 tools/count_chars.py -v           # 按文件明细
python3 tools/count_chars.py --pages 400  # 按 400 汉字/页估页数
python3 tools/count_chars.py --json       # JSON 输出
```

默认扫描 `docs/dl-book/*.html`（各章 + `index.html` + `glossary.html`）。

---

## `build_demo_assets.sh`

```bash
tools/build_demo_assets.sh
```

这个脚本按发布产物方式生成：

```text
docs/dl-book/assets/demos/mnist/model.json
```

`assets/demos/` 已在仓库根 `.gitignore` 中忽略。MNIST JSON 不提交进 git，只在 GitHub Actions 的 `dl-book-pages.yml` 中生成，然后随 `docs/dl-book` 作为 Pages artifact 上传。MNIST 模型文件会通过 Actions cache 复用，cache miss 时脚本会下载/回退模型快照再导出 JSON。

第 25 章 AlphaZero 五子棋模型独立存放在 `deeplearning-model/models/alphazero-gomoku`，由 Cloudflare 静态资产托管；书页 JavaScript 下载约 770KB 的 C++ `.net` 权重，在浏览器内完成 Policy-Value ResNet 前向和 PUCT MCTS，不需要 CI 重新训练或生成模型资产。
发布脚本仍会检查外部 `model.json`、权重长度/SHA-256、浏览器引擎和训练曲线 PNG；任一资源不可用时 Pages 部署直接失败，避免发布一个打不开的主实验台。

---

## `export_pdf.py`

安装导出依赖：

```bash
python3 -m pip install -r tools/requirements-pdf.txt
python3 -m playwright install chromium
```

导出：

```bash
python3 tools/export_pdf.py
python3 tools/export_pdf.py --output /tmp/deeplearning-book.pdf
```

脚本通过 Playwright 逐章渲染，再用 `pypdf` 合并并添加章节书签。成品是浅色 A4 PDF，包含第 0–29 章、术语表和关于页面，保留正文、公式、表格、代码和静态示意图，并移除所有 `data-lab` 交互实验及其说明图块。默认输出到 `docs/dl-book/build/deeplearning-book.pdf`。

CI 会通过 `DL_BOOK_PDF_FONT` 指定系统已安装的普通 TTF 中文字体，避免 Linux Chromium 把大量汉字重复转成 Type 3 字形。这个变量本地可不设置。

推送 `v*` tag 后，`.github/workflows/release.yml` 会自动生成 `from-neuron-to-large-models.pdf`，并与各平台二进制一起上传到 GitHub Release。

---

## 改书后建议顺序

1. 本地改 HTML
2. `python3 tools/check_structure.py`
3. `python3 tools/check_anchors.py`
4. （可选）`python3 tools/count_chars.py -v` 看篇幅变化
5. 推送到 `github` 远程以更新 GitHub Pages（见仓库根 `README.md`）

---

## 自动维护“最后内容更新”时间与全书字数（可选）

仓库提供 `.githooks/pre-commit`：提交暂存区里包含电子书 HTML 或 `assets/` 阅读体验资源时，它会把 `about.html` 中的“最后内容更新”自动改为提交时的完整北京时间，并调用 `tools/count_chars.py --json` 自动刷新 `data-book-word-count` 全书字数统计，然后一并暂存；`tools/` 下的维护脚本改动不会触发。

每个本地 clone 需执行一次：

```bash
git config --local core.hooksPath .githooks
```

这是本地辅助机制；使用 `git commit --no-verify` 或在网页端直接提交会绕过它。
