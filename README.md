<div align="center">

<img src="./assets/logo.svg" width="112" height="112" alt="MinerU HyperExtract Logo" />

# MinerU HyperExtract

**面向科研文献与复杂 PDF 的高并发全链路精准提取引擎**

*Zero-Error One-Shot Prep · Decoupled Cloud/Local Dual-Pool Parallelism · 500-DPI PDF-Native Figure Engine · Publication Markdown Quality Gate*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyMuPDF](https://img.shields.io/badge/Engine-PyMuPDF%20%2B%20Poppler-059669)](#-双池解耦并行架构)
[![DPI](https://img.shields.io/badge/Figures-500%20DPI%20Publication--Grade-2563EB)](#-实测效果对比raw-mineru-vs-mineru-hyperextract)
[![Tests](https://img.shields.io/badge/Tests-51%2F51%20Passing-16A34A)](#-快速开始与安装)
[![License](https://img.shields.io/badge/License-MIT-slate)](./LICENSE)

[核心对比](#-为什么选择-mineru-hyperextract) · [实测对比截图](#-实测效果对比raw-mineru-vs-mineru-hyperextract) · [Markdown 精准修复](#-学术-markdown-深度准确性保障图号不乱--符号表精准--不漏字母) · [多出版社适配](#-主流学术出版社版面全适配) · [最终交付物](#-最终交付物一览开箱即用零冗余文件) · [双池并行架构](#-双池解耦并行架构) · [顶刊实测基准](#-13-篇顶刊文献实测基准) · [快速开始](#-快速开始与安装)

</div>

---

**MinerU HyperExtract** 是基于 [`mineru-open-api`](https://github.com/opendatalab/MinerU-Ecosystem/tree/main/cli) 构建的高阶学术文献提取与 AI Agent Skill。它解决了原生云端提取在**网络代理拦截、前置准备报错、子图切碎漏图、公式/符号表损坏以及多篇串行低效**上的全部痛点——直接从源 PDF 几何层与像素渲染层以 **500 DPI** 重建完整复合插图，并与云端解析**双池并行流水线**无缝融合，**最终为每篇文献一次性干净交付“精修学术 Markdown + 500-DPI 独立插图集 + 表格内嵌缩略图保真目录（`table_images/`）+ 真矢量/HiDPI 全局图表总览卡”，并通过全部门禁审计后自动清理一切中间垃圾文件。**

---

## ⚡ 为什么选择 MinerU HyperExtract

| 能力维度 | 原始 MinerU (`mineru-open-api`) | MinerU HyperExtract |
| :--- | :--- | :--- |
| **前置准备与网络抗性** | 需手动处理本机代理环境变量、PowerShell 包装延迟与参数引号；CDN 偶发 `TLS EOF` 直接失败 | **原生二进制直连 + 零配置一次性通过**：跳过 npm/PS1 包装，毫秒级读取本地鉴权，自动剥离代理、智能判定中英文与扫描件 OCR，触发 `TLS EOF` 时由 Python 自动直连抢救结果 ZIP |
| **复杂学术插图提取** | 直接依赖 VLM `images/`：频繁**切碎多子图**、**漏掉矢量/网格图**、将彩色信息图误判为残缺 HTML `<table>` | **源 PDF 几何+视觉渲染 500 DPI 精准裁图**：合并混排光栅/矢量多子图（16 宫格/6 面板一图不落），跨页 `(continued)` 续图按页独立编号，支持视觉信息图从源 PDF 完整抢救 |
| **全局图表总览交付物** | ❌ 无此功能（只有散落命名混乱的 hash 小图） | **独占生成 `figures_overview.pdf`（真矢量）+ `figures_overview.jpg`（2× HiDPI）**：自动提取去噪后的论文标题、作者、单位、期刊、页码标签与 LaTeX 数学上下标题注 |
| **Markdown 学术质检** | 残留孤立 `(a)(b)` / `(1)–(16)` 标签、断行连字符、扁平 `Nomenclature`、脱落 `(N)` 公式编号 | **全自动落位审计 + 文本语义修复**：逐图核对图注顺序、单行/跨页符号表重建、前置公式 `\tag{N}` 自动回贴、漏识宽公式自动切图补救（`missing_eq_*.png`）、零剩余碎片自动清理 |
| **多篇文献并发吞吐** | 仅 `extract` 有网络并发，本地无并行协同，无自动双阶段重叠 | **云端 I/O 池 + 本地 CPU 进程池双池解耦流式调度**：项目模式 `figures`/`finalize` 多进程并行；`run` 模式自动动态配比内外层线程，13 篇批量本地提速 **2.4×**，3 篇端到端耗时压低至 **34.24s** |

---

## 📸 实测效果对比（Raw MinerU vs. MinerU HyperExtract）

以下对比全部来自 **13 篇真实学术期刊 PDF**（涵盖 *Applied Thermal Engineering*、*Physics of Fluids*、*Chemical Engineering Science*、*Journal of Fluid Mechanics*、*Advanced Science* 等）的同源输入对比：

- 原始 MinerU 共切出 **641 个碎片图像文件**（含大量半截子图、散落图例与空白框），且 13 篇中有 **3 篇无法直接通过严格学术排版审计**；
- **MinerU HyperExtract** 精准重建出全部 **197 张完整 500-DPI 学术大图**（`0` 张漏提、`13/13` 落位审计全部通过）。

### 1. 混合光栅 + 矢量多面板图完整重组（*Chem. Eng. Sci.* 2021）

原始 MinerU 将 Figure 8 暴力拆成 **6 张低分辨率碎片图**（`354×348px` ~ `562×457px`）和 6 行孤立的 `(a)`–`(f)` 文本；**MinerU HyperExtract** 通过“上方光栅面板自动吸附 + 无警告视觉边界对齐”，一步还原出 **`3065 × 3407 px` @ 500 DPI** 的完整六子图：

![Multi-Panel Reconstruction Comparison](./assets/compare_multipanel_clarke.png)

### 2. 16 宫格超密集流场切片防丢失（*Appl. Therm. Eng.* 2025）

原始 MinerU 仅提取出 11 张带编号裁切残缺的小图（`184–235px`），**直接丢失 5 个子图面板**，且正文夹杂 `(6)(9)(7)(13)(10)` 错序文本；**MinerU HyperExtract** 一次性完整保留全部 `(1)–(16)` 截面，并自动清零正文冗余子图标签：

![16-Panel Subfigure Grid Comparison](./assets/compare_16panel_huang.png)

### 3. 被误分类为 HTML 表格的信息图抢救（*Appl. Therm. Eng.* 2026）

原始 MinerU 将带有 3D TPMS CAD 结构图、冷热流体箭头和彩色排名色块的 Figure 12 强行转写为纯 HTML `<table>`，视觉信息 **100% 丢失（0 张图片）**；**MinerU HyperExtract** 基于源 PDF 文本层图注与 `placementAudit` 验证机制，以 **`2852 × 3448 px` @ 500 DPI** 完整重现信息图并清理残缺 HTML：

![Misclassified Infographic Recovery](./assets/compare_misclassified_tang.png)

### 4. Markdown 精准修复、符号表重建与图号保序（*Brambati* · *Liang* · *Zhang* · *Tang* · *Zhong*）

原始 MinerU 常将 `Nomenclature` 挤成损坏的一整行、把跨行词撕裂成 `alu minum`/`speci mens`、漏识标题或图注导致图号缺失/乱序；**MinerU HyperExtract** 基于源 PDF 文本坐标双向校对，自动重构 `Nomenclature` 表格与损坏希腊符号、消除断词与漏字、保序匹配全篇与跨页续图：

![Markdown Accuracy, Nomenclature Recovery & Figure Order Comparison](./assets/compare_markdown_quality.png)

### 5. 独占交付物：真矢量 + 2× HiDPI 全局图表总览卡

每处理一篇文献，均自动产出一份可直接审阅/打印的 `figures_overview.pdf` 与 `figures_overview.jpg`（含论文标题、去噪作者/单位/期刊横幅、页码徽章与富文本 LaTeX 数学公式题注渲染）：

![Exclusive Figures Overview Deliverable](./assets/overview_showcase.jpg)

---

## 🧠 学术 Markdown 深度准确性保障（图号不乱 · 符号表精准 · 不漏字母）

区别于传统解析只追求“能转出 `.md`”，**MinerU HyperExtract** 内置两套独立门禁引擎——[markdown_rewrite.py](./scripts/mineru_fig/markdown_rewrite.py) 与 [markdown_clean.py](./scripts/mineru_fig/markdown_clean.py)，以**源 PDF 文本与几何坐标作为真值基准**，系统修复云端 VLM 提取的各类隐蔽错误：

### 1. 严格图号保序、永不串号或乱序
- **主图注硬边界 & 拆行引用防护**：正文段落中被超链接打断的引用（如换行后出现的 `Fig. 7`）不会劫持真实图注；各图严格锁定自身位置与顺序。
- **跨页续图按页独立队列编号**：支持 `Fig. 7 (Continued.)`、`Fig. 6 Continued` 等跨 2–3 页甚至更多页的续图按实际页序独立拆分映射（`-p12.png` → `-cont-p13.png` → `-cont2-p14.png`），绝不覆盖或少提。
- **OCR 错别标点与 VLM 漏注自愈**：兼容 OCR 将句点误识为逗号的 `Fig, 12` 标题；遇到 VLM 漏识别图注但页内存在图片块时（如 *Zhang 2026* Fig. 2）或无前缀图注时（如 *Wiley* 无 `Figure` 前缀图注），自动按页精准归因并补全图注与图片。
- **`placementAudit` 强制门禁验收**：每篇提取完成后严格核验 `unplacedLabels == []`、`duplicateLabels == []`、`misplacedLabels == []`、`residualRawImages == 0`、`orphanSubpanelLines == 0`、`residualChartLegendLines == 0`，全部归零才允许清理中间文件并返回 `rc = 0`。

### 2. `Nomenclature`（符号表）精准识别与重构
- **全格式坐标重建**：无论原文是规范分栏、**被 MinerU 压扁成单一长行的 `Nomenclature G ...`**（如 *Brambati 2024*），还是纯文本/中文物理量符号列表，均可回溯源 PDF 的 `(x, y)` 文本框几何，自动还原为结构清晰的 `## Nomenclature` Markdown 表格。
- **损坏希腊字母从源 PDF 挽救**：当云端 OCR 把特殊字体希腊符号误识为 `G ` 或错字母（如实测中将 `G ` 精确还原为 `λ`、将 `$\pi$` 还原为 `Π`），引擎直接对照源 PDF 字形编码修复；13 篇文献实测累计高精度重构 **38 条**符号表条目。

### 3. 不漏字母、不断词、不丢上下标与公式标号
- **PDF 核验 + 词典护栏断行修复**：精准拼接跨行或排版撕裂产生的词内空格与多余连字符（13 篇实测无误伤修复 **96 处**，如 `alu minum` → `aluminum`、`de gree` → `degree`、`heat trans fer` → `heat transfer`、`speci mens` → `specimens`、`geometri cally` → `geometrically`、`arti ficial` → `artificial`），同时完整保护合法英文复合连字符词。
- **截断章节标题与文字漏失校验**：对比源 PDF 标题行自动补齐 VLM 偶发吞掉的首/尾字母（`repairedHeadings`），并修复数值区间被吞掉的破折号（如 `42549 42560` → `42549–42560`）。
- **表格净化与图内嵌表保护**：自动将普通 HTML `<table>` 转为洁净的 GFM Markdown 表格（13 篇实测安全转换 **37 张**），面对含复杂 LaTeX 宏（`\overline` 等）或复杂合并单元格表格自动启用防破坏保留机制；若表内嵌入 `<img>` 缩略图，自动无损迁移至 `figure_crops/table_images/`。
- **表格单位上标 & 化学/工程下标保护**：修复 `m^2`、`W/(m^2·K)`、`kg/m^3` 等表格单位上标、孤立下标以及 Symbol 字体 PUA 私用区乱码（`\ue923`、`\uf02d` 等），并通过 `suspectedDroppedSubscripts` 提示潜在漏下标风险。
- **公式标号与缺图兜底**：保护多行 `\begin{align}` 各行独立 `\tag{N}`；将脱落成孤立行 `(5)`/`(22)` 且紧邻前置 `$$...$$` 的公式编号自动回贴为 `\tag{N}`；若遇到云端 VLM 整行漏识宽公式，**自动以高 DPI 从源 PDF 切出 `missing_eq_<N>_p<P>.png`**，不丢失任何关键公式推导。

---

## 🏛️ 主流学术出版社版面全适配

经过多轮跨学科、多期刊真实顶刊 PDF 回归打磨，**MinerU HyperExtract** 已原生兼容并测试覆盖以下主流出版社与排版规范：

| 出版社 / 期刊体系 | 已实测代表期刊 | 核心版面难点与专属适配能力 |
| :--- | :--- | :--- |
| **Elsevier / ScienceDirect** | *Appl. Therm. Eng.*, *Int. J. Heat Mass Transf.*, *Chem. Eng. Sci.* | 双栏紧邻互防串栏、光栅照片与矢量曲线混排自动合并、OCR `Fig, N` 兼容、单行/多栏 Nomenclature 重构 |
| **AIP Publishing** | *Physics of Fluids*, *Appl. Phys. Lett.* | 侧边或 <strong>悬挂缩进（hanging-indent）</strong> 多行图注防截断、3 页以上 `FIG. N (Continued.)` 按页独立拆分、VLM 漏图注页级回补 |
| **ASME** | *J. Therm. Sci. Eng. Appl.* | 自动过滤页面右侧旋转竖排长水印（防止污染邻近公式与图注）、超长合字 `fl` 干扰下的图注字高鲁棒中位数判定 |
| **Springer / Nature / Cell Press** | *J. Therm. Sci.*, *Nature*, *Neuron* | 原生支持 **Extended Data / Supplementary / Appendix Figure** 独立命名空间、侧边栏图注窗口、16 项及以上编号图示键防误判 |
| **Wiley** | *Advanced Science* | 支持 `FIGURE 1` 全大写无标点图注、**无前缀图注**自动识别还原与多栏图文对齐 |
| **Cambridge University Press** | *J. Fluid Mech.* | 极密公式符号表/图注内自定义字体空缺容错、双栏宽表与高密度多子图边界精准锁死 |
| **MDPI** | *Energies* 等 | **页边行数（line numbers）与期刊角标/水印徽标**自动屏蔽剥离，杜绝文字框被误判为图元或裁入正文 |
| **IEEE & 中文期刊 / 学位论文** | IEEE / CNKI 中文核心期刊 | 全大写 `FIGURE N` 与中文 `图 1` / 中文标点/中文符号表全面兼容；预检自动判别中英文（`en`/`ch`）与扫描件强制 `--ocr` |

---

## ⚙️ 双池解耦并行架构

MinerU HyperExtract 针对 **无项目一体化模式 (`run`)** 与 **项目分步沙盒安全模式 (`cloud || figures -> finalize`)** 均实现了原生多文档并行流水线：

```mermaid
flowchart LR
    In["多篇 PDF / 目录输入"] --> Pre["并行 Preflight 自检<br/>(ThreadPool: 语言 / OCR / 依赖 / 权限)"]
    Pre --> CloudPool["☁️ Cloud I/O Pool<br/>ThreadPoolExecutor (--concurrency 4)<br/>代理自动剥离 · TLS EOF 直连抢救"]
    Pre --> LocalPool["⚡ Local CPU Pool<br/>ProcessPoolExecutor (--local-concurrency auto ≤4)<br/>内层动态限流 (local × inner ≤ 12)"]
    CloudPool -->|"云端 MD/JSON 完成"| Coord{"queue.Queue<br/>无锁流式协调器"}
    LocalPool -->|"500-DPI figures 完成"| Coord
    Coord -->|"双方就绪 · 失败自动取消空耗裁图"| Fin["🧩 并行 Finalize<br/>标题回补 · MD 重写清洗 · Vector 总览 · 门禁清理"]
    Fin --> Out["✅ 洁净产出<br/>*.md + figure_crops/*.png + overview"]
```

- **彻底告别嵌套线程超配**：多篇并发处理时通过 `_inner_workers_for_batch` 自动动态收敛单篇内部渲染线程预算，兼顾满核吞吐与 Windows 内存稳定；单篇任务仍独享最高 6 线程加速。
- **结构级零死锁**：流式协调采用单消费线程 + `queue.Queue`，避免回调中取消 future 导致的锁重入死锁。
- **跨进程题注全保真**：即使在项目模式下先运行 `figures`、后续分步多进程运行 `finalize`，也能自动从源 PDF 文本层回补云端 VLM 漏识别的图注。

---

## 📊 13 篇顶刊文献实测基准

### 1. 全量 13 篇批量测试对比（本地项目模式多进程并行）

在 13 篇 TPMS 传热与流体力学领域最新英文顶刊论文集上开展双轮对比实测：

| 评测方案 | 通过率 | 提取总图数 | 本地裁图 + 回写总耗时 | 典型已解决疑难问题 |
| :--- | :---: | :---: | :---: | :--- |
| **改造前基线（串行逻辑 + 旧启发式）** | 10 / 13 (`3 篇失败`) | 187 | `81.4s` | `Fig, 12` OCR 逗号未放置、`(Continued.)` 跨 3 页折叠漏图、1–16 编号键误判 `misplaced`、单行 `Nomenclature` 未重建 |
| **MinerU HyperExtract（多进程并行版）** | **13 / 13 (`100%`)** | **197 (+10 张续图)** | **`30.39s`** (`31.07s` 命令总壁钟时间) | **`figures` `12.89s` + `finalize` `17.5s`（提速 2.4×）**；全部 197 图完整、13/13 `placementAudit.ok == true` |

### 2. 实时端到端 3 篇并行流式 `run` 实测

单条命令 `mineru_pipeline.py run` 同时提交 `Dixit (2022)` + `Hajialibabaei (2025)` + `Hopman (2026)` 至 MinerU 云端并并行执行本地裁图、清洗与总览生成：

| 文献 | 图数 / 目标 | 云端解析耗时 | 本地 Finalize | 单篇总耗时 | 审计 & 清理状态 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| *Dixit et al., Appl. Therm. Eng. 2022* | `7 / 7` | `29.23s` | `2.32s` | `31.59s` | `ok` · `pa=True` · 中间件已清理 |
| *Hajialibabaei et al., Energies 2025* | `14 / 14` | `28.91s` | `3.05s` | `32.01s` | `ok` · `pa=True` · 中间件已清理 |
| *Hopman et al., Appl. Phys. Lett. 2026* | `5 / 5` | `18.50s` | `1.50s` | `20.07s` | `ok` · `pa=True` · 中间件已清理 |
| **端到端批量命令合计** | **26 / 26** | 串行云端需 `76.64s` | — | **实际总耗时 `34.24s`** | **`cloudConcurrency=3`, `localConcurrency=3`, `rc=0`** |

---

## 🚀 快速开始与安装

### 1. 环境依赖

```powershell
# 1) 安装官方 MinerU CLI 并完成鉴权（免登录模式可跳过 auth，限 ≤10MB 且 ≤20页）
npm install -g mineru-open-api
mineru-open-api auth

# 2) 安装 Python 高速几何与图像处理依赖（Python 3.10+）
pip install pymupdf pillow numpy scipy
```

### 2. 作为 AI Agent Skill 安装

将本仓库克隆至你的 Agent 全局或工作区技能目录（例如 `~/.gemini/config/skills/` 或 `.agent/skills/`）：

```bash
git clone https://github.com/1358361259/MinerU-HyperExtract.git
```

### 3. 常用命令速查（Windows 请使用 `python -B`）

```powershell
# 【方式 A · 一体化全自动】单篇或整个文件夹双池并发提取 + 裁图 + 清洗 + 总览
python -B scripts/mineru_pipeline.py run "./papers/" -o "./parsed_out" --concurrency 4

# 【方式 B · 沙盒安全拆分（项目模式）】步骤 1 并行启动云端与本地裁图，步骤 2 合并收尾
python -B scripts/mineru_pipeline.py cloud "./papers/" -o "./parsed_out" --concurrency 4
python -B scripts/mineru_pipeline.py figures "./papers/" -o "./parsed_out" --local-concurrency 4
python -B scripts/mineru_pipeline.py finalize "./papers/" -o "./parsed_out" --local-concurrency 4

# 【方式 C · 纯本地精准提取原 PDF 插图与总览卡】（不上传任何数据到云端）
python -B scripts/mineru_pipeline.py figures "./paper.pdf" -o "./fig_only" --with-overview

# 【方式 D · 批量网页转 Markdown】
python -B scripts/mineru_pipeline.py crawl "https://example.com/a" "https://example.com/b" --concurrency 4

# 运行完整回归测试套件（51 项测试）
python -B scripts/test_extract_pdf_figures.py
python -B scripts/test_mineru_pipeline.py
```

---

## 📦 最终交付物一览（开箱即用，零冗余文件）

运行完成后，**MinerU HyperExtract** 为每篇文献精准交付以下 **4 类可直接使用的核心成果**（仅当 `missingCount == 0` 且 `placementAudit.ok == true` 时自动清理冗余 `images/` 与 `<stem>.json`；若遇云端漏识的极宽公式，会额外留存高清 `missing_eq_<N>_p<P>.png` 供补录）：

1. **洁净精修学术 Markdown（`<paper>.md`）**：已完成图号严格保序绑定、`Nomenclature` 符号表重建、常规 HTML 表转 GFM、断词/漏字/公式 `\tag{N}` 修复，且带图表格中的 `<img src>` 路径已重写为持久化路径；
2. **500-DPI 出版级精准插图集（`figure_crops/figure-*.png`）**：按自然图号与页码（含跨页续图 `-cont-p*.png` / `-cont2-p*.png`）命名，完整保留多子图面板与矢量坐标轴细节；
3. **表格内嵌图片保真目录（`figure_crops/table_images/*`）**：当论文表格中含有 3D 结构图、实物照片或化学分子式缩略图时（如实测 *Liang 2023* Table 1），自动无损迁出并持久化引用路径，清理原始 `images/` 后表格插图依然清晰可用、绝不破图；
4. **全局图表总览卡（`figure_crops/figures_overview.pdf` + `figures_overview.jpg`）**：同步交付真矢量可无限放大 PDF 与 2× HiDPI 审阅大图（含去噪论文标题、作者/单位/期刊横幅、页码徽章与 LaTeX 数学上下标题注）。

以下为真实文献 *Liang et al. (Int. J. Heat Mass Transf. 2023)* 的**完整交付实景**（含精修 Markdown、带 3 张 `table_images/` 缩略图的 Table 1、自动转正的 GFM Table 2、14 张 500-DPI 独立插图及 14 图矢量总览卡，51 个原始散碎文件已自动清理）：

![Final Deliverables Showcase](./assets/deliverable_showcase.png)

```text
<paper_parsed>/
├── <paper>.md                      # 清洗并核验图注、符号表、GFM 表、表内嵌图路径与公式标号的最终稿
└── figure_crops/
    ├── figure-1-p3.png             # 500-DPI 出版级精准插图（含跨页续图 -cont-p*.png 等）
    ├── figures_overview.pdf        # 真矢量科研图表总览卡（可无限放大检索）
    ├── figures_overview.jpg        # 2× HiDPI 审阅总览大图
    └── table_images/               # 论文表格内嵌图保真目录（自动保留 Primitive/Gyroid/S-D 等表内缩略图）
```

<details>
<summary><b>查看源码模块结构（点击展开）</b></summary>

```text
MinerU-HyperExtract/
├── SKILL.md                        # Agent Skill 触发说明与统一调度规范
├── README.md
├── LICENSE
├── assets/                         # 效果对比图与总览演示图
├── references/
│   ├── cli-reference.md            # CLI 参数矩阵、语言包与流水线 safeguard 文档
│   └── figure-extraction.md        # 模块化架构与裁图算法说明
└── scripts/
    ├── mineru_pipeline.py          # 统一预处理、双池流式并发调度、ZIP-EOF 抢救与批处理入口
    ├── extract_pdf_figures.py      # 精准裁图 CLI 与公共 API 门面
    ├── test_mineru_pipeline.py     # 11 项流水线与并发回归测试
    ├── test_extract_pdf_figures.py # 40 项裁图、图注、Markdown 审计回归测试
    └── mineru_fig/
        ├── models.py               # 图注正则（多语言 / OCR 逗号 / 续图）、PUA 字符映射与数据结构
        ├── pdf_io.py               # PyMuPDF 快速几何解析、并发渲染、页眉/页脚/行号检测
        ├── targets.py              # 断行与悬挂缩进图注重组、纵向水印过滤与跨页编号
        ├── localize.py             # 光栅+矢量混合吸附、三策略融合定位与分栏防串栏边界裁剪
        ├── rich_text.py            # LaTeX/HTML 数学富文本解析与自适应排版折行
        ├── overview.py             # 元信息净化、并发缩略图编码与矢量总览 PDF/JPG 渲染
        ├── markdown_rewrite.py     # 图表回写、续图队列对齐、孤立标签清理与 placementAudit 门禁
        └── markdown_clean.py       # HTML→GFM、Nomenclature 重建、连字符与公式 tag/缺图修复
```

</details>

---

## 📄 开源协议

本项目基于 [MIT License](./LICENSE) 开源；上游云端文档解析能力由 [MinerU Ecosystem](https://github.com/opendatalab/MinerU-Ecosystem) 提供支持。
