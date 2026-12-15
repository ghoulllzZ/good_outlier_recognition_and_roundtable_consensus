# ReqRoundtable · 多智能体需求质量评估与圆桌协商评测系统

**简体中文 | [English](README.en.md)**

[![CI](https://github.com/ghoulllzZ/good_outlier_recognition_and_roundtable_consensus/actions/workflows/ci.yml/badge.svg)](https://github.com/ghoulllzZ/good_outlier_recognition_and_roundtable_consensus/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-04765f)](LICENSE)
[![Multi-LLM Roundtable · 5 Heterogeneous LLMs · U/A/C/V](https://img.shields.io/badge/Multi--LLM%20Roundtable-5%20Heterogeneous%20LLMs%20%C2%B7%20U%2FA%2FC%2FV-102941)](configs/models.example.json)

让多个模型独立评审需求，围绕有证据的分歧协商，交付一份可追溯到原文、支持模型和改写建议的人工复核清单。

![四种评审策略的精确率、每篇问题数及离群意见命中率](docs/assets/treatment_comparison.png)

## 为什么保留少数意见

假设只有一名评审指出“及时响应”缺少可测试的时限，按票数表决就可能漏掉这个缺陷。反过来，宽泛地收集告警也会增加人工负担。在 10 篇文档上，单模型家族平均每篇提出 127.44 条问题，Qwen 为 263.90 条，等权聚合为 144.80 条。这约 **127–264 条**的范围来自具体基线，纯多数票没有单独测试。

**完整方法**用六维论证质量识别有依据的离群意见，根据模型画像确定权重，再通过五步圆桌讨论更新置信度。历史基准中，R0 去重候选从 **611 条缩至 159 条，减少 73.98%**，平均每篇 15.90 条。文档级 Micro-Precision 均值从等权聚合的 14.32% 提升至 **26.42%**，中位数为 **28.39%**。10 篇文档的问题集全部收敛（**100%**），平均讨论 **2.9 轮**，末轮与上一轮的平均 Jaccard 为 **0.9838**。

> **适用场景是人工复核前的精确率优先筛选。** 候选降幅衡量清单长度，不能等同于误报降幅。与等权聚合相比，完整方法的[平均 Macro-Recall](benchmarks/common10_v2/rq3_strict4_treatment_summary.csv) 从 40.77% 降至 13.54%，平均 Macro-F1 从 11.53% 降至 7.11%。需要尽量避免漏检时，可同时保留等权结果供复查。

## 10 秒上手 · 无需 API Key

在仓库根目录使用 Python 3.10+。装好依赖后，以下演示、回放、基准和报告均可离线运行。

```bash
pip install -e .
req-roundtable demo
```

打开 `runs/demo/report.html`。五个确定性的 `MockLLMProvider` 评审员会走完整的五步协商流程，并在同一目录导出 Excel 工作簿。

```bash
req-roundtable replay --doc "2003 - tachonet" --treatment equal_weight_aggregation --eval-gt
req-roundtable benchmark --format markdown
req-roundtable report "benchmarks/showcase_runs/2009 - peppol.json" --out runs/peppol.html
```

Tachonet 回放直接读取 [`data/replay_cache/*.jsonl.gz`](data/replay_cache/) 中五个真实模型的首轮评分。55 条需求对应 **275 次命中、0 次缺失**。等权聚合得到 87 条问题，对照人工真值（GT）的精确率为 12.64%，召回率为 100.00%，F1 为 22.45%。

```bash
pip install -e ".[ui,dev]" && req-roundtable ui
```

工作台默认监听 `127.0.0.1:8501`。在 Windows PowerShell 5.1 中将 `&&` 两侧命令分两行执行。

## 七阶段架构

![离群感知多智能体协商框架整体七阶段工作流](docs/assets/fig1_overall_workflow.png)

<details>
<summary>展开查看工程数据流与基线分支（Mermaid）</summary>

```mermaid
flowchart TD
    A["1 · 读取需求 CSV (item, text) 与模型配置"] --> B["2 · R0 独立评审或缓存回放 (U/A/C/V)"]
    B --> C["3 · JSON 修复、校验与评分长表"]
    C --> D["4 · 中位数离群预筛与六维论证质量 Q"]
    D --> E["5 · 生成模型画像、静态权重与候选池"]
    E --> F["6 · 聚合支持度、讨论 Top-K 并更新置信度"]
    F -->|"未收敛且仍可讨论"| F
    F -->|"收敛或停止"| G["7 · 问题清单、GT 评估、Excel、HTML 与 Streamlit"]
    C -->|"单模型或等权聚合"| G
```

</details>

### 四个关键工程决策

1. **按模型配置调用与故障隔离。** OpenAI 兼容客户端为每个模型设置最小调用间隔、超时和重试预算。HTTP 429 优先采用 `Retry-After`，否则与超时一样采用带抖动和上限的指数退避。R0 缓存保存成功结果和失败标记。遇到可跳过的评分错误时，系统在当前文档内停用该模型并移除其已有评分。协商失败时保留上轮状态。
2. **让评分可校验。** 评审智能体按可理解性 U、无歧义性 A、正确性 C、可验证性 V 给出 1–5 分 Likert 评分及 0–1 置信度，附理由、证据与改写。先在本地提取和修复 JSON，解析失败再请求模型修复。运行时校验四维分数和置信度字段，另提供可选的严格 Pydantic Schema。`raw_logs.jsonl` 区分 `raw`、`fixed` 和各自的解析结果。
3. **分开评价意见和模型。** 对同一需求、同一维度，评分偏离群体中位数至少 2 分时触发预筛。规则按原文证据、改写可执行性、可证伪性、具体性、分类匹配度与新颖性各计 0–2 分，总分除以 12 得到 `Q`。证据、改写或分类匹配任一为零即 `hard_fail`。硬失败或 `Q ≤ 0.30` 判为 `bad`，其余按 `Q ≥ 0.60` 判为 `good`，中间为 `uncertain`。模型画像结合好坏离群意见和先验，生成文档内固定权重。完整方法优先锁定 `good` 对应的候选，若没有则沿用全部已标记问题。
4. **五步协商，逐轮更新置信度。** ① 用 pandas 向量运算、合并和分组汇总各支持者的 `权重 × 校准置信度 × Q`（缺少 Q 时取 1）→ ② 按支持度选 Top-K 并整理证据 → ③ 仅让模型修订相关条目 → ④ 在固定候选池内重新聚合，以支持度 ≥ 0.60 形成团队问题集 → ⑤ 检查停止条件。相邻问题集 Jaccard ≥ 0.90 或团队分数最大变化 ≤ 0.25 即收敛，无候选或达到轮数上限也会停止。HTML 和 Streamlit 共用报告指标，可追查每轮变化。

## 从结果回到证据

![历史调用、解析修复、缓存与重试统计](docs/assets/reliability_scorecard.png)

![Peppol 离线报告，包含达标数量、问题原文、证据和建议改写](docs/assets/report_preview.png)

在 Peppol 报告中搜索 `RFC 5322` 可定位 R49 的可验证性问题。模型建议补充邮箱格式和响应时限，新增约束仍需业务方确认。该文档的 [R0 候选](benchmarks/common10_v2/rq3_full_method_issue_pool_vs_final.csv) 和最终问题均为 8 条，其中达到团队阈值的数量由 4 条升至 8 条。

在本机安装 Microsoft Edge 后运行以下命令即可重建三张图片。[生成脚本](tools/generate_showcase_assets.py) 使用无头 Edge 截取报告，非标准安装路径可设置 `EDGE_BIN`。

```bash
pip install -e ".[dev]"
req-roundtable report "benchmarks/showcase_runs/2009 - peppol.json" --out runs/peppol.html
python -m tools.generate_showcase_assets
```

## 基准与可靠性

以下四张表逐行对应 `req-roundtable benchmark --format markdown`。该命令读取 [common10_v2](benchmarks/common10_v2/) 和[历史遥测](benchmarks/reliability_telemetry.json)，无需调用模型。

### 样本与候选

| Docs | Requirements | Units | Positives | Rate | Candidates -> final | Reduction |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 978 | 3,912 | 240 | 6.13% | 611 -> 159 | 73.98% |

一个评估单元为一个需求与一个维度的组合。611 是完整方法在 R0 构建候选池后按文档去重的总数。它与各模型返回的问题行数口径不同。

### 文档级结果

| Treatment | Micro-P mean | Micro-P median | Macro-F1 | Problems/doc | Issue convergence | Rounds | Final Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| equal_weight_aggregation | 14.32% | 11.97% | 11.53% | 144.80 | - | - | - |
| roundtable_no_weighting | 9.86% | 8.17% | 9.68% | 136.70 | 90.00% | 2.3 | 0.9002 |
| single_llm_family_mean | 12.10% | 10.67% | 9.60% | 127.44 | - | - | - |
| full_method | 26.42% | 28.39% | 7.11% | 15.90 | 100.00% | 2.9 | 0.9838 |
| single_llm/deepseek | 14.65% | 13.33% | 8.70% | 30.60 | - | - | - |
| single_llm/glm5 | 10.36% | 10.34% | 11.70% | 171.00 | - | - | - |
| single_llm/kimi | 9.72% | 8.42% | 8.86% | 158.80 | - | - | - |
| single_llm/openai_gpt | 17.50% | 11.61% | 7.65% | 12.90 | - | - | - |
| single_llm/qwen | 8.27% | 7.08% | 11.09% | 263.90 | - | - | - |

先在每篇文档内跨维度计算 Micro-Precision，再取文档均值和中位数。Macro-F1、每篇问题数、轮数和末轮 Jaccard 均为均值。问题集收敛只表示相邻两轮的集合足够相似，不能据此推断评分一致或标注正确。

### 60 次离群事件

| Decision | GT hits | Hit rate | Median Q |
| --- | --- | --- | --- |
| Good | 6/26 | 23.08% | 0.7500 |
| Uncertain | 1/19 | 5.26% | 0.4167 |
| Bad | 0/15 | 0.00% | 0.2500 |
| Non-good | 1/34 | 2.94% | 0.3750 |
| Bad with hard fail | 0/13 | 0.00% | 0.2500 |

`Non-good` 合并 `uncertain` 和 `bad`。全部 `bad` 的 GT 命中为 **0/15**，其中触发 `hard_fail` 的子集为 **0/13**。这两行存在包含关系。

### 全部历史运行的工程遥测

| Metric | Count | Rate |
| --- | --- | --- |
| Online completion | 5,900/5,925 | 99.58% |
| Retry recovery | 218/243 | 89.71% |
| Direct parse | 5,916/5,941 | 99.58% |
| Auto-repair | 22/23 | 95.65% |
| Parse success | 5,938/5,941 | 99.95% |
| Recorded outcome coverage | 5,939/5,941 | 99.97% |
| Round-0 cache hits | 15,411/16,847 | 91.48% |

遥测范围包含这 10 篇以外的运行。**解析成功率 99.95%**（5,938/5,941）计入 5,916 次直接成功与 22 次修复成功。**结果记录覆盖率 99.97%**（5,939/5,941）还包括 1 次返回了修复结果但解析失败的响应。另有 2 次读超时未收到修复响应。

## CLI 参考

| 子命令 | 用途与常用参数 |
| --- | --- |
| `demo` | 用模拟评审员处理 `--req`，可指定 `--out`、`--rounds` 和 `--no-html`。 |
| `replay` | `--doc` 选择归档。`--treatment` 支持 `equal_weight_aggregation`、`single_llm`（可选 `--single-rater`）和 `full_method_mock_rt`。`--eval-gt` 输出真值指标。 |
| `run` | 用 `--req`、`--models` 运行指定策略。可设置 `--topk`、`--rounds`、`--cache-dir` 和 `--require-cache`。 |
| `benchmark` | 从 `--dir` 汇总结果。`--format` 支持 `table`、`markdown`、`json`，`--out` 写文件。 |
| `report` | 从快照 JSON、Excel 或仅含一个报告工作簿的目录导出独立 HTML，可传 `--gt` 和 `--out`。 |
| `ui` | 浏览快照、筛选问题和离群意见、离线运行或下载报告。支持 `--host`、`--port`、`--no-browser`。 |

## 接入五个真实模型

参照 [环境变量模板](.env.example) 在当前进程中设置密钥。CLI 从环境读取变量，不会自动加载 `.env`。[模型配置](configs/models.example.json) 仅引用变量名，可按账号权限调整模型 ID 与端点。以下命令会向服务商发送需求文本，可能产生费用。

| Rater | Model ID | `api_key_env` |
| --- | --- | --- |
| deepseek | `deepseek-reasoner` | `DEEPSEEK_API_KEY` |
| qwen | `qwen-plus` | `DASHSCOPE_API_KEY` |
| openai_gpt | `gpt-5.1` | `OPENAI_API_KEY` |
| kimi | `kimi-k2-0905-preview` | `MOONSHOT_API_KEY` |
| glm5 | `glm-4.7` | `ZHIPU_API_KEY` |

```bash
req-roundtable run --req data/requirements/demo_mini.csv --models configs/models.example.json --treatment full_method --rounds 3 --topk 5 --cache-dir runs/cache/demo_mini --out runs/live
```

`run` 还支持 `single_llm`、`equal_weight_aggregation`、`roundtable_no_weighting` 和 `full_method_equal_weights`。缓存以模型别名和条目编号为键，更换文档、模型或提示词时应另建目录。`--require-cache` 仅约束 R0，后续真实协商仍会请求 API。

## 模块与目录

| [核心包](src/req_roundtable/) | 职责 |
| --- | --- |
| [cli.py](src/req_roundtable/cli.py) | 六个 Typer 子命令与运行产物 |
| [treatments.py](src/req_roundtable/treatments.py) | 策略开关、模型参数与评审员选择 |
| [dimensions.py](src/req_roundtable/dimensions.py) | U/A/C/V 名称与别名 |
| [io_utils.py](src/req_roundtable/io_utils.py) | CSV 读取与条目编号规范化 |
| [llm_client.py](src/req_roundtable/llm_client.py) | 兼容客户端、模拟模型、限流与重试 |
| [json_repair.py](src/req_roundtable/json_repair.py) | JSON 提取、修复与校验契约 |
| [cache.py](src/req_roundtable/cache.py) | R0 归档索引、失败标记与日志回填 |
| [scoring.py](src/req_roundtable/scoring.py) | 评分提示词、长表转换与团队分数 |
| [outlier.py](src/req_roundtable/outlier.py) | 中位数偏差、六维 Q 与离群分类 |
| [weighting.py](src/req_roundtable/weighting.py) | 模型画像、静态权重与置信度校准 |
| [roundtable.py](src/req_roundtable/roundtable.py) | 候选池、支持度、协商调度、收敛与 Excel 导出 |
| [analysis.py](src/req_roundtable/analysis.py) | 基准汇总与去重后的真值评估 |
| [reporting.py](src/req_roundtable/reporting.py) | 工作簿与快照加载、KPI 和离线 HTML |
| [ui/app.py](src/req_roundtable/ui/app.py) | Streamlit 工作台与交互图表 |
| [ui/data.py](src/req_roundtable/ui/data.py) | 样例发现、离线执行与下载数据 |
| [legacy_cli.py](src/req_roundtable/legacy_cli.py) | 旧版命令行参数与执行入口 |
| [兼容脚本](scripts/roundtable/) | 兼容旧版[评审入口](scripts/roundtable/roundtable_req_reconcile.py)与[缓存回填](scripts/roundtable/backfill_round0_cache.py)调用。 |

```text
src/req_roundtable/    评审引擎、CLI、HTML 模板与 UI
configs/               模型配置示例
data/                  需求 CSV、人工真值与 R0 压缩归档
benchmarks/            基准汇总、历史遥测与三份报告快照
scripts/roundtable/    旧版接口
tools/  docs/assets/   图片生成脚本与展示图
tests/  .github/       回归测试与 CI
runs/                  本地输出，Git 忽略
```

## 回归验证与 CI

```bash
pip install -e ".[ui,dev]"
python -m pytest -q
ruff check src scripts tests tools
```

[一致性测试](tests/test_parity_regression.py) 对照 Tachonet 和 Inventory 2.0 快照，逐列核验 R0 离群事件、质量、决策和模型画像，浮点绝对容差为 `1e-9`。单模型与等权基线从原始缓存独立计算期望值。[CI](.github/workflows/ci.yml) 在 Ubuntu 的 Python 3.10、3.11、3.12 上运行 Ruff、pytest 和四条离线 CLI 冒烟命令。安装 UI 依赖后，本地测试还会运行 Streamlit 交互用例。

**复现边界。** `full_method_mock_rt` 使用真实 R0 和模拟修订。已发布基准保留历史运行结果。例如 `2010 - fishing` 用当前归档重算得到 6 个 R0 候选，历史表记录为 7 个。查看已保存的协商轨迹可直接使用[报告快照](benchmarks/showcase_runs/)。

## 许可

项目代码采用 [MIT 许可证](LICENSE)。
