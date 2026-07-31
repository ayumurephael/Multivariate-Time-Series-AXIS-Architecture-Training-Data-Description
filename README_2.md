# 多变量 AXIS 数据集结构与生成流程详解

更新日期：2026-07-31

本文档把原来按多轮问答追加、重复且顺序散乱的说明重新组织成一份可查阅的操作手册。内容覆盖：

- qtrain、part4、part5、part1 的关系；
- 每个目录和文件的具体用途；
- ts61 与 varfeat20k 的区别；
- 原始序列、二维标签、窗口、frame、regular/hard 题干、短答案和长教师答案的完整生成流程；
- `causal_graph`、`prior_relations`、`abnormal_edges`、`causal_path` 在真实推理中的可见性；
- 多变量 AXIS 训练和评测时最容易出错的地方。

数据规模、模型输入输出、真实样例和训练设计请同时阅读 [`README_1.md`](README_1.md)。24 条真实 JSONL 记录见 [`examples/README.md`](examples/README.md)。

---

## 1. 统一术语

以下四个维度彼此独立：

| 维度 | 可能取值 | 含义 |
|---|---|---|
| 窗口真实标签 | anomalous / normal | 目标窗口里到底有没有二维异常标签 |
| 提问视角 | anomaly_frame / normal_frame | 从寻找异常还是保守审查正常性的方向提问 |
| 问题库 | regular / hard | 普通窗口级任务还是高阶多变量关系任务 |
| 回答形式 | choice / judgment / open | 选择题、Yes/No 判断题、开放问答 |

因此：

- `anomaly_frame` 不保证窗口异常；
- `normal_frame` 不保证窗口正常；
- hard 不表示异常幅度更大；
- open 就是开放问答，不存在与 open 并列的第四种“问答题”；
- 当前字段 `question_difficulty` 常保存 frame，而不是 regular/hard，这是历史命名问题。

### 1.1 四级数据粒度

```text
基础序列 base_sample_id
└── 目标窗口 question_pair_id / source_window_sample_id
    ├── anomaly_frame 问题 sample_id
    └── normal_frame  问题 sample_id
```

一个问题块中的“1,000 道题”通常是：

```text
250 条基础序列
× 每序列 2 个窗口
× 每窗口 2 个 frame
= 1,000 道题
```

所以问题数、窗口数和独立基础序列数不能混用。

---

## 2. 四个归档的总关系

```text
part1/data/ts61/raw_series.jsonl
└── 5,000 条 ts61 基础序列
       ↓ 选窗口、生成题目
qtrain 中的 5 个 ts61 问题块

varfeat20k 的 20,000 条基础序列
       ↓ 每条 2 窗口、每窗口 2 frame
part5 的 80 个正式问题级时序 shard
├── 57 个 → qtrain 训练问题块
├──  2 个 → part1 开发评测问题块
└── 21 个 → 未分配

qtrain 的 62 个训练问题块
       ↓ 同名目录连接
part4 的 62 个教师答案块
```

归档职责：

| 归档 | 职责 |
|---|---|
| qtrain part01～part08 | 训练问题、短答案、数值副本、图像 |
| part4 | qtrain 对应的长教师答案 |
| part5 | varfeat20k 的完整正式问题级时序池 |
| part1 | 工程代码、ts61 原始基础序列、开发评测问题和部分评测教师答案 |

---

## 3. qtrain part01～part08

### 3.1 它们不是压缩分卷

更准确的说法是：

> 8 个 qtrain 文件是 8 个可独立解压的存储分包。每个分包装着若干个完整问题块；8 包合起来构成完整 train。

可以把 62 个完整问题块理解为 62 本小册子，分别装进 8 个箱子。没有把单个 JSONL 切成 8 段。

因此：

- 每个 `.7z` 可独立解压；
- part01 不是第 1 折；
- part02 不是验证集；
- 只读取一个包就是读取训练集的一部分；
- split 不能按这 8 个包划分。

### 3.2 八包内容差异

| 分包 | 完整块数 | ts61 | regular | hard | 实际问题数 |
|---|---:|---:|---:|---:|---:|
| part01 | 8 | 1 | 5 | 2 | 11,000 |
| part02 | 7 | 1 | 3 | 3 | 10,000 |
| part03 | 7 | 1 | 5 | 1 | 10,000 |
| part04 | 8 | 1 | 2 | 5 | 11,000 |
| part05 | 8 | 1 | 5 | 2 | 10,999 |
| part06 | 8 | 0 | 1 | 7 | 8,000 |
| part07 | 8 | 0 | 3 | 5 | 8,000 |
| part08 | 8 | 0 | 5 | 3 | 8,000 |
| **合计** | **62** | **5** | **29** | **28** | **76,999** |

包号只描述存储位置。目录名中的 `ts_varfeat20k_part03` 描述原始数据源部分，和 `qtrain_part03` 没有对应关系。

### 3.3 解压后的典型结构

```text
qtrain_part01/
├── summary.json
├── manifest.tsv
├── teacher_question_4000_ts61_.../
│   ├── questions_4000.jsonl
│   ├── series_4000.jsonl
│   ├── questions_4000.txt
│   ├── questions_4000.html
│   ├── summary.json
│   ├── highlight_image_manifest.json
│   └── highlight_images/
└── teacher_ts_varfeat20k_part00_regular_1000_.../
    ├── questions_1000.jsonl
    ├── series_1000.jsonl
    ├── questions_1000.txt
    ├── questions_1000.html
    ├── summary.json
    ├── highlight_image_manifest.json
    └── highlight_images/
```

### 3.4 两种 `summary.json`

#### qtrain 包根目录的 `summary.json`

8 个包中的这份文件内容相同，是被重复放入各包的全局教师答案配对摘要，不是“当前包文件清单”。

核心字段：

| 字段 | 含义 |
|---|---|
| `teacher_root` | 制作教师答案时的历史根路径 |
| `question_root` | 制作问题时的历史根路径 |
| `dir_count` | 全部训练块数，62 |
| `total_lines` | 教师长答案原始总行数，67,820 |
| `entries` | 62 个问题块的逐块配对信息 |

`entries[*]` 常含：

- `name`：问题侧和教师侧的同名配对键；
- `group`：train；
- `line_count`：长教师答案行数，不是问题数；
- 历史 source/target 路径；
- 图片复制和缺失数量。

这份 summary 用于审计教师覆盖，不能作为训练样本读取。

#### 问题块内部的 `summary.json`

它描述本块问题生成结果，常含：

- 输入窗口文件；
- 目标问题数；
- 实际写入问题数；
- answer type 统计；
- frame 统计；
- anomalous/normal 统计；
- 图片数量；
- 模型和配置。

这份 summary 用于检查本块是否生成成功，但也不是逐样本训练数据。

### 3.5 `manifest.tsv`

根级 `manifest.tsv` 是全局配对摘要的制表符版本，便于 Excel、Pandas 或命令行查看。它不会替代逐题 manifest。

---

## 4. qtrain 问题块名称

例：

```text
teacher_ts_varfeat20k_part03_hard_1000_2000_2250_0621ta
```

| 片段 | 含义 |
|---|---|
| `teacher` | 为了与教师答案目录同名配对的前缀 |
| `ts_varfeat20k` | 可变通道数数据族 |
| `part03` | 原始源数据第 03 部分 |
| `hard` | hard 模板库 |
| `1000` | 名义问题数 |
| `2000_2250` | 基础样本索引范围 `[2000,2250)` |
| `0621ta` | 生成批次/版本标签，不应用来做 split |

名称以 `teacher_` 开头，不表示长教师答案已经放在 qtrain 目录。它只是为了让 qtrain 和 part4 可以按目录名对应。

旧 ts61 例：

```text
teacher_question_4000_ts61_1000_2000_0609a_v1
```

含义是 ts61 数据族、名义 4,000 道题、基础样本范围 `[1000,2000)`、批次 `0609a`、版本 v1。

---

## 5. 一个 qtrain 问题块内各文件的作用

### 5.1 `questions_1000.jsonl` / `questions_4000.jsonl`

这是训练问答的权威问题文件。每行是一道问题，包含：

- 完整或重复保存的观测序列；
- `[T,C]` 标签；
- `normal_series`；
- 通道元数据；
- causal graph；
- target interval；
- 窗口真值；
- frame、answer type、family；
- 题干和选项；
- 短参考答案；
- 图片路径与生成元数据。

它是机器训练和精确审计的首选问题侧文件。

### 5.2 `series_1000.jsonl` / `series_4000.jsonl`

这是同一批记录的“时序中心导出”，省略部分问题顶层字段，但仍可能包含：

- 完整 `series.values`；
- `series.labels`；
- `normal_series`；
- `original_data`；
- `target_output`；
- `windows`。

它不是轻量的、按基础序列去重后的 raw 数据。两个 frame 仍可能各写一行并重复相同数组。

用途：

- 不需要题干时读取数值中心版本；
- 构建时序特征；
- 与问题记录核对。

不应用于：

- 把问题行数当独立序列数；
- 与 `questions_*.jsonl` 同时计入训练而造成重复。

### 5.3 `questions_1000.txt`

人类快速阅读格式，通常顺序展示：

```text
Question:
...

Answer:
...
```

这里的 `Answer:` 是短真值摘要，不是 part4 的长教师答案。

适合：

- 快速抽查题目；
- 搜索某个通道或题干；
- 查看标签摘要。

不适合：

- 训练 loader；
- 精确恢复所有 JSON 字段；
- 把 Answer 当 choice 字母或 judgment Yes/No。

### 5.4 `questions_1000.html`

浏览器质检页面。它把题目、短答案、图像和部分元数据排版显示，方便人工检查。

它和 `.txt`、`.jsonl` 不是三份不同数据，只是同一批问题的三种表示：

```text
JSONL → 机器训练
TXT   → 纯文本快读
HTML  → 图文质检
```

### 5.5 `highlight_images/`

每个窗口通常一张 PNG。两个 frame 共用同一窗口，因此 1,000 道 varfeat 题通常只有约 500 张图。

图包含完整序列、目标窗口和所有通道。视觉模型可使用；纯数值模型可以忽略并从数值重绘。

### 5.6 `highlight_image_manifest.json`

记录：

- 样本/窗口与图片路径；
- 图片复制或生成状态；
- 可能的缺失信息。

不能只相信 “copied=true”，还应检查文件存在、大小非零并能解码。

---

## 6. part4：训练长教师答案

典型结构：

```text
multi-axis/
└── teacheranswer/teacher_train/
    ├── summary.json
    ├── manifest.tsv
    └── teacher_ts_varfeat20k_.../
        ├── teacher_gpt55.jsonl
        ├── teacher_gpt55.answers.jsonl
        ├── teacher_gpt55.summary.json
        ├── teacher_gpt55.prompts.json
        ├── teacher_gpt55.answers.html
        └── teacher_gpt55.answers.live.html
```

### 6.1 `teacher_gpt55.jsonl`

每行保留完整问题记录并增加：

```text
teacher_answer_llm.answer
teacher_answer_llm.provider
teacher_answer_llm.model
teacher_answer_llm.latency_seconds
teacher_answer_llm.raw
```

前几个样本可能额外有 prompt preview。

优点：

- 有 `sample_id`；
- 有结构化真值；
- 有题目和教师答案；
- 最适合安全 join、审计和自然语言 SFT。

### 6.2 `teacher_gpt55.answers.jsonl`

精简为：

```json
{
  "answer": "长教师答案",
  "question": "题目",
  "windows_0_answer": "短真值摘要",
  "model_answer": "长教师答案"
}
```

当前生成代码中：

```text
answer == model_answer
```

这个文件缺少稳定 `sample_id`。若脱离原目录后全局拼接，重复题干和不完整前缀会带来错配风险。

### 6.3 其他文件

| 文件 | 作用 |
|---|---|
| `*.summary.json` | 生成数量、错误、模型配置和路径 |
| `*.prompts.json` | 少量 prompt preview |
| `*.answers.html` | 教师答案静态浏览 |
| `*.answers.live.html` | 生成过程中的实时浏览页面 |

### 6.4 覆盖不是完整的

qtrain 有 76,999 道题，根 summary 记录 67,820 行教师输出。部分块完整，部分只生成前缀，部分超出名义数量，部分为 0。

所以：

- 不能假设每题都有长答案；
- 不能按所有目录统一行号盲拼；
- 不能把 67,820 当作已经去重的唯一问题覆盖数；
- 应从 `teacher_gpt55.jsonl` 用 `sample_id` 建索引。

### 6.5 gpt55 文件名与实际模型

文件名沿用 `gpt55`，但实际批量配置和记录中的：

```text
teacher_answer_llm.model
```

显示为：

```text
gpt-5.4
```

准确表述是：

```text
题干生成：GPT‑5.5
长教师答案：GPT‑5.4
```

---

## 7. part5：varfeat20k 问题级时序池

### 7.1 正式 shard

part5 有：

```text
5 个原始 part
× 2 个 bank
× 每个 part/bank 8 个 250 基础样本范围
= 80 个正式 shard
```

每个 shard 1,000 条问题级时序记录，因此正式总量 80,000 行。

### 7.2 它不是额外独立训练数据

qtrain 的 57 个 varfeat 块和 part1 的 2 个 eval 块都来自这个池。它们在数值内容上重复，不能重复计数。

经集合核验：

```text
part5 正式 80
├── qtrain 57
├── eval    2
└── 未分配 21
```

qtrain 与 eval 两组不重叠。

### 7.3 明确的数据泄漏

part1 的两个 eval `series_1000.jsonl` 与 part5 对应 shard 的 CRC 相同：

```text
part02 regular [1000,1250)
part04 hard    [1000,1250)
```

因此不能：

```text
用 part5 全部 80 shard 训练
+ 用 part1 question_eval 测试
```

这会直接把评测时序放入训练。

### 7.4 `.overfull_*`

part5 另有一个名称含 `.overfull_...` 的目录，实际 1,532 行，而正式对应 shard 是 1,000 行。

默认策略：

```text
排除所有 *.overfull_*
```

除非以后专门做去重、恢复和来源审计。不能与正式 shard 同时读取。

### 7.5 part5 manifest 和 shard summary

- 根 manifest：列出 shard 名称、路径、来源范围和行数；
- shard `summary.json`：描述该块的生成参数和统计；
- `series_1000.jsonl`：问题级数值记录。

part5 用于建立完整 varfeat 数据覆盖和选择 train/val/future-test，不应在没有 split manifest 时“一键全读”。

---

## 8. part1：代码、ts61 原始数据和开发评测

`multi-axis_part1_code_eval_20260705` 与 `qtrain_part01` 没有关系。前者是上传包编号，后者是训练问题存储分包号。

### 8.1 目录结构

```text
multi-axis/
├── README.md
├── PROJECT_STRUCTURE.md
├── WORKFLOW_SCRIPTS.md
├── WORKFLOW_GAPS.md
├── package_summary.json
├── configs/
├── src/mvaxis/
├── scripts/
├── legacy/AXIS_repo/
├── data/ts61/
│   ├── dataset_summary.json
│   ├── raw_series.jsonl
│   └── shards/raw_series_0000.jsonl ... raw_series_0004.jsonl
├── question/question_eval/
│   ├── teacher_ts_varfeat20k_part02_regular_1000_1000_1250_0621ta/
│   └── teacher_ts_varfeat20k_part04_hard_1000_1000_1250_0621ta/
└── teacheranswer/teacher_eval/
    ├── 同名 regular 块
    └── 同名 hard 块
```

### 8.2 根目录文档

| 文件 | 作用 |
|---|---|
| `README.md` | 工程目标和主要流程 |
| `PROJECT_STRUCTURE.md` | 源码、脚本、输出目录设计 |
| `WORKFLOW_SCRIPTS.md` | 数据、训练、解释和消融入口 |
| `WORKFLOW_GAPS.md` | 当前缺失项，如外部权重和不完整的正式 SFT/GRPO |
| `package_summary.json` | 打包来源和历史路径 |

part1 不是“解压后立即完成全部训练”的成品工程。历史路径、外部 checkpoint 和一次性实验参数需要重新配置。

### 8.3 `data/ts61/dataset_summary.json`

它记录：

- 5,000 个基础样本；
- 固定 10 通道；
- 长度 128～512，均值 317.71；
- 随机种子 61；
- 5,000 条完整序列都含某处异常；
- 五个 raw shard 的范围。

它是统计文件，不是训练数据。

### 8.4 `raw_series.jsonl` 与五个 shard

```text
raw_series.jsonl
= raw_series_0000 ... raw_series_0004 的合集
```

| shard | 范围 | 行数 |
|---|---|---:|
| 0000 | `[0,1000)` | 1,000 |
| 0001 | `[1000,2000)` | 1,000 |
| 0002 | `[2000,3000)` | 1,000 |
| 0003 | `[3000,4000)` | 1,000 |
| 0004 | `[4000,5000)` | 1,000 |

训练时读完整文件或流式读五个 shard，二选一。两者都读会把 5,000 条基础序列重复两次。

它适合：

- 检测器和时序编码器训练；
- 重新采样窗口；
- 重新出题；
- 按基础序列划分。

qtrain 的约 20,000 道 ts61 题由这 5,000 条基础序列派生，不是另外 20,000 条独立时序。

### 8.5 `question/question_eval`

两个块：

```text
part02 regular [1000,1250) → 1,000 道题
part04 hard    [1000,1250) → 1,000 道题
```

合计 2,000 道题，对应 500 条基础序列、1,000 个窗口。

根 summary 中的 `total_lines=478` 是教师答案数，不是题目数。

### 8.6 `teacheranswer/teacher_eval`

每块 239 条长教师答案：

```text
regular 239
hard    239
合计    478
```

所以：

- 全 2,000 题都有短摘要/结构化真值；
- 只有 478 题有现成长教师答案；
- 用长答案作语义评测时覆盖不完整。

### 8.7 一个已知评测图片问题

1,000 张 eval 高亮图中有 1 张为 0 字节：

```text
teacher_ts_varfeat20k_part04_hard_1000_1000_1250_0621ta/
highlight_images/01165_w002_0236_0266.png
```

视觉评测前应重绘或跳过依赖该图的两个 frame 问题。根清单显示“复制成功”不代表文件可解码。

### 8.8 `src/mvaxis`

核心模块按职责：

#### schema

```text
data_schema.py
answer_schema.py
```

#### 数据生成和 legacy 转换

```text
generator.py
causal_graph.py
legacy_adapter.py
legacy_tsad_generator.py
```

#### 问题生成

```text
question_provider.py
question_template.py
question_template_hard.py
question_quality_expert.py
```

#### 特征、异常区间和模型

```text
features.py
evidence.py
anomaly_score_context.py
axis_interval.py
proposal.py
hint_heads.py
models.py
torch_models.py
training.py
```

#### 教师/学生 LLM

```text
prompts.py
llm_client.py
teacher_answer_provider.py
student_answer_provider.py
student_answer_provider_experimental.py
```

#### 评测和报告

```text
eval.py
llm_eval.py
geval.py
semantic_alignment.py
html_reports.py
progress.py
utils.py
```

`__pycache__`、带时间戳 `.pyc` 和压缩副本不是独立源码。

### 8.9 `scripts`

脚本数量很多，包含正式入口、实验变体、远程启动、历史评测和一次性辅助。可按前缀理解：

| 前缀 | 作用 |
|---|---|
| `mvaxis_generate_*` | 生成序列、窗口、题目、图片、教师答案 |
| `mvaxis_train_*` | 训练异常头、hint、embedding bridge |
| `mvaxis_run_*` | 模型回答、解释和消融 |
| `mvaxis_eval_*` / `evaluate_*` | 检测和问答评测 |
| `mvaxis_score_*` / `mvaxis_compute_*` | G-Eval、F1、AUC、格式统计 |
| `build_*` / `plot_*` / `export_*` | 报告、可视化和导出 |
| `remote_*` | 历史远程 GPU 启动 |
| `run_question_*` | 分批问题生成 |
| `run_teacheranswer_*` | 分批教师答案生成 |

大量脚本含历史绝对路径、GPU 数和临时参数。新架构应优先复用 `src/mvaxis` 库函数，再为当前环境编写少量明确入口。

### 8.10 `configs`

配置包括：

- GPT 教师/出题模型；
- 本地 Qwen 学生模型；
- 单卡/多卡训练；
- TimeRCD/AXIS encoder；
- hint 消融；
- G-Eval。

它们是历史实验快照，不是全部都要运行。

### 8.11 `legacy/AXIS_repo`

用于：

- 对照单变量 AXIS；
- 复用旧 TimeSeriesEncoder；
- 格式兼容；
- 基线比较。

它不属于当前多变量 qtrain split，不能自动混入新数据。

---

## 9. 原始多变量序列是怎样生成的

主要入口：

- `scripts/mvaxis_generate_ts_only.py`；
- `src/mvaxis/legacy_tsad_generator.py`；
- `src/mvaxis/legacy_adapter.py`。

代码调用旧 `TSAD_dataset_gen-axis` 生成：

- 异常后的 `time_series`；
- 反事实 `normal_time_series`；
- 旧 `labels`；
- `attribute_list`；
- DAG；
- 根因和异常形态。

当前包没有包含旧生成器内部的 `src/generate_dataset.py`，所以能确认“调用参数和转换行为”，不能凭现有归档还原每种正常趋势、噪声和异常注入的完整数学公式。

### 9.1 varfeat20k 参数

- 20,000 条基础序列；
- `part_00`～`part_04`，每部分 4,000 条；
- `T` 在 128～512 均匀随机；
- `C` 在 5～50 均匀随机；
- `anomaly_ratio=1.0`，每条完整序列含某处异常；
- 每条基础序列采样 2 个窗口。

五部分 seed：

```text
part00  617
part01 1617
part02 2617
part03 3617
part04 4617
```

通道数使用 `seed+1009` 的独立 RNG，因此 T 和 C 不是同一随机流抽取。

### 9.2 ts61 参数

- 5,000 条基础序列；
- 固定 10 通道；
- T 为 128～512；
- seed=61；
- 每条完整序列含某处异常；
- 每条采样 2 个窗口；
- qtrain 名义 20,000 题，实际 19,999。

---

## 10. legacy 标签怎样转为 `[T,C]`

设：

```text
observed X        [T,C]
normal X_normal   [T,C]
```

### 10.1 旧标签已是二维

若旧标签形状与 X 相同，直接使用。

### 10.2 用反事实差异恢复

逐点差：

\[
D_{t,c}=|X_{t,c}-X^{normal}_{t,c}|
\]

每通道阈值：

\[
threshold_c=\max(10^{-4},0.05(\operatorname{std}(X^{normal}_{:,c})+10^{-6}))
\]

严格使用：

```text
D > threshold
```

不是 `>=`。

若旧标签是一维 `[T]` 且存在正标签，再把差异标签限制到旧标签为 1 的时刻。

### 10.3 一维全零的特殊行为

只有：

```text
raw_labels.max() > 0
```

时才把一维标签当时间 mask。

因此一维标签全零不会自动把差异标签清空；若 observed 与 normal 差异超过阈值，最终仍可能出现二维正标签。

### 10.4 差异法无结果时

若旧标签是一维，则复制到所有通道：

```text
[T] → [T,C]
```

这只能保留“哪些时刻异常”，无法恢复真实受影响通道，会把受影响范围扩大到全部通道。

其他无法恢复的情况返回全零。

### 10.5 provenance 限制

归档只保存最终二维标签，没有保存每行走过哪条转换分支。因此不能从最终 JSON 确认某条标签是：

- 原生二维；
- normal 差异恢复；
- 一维复制。

---

## 11. `affected_channels`、根因和 scope

### 11.1 affected

对窗口 `[start,end)`：

```text
某通道只要在窗口内任一时刻 label=1
→ 加入 affected_channels
```

它不表示：

- 波动最大；
- 一定是根因；
- 一定是 DAG 下游；
- 一定持续异常；
- 一定有因果传播。

### 11.2 窗口真假

```text
affected_channels 非空 → anomalous
affected_channels 为空 → normal
```

### 11.3 窗口级根因

优先级：

1. 原始根因仍在窗口 affected 中，继续使用；
2. 其他原始根因在窗口 affected 中，使用它；
3. 否则退化为第一个 affected channel。

所以部分窗口级根因是启发式补位，不一定严格等于最初注入点。

### 11.4 scope

```text
1 affected       → node
2～3 affected    → edge
4+ affected      → subgraph
```

`edge` 是规模类别，不是对异常边的严格证明。

---

## 12. DAG、abnormal_edges、causal_path

### 12.1 DAG

`causal_graph.edges` 保存定向通道关系，例如：

```text
ch_0 → ch_1 → ch_2
```

它代表生成器/legacy 元数据中的关系。边存在不等于当前窗口这条边异常。

### 12.2 legacy `abnormal_edges`

规则：

```text
选择 DAG 中任一端包含 root_channel 的全部边
```

例如 root=`ch_1`：

```text
ch_0→ch_1
ch_1→ch_2
ch_2→ch_3
```

得到：

```text
ch_0→ch_1
ch_1→ch_2
```

代码不验证：

- 两端都 affected；
- 真实传播；
- 关系破坏；
- 方向的时间证据。

所以它是根因相邻候选边，不是高置信异常边。

### 12.3 legacy `causal_path`

实际设置：

```text
causal_path = affected_channels
```

没有 DAG 搜索、拓扑排序或 lead-lag 验证。因此不能把列表顺序当作传播路径。

### 12.4 DoFlow 与本批 legacy 的区别

`generator.py` 的另一套 DoFlow 生成器可以按图后代关系构造更严格的 path 和 injected edge。但当前 varfeat20k/ts61 行的 source 是 legacy generator，应遵循上述粗规则，不能套用 DoFlow 的严格解释。

---

## 13. 时间窗口怎样选择

主要实现：

- `question_provider.py`；
- `mvaxis_sample_windows_to_images.py`。

### 13.1 候选尝试

窗口长度 15～60，起点随机，区间 `[start,end)`。

尝试次数：

\[
\min(1000,(T-15+1)\times10)
\]

对本批 T≥128，通常达到 1,000 次。

它是随机尝试数，不是最终保存数：

- 可能重复同一窗口；
- 重复会去重；
- 绝大部分候选不保存；
- 不是枚举全部窗口。

### 13.2 候选真假

```text
labels[start:end] 是否有任意 1
```

有则 anomalous candidate，否则 normal candidate。

### 13.3 每条序列保存两个窗口

参数：

```text
samples_per_series=2
window_anomaly_ratio=0.5
```

目标是一异常、一正常。

异常候选随机抽。正常候选使用 hard-negative 策略：

1. 计算窗口全部值的总体方差；
2. 正常候选按方差降序；
3. 70% 概率从最高方差的前三分之一抽；
4. 30% 概率从全部正常候选抽。

因此正常窗口也可能有强波动，避免模型把“平直”当作正常捷径。

若某类不足，从所有候选补足，所以不是严格一异常一正常。

### 13.4 高亮图

- 整条序列，而非仅窗口；
- 每通道独立子图；
- 每通道独立 z-score，近零标准差时仅中心化；
- 蓝色全局曲线；
- 红色目标窗口；
- 黄色背景；
- 全局时间轴；
- `ch_0` 等通道标签。

图能表达上下文和相对形态，但不能表达不同通道的原始绝对量纲。

---

## 14. 同一窗口生成两个 frame

窗口复制后：

```text
...__anomaly_frame
...__normal_frame
```

共享同一 `question_pair_id`。

`anomaly_frame` 常问：

- 是否异常；
- 根因候选；
- affected scope；
- morphology；
- 是否应相信告警。

`normal_frame` 常问：

- 是否可保守视为正常；
- 是否是假警报；
- 是否证据不足；
- 是否不应扩大 affected 范围；
- 是否缺少多通道异常证据。

frame 不改变真值。它的设计目标是让模型阅读数据和题干，而不是用提问语气猜标签。

---

## 15. 三种回答形式

### 15.1 `choice`

四选一，内部映射为 multiple choice。GPT‑5.5 可改写选项文字，但提示要求保持语义锚点顺序。

### 15.2 `judgment`

Yes/No 题，内部对应 true/false。题干是自然问句，不一定写 “True or False”。

答案判断的是题干命题，不是直接复制 `is_anomalous`。

### 15.3 `open`

自然语言开放题，需要解释。它就是用户所说的“问答题”。

---

## 16. regular 模板

regular 是：

```text
2 frame × 3 answer_type × 每格 9 条任务 = 54 条模板任务
```

“每格”是：

| frame \ type | judgment | choice | open |
|---|---:|---:|---:|
| anomaly_frame | 9 | 9 | 9 |
| normal_frame | 9 | 9 | 9 |

模板任务不是最终题干，而是：

```text
出题意图 + instruction + 语义骨架 + 可选选项锚点
```

### 16.1 anomaly-frame judgment

- anomaly_presence
- root_cause_candidate
- multi_channel_scope
- morphology_match
- detector_support
- root_claim_sufficiency
- anomaly_scope
- affected_scope
- stability_profile

### 16.2 anomaly-frame choice

- anomaly_presence
- root_scope
- affected_scope
- morphology_family
- detector_interpretation
- anomaly_scope
- affected_scope 的另一侧重点
- stability_profile
- root_claim_sufficiency

### 16.3 anomaly-frame open

- anomaly_evidence
- root_candidate_comparison
- root_vs_affected
- morphology_and_timing
- anomaly_vs_benign
- root_claim_sufficiency
- affected_scope
- anomaly_scope
- stability_profile

### 16.4 normal-frame judgment

- normality_presence
- context_consistency
- absence_of_local_anomaly
- false_alarm_check
- timing_alignment
- root_claim_sufficiency
- anomaly_scope
- affected_scope
- stability_profile

### 16.5 normal-frame choice

- normality_label
- channel_stability
- context_fit
- false_alarm_interpretation
- fluctuation_level
- anomaly_scope
- affected_scope
- stability_profile
- root_claim_sufficiency

### 16.6 normal-frame open

- normality_explanation
- channel_stability_explanation
- context_fit_explanation
- false_alarm_reasoning
- normal_uncertainty
- root_claim_sufficiency
- affected_scope
- anomaly_scope
- stability_profile

54 是模板条目数，不是 54 个互不重复 family。

---

## 17. hard 模板

每个 frame：

```text
4 judgment + 4 choice + 8 open = 16
```

两 frame 共 32 条模板任务。

judgment：

- lead_lag
- propagation_path
- relation_break
- counterfactual_exclusion

choice：

- minimal_affected_set
- root_vs_follower
- stage_localization
- cross_channel_consistency

open：

- 上述 8 个 family 全部可出现。

hard 的复杂性来自关系、时序阶段、传播、反事实和最小集合推理，不是靠把 regular 题写得更长。

同一 hard 窗口的两个 frame 被明确分配同一种 answer type；regular pair 不保证同 type。

varfeat bank 分配：

| 原始 part | bank |
|---|---|
| part00 | 全 regular |
| part01 | 全 regular |
| part02 | 偶数范围 regular，奇数范围 hard |
| part03 | 全 hard |
| part04 | 全 hard |

---

## 18. GPT‑5.5 题干生成

### 18.1 可见材料

1. 高亮全序列图；
2. window start/end/size；
3. frame；
4. answer type；
5. 抽中的模板任务；
6. choice 语义锚点；
7. 隐藏真值摘要：
   - is anomalous；
   - root；
   - affected；
   - scope；
   - anomaly type；
8. 用户风格：
   - 初学者；
   - 业务/运维；
   - 怀疑型审计者。

### 18.2 不直接提供

- observed 的逐点数值表；
- normal 的逐点数值；
- labels 矩阵；
- 完整 DAG 文本；
- abnormal_edges/causal_path 完整 JSON；
- 短答案字段；
- 长教师答案。

出题模型有标签辅助，但被要求不能在题干中直接泄露答案。

### 18.3 分配和平衡

每个 1,000 题 varfeat 块通常：

```text
500 anomaly_frame
500 normal_frame
choice/judgment/open 约 1/3
```

具体 family 从对应任务池随机抽，并不严格轮流，因此 family 频数不保证相等。

### 18.4 GPT 调用

实际配置：

```text
model=gpt-5.5
temperature=0.5
max_tokens=900
provider=openai_compatible
```

函数签名中的旧默认值会被 JSON 配置覆盖。

### 18.5 输出清洗

- 去 `<think>`；
- 去 Markdown fence；
- 去 `Question:` / `Q:` 前缀；
- 清理空格和标点；
- choice 解析 A/B/C/D；
- choice 选项不足时跳过，过多时截断；
- judgment/open 至少要求非空。

### 18.6 未执行的统一质量复审

虽然存在 `question_quality_expert.py`，当前正式问题生成主链没有对全部题目调用第二个质量专家。因此必须把题目语义审计视为训练准备的一部分。

---

## 19. 短参考答案

短答案在题目写回后由代码根据结构化真值生成。

### 19.1 正常

```text
The interval is not anomalous.
No root-cause channel or affected channel should be assigned...
```

### 19.2 异常

```text
The interval is anomalous.
The root-cause channel is ...
The affected/abnormal channels are ...
The scope is ...
The true anomaly type is ...
```

### 19.3 为什么它不是题目直接答案

choice：

- 短答案不是 A/B/C/D；
- 规则字母在 `fact_check.choice_answer`。

judgment：

- 短答案不是针对当前命题生成的 Yes/No。

open：

- 可能只报告窗口事实，没有回答题目要求的比较或反事实焦点。

准确名称：

> 窗口级确定性真值摘要。

### 19.4 它仍然有用

- 教师尚未生成时提供真值；
- TXT/HTML 抽查；
- `windows[0].answer`；
- `.answers.jsonl.windows_0_answer`；
- 教师缺失时的后备；
- 长答案一致性检查。

当前长教师提示不是读取短答案再扩写，而是重新读取真值和数值。

---

## 20. choice 字母的已知风险

规则代码按预设选项语义锚点生成 `choice_answer`。典型 scope 映射类似：

```text
normal          → A
node            → B
edge            → C
subgraph        → D
```

但 GPT‑5.5 会生成实际选项文本，某些 family 尤其 hard 没有完整专用映射，可能落到粗糙默认字母。

真实 24 条配套样例中的 8 条 choice 已发现 3 条：

```text
fact_check.choice_answer != GPT‑5.4 教师首行字母
```

这不能估计全库错误率，但证明全量 choice 必须联合审计：

```text
actual choices
+ structured truth
+ choice_answer
+ teacher letter
```

---

## 21. GPT‑5.4 长教师答案

### 21.1 教师可见材料

对异常窗口，提示可包含：

- 题目和选项；
- target interval；
- is anomalous；
- root/root_cause；
- affected；
- anomaly type/scope；
- abnormal_edges；
- causal_path；
- 目标窗口所有 observed 数值；
- 对应 normal 反事实数值；
- 全序列高亮图。

数值格式：

```text
ch_12=-1.738(-1.117)
```

括号外 observed，括号内 normal。生成脚本默认保留目标窗口全部行并使用 3 位小数。

因此教师具有学生真实推理不应拥有的 privileged information。

### 21.2 choice 格式

```text
Answer: B

<约 120 词以内解释>
```

### 21.3 judgment 格式

```text
Yes.

<解释>
```

或：

```text
No.
```

Yes/No 是教师根据题干命题和真值现场判断，不是短答案代码预先给出的。

### 21.4 open 格式

```text
Decision:
This interval is anomalous.

Main evidence:
...

Interpretation:
...
```

### 21.5 蒸馏风险

教师看过 normal 和标签后可能给出学生只看 observed 无法稳定推出的细节。不能把所有教师文字都当作“学生可见证据的忠实解释”。

建议：

- 结构化结论可以监督；
- 解释文本需检查是否引用 hidden normal；
- 训练 prompt 明确学生只可用 observed/hints；
- 对解释做 evidence-grounded 重写或过滤。

---

## 22. 当前学生推理实际看到什么

### 22.1 `student_answer_provider.py`

当前学生提示组织：

- observed target-window values；
- 全局位置；
- 题目和选项；
- 可选 AXIS hidden hints；
- 可选异常分数；
- 可选 raw/highlight image 说明。

它会删除旧教师 prompt 中的：

- anomaly description；
- current(normal) 里的 normal；
- 教师真值措辞。

代码注释明确表示不把 evidence card 插入当前学生提示。

### 22.2 `prompts.py`

另一路 `build_prompt`：

- 默认隐藏 normal counterpart；
- 只在显式 ablation 时允许 normal；
- 默认不把 causal graph 写入 prompt。

虽然参数有：

```text
include_causal_graph
include_channel_roles
include_channel_relations
```

当前实现中 graph note 为空，channel roles/relations 参数被丢弃。因此参数存在不等于功能实际生效。

### 22.3 graph 和 prior 的结论

```text
JSON 存有 causal_graph
≠ 当前学生推理已知 causal_graph
```

`prior_relations` 在本批 legacy 行中为空，也没有进入学生 prompt。

若新架构要用图，必须显式实现并将实验标成：

- graph-free；
- externally provided graph；
- oracle generator graph。

---

## 23. 从原始序列到最终训练样本的完整链

```text
1. legacy TSAD 生成 observed / normal / labels / DAG / anomaly metadata
2. legacy_adapter 规范化 schema，并恢复 [T,C] labels
3. 对每条基础序列做最多 1,000 次随机窗口尝试
4. 去重候选，按 labels 分 anomalous/normal
5. 随机选 anomalous，按高方差 hard-negative 选 normal
6. 每条基础序列保存 2 个窗口
7. 计算窗口 affected/root/scope/type
8. 画全序列高亮图
9. 每个窗口复制 anomaly_frame / normal_frame
10. 分配 choice/judgment/open
11. 选择 regular 或 hard 对应模板池
12. 从正确的 frame×type 格子随机抽模板任务
13. GPT‑5.5 看图、窗口、任务和隐藏真值生成题干
14. 清洗并解析题目
15. 代码根据 fact_check 生成短真值摘要
16. 写 questions / series / txt / html / images / summary
17. GPT‑5.4 读取题目、真值、observed(normal) 和图
18. 生成结构化长教师答案
19. 写 teacher_gpt55.jsonl 和精简 answers.jsonl
```

---

## 24. 一个真实窗口的概念实例

窗口 ID：

```text
ts_varfeat20k_00_00866_w001_0090_0139
```

区间：

```text
[90,139) = 全局位置 90～138
```

窗口真值示例：

```text
is_anomalous=true
root_cause_channel=ch_12
affected_channels=[ch_12]
anomaly_scope=node
anomaly_type=downward_spike
```

然后得到：

```text
...__anomaly_frame
...__normal_frame
```

两条题共享数值和真值，但问题角度不同。短答案报告上述窗口事实，长教师答案再针对各自题干组织 choice/Yes-No/open 解释。

更多真实、可追溯记录见 `examples/*.jsonl`。

---

## 25. 实际训练应读取什么

### 25.1 时序编码器/异常检测器

ts61：

```text
part1/data/ts61/raw_series.jsonl
```

varfeat：

- 使用 part5 中明确划为 train 的 shard；
- 排除两块 eval；
- 排除 `.overfull_*`；
- 对 21 个未分配 shard 先决定用途；
- 按 `base_sample_id` 去重。

### 25.2 问答输入

从 qtrain `questions_*.jsonl` 读取：

- observed values；
- target interval；
- question；
- choices；
- channel ids；
- frame/type/family 仅作任务元数据。

### 25.3 自然语言监督

优先：

```text
part4 teacher_gpt55.jsonl
→ teacher_answer_llm.answer
```

只使用：

- 非空；
- sample_id 成功匹配；
- 格式通过；
- 标签和解释通过审计的行。

### 25.4 结构化监督

读取 `fact_check`：

- `is_anomalous`；
- root；
- affected；
- type；
- scope。

choice/judgment 直接标签要单独审计，不能统一从短答案获取。

### 25.5 开发评测

```text
part1/question/question_eval
```

它更接近 dev/validation。归档中没有独立 final test。

---

## 26. split 和去重

首选 split 键：

```text
base_sample_id
```

原因是同一基础序列可产生：

- 两个窗口；
- 每窗口两个 frame；
- 多种题型；
- 多份问题/series/teacher 表示；
- 相同图片和重复数值。

最低要求是 `question_pair_id` 不跨 split，但只按 pair 切仍可能让同一基础序列的另一个窗口泄漏。

严禁：

- 按 qtrain part01～08 切；
- 逐问题随机切；
- 把同一窗口两个 frame 分开；
- part5 全量训练再用 part1 eval；
- raw_series 和它的 shards 同时读；
- questions 与 series 作为两份独立训练样本。

---

## 27. 多变量 AXIS 架构落地要点

### 27.1 可变 T 和 C

输入：

```text
X [B,T,C]
time_mask [B,T]
channel_mask [B,C]
window_mask [B,T]
```

不要固定 10 通道，也不要跨样本把相同 `ch_k` 当同一物理变量。

### 27.2 两阶段与端到端

oracle-window：

```text
真值 target_interval
→ 时序编码
→ QA
```

真实端到端：

```text
完整序列
→ anomaly score / window proposal
→ window hints
→ QA
```

两者必须分开报告。

### 27.3 graph 实验

默认 graph-free。只有部署确实有业务拓扑时才做 provided graph。数据行内 generator DAG 只能作为 oracle 上界或辅助监督。

### 27.4 多任务输出

- point/channel anomaly；
- window decision；
- root；
- affected mask；
- type；
- scope；
- question answer；
- answer format；
- structure/text consistency。

---

## 28. 常见错误对照

| 错误做法 | 为什么错 | 正确做法 |
|---|---|---|
| part01～08 当 8 折 | 只是存储分包 | 合并后按 base ID 切 |
| normal_frame 当 normal label | frame 是提问视角 | 读 `fact_check.is_anomalous` |
| `final_answer` 当统一 direct answer | 只是窗口摘要 | 按题型取 teacher/审计标签 |
| judgment 用 anomaly bool 转 Yes/No | Yes/No 针对题干命题 | 解析教师首行并审计 |
| choice 无条件用 `choice_answer` | 与实际选项可能错位 | 联合检查选项、真值、教师 |
| part5 80 shard 全部训练 | 含 eval 两块 | 按 57/2/21 manifest |
| 读取 overfull | 可能重复追加 | 默认排除 |
| JSON 有 graph 就喂给模型 | 当前学生推理不知 graph | 单独 oracle/provided 实验 |
| 用 normal 做推理归一化 | 部署不可获得 | 只用 observed 统计 |
| 两个 frame 当独立时序 | 数值相同 | 按窗口缓存/去重 |
| 用问题文本全局 join 教师 | 文本可重复 | 用目录+sample_id |
| 把 causal_path 当严格路径 | legacy 只是 affected 列表 | 作为粗标签或重新计算 |

---

## 29. 推荐的数据准备报告

完成预处理后至少输出：

```text
dataset_statistics.json
├── split 规模
├── base/window/question 去重数
├── T/C/window-length 分布
├── anomalous/normal
├── frame/type/family
├── anomaly type/scope
├── teacher coverage
└── graph/prior 可用性

teacher_alignment_report.json
├── matched
├── empty
├── duplicate_same
├── duplicate_conflict
└── unmatched

label_audit_report.json
├── choice rule-vs-teacher
├── judgment parsed label
├── open decision consistency
└── teacher hidden-evidence violations
```

训练日志还应记录：

- manifest 哈希；
- 排除的 eval/overfull 路径；
- graph 设置；
- oracle/predicted window 设置；
- short/teacher/canonical 哪种答案源；
- 每种题型的过滤数量。

---

## 30. 最终使用建议

推荐顺序：

1. 先用 part1 ts61 raw 和允许训练的 varfeat shard训练时序编码器；
2. 用 `[T,C]` 标签训练检测与 affected heads；
3. 按 base ID 固定 train/val；
4. 扫描 qtrain 62 块建立问题 manifest；
5. 扫描 part4 以 `sample_id` 连接长教师答案；
6. 全量审计 choice 和 judgment；
7. 过滤教师空值、冲突和不可见证据；
8. 训练 regular，再混入 hard；
9. 用 part1 的 2,000 题做 dev_eval；
10. 分开报告 graph-free/oracle-graph 和 oracle/predicted-window；
11. 最后再建立从未用于调参的 final test。

这样使用时，qtrain、part4、part5、part1 才构成一条可追溯的研发链，而不是四份彼此独立、可以随意拼接的数据。
