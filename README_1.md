# 多变量 AXIS 时间序列问答数据集说明

更新日期：2026-07-31

本文档面向三个直接用途：

1. 准确区分训练、开发评测和未分配数据；
2. 说明从原始多变量序列到窗口、题干、短答案和长教师答案的实际生成链；
3. 给出可落地的多变量 AXIS 输入、输出、数据划分、标签审计和训练建议。

配套的 24 条真实记录位于：

- [`examples/regular_examples_12.jsonl`](examples/regular_examples_12.jsonl)；
- [`examples/hard_examples_12.jsonl`](examples/hard_examples_12.jsonl)；
- [`examples/README.md`](examples/README.md) 给出逐条索引、字段解释和已发现的标签冲突。

这 24 条不是虚构例子，而是从 `multi-axis_part4_teacher_train_20260705.7z` 的真实 `teacher_gpt55.jsonl` 行中裁剪大数组后得到的可追溯记录；每条都保留完整题干、选项、真值、短参考答案和 GPT‑5.4 教师答案。

---

## 1. 先记住的十个结论

1. `qtrain_part01`～`qtrain_part08` 是 8 个可独立解压的存储分包，合起来才是完整训练问题集；它们不是 8 折，也不是 train/val/test。
2. qtrain 共 62 个完整问题块：5 个 `ts61`、29 个 varfeat regular、28 个 varfeat hard，实际共 76,999 道题。
3. 76,999 道题来自 19,250 条基础序列、38,500 个窗口；同一窗口通常生成两个 frame 问题，因此“问题数”不能当作独立时序数。
4. `anomaly_frame`、`normal_frame` 是提问视角，不是真实异常标签。真实标签读取 `target_output.fact_check.is_anomalous`。
5. `target_output.final_answer` 是窗口级短真值摘要，不是所有题型都可直接使用的题目答案。
6. 长教师答案应读取 `teacher_answer_llm.answer`；`teacher_gpt55.answers.jsonl` 中 `answer == model_answer`，`windows_0_answer` 才是短摘要。
7. 文件名虽然是 `teacher_gpt55*`，这批长答案的实际模型字段是 `gpt-5.4`；题干生成模型才是 GPT‑5.5。
8. JSON 行中存有 `causal_graph`，但当前学生推理提示并没有把它或 `prior_relations` 提供给模型；本批 legacy 数据的 `prior_relations` 实际为空。
9. `normal_series`、`series.labels`、根因、受影响通道、`abnormal_edges`、`causal_path` 和教师答案都属于标签/教师侧信息，真实推理不能直接读取。
10. 当前 part1 的 2,000 道留出题更适合作为开发评测集；归档没有独立的最终盲测集，也没有官方验证集。

---

## 2. 数据资产和集合关系

### 2.1 四类归档

| 归档 | 主要内容 | 正确用途 |
|---|---|---|
| `qtrain_part01_20260705.7z`～`qtrain_part08_20260705.7z` | 62 个训练问题块、时序副本、短答案、图像和浏览文件 | 训练问题侧数据 |
| `multi-axis_part4_teacher_train_20260705.7z` | 与 qtrain 同名块对应的长教师答案 | 自然语言监督；覆盖不完整，需对齐和去重 |
| `multi-axis_part5_ts_varfeat20k_20260705.7z` | varfeat20k 的 80 个正式问题级时序 shard，另有 1 个异常 overfull 备份 | 更大的 varfeat 源池；不能整体直接当训练集 |
| `multi-axis_part1_code_eval_20260705.7z` | 源码、脚本、配置、5,000 条 ts61 原始基础序列、2 个留出问题块和 478 条评测教师答案 | 复现生成链、训练检测器、开发评测 |

### 2.2 qtrain 的真实规模

| 来源 | 基础序列 | 窗口 | 问题 | 教师长答案原始行数 |
|---|---:|---:|---:|---:|
| `ts61` | 5,000 | 10,000 | 19,999 | 19,998 |
| 已选 `ts_varfeat20k` | 14,250 | 28,500 | 57,000 | 47,822 |
| **合计** | **19,250** | **38,500** | **76,999** | **67,820** |

67,820 是根级 summary 记录的教师输出原始行数，不等于 67,820 个已经严格去重并确认正确的监督样本。已知：

- 67,803 行 `model_answer` 非空，17 行为空；
- 不同目录的覆盖不均匀；
- 个别目录存在 999、1001、1003 等非名义数量；
- 有的目录为 0 或仅覆盖前缀；
- 问题文本有重复，不能仅靠问题字符串做唯一键。

训练前必须按目录和 `sample_id` 建立统一 manifest，并把重复且答案冲突的记录放入隔离表。

### 2.3 八个 qtrain 分包的区别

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

part05 少 1 条来自一个名义 4,000 题的 ts61 块实际只有 3,999 条。

八个压缩包的差异只是各自装了哪些完整块。单个块没有被切成 `.001/.002` 式压缩分卷，因此：

- 每个 `.7z` 可单独解压；
- 只读取 part01 得到的是训练集子集；
- 不能用 part01 作训练、part02 作验证；
- `qtrain_part03` 与目录名中的 `ts_varfeat20k_part03` 是两套不同编号。

### 2.4 part5 的准确集合关系

part5 中：

```text
80 个正式 shard × 1,000 行 = 80,000 条问题级时序记录
```

它们分为：

```text
57 个 shard → qtrain 的 varfeat 训练块
 2 个 shard → part1 的开发评测块
21 个 shard → 当前未分配
```

另有一个名称含 `.overfull_...` 的 1,532 行备份目录。它很可能来自重复运行或追加写入，默认必须排除，不能与正式 shard 同时读取。

21 个未分配 shard 不会自动变成训练集、验证集或测试集。若要使用，必须先固定用途和 manifest，避免将来把同一数据既当训练又当测试。

### 2.5 当前 split 应怎样定义

推荐将集合命名为：

```text
train        = qtrain 的 62 个问题块
dev_eval     = part1/question/question_eval 的 2 个问题块
final_test   = 尚未提供
unassigned   = part5 剩余 21 个正式 shard
excluded     = part5 的 .overfull_* 目录
```

若需要训练过程中的 validation：

1. 从 train 内按 `base_sample_id` 分组抽取 5%～10%；
2. 同一 `base_sample_id` 的所有窗口、frame、题型必须在同一 split；
3. 至少保证同一 `question_pair_id` 不跨 split；
4. 固化 `train_manifest.jsonl`、`val_manifest.jsonl`、`dev_manifest.jsonl`；
5. 不要反复查看 dev_eval 再调参，否则它会退化为验证集。

---

## 3. 两个数据族：ts61 与 varfeat20k

| 属性 | ts61 | varfeat20k |
|---|---|---|
| 基础序列数 | 5,000 | 20,000 |
| 通道数 | 固定 10 | 5～50，可变 |
| 序列长度 | 128～512，均值 317.71 | 128～512 范围生成；逐行读取 |
| 原始基础序列位置 | part1 `data/ts61/raw_series.jsonl` | 当前归档主要给出问题级 shard |
| qtrain 问题 | 19,999 | 57,000 |
| qtrain 块数 | 5 | 57 |
| regular/hard 命名 | 旧式块名未显式写 bank | 29 regular、28 hard |

`ts61` 中的 61 是生成随机种子，不是 61 个通道。`varfeat20k` 也不是“20,000 个特征”，而是 20,000 条可变特征数基础序列。

两者都可包含异常窗口和正常窗口。ts61 的每条完整基础序列在某处都注入过异常，但从完整序列中截出的局部窗口仍可能是正常的。

多变量 AXIS 若混合训练两族，必须支持动态 `C`：

- 时间 padding mask；
- 通道 padding mask；
- 每样本独立的通道集合；
- 不能把固定 10 通道写死；
- 不能假设不同样本的 `ch_3` 对应同一物理传感器。

---

## 4. 一条问题记录的粒度和标识符

### 4.1 四级粒度

```text
基础完整序列 base_sample_id
└── 窗口 source_window_sample_id / question_pair_id
    ├── anomaly_frame 问题 sample_id
    └── normal_frame  问题 sample_id
```

常见 ID：

```text
base_sample_id:
ts_varfeat20k_00_00013

question_pair_id:
ts_varfeat20k_00_00013_w001_0004_0036

sample_id:
ts_varfeat20k_00_00013_w001_0004_0036__anomaly_frame
```

字段用途：

| 字段 | 粒度 | 用途 |
|---|---|---|
| `base_sample_id` | 完整基础序列 | split 和防泄漏的首选分组键 |
| `source_window_sample_id` | 目标窗口 | 去重窗口、缓存时序编码 |
| `question_pair_id` | 目标窗口 | 关联两个 frame；通常等于窗口 ID |
| `sample_id` | 单道问题 | 连接问题和教师答案的首选键 |
| `question_id` | 题目模板实例 | 描述 bank/frame/type/family，不保证跨块全局唯一 |

### 4.2 易误读字段

- `question_frame_override` 才是明确的 frame 字段。
- 当前记录的 `question_difficulty` 实际常保存 `anomaly_frame` 或 `normal_frame`，并不保存 regular/hard。
- regular/hard 应从块目录名、`question_type` 或构建时 manifest 解析。
- `question_family` 是任务主题，如 `affected_scope`、`lead_lag`。
- `question_answer_type` 为 `choice`、`judgment` 或 `open`。

### 4.3 数值与标签

设一条序列：

```text
series.values: float [T,C]
series.labels: int/bool [T,C]
normal_series: float [T,C]
target_interval: {start,end}
```

区间采用半开区间：

```text
[start,end)
```

因此最后一个有效位置是 `end-1`，窗口长度是 `end-start`。

字段语义：

| 字段 | 含义 | 真实推理可见 |
|---|---|---:|
| `series.values` | 异常注入后的实际观测 | 是 |
| `series.labels` | 每时刻、每通道的真值标签 | 否 |
| `normal_series` | 未注入异常的反事实正常轨迹 | 否 |
| `target_interval` | 本题分析窗口 | oracle-window 设置中是 |
| `channels` | 通道 ID、尺度等元数据 | 基本元数据可见 |
| `causal_graph` | 生成器侧图 | 默认学生推理不可见 |

`series_*.jsonl` 不是“去重后的原始序列小文件”。它仍可包含完整 `series`、`normal_series`、`original_data` 和 `target_output`，只是省略部分问题生成字段。两条 frame 记录通常仍重复同一数值序列。若训练检测器，应按窗口或基础序列去重，不要把它当作问题数同等数量的独立时序。

---

## 5. 从旧标签到二维标签

legacy 数据进入当前 schema 时，目标是得到与观测矩阵同形状的 `[T,C]` 标签。

### 5.1 优先级

1. 若旧标签已经是形状正确的二维 `[T,C]`，直接使用。
2. 否则若存在 `normal_series`，计算逐点、逐通道差异：

   \[
   D_{t,c}=|X_{t,c}-X^{normal}_{t,c}|
   \]

3. 每个通道的阈值：

   \[
   threshold_c=\max(10^{-4},0.05(\operatorname{std}(X^{normal}_{:,c})+10^{-6}))
   \]

4. 当 `D_{t,c}>threshold_c` 时先标为 1。
5. 若旧标签是一维 `[T]` 且其中存在正标签，再与其作时间掩码 AND。
6. 若一维旧标签全为 0，不会用它把差异标签全部清除。
7. 若差异法没有发现异常，而旧标签为一维，则把该一维标签复制到全部通道。
8. 其他无法恢复的情况返回全零矩阵。

归档只保存转换后的 `series.labels`，没有保留“该行走了哪条转换分支”的 provenance。因此无法仅凭最终文件判断某个 `[T,C]` 标签是原生二维、差异恢复还是一维复制得到的。

### 5.2 `affected_channels`

对窗口 `[start,end)`，只要通道 `c` 在窗口内至少一个标签为 1，就进入：

\[
affected(c)=\mathbf{1}\left[\max_{t=start}^{end-1}labels_{t,c}>0\right]
\]

它不是“波动最大通道”，也不等于“全部因果下游通道”。即使只在一个时刻为 1，也会被计入。

窗口真假和 scope：

```text
affected_channels 为空     → normal
affected_channels 非空     → anomalous

1 个通道                  → node
2～3 个通道               → edge
4 个及以上                → subgraph
```

这里的 `edge` 只是“小规模多通道异常”类别，不保证恰好有一条因果边异常。

---

## 6. 图、abnormal_edges、causal_path 和 prior_relations

### 6.1 `causal_graph`

legacy 行通常保存：

```json
{
  "graph_type": "legacy_random_dag",
  "edges": [["ch_0","ch_17"],["ch_0","ch_11"]],
  "is_endogenous": "Exogenous"
}
```

它是合成生成器/旧元数据中的通道关系图。图存在不代表某条边在当前窗口发生异常。

### 6.2 当前 legacy 的 `abnormal_edges`

实际规则是：从 DAG 中选出所有“任一端包含根因通道”的边。它没有验证：

- 两端是否都受影响；
- 是否发生真实传播；
- 关系是否在窗口内破坏；
- 方向和领先滞后是否被观测支持。

因此它更准确地表示“与根因节点相邻的候选异常相关边”，不是高置信的异常边真值。

### 6.3 当前 legacy 的 `causal_path`

legacy adapter 直接令：

```text
causal_path = affected_channels
```

没有执行 DAG 路径搜索、拓扑排序或领先滞后分析。其顺序主要来自通道索引，不能解释为严格传播顺序。

### 6.4 `prior_relations`

`channels[*].prior_relations` 在 schema 中存在，但本批 varfeat20k/ts61 legacy 实际记录为空列表。它不能给当前模型提供有效关系先验。

### 6.5 对新架构的含义

建议分开报告三种设置：

| 设置 | 模型输入 | 现实含义 |
|---|---|---|
| `graph_free` | 仅观测序列、窗口、题目 | 默认、最接近未知关系的部署 |
| `provided_graph` | 外部业务确实已知的拓扑 | 只适用于部署时同样能获得该图 |
| `oracle_graph` | JSON 中保存的生成器 DAG | 上界/消融，不可与 graph-free 结果混报 |

`abnormal_edges`、`causal_path`、根因和受影响通道绝不能作为学生输入；它们是预测目标或教师侧标签。

---

## 7. 窗口是怎样选择的

### 7.1 候选窗口

窗口长度默认在 15～60 中随机选择。每条基础序列的随机候选尝试次数：

\[
\min(1000,(T-\text{min\_window\_len}+1)\times10)
\]

这表示“随机尝试次数”，不是最终保存窗口数：

- 不枚举全部窗口；
- 两次尝试可能得到同一 `[start,end)`；
- 候选会按位置去重；
- 大量候选最终不会保存。

对本批 `T=128～512`，实际上通常达到 1,000 次尝试。

### 7.2 从候选中保存

目标是每条基础序列保存 2 个窗口，优先兼顾：

- 1 个与异常标签相交的窗口；
- 1 个不含异常标签的窗口。

若某类候选不足，会从剩余候选补足，所以这不是不可违背的数学保证。实际 varfeat 基本接近一异常一正常；ts61 存在少量 1998/2002 式偏差。

### 7.3 图像

每个窗口生成一张高亮图，通常包括：

- 整条多通道序列和上下文；
- 通道 ID；
- 黄色目标区间；
- 目标区间内的红色曲线；
- 全局时间位置。

绘图时各通道会独立标准化，图中纵向幅度不应被当作原始量纲。

---

## 8. 一个窗口为什么有两个 frame

同一窗口复制成：

```text
...__anomaly_frame
...__normal_frame
```

二者共享：

- `question_pair_id`；
- `target_interval`；
- 数值序列；
- 真实窗口标签；
- 短真值摘要；
- 通常也共享高亮图。

区别只是出题方向：

- `anomaly_frame`：要求从“是否存在异常、根因、影响范围、异常形态”等方向审查；
- `normal_frame`：要求从“是否可解释为正常、告警是否可能误报、正常性是否足够稳定”等方向审查。

所以四种组合都合法：

| frame | 真实标签 | 含义 |
|---|---|---|
| anomaly_frame | anomalous | 从异常角度询问，窗口确实异常 |
| anomaly_frame | normal | 从异常角度询问，但正确结论可能是不支持异常 |
| normal_frame | normal | 从正常角度询问，窗口确实正常 |
| normal_frame | anomalous | 从正常角度质疑，但正确结论可能是否定正常性 |

frame 是避免“只看提问语气猜标签”的对抗式设计，不能作为标签。

---

## 9. regular、hard 和三种题型

### 9.1 三种 `answer_type`

| 类型 | 问题形式 | 直接答案格式 |
|---|---|---|
| `choice` | 四选一 | `Answer: A/B/C/D` |
| `judgment` | 对题干命题作判断 | `Yes.` 或 `No.` |
| `open` | 开放解释 | `Decision / Main evidence / Interpretation` |

判断题的 Yes/No 是对“题干命题”的真假作答，不等于窗口 `is_anomalous`。

### 9.2 模板任务不是最终题干

模板任务是一份结构化出题说明，通常含：

- `key`；
- `focus_type`；
- `instruction`；
- `template`；
- choice 的选项语义锚点。

GPT‑5.5 再结合图像、frame 和隐藏真值生成具体英文题干。因此同一个 family 可以有很多不同表述。

### 9.3 regular 模板规模

regular 是：

```text
2 个 frame × 3 种题型 × 每格 9 个任务条目 = 54 个模板条目
```

这不是“54 个互不重复 family”。同一 key 可出现在多个格子，甚至同一格中有两个不同侧重点的 `affected_scope`。

主要主题包括：

- anomaly/normality presence；
- root cause candidate 或 claim sufficiency；
- affected/anomaly scope；
- morphology；
- detector/false-alarm interpretation；
- stability/context/timing。

### 9.4 hard 模板规模

每个 frame：

```text
4 judgment + 4 choice + 8 open = 16
```

两个 frame 共 32 个模板条目。8 个主要 hard family：

- `lead_lag`；
- `propagation_path`；
- `relation_break`；
- `minimal_affected_set`；
- `counterfactual_exclusion`；
- `root_vs_follower`；
- `stage_localization`；
- `cross_channel_consistency`。

hard 表示推理结构更复杂，不表示异常幅度一定更大。

### 9.5 题型分布

| 来源 | 异常题 | 正常题 | choice | judgment | open | anomaly_frame | normal_frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| ts61 | 9,997 | 10,002 | 6,664 | 6,667 | 6,668 | 10,000 | 9,999 |
| varfeat train | 28,492 | 28,508 | 19,013 | 19,015 | 18,972 | 28,500 | 28,500 |
| **合计** | **38,489** | **38,510** | **25,677** | **25,682** | **25,640** | **38,500** | **38,499** |

按窗口去重后：

```text
异常窗口 19,245
正常窗口 19,255
```

题型和顶层真假很平衡，但具体 `question_family` 是从对应任务池随机抽取，并不保证 family 均衡。教师答案覆盖也不是均匀随机缺失，因此必须在“成功连接教师答案后的训练子集”上重新统计分布。

---

## 10. GPT‑5.5 生成题干的实际材料

GPT‑5.5 可看到：

1. 整条多通道高亮图；
2. `window_start`、`window_end`、窗口长度；
3. 当前 frame；
4. 当前 answer type；
5. 抽中的模板任务和 choice 语义锚点；
6. 隐藏真值摘要：是否异常、根因、受影响通道、scope、异常类型；
7. 随机用户角色风格。

题干生成提示不直接提供：

- `normal_series` 的逐点数值；
- `series.labels` 矩阵；
- 原始观测的逐点数值表；
- 完整 `causal_graph` 文本；
- `abnormal_edges`、`causal_path` 的完整 JSON；
- 已生成短答案；
- 长教师答案。

提示要求 GPT‑5.5 利用真值保证题目可答，但不能把答案直接泄露在题干中。

生成后会：

- 去除 `<think>` 和代码围栏；
- 清理 `Question:` 等前缀；
- 解析 choice 的 A/B/C/D；
- choice 选项不足时判为无效，过多时截断；
- judgment/open 主要检查非空；
- 写回 `question_id`、frame、type、family、choices 和 question。

现有实际链没有调用 `question_quality_expert.py` 对所有题目做第二模型统一复审。质量主要来自模板约束、choice 解析和失败跳过，因此训练前仍需语义审计。

---

## 11. 短参考答案是什么

`target_output.final_answer` 和 `windows[0].answer` 通常相同，由结构化真值确定性生成。

正常窗口常见形式：

```text
The interval is not anomalous. No root-cause channel or affected channel
should be assigned; observed channel movements should be treated as
normal/background behavior.
```

异常窗口常见形式：

```text
The interval is anomalous.
The root-cause channel is ch_3.
The affected/abnormal channels are ch_3.
The scope is one-channel.
The true anomaly type is downward_spike.
```

它的正确定位是：

> 低成本、确定性生成的窗口级真值摘要和后备答案。

它不是统一的题目直接答案：

- choice：字母另在 `target_output.fact_check.choice_answer`；
- judgment：短摘要没有对具体命题生成 Yes/No；
- open：摘要可能没有回答题目要求比较的具体对象。

它仍有用途：

- 教师长答案尚未生成时保存真值摘要；
- `questions_*.txt/.html` 人工抽查；
- 保存为 `teacher_gpt55.answers.jsonl.windows_0_answer`；
- 教师缺失时的后备文本；
- 检查长答案是否与异常真假、根因、影响通道一致。

---

## 12. 长教师答案怎样生成

教师模型重新作答，不是简单扩写短摘要。对异常记录，教师提示可包含：

- 题目和选项；
- target interval；
- `fact_check` 中的异常真假、根因、受影响通道、类型、scope、`abnormal_edges`、`causal_path`；
- `root_cause` 元数据；
- 目标窗口内全部观测值；
- 同位置的反事实 `normal_series`；
- 整条序列的高亮图。

默认脚本：

- `max_window_rows=0`，即目标窗口全部行；
- 数值保留 3 位小数；
- 使用全局位置；
- 教师答案生成实际模型字段为 `gpt-5.4`。

不同题型格式：

```text
choice:
Answer: B
<短解释>

judgment:
Yes.
<短解释>

open:
Decision:
This interval is anomalous.
Main evidence:
...
Interpretation:
...
```

教师可见反事实和值标签，而学生默认不可见。这会产生“教师解释用了学生无法复现的依据”的蒸馏风险。训练新 AXIS 时应检查教师文字是否引用只有反事实才能知道的结论，并尽量把监督改写成学生可见证据能够支持的表达。

### 12.1 两种教师文件

`teacher_gpt55.jsonl`：

- 保留完整问题记录；
- 增加 `teacher_answer_llm.answer/model/provider/latency_seconds/raw`；
- 早期样本可能有 `prompt_preview`；
- 有 `sample_id`，更适合安全 join。

`teacher_gpt55.answers.jsonl`：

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

这个精简文件没有可靠的 `sample_id`，不宜脱离原目录仅靠问题文本全局拼接。

---

## 13. 24 条真实记录

### 13.1 抽取设计

每个 bank 各 12 条：

```text
2 frame × 3 answer_type × 2 窗口真假 = 12
```

所以 regular 与 hard 各自都覆盖：

- 4 条 choice；
- 4 条 judgment；
- 4 条 open；
- 6 条 anomaly_frame、6 条 normal_frame；
- 6 条异常真值、6 条正常真值。

文件：

- [`regular_examples_12.jsonl`](examples/regular_examples_12.jsonl)；
- [`hard_examples_12.jsonl`](examples/hard_examples_12.jsonl)。

每行含：

```text
provenance
identifiers
bank / frame / answer_type / question_family
question / choices
target_interval / series_shape / channel_ids
causal_graph / prior_relations 摘要
gold 结构化真值
short_reference_answer
teacher.answer
```

大数组被省略只是为了便于阅读；`provenance.source_member` 和行号可回到原始整行。

### 13.2 样例揭示的 choice 冲突

8 条 choice 样例中有 3 条出现：

```text
fact_check.choice_answer != 教师答案第一行字母
```

具体是：

| ID | family | 规则字母 | 教师字母 |
|---|---|---:|---:|
| regular-02 | channel_stability | A | B |
| hard-03 | cross_channel_consistency | C | B |
| hard-04 | stage_localization | C | B |

这 8 条是分层样例，不是随机样本，不能据此报告全库 `3/8` 错误率。但它证明：

- 规则映射可能与 GPT‑5.5 最终生成的选项语义错位；
- hard 某些 family 会落入粗糙默认映射；
- 教师模型也可能出错；
- 任何一个来源都不能未经审计就当 canonical label。

全量 choice 训练前应把：

```text
实际选项文本
结构化真值
fact_check.choice_answer
教师第一行字母
```

放在一起核验。不一致样本应人工复核或排除。

---

## 14. 真实推理时哪些字段已知

| 信息 | JSON 中存在 | 当前学生提示实际可见 | 推荐真实推理 |
|---|---:|---:|---:|
| `series.values` | 是 | 是，仅目标窗口数值；可选图像 | 是 |
| `target_interval` | 是 | 是 | oracle-window 评测是；端到端需模型先预测 |
| `question`、`choices` | 是 | 是 | 是 |
| 通道 ID | 是 | 是 | 是 |
| `causal_graph` | 是 | 否 | 默认未知；另做 provided/oracle 实验 |
| `prior_relations` | 是但实际为空 | 否 | 无有效信息 |
| `series.labels` | 是 | 否 | 否 |
| `normal_series` | 是 | 否 | 否 |
| `root_cause`、`synthetic_label` | 是 | 否 | 否 |
| `fact_check` | 是 | 否 | 否 |
| `abnormal_edges`、`causal_path` | 是 | 否 | 否 |
| 短答案、教师答案 | 是 | 否 | 否 |

代码层面有两条直接证据：

1. `student_answer_provider.py` 只组织观测窗口值、题目、可选 AXIS 模型提示和图像说明，并显式移除教师真值。
2. `prompts.py` 虽有 `include_causal_graph` 参数，但当前实现没有将图写入 prompt；`include_channel_roles` 和 `include_channel_relations` 也被直接丢弃。

因此不能因为行中存有 `causal_graph` 就声称“当前模型推理已知真实 DAG”。

---

## 15. 多变量 AXIS 的推荐输入和输出

### 15.1 阶段 A：异常检测/窗口提议

输入：

```text
X              float [B,T,C]
time_mask      bool  [B,T]
channel_mask   bool  [B,C]
```

可选：

```text
external_graph        # 仅部署时确实已知
channel_metadata      # 不含真值关系
```

输出：

```text
anomaly_score         float [B,T,C] 或 [B,T]
window_proposals      [start,end,score]
channel_scores        float [B,C]
```

监督：

```text
series.labels         [B,T,C]
窗口是否异常
affected channel mask [B,C]
```

不要把 qtrain 的两个 frame 当成两条独立检测器样本；它们共享同一窗口。

### 15.2 阶段 B：oracle-window QA

输入建议：

```text
完整或裁剪后的观测序列 X
target_interval 或 window mask
time_mask / channel_mask
question tokens
choice tokens（choice 时）
可选高亮图或 AXIS encoder hints
```

推荐保留完整序列上下文并用 window mask 标目标区间，因为题目和图像生成时使用了窗口前后上下文。若只输入裁剪窗口，应把它单独定义为 ablation。

输出主任务：

```text
choice    → A/B/C/D + 简短解释
judgment  → Yes/No + 简短解释
open      → 决策、证据、解释
```

辅助结构化头：

```text
is_anomalous
root_cause_channel / root mask
affected_channels mask
anomaly_type
anomaly_scope
```

正常窗口的 root/type/scope 应使用空值 mask，而不是创建字符串 `"none"` 类别。

### 15.3 阶段 C：端到端真实推理

端到端模型不能假设 `target_interval` 已知：

```text
完整序列
→ 检测器提出窗口
→ 对每个候选窗口生成 AXIS hints
→ QA 模型回答
```

应分别报告：

- `oracle-window`：使用真值窗口，测问答能力；
- `predicted-window`：使用检测器窗口，测完整系统；
- 窗口召回失败会如何传递到 QA。

只报告 oracle-window 不能证明模型具备完整异常发现能力。

---

## 16. 推荐训练目标

一个可操作的多任务损失：

\[
\mathcal{L}=
\lambda_{det}\mathcal{L}_{det}
\lambda_{root}\mathcal{L}_{root}
\lambda_{aff}\mathcal{L}_{affected}
\lambda_{type}\mathcal{L}_{type}
\lambda_{scope}\mathcal{L}_{scope}
\lambda_{qa}\mathcal{L}_{text}
\lambda_{fmt}\mathcal{L}_{format}
\lambda_{cons}\mathcal{L}_{consistency}
\]

其中：

- `L_det`：时间×通道检测；
- `L_root`：根因通道；
- `L_affected`：多标签受影响通道；
- `L_type`：异常类型；
- `L_scope`：node/edge/subgraph；
- `L_text`：教师答案 next-token；
- `L_format`：choice/judgment/open 格式；
- `L_consistency`：文本决策与结构化头一致。

训练顺序建议：

1. 用基础序列/去重窗口训练时序编码器；
2. 用结构化真值训练检测、根因、affected、type、scope；
3. 用有教师答案且通过审计的问题训练文本回答；
4. 混合 regular 和 hard 做 curriculum；
5. 最后加入模型自己提出的窗口做 exposure，减少 oracle-window 依赖。

---

## 17. 训练前统一 manifest

推荐每条可训练问题至少保存：

```json
{
  "split": "train",
  "block_name": "...",
  "sample_id": "...",
  "base_sample_id": "...",
  "question_pair_id": "...",
  "bank": "regular",
  "frame": "anomaly_frame",
  "answer_type": "choice",
  "question_family": "affected_scope",
  "question_path": "...",
  "question_row": 14,
  "teacher_path": "...",
  "teacher_row": 14,
  "has_teacher": true,
  "teacher_nonempty": true,
  "label_audit_status": "pass"
}
```

对齐顺序：

1. 优先直接读取 part4 的完整 `teacher_gpt55.jsonl`；
2. 用 `sample_id` 与 qtrain 问题核对；
3. 再核对 `question_id`、`question_pair_id` 和题干哈希；
4. 不要跨目录只按行号拼接；
5. 不要仅靠问题字符串全局 join；
6. 精简 `.answers.jsonl` 只作辅助，因为没有稳定 ID。

重复处理：

- 同一 `sample_id`、答案完全相同：保留一条并记录来源；
- 同一 `sample_id`、答案不同：放入冲突表；
- 教师空答案：不能进入文本 SFT；
- 问题有而教师无：可用于结构化监督或留作未标注问题；
- 教师有而问题键无法匹配：隔离，不做位置猜测。

---

## 18. 答案审计规则

### 18.1 choice

必须同时检查：

- 选项是否恰好 A～D；
- `choice_answer` 指向的选项语义是否符合结构化真值；
- 教师第一行是否为 `Answer: [A-D]`；
- 教师字母与规则字母是否一致；
- 教师解释是否支持所选选项。

不一致时不能简单规定“教师永远正确”或“规则永远正确”。

### 18.2 judgment

从教师第一行解析 Yes/No，再检查题干的肯定/否定方向。禁止使用：

```text
is_anomalous=true  → Yes
is_anomalous=false → No
```

这种机械映射。

### 18.3 open

检查：

- 是否含三个要求的 section；
- Decision 是否与窗口真值一致；
- 是否直接回答 family 的具体问题；
- 根因/affected/type 是否与 `fact_check` 一致；
- 是否声称学生不可见的反事实为“观测证据”；
- 时间位置是否使用全局坐标。

---

## 19. 评测设计

### 19.1 part1 开发评测分布

| 指标 | 数量 |
|---|---:|
| regular / hard | 1,000 / 1,000 |
| anomalous / normal | 1,000 / 1,000 道题 |
| choice / judgment / open | 664 / 670 / 666 |
| anomaly_frame / normal_frame | 1,000 / 1,000 |
| 有教师答案 | 478 |

这对应 500 条基础序列、1,000 个窗口、2,000 道题。1000 个窗口中异常/正常各 500。

### 19.2 结构化指标

- time-point AUROC/AUPRC；
- channel-level affected F1；
- window recall/precision/IoU；
- root cause top-1/top-k；
- anomaly type accuracy/macro-F1；
- scope accuracy。

### 19.3 问答指标

- choice accuracy：仅在审计后 canonical label 上；
- judgment accuracy；
- open 的 anomaly decision accuracy；
- root/affected/type 抽取 F1；
- explanation factual consistency；
- frame robustness：同一窗口两个 frame 的结构化结论应一致；
- regular/hard、family、真假、scope、异常类型分组结果。

### 19.4 图输入实验

至少分开：

```text
graph_free
provided_graph
oracle_graph
```

不得把 oracle graph 的提升写成现实推理能力提升。

---

## 20. 已知风险和设计注意事项

1. **教师覆盖选择偏差**：有教师答案的 67,820 原始行不是对 76,999 问题的均匀随机抽样。
2. **choice 标签冲突**：实际 24 条样例已经发现规则字母与教师字母不一致。
3. **frame 泄漏**：若训练数据中 frame 与真假意外相关，模型可能学提问语气；应按配对窗口评估。
4. **窗口 oracle 假设**：qtrain 问答默认目标区间已知。
5. **重复数值**：两个 frame、`questions` 和 `series` 文件都可能重复同一序列。
6. **legacy 图标签粗糙**：`abnormal_edges`、`causal_path` 不应作为严格传播真值。
7. **反事实蒸馏差距**：教师见 `normal_series`，学生不见。
8. **通道身份不跨样本固定**：`ch_0` 是样本内索引，不是统一业务传感器。
9. **未调用全量质量专家**：题目需再审计。
10. **图片缺失/空文件**：应以 manifest 和实际可读性检查为准，并支持从数值重绘。
11. **旧 validator 兼容**：部分旧代码要求 `evidence_card`，而正式问题导出可能没有；应从观测重算或修改 loader，不能用真值回填。
12. **归一化泄漏**：不可用 `normal_series` 计算测试归一化统计。

---

## 21. 最小可执行工作流

```text
1. 解压 qtrain 8 包
2. 扫描 62 个问题块，生成 question manifest
3. 扫描 part4，按 sample_id 建 teacher index
4. 去重并输出 conflict / empty / unmatched 报告
5. 按 base_sample_id 固定 train/val
6. 保留 part1 question_eval 为 dev_eval
7. 全量审计 choice 字母和 judgment 首行
8. 生成学生可见 input，不含 labels/normal/truth
9. 先训时序与结构化头，再训文本回答
10. 分别评估 oracle-window 与 predicted-window
11. 分别报告 graph-free 与 oracle/provided graph
12. 保存最终 manifest、统计和代码版本
```

推荐输出目录：

```text
prepared/
├── train_manifest.jsonl
├── val_manifest.jsonl
├── dev_manifest.jsonl
├── teacher_conflicts.jsonl
├── teacher_unmatched.jsonl
├── teacher_empty.jsonl
├── choice_label_audit.jsonl
├── judgment_label_audit.jsonl
├── dataset_statistics.json
└── provenance.json
```

只有完成 manifest、对齐、去重和标签审计后，76,999 道题才应被视为可控的数据资产，而不是“把全部 JSONL 拼起来就能训练”的现成表。
