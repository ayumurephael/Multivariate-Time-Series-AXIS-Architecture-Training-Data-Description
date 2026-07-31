# 实际 JSONL 样例说明

本目录给出从 `multi-axis_part4_teacher_train_20260705.7z` 中抽取的真实记录：

- `regular_examples_12.jsonl`：12 条 regular；
- `hard_examples_12.jsonl`：12 条 hard。

每个文件都按以下 12 个组合各取 1 条：

```text
2 个 frame
× 3 种 answer_type
× 2 种真实窗口状态
= 12 条
```

因此每个文件同时覆盖：

- `anomaly_frame`、`normal_frame`；
- `choice`、`judgment`、`open`；
- `gold.is_anomalous=true`、`false`。

这是一组为了看清字段和语义而设计的分层样例，不是随机抽样，不能用它估计全数据集比例。

## 1. 为什么样例不是原始整行的原样复制

原始 `teacher_gpt55.jsonl` 每一行还带有：

- 整条 `series.values`；
- 完整 `[T,C]` 的 `series.labels`；
- `normal_series`；
- `original_data` 中的重复数值；
- 图像和生成过程元数据；
- 教师接口原始返回对象。

这些字段使单行非常大。为了让样例可以直接阅读，本目录保留题目、选项、标识符、形状、图信息、真值、短答案和完整教师答案，省略大数组与接口原始返回。

每条样例的 `provenance` 保存：

- 来源压缩包；
- 压缩包内成员路径；
- 原文件的 1-based 行号；
- 对应问题索引。

需要数值矩阵时，可以据此回到原始 `teacher_gpt55.jsonl` 行。这里的“字段裁剪”只影响展示，不代表原始训练记录缺少时序值。

## 2. 样例字段

| 字段 | 含义 |
|---|---|
| `example_id` | 本样例集中的编号 |
| `provenance` | 能定位原始记录的来源信息 |
| `identifiers.sample_id` | 问题记录 ID，含窗口和 frame |
| `identifiers.base_sample_id` | 原始完整时序 ID；数据划分应优先按它分组 |
| `identifiers.question_pair_id` | 同一窗口两个 frame 的配对 ID |
| `bank` | `regular` 或 `hard` |
| `frame` | 提问视角，不是异常标签 |
| `answer_type` | `choice`、`judgment` 或 `open` |
| `question_family` | 模板任务主题 |
| `question`、`choices` | 实际题干和选项 |
| `observed_input_metadata` | 窗口、长度、形状和通道 ID；大数组已省略 |
| `stored_optional_metadata.causal_graph` | 原 JSON 中保存的生成器图 |
| `stored_optional_metadata.channels[*].prior_relations` | 通道先验关系；本批实际样例均为空 |
| `gold` | 标签侧真值，不应直接送给真实推理模型 |
| `short_reference_answer` | 确定性生成的窗口真值摘要，不一定直接回答当前题目 |
| `teacher.answer` | 完整 GPT‑5.4 长教师答案 |
| `teacher.first_nonempty_line` | 教师答案第一条非空行 |

## 3. 24 条记录索引

### regular

| ID | frame | 题型 | family | 窗口真值 | `sample_id` | 教师答案开头 |
|---|---|---|---|---:|---|---|
| regular-01 | anomaly_frame | choice | root_scope | normal | `ts_varfeat20k_00_00093_w002_0261_0286__anomaly_frame` | `Answer: A` |
| regular-02 | normal_frame | choice | channel_stability | normal | `ts_varfeat20k_00_00033_w002_0089_0131__normal_frame` | `Answer: B` |
| regular-03 | anomaly_frame | choice | affected_scope | anomalous | `ts_varfeat20k_00_00205_w001_0373_0391__anomaly_frame` | `Answer: B` |
| regular-04 | normal_frame | choice | anomaly_scope | anomalous | `ts_varfeat20k_00_00173_w001_0001_0052__normal_frame` | `Answer: B` |
| regular-05 | anomaly_frame | judgment | anomaly_scope | normal | `ts_varfeat20k_00_00033_w002_0089_0131__anomaly_frame` | `No.` |
| regular-06 | normal_frame | judgment | normality_presence | normal | `ts_varfeat20k_00_00093_w002_0261_0286__normal_frame` | `Yes.` |
| regular-07 | anomaly_frame | judgment | anomaly_presence | anomalous | `ts_varfeat20k_00_00139_w001_0311_0328__anomaly_frame` | `Yes.` |
| regular-08 | normal_frame | judgment | timing_alignment | anomalous | `ts_varfeat20k_00_00205_w001_0373_0391__normal_frame` | `No.` |
| regular-09 | anomaly_frame | open | root_candidate_comparison | normal | `ts_varfeat20k_00_00197_w002_0002_0019__anomaly_frame` | `This interval is normal.` |
| regular-10 | normal_frame | open | stability_profile | normal | `ts_varfeat20k_00_00105_w002_0024_0081__normal_frame` | `This interval is normal.` |
| regular-11 | anomaly_frame | open | root_claim_sufficiency | anomalous | `ts_varfeat20k_00_00013_w001_0004_0036__anomaly_frame` | `This interval is anomalous.` |
| regular-12 | normal_frame | open | normal_uncertainty | anomalous | `ts_varfeat20k_00_00013_w001_0004_0036__normal_frame` | `This interval is anomalous.` |

### hard

| ID | frame | 题型 | family | 窗口真值 | `sample_id` | 教师答案开头 |
|---|---|---|---|---:|---|---|
| hard-01 | anomaly_frame | choice | root_vs_follower | normal | `ts_varfeat20k_03_00100_w002_0091_0141__anomaly_frame` | `Answer: A` |
| hard-02 | normal_frame | choice | minimal_affected_set | normal | `ts_varfeat20k_03_00100_w002_0091_0141__normal_frame` | `Answer: A` |
| hard-03 | anomaly_frame | choice | cross_channel_consistency | anomalous | `ts_varfeat20k_03_00172_w001_0106_0159__anomaly_frame` | `Answer: B` |
| hard-04 | normal_frame | choice | stage_localization | anomalous | `ts_varfeat20k_03_00172_w001_0106_0159__normal_frame` | `Answer: B` |
| hard-05 | anomaly_frame | judgment | counterfactual_exclusion | normal | `ts_varfeat20k_03_00194_w002_0046_0070__anomaly_frame` | `Yes.` |
| hard-06 | normal_frame | judgment | counterfactual_exclusion | normal | `ts_varfeat20k_03_00194_w002_0046_0070__normal_frame` | `Yes.` |
| hard-07 | anomaly_frame | judgment | relation_break | anomalous | `ts_varfeat20k_03_00234_w001_0141_0164__anomaly_frame` | `Yes.` |
| hard-08 | normal_frame | judgment | propagation_path | anomalous | `ts_varfeat20k_03_00234_w001_0141_0164__normal_frame` | `Yes.` |
| hard-09 | anomaly_frame | open | counterfactual_exclusion | normal | `ts_varfeat20k_03_00063_w002_0072_0088__anomaly_frame` | `This interval is normal.` |
| hard-10 | normal_frame | open | relation_break | normal | `ts_varfeat20k_03_00063_w002_0072_0088__normal_frame` | `This interval is normal.` |
| hard-11 | anomaly_frame | open | minimal_affected_set | anomalous | `ts_varfeat20k_03_00000_w001_0028_0065__anomaly_frame` | `This interval is anomalous.` |
| hard-12 | normal_frame | open | lead_lag | anomalous | `ts_varfeat20k_03_00000_w001_0028_0065__normal_frame` | `This interval is anomalous.` |

## 4. 小样例已经暴露的标签风险

下面比较选择题记录中的：

- `gold.choice_answer`：规则代码按预设选项语义生成的字母；
- `teacher.answer` 第一行：GPT‑5.4 阅读实际生成选项后给出的字母。

| ID | family | `choice_answer` | 教师字母 | 一致 |
|---|---|---:|---:|---:|
| regular-01 | root_scope | A | A | 是 |
| regular-02 | channel_stability | A | B | 否 |
| regular-03 | affected_scope | B | B | 是 |
| regular-04 | anomaly_scope | B | B | 是 |
| hard-01 | root_vs_follower | A | A | 是 |
| hard-02 | minimal_affected_set | A | A | 是 |
| hard-03 | cross_channel_consistency | C | B | 否 |
| hard-04 | stage_localization | C | B | 否 |

这 8 条是刻意分层挑选的小样本，不能据此声称全数据集有 `3/8` 的错误率。它只能证明一件事：`choice_answer` 与教师字母并不天然等价，尤其 hard 映射和生成后选项需要全量复核。

训练选择题分类头前，至少应：

1. 从教师答案第一行解析字母；
2. 与 `fact_check.choice_answer` 比较；
3. 结合实际选项语义和结构化真值确定最终 canonical label；
4. 不一致样本进入人工复核或暂时排除；
5. 输出审计后的 `choice_label_audit.jsonl`，不要覆盖原始文件。

## 5. 判断题不能用窗口真假直接当答案

判断题问的是“题干中的命题是否成立”。因此：

```text
窗口 anomalous
≠ 判断题必然 Yes
```

例如 normal-frame 可能询问“该窗口是否足够正常”，真实窗口异常时正确答案往往是 `No.`。相反，某些反事实题即使窗口正常，也可能因为“移除某通道不会改变正常结论”而回答 `Yes.`。

判断题的直接监督应从教师答案第一行解析 `Yes.`/`No.`，再做语义一致性检查；不能从 `gold.is_anomalous` 机械转换。

## 6. 图字段不是默认学生输入

样例保留了 `causal_graph`，只是为了展示原始记录确实存有它。当前学生提示构建代码：

- 不把 `causal_graph` 写入学生提示；
- 不把 `prior_relations` 写入学生提示；
- 本批 legacy 记录的 `prior_relations` 实际为空。

如果新架构显式读取图，必须把实验命名为 `oracle_graph` 或 `provided_graph`，并与只看观测序列的 `graph_free` 设置分开报告。
