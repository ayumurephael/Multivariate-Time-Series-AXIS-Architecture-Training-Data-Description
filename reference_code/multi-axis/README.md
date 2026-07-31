# MultiAXIS 项目结构

此目录是当前多变量 AXIS 工作的单一本地工作区。

## 当前工作

- `src/mvaxis/`：MultiAXIS 库代码，包括数据生成适配器、证据卡、提示构建、区间提议、LLM 评估，以及 TimeRCD/AXIS 检查点加载。
- `configs/`：实验和 LLM 配置文件。
- `scripts/`：可运行的实验脚本。
- `scripts/remote_tools/`：用于远程 GPU 机器的 SSH/SCP 辅助脚本。
- `external_checkpoints/`：当前工作流程中使用的已下载第三方或预训练检查点。
- `outputs/`：生成的数据、日志、报告、案例研究和可视化结果。

## 遗留代码与参考资料

- `legacy/AXIS_repo/`：原始 AXIS 代码库的一份保留副本，MultiAXIS 需要它，尤其是原始的 `TimeSeriesEncoder`。
- `legacy/TSAD_dataset_gen-axis/`：原始 AXIS/ChatTS 合成数据生成器的一份保留副本。`scripts/generate_from_legacy_axis.py` 默认使用此路径。
- `references/TimeRCD/`：公共 TimeRCD 实现的本地只读参考副本。当前工作流程使用的是 `external_checkpoints/` 下的检查点，而非直接使用此源码树。

## 当前关键产出物

- `outputs/runs/legacy_axis50_original/data/test.jsonl`：使用原始 AXIS 多元 DAG 生成器生成的 50 个样本。
- `outputs/runs/legacy_axis50_original/timercd_multi_interval_eval_test_after_move.json`：目录迁移后的 TimeRCD 多检查点评估结果。
- `outputs/runs/legacy_axis50_original/timercd_multi_interval_overlap_detail.json`：每个案例的提议/真实区间重叠详情。
- `external_checkpoints/timercd/best_model/pretrain_checkpoint_best_multi.pth`：TimeRCD 多检查点，包含 `ts_encoder` 和 `anomaly_head`。

------

# Multi-axis

Multi-axis 是一个用于多元 AXIS 风格异常解释的本地工作空间。
它结合了：

- 多通道时间序列数据生成
- AXIS 风格的区间提议和异常头
- 基于高亮窗口的问题生成
- 教师和学生答案生成
- 答案审核与修复
- 保留旧版 AXIS 参考资料以作对比

此目录是活跃的工作树。它有意包含本地专用产出物，如检查点、生成数据和实验结果。发布到 GitHub 的快照是经过修剪的副本，不含这些大型结果。

## 主要工作流

### 1. 数据集和问答生成

- 生成多变量合成数据
- 将旧版 AXIS 风格数据转换为当前模式
- 为同一高亮窗口构建配对问题：
  - `anomaly_frame`
  - `normal_frame`

代表性脚本：

- `scripts/mvaxis_generate_doflow_dataset.py`
- `scripts/mvaxis_generate_legacy_axis_dataset.py`
- `scripts/mvaxis_generate_question_images.py`

### 2. 教师和学生答案

- 使用 API 模型生成教师答案
- 使用本地或远程 LLM 配置生成学生答案
- 保持答案格式一致，便于后续评估

代表性脚本：

- `scripts/mvaxis_generate_teacher_answers.py`
- `scripts/mvaxis_run_raw_qwen_answers.py`

### 3. 答案审核与修复

- 对照问题和参考事实审核答案质量
- 标记小问题、错位和不良答案
- 可选择修复严重问题，同时保留原始答案

主入口：

- `mvaxis_answer_audit/answer_audit_workflow.py`

### 4. 编码器和提示训练

- 训练异常头和区间提议模型
- 训练提示桥接 / 嵌入对齐模块
- 评估基于真实区间和提议的解释流程

代表性脚本：

- `scripts/mvaxis_train_anomaly_head.py`
- `scripts/mvaxis_train_embedding_bridge.py`
- `scripts/mvaxis_run_llm_explanation.py`

## 项目布局

### 核心代码

- `src/mvaxis/`
  主要库代码，涵盖模式定义、生成、问题构建、答案提供者、区间提议、提示头、LLM 客户端、HTML 报告和评估。

### 可运行脚本

- `scripts/`
  面向任务的入口点。目前此文件夹混合了：
  - 稳定工作流脚本
  - 一次性实验运行器
  - 绘图工具
  - 旧兼容别名

### 审核工具

- `mvaxis_answer_audit/`
  问答/答案审核工作流、报告和修复管道。

### 配置文件

- `configs/`
  LLM 配置、训练配置、冒烟测试配置以及机器特定的本地模型配置。API 配置应优先使用环境变量，如 `OPENAI_API_KEY` 或 `DEEPSEEK_API_KEY`。

### 本地专用大型数据

- `outputs/`
  生成的问题、答案、图表、HTML 预览和审核报告。
- `checkpoints/`
  本地训练检查点。
- `external_checkpoints/`
  已下载的第三方检查点。
- `data/`
  本地冒烟测试或小型工作数据集。

### 参考资料

- `legacy/`
  保留的旧版 AXIS 和 TSAD 生成代码，用于比较和部分复用。
- `references/`
  只读本地参考资料，如 TimeRCD。

## 当前文档

- `PROJECT_STRUCTURE.md`
  重要目录的简短说明。
- `WORKFLOW_SCRIPTS.md`
  主要工作流脚本的说明。
- `WORKFLOW_GAPS.md`
  当前流程中已知的缺口或待清理项。

## 推荐工作约定

对于新工作，请将这些视为规范路径：

- 库逻辑：`src/mvaxis/`
- 可运行工作流：`scripts/`
- 审核与修复：`mvaxis_answer_audit/`
- 生成产出物：`outputs/`

新配置文件尽量采用环境驱动，避免在 `outputs/` 之外引入新的结果文件。

## 默认学生评估组语义

对于未来的学生答案评估，默认使用以下图像策略：

- 每个组都应包含图像输入
- `score_text*` 组使用原始窗口图像外加异常分数文本
- `score_image*` 组使用异常分数曲线图像
- `score_text_image*` 组使用异常分数曲线图像外加异常分数文本

操作上，保持以下解释：

- `all_hints` / `no_global_hints` / `no_channel_hints`：
  原始窗口图像 + 相应的提示配置
- `raw_image`：
  原始窗口图像，不含 AXIS 提示
- `score_text_*`：
  原始窗口图像 + 分数文本，带相应的提示配置
- `score_image_*`：
  异常分数曲线图像，带相应的提示配置
- `score_text_image_*`：
  异常分数曲线图像 + 分数文本，带相应的提示配置

历史备注：

- 本工作区中的旧运行并不总是遵循此规则
- 特别是一些旧的 `all_hints` / `no_global_hints` 风格运行是纯文本的（`data(str)` + 提示），没有图像
- 在将旧产出与新产出进行比较时，请先检查保存的运行上下文，不要直接将它们视为可比较的

## 未来评估合约默认项

对于未来的教师对齐学生评估，始终默认保留以下三个指标作为必需摘要：

- `overall_with_open_acc`
- `explicit_answer_rate`
- `judgment_true_f1`

解释：

- `overall_with_open_acc` 仍是主要的顶层问答指标。
- `explicit_answer_rate` 是必需的，因为格式漂移否则可能将真实行为差异隐藏在解析失败之后。
- `judgment_true_f1` 是必需的，因为最重要的故障模式之一是将异常区间报告为正常。

将这些与现有的按类型准确率表并列。如果可用，也请跟踪：

- `open_decision_anomalous_f1`
- `answer_first_rate`
- `finish_reason`
- `hit_max_new_tokens`

## 提示对齐冒烟测试协议

在检查 AXIS 提示是否真正有帮助而不仅仅是扰动语言模型时，使用固定的冒烟数据集并比较：

- `无提示`
- `真实提示，ct=16，scale=0.05`
- `真实提示，ct=16，scale=0.10`
- `真实提示，ct=16，scale=0.20`
- `打乱提示，ct=16，scale=0.05`
- `打乱提示，ct=16，scale=0.10`
- `打乱提示，ct=16，scale=0.20`

评估规则：

- 真实提示运行应相对于无提示运行提高答案质量
- 打乱提示运行不应提供相同的增益

对于此冒烟协议，暂时不要更改训练损失。将其视为接口就绪后的仅评估对齐检查。

对于此协议中的每次运行，总结：

- `overall_with_open_acc`
- `judgment_true_f1`
- `open_decision_anomalous_f1`
- `answer_first_rate`
- `finish_reason`
- `hit_max_new_tokens`

## outputs

时序数据现在有：

- data_600_0529
- ts_data(1w条)
