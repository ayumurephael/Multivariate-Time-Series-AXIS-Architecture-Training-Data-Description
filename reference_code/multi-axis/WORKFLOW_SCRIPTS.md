# 多元 AXIS 脚本

此目录保留原始实验脚本，并为当前多元工作流添加更清晰的别名。

## 数据生成

- `scripts/mvaxis_generate_doflow_dataset.py`
  生成 DoFlow 风格的多变量 SCM/DAG 数据，附带合成异常标签和教师解释。`generate_synthetic.py` 的别名。
- `scripts/mvaxis_generate_legacy_axis_dataset.py`
  导入原始 AXIS/TSAD 数据集生成器，将其输出转换为多元 AXIS QA 模式，并写入训练/验证/测试 JSONL 文件。`generate_from_legacy_axis.py` 的别名。

## 训练

- `scripts/mvaxis_train_anomaly_head.py`
  训练 AXIS TimeSeriesEncoder 以及多变量异常区间头。`train_axis_interval_proposal.py` 的别名。
- `scripts/mvaxis_train_embedding_bridge.py`
  冻结本地 LLM，仅训练 AXIS 嵌入-提示桥接/Perceiver。`train_axis_embedding_bridge.py` 的别名。

## 评估与解释

- `scripts/mvaxis_run_llm_explanation.py`
  在真实区间或异常头提议区间上运行 LLM，写入指标、原始响应和提示示例。`run_llm_on_proposals.py` 的别名。
- `scripts/mvaxis_run_hint_ablation.py`
  在同一划分上运行四种文本提示消融：所有文本提示、无通道提示、无全局提示、无证据卡。

## 输出布局

远程运行应将生成产出写入：

- `outputs/runs/<运行名称>/`，用于报告、JSONL 响应、原始示例和运行清单。
- `outputs/runs/<运行名称>/checkpoints/`，用于桥接检查点。

`/root/shared-nvme/axis_project/scripts` 下的远程 shell 包装器将日志保存在 `/root/shared-nvme/axis_project/runs/logs`，PID 保存在 `/root/shared-nvme/axis_project/runs/pids`。



