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
