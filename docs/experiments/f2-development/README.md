# F2 潜在捕获开发比较

日期：2026-11-29。固定九次开发比较已完成。F2 逐行概率指标略好，但准确率、每局等权结果与潜在捕获子集未改善；当前不支持可靠特征收益。依据 [0004](../../decisions/0004-f2-development-comparison.md) 与 [F2 规范](../../specs/potential-captures.md)，不是正式论文测试协议。

先读 [这两个实验在验证什么](purpose.md) 理解输入、训练和对照，再读 [实际结果与分析](results.md)。[原始汇总](comparison-result.json)、[复核记录](verification.json) 与 [说明用局面](example.json) 随 Git 保存。

本轮问题：在相同棋盘、公共上下文、结果标签与训练设置下，显式潜在捕获旗标是否改善开发预测？这种变化是否也能由较大 F1 获得，计算成本增加多少？

## 事先固定的配置

使用原 katago-none-development-v1 的 train 1,623 行/43 局、dev 233 行/11 局，不换规则、标签、种子划分或增加数据。每个模型从随机初始化开始训练，不使用初次 F1 权重做 F2 微调。

| 模型 | 特征索引 | 隐藏宽度 | 参数 | 作用 |
| --- | --- | --- | --- | --- |
| F1-H64 | 1008 | 64 | 65,859 | 基础位置表示 |
| F2-H64 | 2016 | 64 | 130,371 | 同宽度加入被捕获旗标 |
| F1-H128 | 1008 | 128 | 131,715 | 参数量接近 F2 的容量对照 |

三组都有相同 17 维公共输入；F2 与 F1-H128 的参数差约 1.03%，这是近似对照，不是相同网络形状。种子固定为 1729/1730/1731，总共九次。Adam lr=0.003、batch=256、CPU 两线程、12 epoch，最终都用第 12 轮，不挑最优 dev 轮次。

协议：[f2-development-v1.json](../../../configs/experiments/f2-development-v1.json)。共享逻辑：[comparison.py](../../../src/jungle_nnue/comparison.py)，沿用同一训练、断点与独立 CPU 推理流程。每次输出新目录，保存所有 trial 配置、逐轮指标、预测和权重；主仓库只保存轻量证据。

## 执行

```sh
.venv/bin/python -B scripts/compare_features.py \
  artifacts/data/katago-none-development-v1/prepared \
  --output artifacts/runs/f2-development/comparison-v1
```

需主项目 training 依赖；Windows 使用 .venv\Scripts\python.exe。配置固定不含机器路径。独立标准库推理仍可使用 scripts/predict_f1.py，按导出 feature_schema 自动提取 F1 或 F2；该脚本历史名称保留。

## 分析边界

保存每个种子原权重 CE/accuracy/Brier、对局组 CE 差、带/不带潜在捕获的开发行子集、旗标训练覆盖，以及特征提取和完整 Python 推理耗时。三个种子的均值/标准差只观察训练波动，不代表 233 行为独立样本或已证明显著性。

两个开发子集依据同一固定 F2 关系生成，适用于三个模型，不是具有独立真值的新专项测试集。F2 旗标从棋盘计算，不包含教师或真实标签；所有模型学习来源自弈分布的对局结果。

规则子集已通过四个小用例及 [5,568 个棋盘来源差分](capture-validation.json)。共享模型已通过 F1 两个集成用例和一个 F2 稠密/稀疏、断点/导出用例。九次训练、恢复、导出与全部 1,856 行独立 CPU 对照通过，详见结果。没有增量、量化、搜索或棋力验证。本轮结束后先消化与讨论正式设计，不自动增加数据或训练。
