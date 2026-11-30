# 双监督 NNUE／固定 CNN 实验接口

更新日期：2026-11-30。依据 [执行方案](../experiments/supervision-feature-study/plan.md)，实际数据绑定见 [准备报告](../experiments/supervision-feature-study/preparation.md)。

实际运行遇到 CNN 批量 float32 评估舍入超出独立前向容差，按 [数值修复记录](../experiments/supervision-feature-study/numerical-repair.md) 将 CNN eval 计算统一为 float64，训练和保存权重保持 float32；六份 CNN 全部重放，24 份 NNUE 原计算不变并保留来源。正式机器协议与输出更新为 paired-supervision-v2.json／artifacts/runs/paired-supervision/v2，原 v1 故障记录保留。

四个稀疏模型使用原 StudyNetwork：存在性 H64、位置 F1 H64、F1＋128 共享捕获 H64、位置 F1 H72。参数分别为 2,371／65,859／74,051／74,091；共享沿用既有 jungle-f2-shared-capture-context-v1，不改变关系定义。

固定 CNN 输入为 N×22×9×7，先 16 个“行棋方／对方×棋种”位置通道，再 mask、己方穴、对方穴、己方陷阱、对方陷阱、河流。棋盘索引 square=y*7+x。两层 3×3、16 输出通道、padding=1、stride=1，每层 clip[0,1]；按通道／y／x 展平，拼接 17 公共值，Linear1025→64、clip[0,1]、Linear64→3。参数 71,363，不加入策略头、搜索、历史或教师预分析。

所有标签为行棋方 W/L/D。硬标签优化读取 target_wld；软标签优化读取 search_wld。数据输入、原权重、分量、顺序完全相同。公共 fit 按源权重派生分量总质量相等、均值为一的训练权重；CE 每批除以实际批次大小。soft 只替换优化目标，训练／D 的检查点评价与权重选择始终用硬结果。三种子与 4096 步／19 检查点固定；同种子所有条件批次哈希相同，同架构硬／软初始权重哈希相同。

研究断点 schema=jungle-paired-value-checkpoint-v1，包含 spec、state、selected_step、provenance。它不承诺生产引擎兼容或续训。每份模型保存 D 的全部检查点概率、选中 train／D 概率及选中断点；不保存每一步权重。稀疏 NumPy 求和及 CNN NumPy im2col／矩阵乘独立前向，float64 与 Torch float32 最大概率误差要求 ≤1e-5，恢复误差要求零。

准备数据核验通过后，先用固定 CNN 的 256 行／64 更新检查前向与吞吐，不查看 D 指标或 E。使用两倍吞吐预测余量，累计新增训练不超过两小时，新产物不超过 2 GB。全部实际条件统一执行；不因速度临时改深度或更新步数。推理成本另测每份模型前 128 条 D 的三次 CPU2 单行完整路径，包含输入验证、构建、前向和 softmax，排除加载／IO；不与旧 Python 独立增量计时混用。

主统计是硬结果分量 CE；辅以行 CE、准确率、Brier、W−L MSE 与同教师分布的软 CE／KL／W−L MSE。教师一致性不当作实际结果校准或棋力。独立脚本 scripts/verify_paired_training.py 复算保存曲线、最早选点、全部选中概率和匹配哈希；不推理模型或打开 E。首次 E 接口在冻结阶段另行绑定。

运行入口：scripts/run_paired_supervision.py。机器协议 configs/experiments/paired-supervision-v1.json。大文件位于 artifacts/runs/paired-supervision/v1，Git 只保留配置与轻量结果。
