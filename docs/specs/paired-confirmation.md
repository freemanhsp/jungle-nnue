# 双监督实验的首次 E 确认

更新日期：2026-11-30。主比较沿用 [0014 执行方案](../experiments/supervision-feature-study/plan.md)，不改变数据、训练或选点。

scripts/confirm_paired_supervision.py 提供 freeze 和 evaluate 两个动作。训练与保存概率复核通过后，先绑定实际训练／核验／数据哈希到 configs/experiments/paired-confirmation-v1.json 并提交。freeze 不打开 E，记录全部 30 份断点、参数规格、种子、所选步数、D 选定 NNUE 路线及推理代码哈希；再提交 frozen-models.json 才执行 evaluate。

evaluate 要求干净提交、冻结配置及代码、训练证据、全部模型和数据 manifest 一致，然后才建立首次运行标记并打开 E。输出目录已存在（包括未完成尝试）即拒绝覆盖；实现故障不得以无痕重跑消除第一次记录。无质量驱动修改、训练或 A/B/C 再评价。

E 使用已在 train／D 校验的独立 float64 NumPy 前向，避免再运行一遍 Torch E 推理。四个稀疏模型沿用稀疏求和，固定 CNN 使用 im2col 卷积；E 不用于更改路径或数值容差。每份模型保存有序三概率；行身份和分量由已冻结数据文件哈希绑定。

主指标为硬结果分量 CE，三种子先各自计算每分量损失，再平均损失，不平均概率形成新集成。六个预定主比较包含监督主效应、位置／关系交互效应、共享与基础／近容量对照，以及 CNN 软与 F1 软。配对分量 bootstrap 10,000 次、random.Random(3952)，共享分量抽样序列；每项 Bonferroni 双侧覆盖率 1−0.05/6，排序后采用零起始 floor((B−1)*q)，索引 41／9957。区间全负才支持相应改善；共享须两项对照都通过。近似区间仅对本批固定训练及来源材料成立。

行 CE／准确率／Brier、硬 W−L MSE、教师软 CE／KL／W−L MSE、均匀与训练先验及来源搜索均为辅助。D 所选最终 NNUE 路线在 E 前冻结，存在性和 CNN 为控制；即使 E 排名不同也不重新选择。本批不产生棋力结论。

scripts/verify_paired_evaluation.py 只读保存 E 概率、冻结数据和模型哈希，独立复算指标、种子平均、六项效应及百分位区间。没有模型推理、NPZ 读取或训练。完成首次评价与复算即收束，实际轻量报告随后更新状态。
