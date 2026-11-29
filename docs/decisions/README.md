# 重要决策

记录已经作出的、会影响后续开发或研究的重要选择。候选方案和开放问题分别维护在项目目标、状态或相关规范中。

采用 `NNNN-short-name.md` 命名，每条记录包含日期、状态、问题、决定、原因、影响和回退方式。

| 决策 | 状态 |
|---|---|
| [0001 工作区与主仓库组织](0001-workspace-layout.md) | 已采用 |
| [0002 参考源码快照随主仓库交付](0002-reference-source-snapshots.md) | 已采用 |
| [0003 外部规则下的离线开发任务](0003-offline-development-task.md) | 已采用；F2 开发候选见 0004，正式协议待定 |
| [0004 F2 潜在捕获与容量开发对照](0004-f2-development-comparison.md) | 已采用为开发候选；正式协议待定 |
| [0005 共享捕获关系与扩大对局筛选](0005-shared-relations-screening.md) | 已采用本轮边界；先开发筛选再冻结协议 |
| [0006 对齐训练与主评价统计权重](0006-align-group-training.md) | 一次有界共同修订；旧 24 次结果保留 |
| [0007 冻结观察任务三组保留测试](0007-frozen-observation-holdout.md) | 已按冻结内容执行；未满足共同收益条件，保留全部结果 |
| [0008 Pikafish 特征与网络迁移](0008-pikafish-adaptation.md) | 已执行39次训练与新保留检验；完整组合未支持收益 |
| [0009 迁移稳定性开发诊断](0009-pikafish-stability.md) | 60次诊断/逐轮复核完成；粗档改善，全部新组主CE仍高于F1 |
