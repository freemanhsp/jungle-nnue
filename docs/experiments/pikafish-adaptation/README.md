# Pikafish 特征与网络迁移

本轮直接回答用户的问题：尽量组合 Pikafish 中适合斗兽棋的输入与 NNUE 机制，效果究竟如何？

- [固定问题、对照与施工计划](plan.md)
- [实际新数据与隔离](data.md)
- [首次新保留评价与冻结权重](evaluation.md)
- [输入、网络与导出规范](../../specs/pikafish-adaptation.md)
- [采用决策](../../decisions/0008-pikafish-adaptation.md)
- [原源码特征信息](../../references/pikafish-features.md)

代码分别维护在包内特征、模型、标准库推理、训练与数据准备模块；scripts 仅作入口。完整数据、模型、曲线和逐行预测留在 artifacts，轻量证据随 Git 记录。首次独立评价前冻结全部所选权重；结果与验证记录在完成后追加。
