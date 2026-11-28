# 数据、模型与运行输出

本机已有 `runs/data-adaptation/` 的有限数据审计输出，轻量记录归档到 [数据适配报告](../docs/experiments/data-adaptation/README.md)。运行目录与详细样例默认由 Git 忽略，不随 clone 提供；后续按需要建立 `data/`、`models/` 和其他 `runs/<experiment-id>/`。

原始大数据、处理后的数据、checkpoint、模型权重和完整运行日志放在此处。它们仍需要持久保存与备份，Git 忽略不等于可以丢弃。存储及备份方式后续确定。

实验配置维护在 `configs/`。支撑论文结果的轻量记录，如代码与数据版本、环境摘要、指标表、模型索引和分析，保存到 `docs/experiments/<experiment-id>/`。记录应包含原始产物的相对位置和必要校验值，形成可追溯关系。

不同实验使用不同 ID，恢复运行与最佳评估模型应能明确区分。具体产物格式在训练器实现时确定。
