# 新标准教师确认执行计划

记录日期：2026-12-01。依据[0023](../../decisions/0023-standard-confirmation.md)。

运行恢复：v1在GPU枚举阶段返回0响应；保留失败目录，采用同样样本／预算的[v2恢复配置](../../../configs/experiments/standard-confirmation-v2.json)并申请系统GPU访问。详情见[恢复记录](device-recovery.md)。

输入是0021的固定4盘、115个确认候选，以及0022冻结的12份模型。原始包、确认结构、教师版本、模型清单、运行实现全部绑定SHA；规则、教师桥、旧实验及权重不修改。

standard_confirmation.py负责新确认根评分、独立谱系／合法性／换方核验、非终局权重、全部模型预测与固定指标；standard_evaluation.py提供已验证的便携前向和标准库度量。CLI为scripts/confirm_standard_training.py。

运行前提交[配置](../../../configs/experiments/standard-confirmation-v1.json)及实现。先运行run，再运行verify复算保存概率与原生目标视角，最后归档实际结果。大产物位于artifacts/runs/standard-confirmation/v1与teacher-v2/v1/standard-confirmation-v1-root，Git只保存轻量证据。
