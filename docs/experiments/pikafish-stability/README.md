# Pikafish 迁移稳定性探索

原始问题：完整16档方案为何训练集迅速拟合、开发集恶化？减小模型、合并档位、共享参数或加入正则化能否改善？

[决策0009](../../decisions/0009-pikafish-stability.md) 固定本轮边界，[计划](plan.md) 说明20组对照，[模型规范](../../specs/pikafish-stability.md) 定义头映射、共享修正与加权贡献。60次训练与逐轮独立复核已完成，[结果](results.md) 保存全部候选、失败分析及后续设计修正；[轻量汇总](development-summary.json)、[复核](verification.json) 和 [派生诊断](diagnostics.json) 随Git交付。

从主项目根目录执行，Windows将.venv/bin/python替换为.venv/Scripts/python.exe：

~~~sh
.venv/bin/python -B scripts/explore_stability.py artifacts/data/pikafish-task-v1/prepared --output artifacts/runs/pikafish-stability/v1
python3 -B -S scripts/verify_stability_results.py artifacts/runs/pikafish-stability/v1 artifacts/data/pikafish-task-v1/prepared --output artifacts/runs/pikafish-stability/v1/verification.json
python3 -B -S scripts/analyze_stability_results.py artifacts/runs/pikafish-stability/v1 artifacts/data/pikafish-task-v1/prepared --output artifacts/runs/pikafish-stability/v1/diagnostics.json
~~~

训练要求当前协议与HEAD一致且工作树干净。未完成输出可用--resume恢复，必须保持相同提交、协议及来源；完整旧结果不覆盖。历史复核根据保存的训练提交检查代码，不加载模型，不需要PyTorch或原test。

本轮训练提交233f61b；要重做训练使用新的输出目录，要恢复当时未完成输出则使用当时提交。分析脚本要求verification.json已通过并匹配原始result哈希；只读train/dev和保存结果，不载入模型。公开摘要逐字节复制原result，复核中的哈希指向该原始结果。

每个trial包含最佳断点与JSON、train-probe、dev-predictions、dev-metadata、21轮gzip概率轨迹和含原硬标签指标/分档贡献的result。轨迹头绑定dev元数据文件和来源顺序；trial结果绑定全部产物哈希。所有大产物留在artifacts，轻量汇总/复核及分析随Git交付。本轮没有新的test或棋力结论。
