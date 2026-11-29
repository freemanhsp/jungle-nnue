# 棋盘分支尺度与早期训练诊断

依据 [0010 决策](../../decisions/0010-pikafish-signal.md)，固定方案见 [施工计划](plan.md) 和 [配置](../../../configs/experiments/pikafish-signal-v1.json)。15次已在ad86e9b完成，见 [结果与后续建议](results.md)、[逐步诊断](diagnostics.json) 和 [复核](verification.json)。只读现有 train/dev，旧模型/结果不变。

从主项目根目录，在协议和实现已提交且工作树干净时执行：

~~~sh
.venv/bin/python -B scripts/explore_signal.py artifacts/data/pikafish-task-v1/prepared --output artifacts/runs/pikafish-signal/v1
python3 -B -S scripts/verify_signal_results.py artifacts/runs/pikafish-signal/v1 artifacts/data/pikafish-task-v1/prepared
python3 -B -S scripts/analyze_signal_results.py artifacts/runs/pikafish-signal/v1 artifacts/data/pikafish-task-v1/prepared --output artifacts/runs/pikafish-signal/v1/analysis.json
~~~

输出目录须不存在，失败输出也保留。完整概率和专用诊断断点留在 artifacts；本目录保存轻量结果。诊断断点携带 gain，不能按旧浮点模型格式加载，不提供生产推理/量化接口。
