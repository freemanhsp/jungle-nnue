# 冻结CNN共同搜索对照方案

方案日期：2026-12-01。

要验证：原小CNN离线优势是否在相同搜索深度下仍有走法/整盘表现价值？同时新开局的F1/手工对照帮助识别是否仅开局改变。当前不重新选择模型或特征，不用两个开局估算人类棋力。完整边界见[0019](../../decisions/0019-cnn-common-search.md)。

输入/成本规则由[配置](../../../configs/experiments/cnn-search-cost-v1.json)固定。75完整非终局的CNN概率与原22平面构造/独立NumPy计算核对；六个状态×三评价器×2/4层用于成本，先提交再执行。成本选择只决定可完成的共同目标深度，不观察比赛结果。

工程位置：src/jungle_nnue/engine/cnn.py只加载冻结权重、编码原输入和输出W−L；cnn_match.py负责有界试跑/新配对开局/完整棋谱；cnn_match_verification.py用既有全起终点规则、PV叶值和AND/OR终局证明独立复核。入口是scripts/run_cnn_matches.py与scripts/verify_cnn_matches.py。前向检查会复用原训练模块的架构/独立NumPy函数，但不调用训练器或读取数据集。

本机使用已有训练虚拟环境执行：

```sh
.venv/bin/python -B scripts/run_cnn_matches.py probe --protocol configs/experiments/cnn-search-cost-v1.json
.venv/bin/python -B scripts/verify_cnn_matches.py artifacts/runs/cnn-common-search/v1/probe --output artifacts/runs/cnn-common-search/v1/probe/verification.json
```

探测完成并冻结正式配置后才执行matches。新增测试只覆盖新的白方输入映射/WLD尺度与共同深度中断不落子；原14项引擎快速回归已通过。真实前向、成本和对局不纳入默认单元测试。

成本结果：75状态最大前向差4.44e-16；CNN/F1/手工单次中位65.93/79.96/2.86微秒（Python编码和各自CPU推理均计入）。36次搜索全部完成，耗时7.04秒；12局完整四层保守预测1873.74秒，大于事前1800秒上限，因此按规则固定完整两层（预测39.27秒）。[成本证据](cost.json)与[复核](cost-verification.json)保存实际数字，不能据单次Python计时写成NNUE原生增量性能结论。

正式[比赛配置](../../../configs/experiments/cnn-common-matches-v1.json)绑定原成本、两个新开局和冻结权重，12局均为完整两层，不与0017的完整四层结果直接合并。

```sh
.venv/bin/python -B scripts/run_cnn_matches.py matches --protocol configs/experiments/cnn-common-matches-v1.json
.venv/bin/python -B scripts/verify_cnn_matches.py artifacts/runs/cnn-common-search/v1/matches --output artifacts/runs/cnn-common-search/v1/matches/verification.json
```
