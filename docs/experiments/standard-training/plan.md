# 新标准教师四条件训练与冻结核验

记录日期：2026-12-01。依据[0022](../../decisions/0022-standard-teacher-training.md)。

按既定[训练配置](../../../configs/experiments/standard-training-proposal-v1.json)，12次训练已在4f7faa8干净树完成，各512次更新；全部确认材料保持未评分。此时只把训练结果视为开发现象，不改选点、预算或结构。

核验实现位于standard_training_verification.py；标准库度量和便携评价接口位于standard_evaluation.py，旧冻结评价器／规则／搜索与教师桥保持既定版本。实际核验前提交实现与本协议。

核验全部曲线检查点与最早开发KL最小值、断点条件／种子／数据身份、初始状态、参数更新、文件哈希及共同批次顺序；恢复12断点，并在全部399训练／102开发非终局行比较Torch、独立NumPy及标准库导出预测，独立复算分量软CE／熵／KL／效用误差及开发走法指标。核验不执行优化，不打开确认材料。

核验通过后将实际结果、轻量核验及全部12模型路径／SHA清单纳入Git；模型本体和完整预测仍在artifacts/runs/standard-training/v1。确认和共同搜索另作协议，所有权重先冻结，不按确认结果回选模型。
