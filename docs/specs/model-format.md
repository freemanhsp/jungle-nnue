# F1/F2 浮点模型与断点格式

日期：2026-11-29。独立推理实现：[inference.py](../../src/jungle_nnue/inference.py)；训练、保存与导出：[training.py](../../src/jungle_nnue/training.py)。

## 可移植 JSON

F1 schema 为 `jungle-f1-float-json-v1`、feature_schema 为 [F1 v1](features.md)；F2 schema 为 `jungle-f2-float-json-v1`、feature_schema 为 [F2 v1](potential-captures.md)。二者严格匹配，必需字段包含 hidden、rules、classes=`[win,loss,draw]`、activation=`clip_0_1`、source_dtype=`float32` 与 weights；provenance 记录原断点哈希、开发集 manifest 哈希和 epoch。非当前规则、schema 不匹配、维度错误、非有限权重拒绝加载。

[共享捕获关系](shared-captures.md) feature_schema 为 jungle-f2-shared-capture-context-v1，JSON schema 为 jungle-f2-shared-float-json-v1。查表 N=1136，其余字段及断点格式相同。共享关系 H64 为 74,051 参数，近似容量对照 F1-H72 为 74,091；旧两种 schema 保持兼容。

| weights 字段 | 形状 | 含义 |
| --- | --- | --- |
| pieces | N×H | 稀疏查表行；F1 N=1008，F2 N=2016（位置加旗标） |
| context | H×17 | 每个隐藏单元的公共输入权重 |
| hidden_bias | H | 隐藏偏置 |
| output | 3×H | 按赢/输/和排列的输出权重 |
| output_bias | 3 | 输出偏置 |

公式：`h=clip(sum(pieces[id])+context*g+hidden_bias,0,1)`，`logits=output*h+output_bias`，输出为减去最大 logit 后的稳定 softmax。参数数为 `(N+21)*H+3`。F1-H64 为 65,859 参数（原始 float32 共 263,436 字节），F2-H64 为 130,371 参数，F1-H128 为 131,715 参数。JSON 带可读十进制与结构开销；没有量化或二进制压缩。

PyTorch 使用 float32。标准库推理使用 Python float（通常 float64），在同一观察上核对三项概率；开发配置容差为绝对误差 1e-5。独立评估不调用 torch/NumPy，数值对照不代表搜索、增量推理或棋力已经验证。

## PyTorch 断点

沿用初次断点 schema `jungle-f1-checkpoint-v1`，以 feature_schema 区分 F1/F2；保存模型 state_dict、Adam 状态、训练配置、完成 epoch、torch/shuffle RNG 状态与数据 manifest 哈希。加载使用 `torch.load(map_location='cpu', weights_only=True)` 并严格匹配特征与模型维度。当前读取器保留对初次 F1 断点/JSON 的兼容。

指定 [dev 选择](training-selection.md) 时，epoch、模型、优化器和 RNG 均对应所选轮次；最大训练轮次仍在配置中。报告保留最后一轮指标与选择依据，避免混用最佳权重和最后优化器状态。

继续训练时需核对数据/配置，恢复优化器、两个 RNG 和 epoch；当前提供底层保存/加载接口及续一步一致性测试，没有自动续训 CLI。推理只需导出的 JSON。跨平台的浮点实现与依赖版本可能影响训练复现，当前仅验证本机 CPU。
