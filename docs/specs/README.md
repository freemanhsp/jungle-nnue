# 规范入口

当前已建立 V201 观察、开发数据、F1/F2 开发特征和浮点模型规范；正式规则及 F1/F2 协议仍待确定。

| 后续文档 | 应明确的内容 | 当前状态 |
|---|---|---|
| `ruleset-v1.md` | 地形坐标、初始摆法、移动与吃子优先级、终局与历史规则 | 待确认 |
| `position-format.md` | 棋子、颜色、格子索引、序列化与必要历史信息 | 待设计 |
| [features.md](features.md) | 特征语义、索引、激活条件、视角和更新机制 | F1 开发 v1；尚无真实增量更新 |
| [potential-captures.md](potential-captures.md) | 来源几何捕获子集与 F2 旗标 | F2 开发候选已核验；非完整规则状态 |
| [shared-captures.md](shared-captures.md) | 128 项跨位置共享捕获关系 | 手算/模型接口通过；预测收益待测 |
| [research-dataset.md](research-dataset.md) | 旧材料隔离、保留 test、嵌套训练档位 | 扩充数据与结构复核已完成 |
| [dataset-schema.md](dataset-schema.md) | 观察字段、标签/来源、开发分组切分与版本约束 | 开发 v1 已建立；正式数据协议待定 |
| [model-format.md](model-format.md) | 导出权重、版本、数值范围、推理一致性要求 | F1 浮点 JSON 与断点 v1 |
| [training-selection.md](training-selection.md) | dev 分量等权选权重、旧配置兼容 | 三个选择/隔离用例通过 |
| [reserved-evaluation.md](reserved-evaluation.md) | 已提交协议、冻结权重与标准库保留测试评分 | dev 数值核对通过；test 等协议提交后评估 |

规范供不同语言实现共同使用。确认后的文档需区分已决定内容与待定问题，记录版本和兼容性变化。原始规则说明是需求起点，尚未解决的歧义见 [status.md](../status.md)。
