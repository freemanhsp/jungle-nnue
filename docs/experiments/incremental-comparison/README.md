# NNUE 增量计算对照

日期：2026-11-29。状态：已在 9867c4a 干净工作树完成十二份权重、2,496 个转移的固定对照。输出与撤销一致，首层运算下降但 Python 完整路径未加速，见 [实际报告](results.md)、[结果](result.json) 与 [独立复核](verification.json)。起始问题：Pikafish 的双视角/增量逻辑用于当前斗兽棋模型，能保持预测不变吗，完整推理能快多少？

设计依据见 [Pikafish 完整链路分析](../../references/pikafish-strategy.md)。当前模型只读取单一行棋方视角；新双视角是两份缓存，预测仍只用当前一份，不改变后层输入或模型容量。公共上下文按实际观察重算，不从一方伪造另一方的上下文。

## 固定对照

复用共享关系 screening-v2 的 full F1-H64、原旗标-H64、共享-H64、容量 F1-H72，各种子 1729/1730/1731，共十二份权重。只读取 research-v2 的 train/dev，不读取已观察 test。固定协议记录数据、权重和来源哈希，代码/配置先提交，再执行。

| 推理方法 | 首层计算 | 要回答的问题 |
| --- | --- | --- |
| 单视角全量 | 每行提取后重新求和 | 既有独立 CPU 基准 |
| 单视角差量 | 当前规范视角的新增/移除 ID | 换方造成大量 ID 改变，朴素增量是否更慢 |
| 双固定视角全量 | 两份缓存每步重建 | 额外维护两份表示的对照 |
| 双固定视角差量 | 棋子按固定格子变化更新两份；关系先全量提取，再差量加减 | 加减首层能省多少，关系提取是否抵消收益 |

四种均使用同一权重、激活、17 维上下文与输出层。差量保留未裁剪值，栈保存原状态；撤销恢复包括棋盘、视角、上下文、索引与累加器。共享/旗标关系初版仍全量检测，不能声称完整关系局部更新或搜索引擎已完成。

## 数据与测量边界

先按 game hash、原 turn_index 和来源排序消除同一原时刻重复，分量/规则一致且相邻完整走子相差 2 才连接；有间隙时新建段，不推测丢失走法。新观察经纵向翻转并换符号，恢复到前一方坐标，再核对一次移动/吃子几何。首行视角只定义参考方 A/B，不恢复真实红蓝身份或完整历史状态。

初步找到 train 2,157/dev 339 个相邻转移，共 2,496；连续段 1,622/260。执行时重新核对完整 train/dev 身份与所有候选，不用标签选择速度有利案例，也不写入新训练数据。

每份模型核对四种输出与全量参考，允许绝对概率误差 1e-9；逐层撤销和分支复走验证恢复。计时固定三轮、轮换方法顺序，模型加载和每段初始化单独记录；主要测前进状态切换及预测，另报撤销时间、首层加减项数、初始化和增量维护成本。缓存初建不能算成每步都免费，短段来自稀疏抽样，不代表真实搜索树负载。

初步预计本机一至两分钟以内、无新增训练/下载、产物为轻量统计。计时和较多真实状态差分是研究实验，独立入口运行；少量单元/接口检查验证换方、捕获/远处关系、未裁剪状态、撤销与错误输入保护，不扩充重复压力用例。

## 工程分工与提交

1. 来源分析与比较问题：本说明和参考审查单独提交。
2. src/jungle_nnue/accumulators.py 维护模型首层缓存与恢复；src/jungle_nnue/data/transitions.py 建立观察转移；src/jungle_nnue/incremental_comparison.py 负责固定协议、对照、计时及证据；scripts/compare_incremental.py 为薄 CLI。
3. configs/experiments/incremental-comparison-v1.json 固定身份/方法/预算；docs/specs/accumulators.md 记录接口边界；tests/test_accumulators.py 用少量独立风险场景验收。代码、配置、测试和直接文档一起提交。
4. 实际执行后，原始细项在 artifacts/runs/incremental-comparison/v1/，轻量摘要和报告随 Git 保存，再提交结果与导航。

不修改原参考快照、旧数据、训练权重或首次 holdout 结果。若输出相同但整体没有加速，同样保留结果，不因它未达预期扩大训练或修改指标。

## 执行入口

[缓存规范](../../specs/accumulators.md) 和 [固定配置](../../../configs/experiments/incremental-comparison-v1.json) 已建立。代码/配置提交并确认工作树干净后，从主项目执行：

```sh
python3 -B -S scripts/compare_incremental.py artifacts/data/katago-none-research-v2/prepared --screening artifacts/runs/shared-relations/screening-v2 --check-only
python3 -B -S scripts/compare_incremental.py artifacts/data/katago-none-research-v2/prepared --screening artifacts/runs/shared-relations/screening-v2 --output artifacts/runs/incremental-comparison/v1
```

只需标准库与已准备数据/导出模型，不导入训练器或 PyTorch。check-only 核对身份和真实转移，不运行模型。原始差分轨迹与计时留在 artifacts/，没有新训练或 test 推理。v1 已存在，复现时指定新输出目录；严格复现本轮代码可使用结果所记的 9867c4a 版本，协议和模型身份仍须一致，工作树保持干净。
