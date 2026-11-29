# 数据、上下文与特征覆盖：执行计划

日期：2026-11-30。依据 [0011](../../decisions/0011-data-supervision-study.md)。本批先执行数据准备，模型协议在实际规模确认后冻结；不通过新test成绩挑方案。

## 问题与文件

1. 当前F1/上下文差异集中在哪些来源、阶段、子力与效用条件？共享捕获关系究竟有多少独立对局支持？
2. 保持原规则和最终W/L/D标签，扩大独立分量是否改善F1/共享关系的开发预测？
3. 只给上下文、加入16项棋种存在性、只给棋盘和完整F1分别表现怎样？

复用原V201筛选、特征、分组和分量权重；[新数据逻辑](../../../src/jungle_nnue/data/supervision_study.py)、[薄入口](../../../scripts/prepare_supervision_study.py)、[数据协议](../../../configs/data/supervision-study-v1.json) 和 [抽样配置](../../../configs/data/supervision-source-v1.json) 独立维护。轻量报告保存在本目录，原始产物在 artifacts/data/data-supervision-v1/ 及 artifacts/runs/data-supervision/，旧模块与数据不覆盖。

## 数据预算与隔离

按归档成员清单选择未抽取过的20个时期，每期字典序前8片，共160 NPZ；选期为所有未用且至少8片的时期排序后的等距20点，无标签查看。已核对成员大小共891,340,856字节，预计约800万原始行。单成员上限16MiB，候选上限10万行。处理时一次流式读取一个NPZ；复用历史完整归档校验，不重复下载或全量解包。

准备阶段估计数分钟至约20分钟、新增磁盘小于2GB；若超过候选上限、出现超过20局的新巨型关联分量或无法形成至少250/550/80/80分量的Small/Medium/D/C，则保留可行性报告并停止本批训练，不放宽规则或重抽到满意。

历史80＋40片重新筛出的候选仅提供game hash和棋盘族锚，再补最初开发train/dev。联合图中含历史非训练对局的分量整体隔离；若新数据桥接到旧训练，受影响旧行也移出本轮。Small尽可能保留旧训练行，Medium包含Small再加完全无历史关联的新训练分量。与任一历史材料相连的新行不用于扩容。原文件不修改，报告实际损失及分量ID变化。

全新分量按其最早来源时期分入预定五档，档内按SHA256(7439:group_id)排序，以70%/15%/余量分配新增train、D、C，分量整体划分。D/C共同用于不同规模；C只在准备阶段检查格式、规模、来源、划分，不输出模型预测。后续训练器只读Small/Medium/D。图隔离仅保证已抽取候选的关联，不能声称排除了全归档隐藏关联。

## 审查口径

历史train/dev保持原划分；按来源目录时期、在场棋子1–8/9–12/13–16、源turn_index小于64/64–127/至少128、行棋方和棋效用小于−0.05/近零/大于0.05列出支持量与W/L/D。turn_index是源动作编号，不能直接称为完整走子步数；目录时期不是逐行精确生成模型身份。

每个分量等权，其内部按原行权重分配质量；切片报告限制在该子集后的质量、组数与指标，不能把同一分量出现在多个切片当独立样本。逐列上下文分布、F1位置/共享关系的独立分量支持、D中未见与最多10分量支持特征均记录。稀疏覆盖只是解释线索，不自动证明因果。

复用已保存的F1及54参数线性上下文三个种子dev预测，核对result/预测哈希及逐行身份。它们按历史整轮选择，不能当作本轮新消融或与新检查点直接合并。另有输入消融须重新训练。

## 执行命令

在主项目根目录运行：

    python3 scripts/sample_dataset.py ../references/research/datasets/katago-animalchess-2025/selfplay.zip --config configs/data/supervision-source-v1.json --output artifacts/data/data-supervision-v1/source
    python3 scripts/prepare_supervision_study.py --source artifacts/data/data-supervision-v1/source --output artifacts/data/data-supervision-v1/prepared

代码、测试、协议先提交。三项独立风险用例覆盖跨历史测试的桥接隔离、非均匀组大小的手算统计以及缺少test文件仍能完成历史审查。实际数据另检查哈希、嵌套和交集，不重复算法测试或训练旧模型。
