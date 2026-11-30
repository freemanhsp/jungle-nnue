# 来源参照诊断：原始网络、搜索和冻结 F1

实验协议日期：2026-11-30。用户认可下一步安排后执行的有界来源诊断。先提交实现与协议，再在干净工作树运行；不是再次选择特征或训练模型。

## 回答的问题

在同一批开发局面上，生成时 CNN 网络的静态 W−L、生成时搜索的 W−L，以及冻结位置 F1 的 W−L，对实际最终结果的误差各有多大？按局面阶段、子力、效用和来源时期看，差距出现在哪里？

这可以提供来源系统参照，不能估计理论最优 CE、证明某网络超过普通人，或成为外部模型未见数据的公平排行。来源 CNN 和小型 F1 的结构、输入、训练覆盖及生成时间不相同；D 已反复参与 F1 开发与选点，不能视为独立测试。

## 固定材料与资源

仅使用 data-supervision-v1 的 dev：4,312 行、135 关联分量。数据 manifest SHA256 为 53c9831eb1273918db2870a07da33ab0be82384e230f4a6dd8c4059a09f731d1。对应 91 个已下载源 NPZ，压缩字节合计 520,023,035；不展开剩余原始分片，不读取 C 或其他保留集。

复用 feature-convergence/budget-v1 中由 D 选定的 F1-H64 三种子 1729/1730/1731 预测，所选步为 132/132/88。不加载模型权重、不重新推理、不重训。Medium 的行与分量先验沿用同一冻结结果，不重新拟合常量。

机器配置见 [source-values-v1.json](../../../configs/experiments/source-values-v1.json)。源文件上限 100 个/600 MB，单文件最多 100,000 行；预计数分钟 CPU，内存以单个源分片三项数组为主约 50～100 MB，总新产物预计低于 10 MB。只用已安装 NumPy 和标准库，不联网。

## 逐行对应与来源例外

核对源 manifest、源 NPZ、准备 manifest/dev 文件以及三份 F1 预测哈希。按原 NPZ 与零起始行号回取，解码后逐项核对棋盘、上下文、历史、规则、目标、权重、game hash、turn index、访问数和主对局身份。预测顺序绑定同一准备 manifest；不得靠相似棋盘拼接。

保存 globalTargets[57] 的原始网络 W−L、16:19 的搜索三概率，以及生成模式/起始 turn index/当局网络变化等元数据。固定源码的 hintLoc 分支会替换第一条搜索值；MODE_HINTPOS=5。用 mode=5 且 turn index 等于 startHist 长度标记初始 hint 候选行，报告数量，并在存在时按预定方案补充排除它们的敏感性结果。元数据只在核对的生成路径下解释，不能证明整套实际生产程序都与快照相同。

## 指标与比较

标签 y 为胜 +1、负 −1、和 0，概率值 v=P(胜)−P(负)。所有值为行棋方视角。

主指标为分量等权的 (v−y)²，即 W−L MSE；辅助为同口径绝对误差、平均偏差，以及原行权重指标。它们衡量对一次实际结果的拟合，不能单凭 MSE 小就认为策略更强。

基线为恒零、Medium 行先验和 Medium 分量先验。F1 三种子分别报告，聚合为各自误差均值，不平均概率后当成一个新集成模型。原网络只有 W−L，不伪造三分类 CE；搜索三概率、F1 与先验的硬结果 CE/准确率/Brier 作辅助记录。

三个预定差值为搜索减原网络、F1 种子均值减原网络、F1 种子均值减搜索。对 135 分量配对重采样 5,000 次，种子 3951，描述性 95% 百分位索引 124/4874；不把它们当正式显著性检验或新模型选择依据。

预定切片：最终类别；当前棋子数 1–8/9–12/13–16；来源起始后动作计数 0–63/64–127/128+；和棋效用负/近零/正；原始未缩减访问数 ≤128/129–512/≥513；来源训练时期。切片保留全 D 分量质量再归一化；动作计数不称为完整走棋步数，访问数不是该局面的精确实耗成本。

## 实现、验证与停止

包内采集/统计在 [source_values.py](../../../src/jungle_nnue/data/source_values.py)，薄 CLI 为 [audit_source_values.py](../../../scripts/audit_source_values.py)。独立 [verify_source_values.py](../../../scripts/verify_source_values.py) 只读保存证据与原 dev/F1 预测，复算分量/行误差、配对区间、六轴切片、辅助 WLD 指标与 hint 敏感性，并核对身份、冻结先验、预测顺序和来源清单；不再次解码真实源 NPZ 或推理模型。

三项小风险用例检查非均匀分量权重/种子均值不等于集成、稀疏源行读取和身份拒绝，以及无 C 的完整采集与篡改/重复输出保护。真实数据运行与这些测试分开。

主项目根目录执行：

    .venv/bin/python -B -m unittest discover -s tests -p 'test_source_values.py' -v
    .venv/bin/python -B scripts/audit_source_values.py --output artifacts/runs/source-values/v1
    python3 -B -S scripts/verify_source_values.py artifacts/runs/source-values/v1 --output artifacts/runs/source-values/v1/verification.json

取得一次完整结果、保存预测与独立复核后归档，停止本诊断；不因结果再调特征、训练或读取 C。大文件放 artifacts/runs/source-values/v1，轻量结果与分析随 Git。下一步依据这轮证据安排监督核验和完整规则/搜索。
