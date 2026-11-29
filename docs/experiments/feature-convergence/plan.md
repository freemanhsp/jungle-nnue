# 特征路线收束：预算检查与首次C确认协议

日期：2026-11-30。用户授权继续推进直到形成可共同复盘的结果。依据 [0013](../../decisions/0013-feature-convergence.md)，本轮完成一次共同预算检查、冻结权重后的首次C评价和整体实验复盘；不以反复增加候选追求正结果。

## 收束问题与停止边界

[上一轮](../piece-sharing/results.md) 发现存在性优于位置F1，但去上下文的六次训练中五次在512步达到最好。此次先回答它是否受预算限制，再用保留C判断存在性路线能否在未参与选点的分量上保持优势。

研究收束定义为：预算边界已检查、三组九份权重已冻结、C首次评价与独立复核已完成、结论和不足已归档。它不要求所有优化器达到全局最优，也不等于完成整篇论文或棋力引擎。无论C支持、否定还是证据不足，均停止本批模型选择，不再用C调参。

## 第一阶段：共同预算

只保留原F1-H64、存在性＋上下文H64、存在性去上下文H64，三组×种子1729/1730/1731，共九次；全部使用Medium 31,782行/976分量和D 4,312行/135分量。数据manifest仍为53c9831eb1273918db2870a07da33ab0be82384e230f4a6dd8c4059a09f731d1。保持规则、硬W/L/D、输入、Adam lr=.003、batch256与CPU两线程。

统一从头重放到4096更新步。保留原13个检查点0/4/8/16/24/32/44/66/88/132/256/384/512，再加768/1024/1536/2048/3072/4096，共19个。逐点核对前512步和历史曲线完全相同；同档同种子三组批次顺序相同。保留原F1共同延长，避免仅给新候选额外选择预算。

所选权重为D分量等权CE的最早严格最小值。若仍选4096，记录预算上限，禁止临时再加步数或换学习率；仍在这一明确有限预算下完成冻结评价。D用于选择和解释，不能当作独立确认。预计数分钟CPU运行，加导出/复核控制在十分钟量级、新增产物200MB以内；不下载数据。

训练和复核只读取Medium/D，C不打开。前512步九条精确重放、所选恢复、独立NumPy前向与保存概率评分均核验。将所选模型展开为既有F1浮点JSON；存在性重复棋种向量到63格，去上下文把投影置零。展开仅供标准库CPU推理验证，不增加可训练参数，也不声称这是最小存储格式。每个导出模型先在D与所选Torch概率核对，最大允许误差1e-5。

## 第二阶段：独立确认提前固定什么？

本节及 [机器协议](../../../configs/experiments/feature-convergence-budget-v1.json) 在延长训练前提交。完成第一阶段后，再提交具体九份权重、导出JSON、来源结果/复核哈希和C身份的冻结清单。已有C在准备时接受过结构/标签组成统计；它从未用于模型预测、选权重或选择本轮候选。不能把已知准备元信息说成完全未见过任何信息。

模型固定为上述三组各三个种子，所有权重只由D选择，不挑有利种子、不做集成、不用Medium+D重训。C为4,684行/144关联分量，规则/标签不变；模型评价器不导入Torch，不更新权重。检查提交、干净树、数据/来源/权重哈希和导出验证后才读取C。check-only只查冻结来源，不读C。首次输出目录必须不存在，部分失败证据也保留，禁止无记录覆盖首次评价。

主指标为分量等权CE。两项预定主比较：存在性＋上下文减F1、存在性去上下文减F1。每个分量先计算三种子的平均损失差，再对144分量配对bootstrap 10,000次（固定种子2632），两项各报告97.5%百分位区间，用Bonferroni控制两项主比较的名义家族覆盖率约95%。排序后零基索引124/9874；三种子分别报告，不能把它们当432个独立数据分量。重采样区间只是给定来源样本与固定训练种子的近似，不覆盖所有训练/来源不确定性。

两个区间上端都小于0时，记为“两个存在性版本在本来源任务上均支持优于F1”；否则分别报告支持/未支持，不把区间含零写成证明无差别。存在性去上下文减联合存在性是预定辅助比较，报告描述性95%区间（索引249/9749），不用于事后改变主问题。

辅助报告行CE、行准确率、三类Brier和种子离散程度。常量为均匀概率、Medium原行先验和Medium分量等权先验，均在C前确定。预定诊断为胜/负/和类别，以及分量保留行数1–16/17–64/≥65；保留全C分量权重后在切片内归一化，切片只解释结果，不重新选模型。

独立复核只读取保存预测，核对来源/行身份/标签/权重、文件哈希、主/行指标、分量配对区间、常量和事前判断，不再次推理或训练。A/B不重开，C评价后永久视为已观察；后续标准开局、完整规则和真实棋力问题需要另外的数据/协议。

## 实现与复现

包内训练/评价分别为convergence_training.py和convergence_evaluation.py；脚本converge_features.py提供budget/freeze/evaluate入口，verify_convergence.py只复算保存证据。两项小风险测试覆盖展开导出的上下文消融和手算概率，以及无C文件的冻结核验、文件改动拒绝、小完整评价/分量权重和首次结果保护。

主项目根目录，Windows使用本机Python路径：

    .venv/bin/python -B -m unittest discover -s tests -p 'test_convergence.py' -v
    .venv/bin/python scripts/converge_features.py budget --dataset artifacts/data/data-supervision-v1/prepared --output artifacts/runs/feature-convergence/budget-v1
    python3 -B -S scripts/verify_convergence.py budget artifacts/runs/feature-convergence/budget-v1 artifacts/data/data-supervision-v1/prepared --output artifacts/runs/feature-convergence/budget-v1/verification.json
    python3 -B -S scripts/converge_features.py freeze --dataset artifacts/data/data-supervision-v1/prepared --training artifacts/runs/feature-convergence/budget-v1 --protocol configs/experiments/feature-convergence-confirmation-v1.json

提交冻结清单和开发结果后，先check-only，再首次评价与保存预测复核：

    python3 -B -S scripts/converge_features.py evaluate --check-only --dataset artifacts/data/data-supervision-v1/prepared --training artifacts/runs/feature-convergence/budget-v1 --protocol configs/experiments/feature-convergence-confirmation-v1.json
    python3 -B -S scripts/converge_features.py evaluate --dataset artifacts/data/data-supervision-v1/prepared --training artifacts/runs/feature-convergence/budget-v1 --protocol configs/experiments/feature-convergence-confirmation-v1.json --output artifacts/runs/feature-convergence/confirmation-v1
    python3 -B -S scripts/verify_convergence.py confirmation artifacts/runs/feature-convergence/confirmation-v1 artifacts/data/data-supervision-v1/prepared --training artifacts/runs/feature-convergence/budget-v1 --output artifacts/runs/feature-convergence/confirmation-v1/verification.json

原始权重/预测由Git忽略，轻量证据及结论归档本目录。历史实验保留，当前协议不授权云端上传或推送。
