# 棋种共享与位置细节：事前实验协议

日期：2026-11-30。状态：本轮固定开发协议。用户授权继续研究 [上一轮遗留问题](../data-supervision-study/results.md)，依据 [0012](../../decisions/0012-piece-sharing.md)。源码、配置与本协议先提交，真实运行使用干净工作树。

## 要回答什么

1. Small上存在性＋上下文的优势在Medium是否仍在？更多数据是否改变它与原F1的相对表现？
2. 去掉17项上下文后，16项存在性还包含多少可学习信号？不能从原联合模型推断存亡单项解释全部收益。
3. 从相同预测出发，持续共享棋种向量并学习位置修正，比让各位置完全独立学习更好吗？能否优于只共享而忽略位置的存在性模型？

保持最终硬W/L/D、原规则与划分；不读A/B或新C，不追加来源、Large、软标签、复杂关系或超参数网格。

## 五组模型与控制

全部H64。模型语义、参数数与可折叠性质见 [规范](../../specs/piece-sharing.md)：

| ID | 输入与目的 |
|---|---|
| f1-h64 | 原位置F1，复现历史基准 |
| presence-h64 | 16项存在性＋上下文，补齐Medium |
| presence-board-h64 | 存在性，关闭并冻结上下文投影 |
| f1-tied-init-h64 | 首层位置表从存在性表复制，训练后各位置独立；控制初始函数 |
| factorized-h64 | 共享棋种向量＋从零开始的位置修正 |

presence、tied-init和factorized同种子初始预测必须完全相同；同一模型跨规模初始权重相同，同规模同种子所有模型的小批次顺序相同。full保留历史随机初始化。位置修正可以折叠回F1，函数类没有扩大；本批检验参数化/共享更新的作用，不能解释成新信息或纯参数量效应。也不能由一个Adam学习率概括所有优化器/正则策略。

F1两档六次和Small存在性三次必须精确复现上一轮初始权重哈希、批次顺序、完整曲线、所选步数和最终指标；历史结果哈希绑定在 [机器配置](../../../configs/experiments/piece-sharing-v1.json)。其余21次为新对照。发现不一致先排查实现，不靠另选种子消除差异。

## 数据、预算与判断边界

复用data-supervision-v1：Small 11,107行/334分量，Medium 31,782行/976分量，共同D 4,312行/135分量。manifest SHA-256为53c9831eb1273918db2870a07da33ab0be82384e230f4a6dd8c4059a09f731d1。只有Small/Medium/dev三个文件可被训练和复核读取；C仍保留，数据准备时的结构检查不等于本轮可评价。

5组×2档×3种子（1729/1730/1731），共30次。Adam lr=.003、batch256、CPU两线程、512次更新；检查点0/4/8/16/24/32/44/66/88/132/256/384/512，按D分量等权CE最早严格最小值选择。每次仍跑完512步，记录后期过拟合及到达预算端点情况；不因结果不好临时加步数或调参。预算预计数分钟，新增产物上限200 MB量级，不下载新数据。

主指标仍是分量等权CE，辅助指标为行CE、准确率与三类Brier；按三个种子分别及均值报告。机器配置预定15个配对比较：每档的存在性−F1、去上下文−存在性、tied-init−存在性、factorized−存在性、factorized−tied-init，以及五组各自Medium−Small。固定2,000次分量配对bootstrap只给开发描述性区间，D参与选权重且已被多轮查看，不写成独立确认。

用保存的D预测分析预定切片：总子数≤8/9–12/13–16、我方子数少/相同/多、来源turn_index<64/64–127/≥128、当前分量行数≤16/17–64/≥65、来源训练时期。保留全D的原分量权重，再在切片内归一化；分量可跨切片，切片不是新的独立样本集。同时报告切片质量和标签分布，避免只挑有利案例。现有行格式没有可靠的“标准开局生成/随机初始化生成”标记，不把子数或步数代理当作该标记，不能从本批推断标准开局棋力。

固定30次后收束：若位置模型仍只改善训练，就保留存在性为紧凑开发基线；若共享位置有一致收益，再冻结后续最小确认方案。无论结果如何，本批不自动打开C。主/行指标冲突必须同时保留，不以多数和棋准确率或单个主CE替代完整结论。

## 实现、验收与复现

复用已有固定步数训练/保存机制，仅增加可注入的模型与独立前向。新增四项小风险用例覆盖手算共享/位置/填充、相同初值与未见位置梯度差异、专用断点恢复，以及无test文件的数据边界；原两项输入与训练用例回归。真实30份所选权重均检查恢复和独立NumPy折叠前向；保存的所有概率、最早选点、哈希、初值和历史重放由标准库单独复算，不重复训练。

主项目根目录执行，Windows替换为本机虚拟环境Python：

    .venv/bin/python -B -m unittest discover -s tests -p 'test_piece_sharing.py' -v
    .venv/bin/python scripts/run_piece_sharing.py --dataset artifacts/data/data-supervision-v1/prepared --output artifacts/runs/piece-sharing/v1
    python3 -B -S scripts/verify_piece_sharing.py artifacts/runs/piece-sharing/v1 artifacts/data/data-supervision-v1/prepared --output artifacts/runs/piece-sharing/v1/verification.json

输出目录须不存在。轻量result/verification及解释归档到本目录，完整权重/预测留在上述artifacts路径并由Git忽略；未做Windows/WSL实机验证。
