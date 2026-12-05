# 皮卡鱼的静态评分、搜索分与静态补搜

审查日期：2026-12-05。

## 本次要回答的问题

穴前威胁延伸是不是此前遗漏的皮卡鱼规则优化？皮卡鱼是不是在NNUE分之外，还加一个静态评分？

结论：延伸借鉴的是搜索层对不稳定叶子的处理。斗兽棋合法规则已经用于生成走法、捕食、陷阱、下水、跳河和终局裁判；本次没有补规则。静态评分通常就是NNUE在一个当前局面上、不继续搜索时给出的评分，外围再作有限修正。静态评分与静态搜索（qsearch）是两个概念。

## 三种分工

| 名称 | 做什么 | 本项目中的对应 |
|---|---|---|
| 静态评分 | 看当前棋盘，给一个分数 | 冻结NNUE输出的当前方W−L |
| 搜索分 | 在合法后续走法中递归选择，并传播叶子分／终局分 | 迭代加深negamax α–β |
| 静态搜索／qsearch | 普通深度耗尽后，继续处理战术不稳定局面 | 本轮只试有界穴前延伸，尚非完整qsearch |

例如普通两层搜索看到“己方走→对手走”后就交给NNUE。如果叶子里对手已逼近穴而网络仍给正分，两层搜索会保留这个误估。额外搜索若看到了实际入穴，就用规则确证的终局分覆盖网络；它不是再加一项手工穴危险扣分。

## 正式皮卡鱼快照的实际数据流

版本3063a28667d141bfb550124b76a7a74215f31d9a，来源见reference-sources/pikafish/.reference-provenance.json；这里只读核对，没有运行象棋引擎或联网。主Agent及独立只读审查均核对了正式源码。

1. src/nnue/network.cpp:141–157通过位置／关系特征、材料分桶后层，返回网络输出positional / OutputScale。positional是变量名，并非另一个手工位置分。nnue_architecture.h:124–139的skip_0也是学习到的网络支路。
2. src/evaluate.cpp:50–57首先调用network.evaluate，再scale_evaluation。40–45的simple_eval是当前方加权子力差；60–84用它与NNUE的相关性做小幅缩放，再按总子力、rule60计数缩放并限制在非将死范围。
3. 相关性公式为v = nnue + nnue × correl / 65536，随后v += material × v / 80030，v -= v × rule60_count / 244。这不是“NNUE分＋完整手工位置评价”，也不是直接加子力差。它们仍是上游象棋评分单位下的标定，不能原常数套到本项目[-1,1]的概率效用。
4. search.cpp:80–101的correction history对静态分作动态偏差修正，1553–1561按搜索结果与静态分的差更新表；797–826区分rawEval、staticEval与TT中搜索得到的value。正常搜索1564–1566返回bestValue，不把搜索分再加到NNUE分上。

本快照没有独立PSQT、optimism或tempo项。历史版本、Stockfish文章及旧研究材料可能有不同设计；不能混用。更完整的版本差别见[特征系统审计](2026-12-02-pikafish-feature-system-audit.md)。

同日按用户指定继续核对[2025-06-23官方版本](2026-12-05-pikafish-2025-06-psqt.md)：该版本确实有独立PSQT，evaluate.cpp明确相加psqt＋positional，也有optimism／complexity接线。PSQT参数从NNUE文件读取，两支路合成静态评分；它仍不是额外全套手工位置评价。本文上方“无PSQT”的结论仅针对3063a286，不代表整个皮卡鱼历史。

## 哪部分可以借鉴

search.cpp:693–695在普通深度耗尽后进入qsearch；1570–1577注释明确说用于减轻战术造成的horizon effect。1648–1694：不在将军中，静态分可作为stand pat基线；在将军中，不能假设原地不动逃过危险。1701–1705及movepick.cpp:166生成吃子或应将，1754–1758递归补搜；上游仍含剪枝，不是无条件全枚举。1157–1189的singular extension则是另一类“唯一较好走法”延伸，与本轮触发器不同。

斗兽棋没有“被将军时只能走应将着”的合法限制，也没有象棋的穴。防穴可能需要不吃子的移防、堵路或抢先入穴，因此第一版保留所有合法着、没有stand pat、额度有界，并统一计入时间／节点预算。穴邻域只是触发器，不判败、不改变合法着。

网络外围子力／计步缩放、correction history和更广的吃子补搜可另行研究；本轮不同时加入，避免无法区分效果来源。皮卡鱼有这些机制只说明可以研究，不证明移植后一定提高斗兽棋棋力。

## 来源完整性

本次定向读取的evaluate.cpp、search.cpp、nnue/network.cpp、nnue/nnue_architecture.h、movepick.cpp共五文件SHA-256与正式来源记录一致。evaluate.cpp为6ea580c58fac822cb093a4df7af9291f735e997c3003e9675ad29de51fb5f247；search.cpp为036a02b07fce3f2752b6df7d9689b36a0fb99d2fb16a4bc4443c9003e9e68bca。未修改第三方源码。新的穴前算法与输出口径见[搜索规范](../specs/optimized-search.md)。
