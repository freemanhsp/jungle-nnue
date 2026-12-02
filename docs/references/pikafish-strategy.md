# Pikafish 的完整执行链路与斗兽棋迁移分析

日期：2026-11-29。起始问题：Pikafish 的逻辑能否用于斗兽棋，能否还原其完整策略？

更新日期：2026-12-02。新增[完整特征审计](2026-12-02-pikafish-feature-system-audit.md)，精确数值、专家 fallback、缓存和正式版本评分链以该文为准；本版本无 optimism 入参，不能沿用早期混合版本的描述。[训练目标专项核对](2026-11-30-pikafish-training-objective.md)仍说明发布网络实际配方尚缺。本文保留原始实验阶段说明，最新本项目结果见[status](../status.md)。

回答：可以从本地公开源码还原固定版本的规则、特征、NNUE 推理和搜索执行链路，关键机制也能迁移。但不能凭推理代码还原发布权重的完整训练过程，不能直接将象棋模型或所有搜索阈值搬到斗兽棋。本文按实际源码解释工程策略，不声称分析所有棋局的最优策略或证明游戏已求解。

范围为正式快照 3063a28667d141bfb550124b76a7a74215f31d9a，来源与许可见 [manifest](manifest.json)。它和外层另一个 Pikafish 版本不是同一快照。根 [GPL v3](../../reference-sources/pikafish/Copying.txt) 已识别；本文阅读、解释设计，本轮累加器为独立实现，不复制第三方代码。没有运行 Pikafish、其测试或发布权重，也没有联网查询。

## 1. 它是如何选出一步棋的

NNUE 只回答“这个局面大约有多好”，搜索决定“现在应该走哪一步”。规则层先决定可走的棋、终局与历史判罚，不能让网络猜是否合法。

```mermaid
flowchart LR
    A[规则状态与合法走法] --> B[搜索生成候选后继]
    B --> C[维护棋子与关系变化]
    C --> D[双视角 NNUE 累加器]
    D --> E[静态局面分数]
    E --> F[搜索剪枝与分数回传]
    F --> B
    F --> G[根节点最佳走法]
```

这是迭代加深的 Alpha-beta/PVS 搜索框架，源码的主要走法选择路径不是 AlphaZero 式策略网络加 MCTS。树中需要很多次低成本局面评分，才会特别重视 NNUE 的增量、量化和缓存。更快的评估可能让同一时间内搜索更多节点，但仍须用实际对弈验证棋力。

入口：[search.cpp](../../reference-sources/pikafish/src/search.cpp#L257) 的 iterative_deepening，递归主体从 [节点初始化](../../reference-sources/pikafish/src/search.cpp#L719) 开始；[Worker::evaluate](../../reference-sources/pikafish/src/search.cpp#L1820) 调用独立的 NNUE 评估。

## 2. 输入到底是什么，和当前 F1/F2 一样吗

2026-11-30 用户澄清重点为特征设计。详细字段、现有 F2 的简化、同方几何联系的语义与迁移顺序见 [专门的特征分析](pikafish-features.md)。上一轮增量实现是独立的计算实验，不代表已完成 FullThreats 特征迁移。

当前快照在 [nnue_architecture.h](../../reference-sources/pikafish/src/nnue/nnue_architecture.h#L38) 组合 K6H4 与 FullThreats。

| 输入 | 此版本的实际含义 | 迁移边界 |
| --- | --- | --- |
| K6H4 | 将位置六分区 × 本方车是否存在 × 本方马或炮是否存在 × 棋子位置；总 4×6×689=16,536 项 | 借鉴局面条件化的位置表示；斗兽棋没有将，不能照抄分区 |
| FullThreats | 攻击棋种、起点、目标点、目标棋种的几何关系，包含异方攻击及同方关系；45,547 项 | 可研究关系输入，但必须按斗兽棋几何与吃子规则重新定义 |

[K6H4 定义](../../reference-sources/pikafish/src/nnue/features/k6h4.h#L39) 和 [分区计算](../../reference-sources/pikafish/src/nnue/features/k6h4.cpp#L50) 还使用将位置及局面编码决定左右镜像。位置输入依赖当前分区，某些吃子改变子力分区、将移动或镜像变化，可能使一批位置索引整体失效。不是所有走子都永远只加减两项。

[FullThreats::append_active_indices](../../reference-sources/pikafish/src/nnue/features/full_threats.cpp#L129) 将棋子的几何攻击格与全部占据格相交，没有只保留敌方。索引还会筛掉超出有效维度的组合；它不是“所有合法吃子”或“目标必然损失”。自我将军、钉住、长将和追逐等仍需规则层处理。

我们的原 F2 只记录潜在被捕获位置；共享 F2 则把异方潜在捕获压成“目标所属方、攻击棋种、目标棋种”的 128 项，丢弃具体关系位置，并且不含同方保护。它们借鉴了显式关系思想，不能称为已经复刻 Pikafish FullThreats。共享有更少未见参数组合，是否有收益仍取决于标签、数据与容量对照。

斗兽棋兽穴位置固定。若用“兽穴”直接替代可移动的“将”做锚点，同一视角下没有变化的将分区，不能自动产生 K6H4 的同类信息增益。将来可以讨论子力阶段或地形关系分区，但每个条件都会拆分参数、减少各分区样本，应先验证数据量。

## 3. 网络结构和我们现在的模型差多远

[FeatureTransformer](../../reference-sources/pikafish/src/nnue/nnue_feature_transformer.h#L80) 的两方累加器各有 1,024 个 int16 单元，位置和关系输入贡献加到同一个累加器。两类首层权重都是 int8；[类型与缩放常数](../../reference-sources/pikafish/src/nnue/nnue_common.h#L56) 与浮点训练模型不同。两个输入表共有 62,083×1,024=63,572,992 个权重项，不计偏置和后层；不能把这一规模直接作为本项目七万参数模型的训练模板。

[变换](../../reference-sources/pikafish/src/nnue/nnue_feature_transformer.h#L237) 按“行棋方、对方”取累加器。每个视角把 1,024 单元分成两半，分别截断到 0..255 后配对相乘、除以 512，产生 512 项；两个视角合成 1,024 项。标量回退公式见 [配对乘法](../../reference-sources/pikafish/src/nnue/nnue_feature_transformer.h#L407)。它不只是把两个向量原样拼起来。

[后层结构](../../reference-sources/pikafish/src/nnue/nnue_architecture.h#L49) 为 1,024→32，平方裁剪与普通裁剪各产生 32 项；64→32 后再次产生两组激活，最后合并前后两层的 128 项输出一个标量，并有来自首个后层的跳连分数。乘法、平方裁剪和跳连的语义都要在训练、导出和整数推理中一致。

[layer_stack](../../reference-sources/pikafish/src/nnue/network.cpp#L105) 按双方车数量、马炮数量选择 32 个原始子力分区，通过 layerStackIndex 映射到后层网络。这是根据局面类型选评估头，不是每次跑 32 次评估、也不是 32 个搜索教师。

我们的模型是单一行棋方输入的稀疏和＋17 维共同上下文→H64/H72 裁剪→三类 softmax，没有配对乘法、分区头、量化或策略输出。新增双视角缓存可以保持原输出完全不变；若改为同时让后层读取双方表示，则是新架构，需要重新训练与容量对照。两个方案必须区分。

## 4. 增量、撤销和缓存如何工作

设某个视角的未激活累加器为 A=b+ΣE[id]。走子后使用 A'=A−ΣE[removed]+ΣE[added]，最后再做激活和后层。必须保存裁剪之前的值；截断后再加减会丢失信息。

[Position::do_move](../../reference-sources/pikafish/src/position.cpp#L574) 更新棋盘、子力、哈希与规则状态，同时收集 DirtyPiece/DirtyThreats。关系变化可能来自遮挡解除、炮架或马腿变化，不仅来自移动棋子本身。[Search 的走子/撤销](../../reference-sources/pikafish/src/search.cpp#L628) 将这些变化与累加器栈绑定。

[AccumulatorStack](../../reference-sources/pikafish/src/nnue/nnue_accumulator.cpp#L79) 的 push 先登记变化、标记未计算，直到真正调用评估时才沿可用祖先状态更新；pop 回到原层。这样，被规则或置换表提前截断的节点可以不付完整 NNUE 计算成本。

两方缓存以固定视角维护，轮到另一方时改读取顺序，不因轮换行棋方重新解释所有位置权重。[查找可用状态](../../reference-sources/pikafish/src/nnue/nnue_accumulator.cpp#L126) 遇到 K6H4 刷新条件时停止跨越；[刷新条件](../../reference-sources/pikafish/src/nnue/features/k6h4.cpp#L104) 包含本方将移动、子力块或镜像变化。

[Finny 缓存](../../reference-sources/pikafish/src/nnue/nnue_accumulator.h#L49) 按线程、子力块、将位置和视角存位置部分及棋盘信息，必要重建时利用差量减少工作；这与保存搜索结果的置换表是两种不同缓存。量化整数、SIMD、对齐和稀疏后层进一步降低每次运算成本，但本地源码分支存在不等于本机速度或棋力已经测得。

斗兽棋最直接的迁移是固定双视角、棋子移除/加入、未激活累加器、栈撤销和全量对照。捕获关系还要处理水中鼠解除虎狮跳河阻挡等远处变化。本轮先全量提取关系，再差量更新首层，不声称完成了关系事件的局部检测或完整引擎的延迟计算。

## 5. NNUE 评分怎样被搜索使用

[evaluate.cpp](../../reference-sources/pikafish/src/evaluate.cpp#L50) 在非被将军局面调用网络，再做子力相关性、总子力与 rule60 衰减，限制分数不落入将死专用区间。规则终局分数与普通 NNUE 分数分开。源码中的整数单位、UCI 分数和真实胜率也不是同一个概念。

递归搜索可按下列阶段理解；每项都有局面和节点类型条件，不是无条件依次剪枝：

| 搜索环节 | 所做的判断 | 源码入口 |
| --- | --- | --- |
| 终局与窗口 | 检查历史判罚、停止、最大深度和将死距离，收紧 Alpha-beta 窗口 | [节点前置判断](../../reference-sources/pikafish/src/search.cpp#L742) |
| 置换表与静态评价 | 读取此前搜索的分数/上下界/深度/最佳棋；网络评价再结合 correction history | [TT 与评价](../../reference-sources/pikafish/src/search.cpp#L786) |
| 提前截断 | 足够深的 TT 边界可截断；接近 rule60 上限时限制使用，以减轻历史交互问题 | [TT cutoff](../../reference-sources/pikafish/src/search.cpp#L844) |
| 静态预剪枝 | Razoring、futility 在特定非主线节点减少不值得深入的分支 | [静态剪枝](../../reference-sources/pikafish/src/search.cpp#L912) |
| 空着探测 | 假设跳过一手，以窄窗口判断优势是否足够；深层有验证搜索 | [Null move](../../reference-sources/pikafish/src/search.cpp#L933) |
| 内部缩深与 ProbCut | 没有可信 TT 走法时调整深度；用较浅战术搜索尝试建立足够强的边界 | [内部缩深/ProbCut](../../reference-sources/pikafish/src/search.cpp#L981) |
| 排序与浅层剪枝 | 优先 TT 走法、好的吃子、好的安静棋，再处理较差走法；用 SEE/历史等筛选 | [MovePicker](../../reference-sources/pikafish/src/movepick.cpp#L29)、[走法循环](../../reference-sources/pikafish/src/search.cpp#L1051) |
| 特殊延伸 | 通过排除候选走法的搜索判断是否只有该步足够好，决定 singular extension 等 | [特殊延伸](../../reference-sources/pikafish/src/search.cpp#L1157) |
| LMR/PVS | 排在后面的走法先缩深、窄窗口试探；足够好时重搜，主线用完整窗口 | [LMR 与重搜](../../reference-sources/pikafish/src/search.cpp#L1288) |
| 回传与学习排序 | 撤销走子、更新最佳分数与窗口；更新历史表、保存 TT 上下界和走法 | [回传](../../reference-sources/pikafish/src/search.cpp#L1352)、[TT 写入](../../reference-sources/pikafish/src/search.cpp#L1543) |

Alpha-beta 表示：已知某分支不能改进当前选择时，可提前停止。PVS 表示：先完整搜索较可信的首步，其他步先问“能否超过它”，值得竞争才付完整搜索成本。LMR 表示：排序靠后的步先少看几层，如果表现好再增加搜索。排序与边界判断影响它们是否有效；不是网络替代搜索。

[qsearch](../../reference-sources/pikafish/src/search.cpp#L1573) 在主搜索深度耗尽后继续处理战术变化，缓解刚吃到一子、尚未看到被吃回时的视野问题。非被将军局面主要搜索吃子并用静态分数作 stand pat；被将军时搜索应将、不能站着不动直接估分。斗兽棋没有同样的将军定义，兽穴威胁、陷阱和强制应对也不能保证由“只搜吃子”覆盖。

根节点 [迭代加深与 aspiration window](../../reference-sources/pikafish/src/search.cpp#L345) 围绕上一轮分数先使用窄窗口，超出窗口后扩展重搜。它同时支持多主线、并行线程、思考时间管理与停止，结束时从 [线程结果](../../reference-sources/pikafish/src/search.cpp#L233) 选择 bestmove。[时间管理](../../reference-sources/pikafish/src/search.cpp#L546) 考虑分数下降、最佳棋变化及搜索用量。启发式参数由工程和对弈测试积累，不能因为数据集 CE 改善就宣称同样参数适合斗兽棋。

## 6. 为什么不能把象棋规则直接换个棋盘

[规则判定](../../reference-sources/pikafish/src/position.cpp#L1283) 处理重复、长将、追逐、rule60 与某些子力和棋；[合法性](../../reference-sources/pikafish/src/position.cpp#L485) 与将受攻击有关。没有合法棋在主搜索中按 [负终局分数](../../reference-sources/pikafish/src/search.cpp#L1476) 处理。斗兽棋的吃象鼠、入水、水岸、跳河、陷阱、兽穴与特殊历史规则必须独立实现，不能沿用这些判断。

| 机制 | 迁移建议 | 需要重新验证的点 |
| --- | --- | --- |
| 双视角增量与撤销 | 优先独立实现 | 换方翻转、吃子、关系远处变化、恢复与全量一致 |
| 稀疏＋关系输入 | 保留为受控候选 | 定义、信息共享、容量、标签、独立数据和成本 |
| 整数/SIMD 推理 | 增量基线清楚后再做 | 溢出、缩放、训练/导出一致、硬件速度 |
| Alpha-beta、PVS、迭代加深与 TT | 有完整规则后逐步引入 | 终局分数、历史状态、搜索结果缓存的身份 |
| SEE、静态搜索与走法排序 | 按斗兽棋重写 | 棋种强弱不等于固定价值，地形/兽穴可能逆转交换结果 |
| Null move、LMR、ProbCut 等 | 暂不作为直接移植目标 | 等着/被迫走动、战术漏搜、评分尺度和预算重新调校 |
| K6H4、32 子力头、rule60 数值 | 不直接沿用 | 缺少同构锚点和子力类别，历史规则不同，分区数据不足 |

未来将三类 W/L/D 接入搜索还要定义标量效用；例如赢输差只是一个候选。现有共同上下文包含和棋效用等条件，必须先明确零和/换方口径，不能不加分析就把一方概率换成负号，也不能用已缺失的历史做可靠 TT 身份。

## 7. 训练策略能还原到什么程度

[README 来源声明](../../reference-sources/pikafish/README.md#L128) 说明使用 Pika Xiangqi Zero 提供的数据，并声明 ODbL。它没有给出此权重的完整数据清单、搜索重评分、采样、标签混合比例、超参数、训练预算或筛选过程。当前快照不包含发布网络生产配方或权重。

已取得的通用 nnue-pytorch 具有评分/结果混合接口，见 [既有审查](source-review.md)；但其当前特征配置与 Pikafish K6H4 不同，不能把它的默认 lambda 或架构当作 Pikafish 的真实训练设置。训练输出与推理格式匹配并不自动证明数据来源、抽样和棋力验证已复现。

因此，公开执行机制能用于指导设计；“完整复现发布模型训练”目前不能保证。只有需要复现生产配方时，才有理由取得相应 trainer、数据与参数。本项目已有斗兽棋来源结果标签，增量对照无需先解决上游象棋训练缺口。

## 8. 本轮对照究竟回答什么

已在当前 train/dev 中找到 2,496 对相邻完整走子观察：来源采用选子/落子两阶段，完整走子前的 turn_index 相差 2，而非 1；全部在变换回前一行视角后只改变两个格子。进一步核对几何与来源后用于 [增量计算对照](../experiments/incremental-comparison/README.md)，不会再读取已观察 test。

固定既有四组、三种子权重，对照单视角全量、单视角差量、双固定视角全量、双固定视角差量。它检查输出是否相同、换方是否抵消朴素增量收益、共享关系是否增加维护成本；没有重新训练，不回答新特征是否更强。双固定视角仍只读取当前一方的缓存，保持原模型语义。

只增加对照数量而不明确控制变量没有价值。本轮保留已冻结测试，将增量正确性、实际成本和训练质量分开研究；完整规则、搜索棋力及真正局部关系检测另立后续阶段。

后续执行已完成，见 [实际结果](../experiments/incremental-comparison/results.md)：十二份权重在 2,496 个转移上预测与恢复一致，实测最大概率差 0。双固定视角差量减少约 60%～65% 的首层权重行运算，但本机 Python 完整前进推理仍慢约 3%～6%；短段初建另有成本。该结果支持固定视角和增量算术的正确性，尚不支持此实现整体加速；也不否定大网络、编译实现和真实搜索负载下的可能收益。
