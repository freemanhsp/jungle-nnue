# 搜索怎样利用思考时间：Pikafish、KataGo 与当前斗兽棋 NNUE

调研日期：2026-12-05。

## 先回答你的判断

你提出的“给定一段时间，在到期前尽可能往后搜索”是合理方向。皮卡鱼主要用迭代加深的 α–β／PVS 搜索；KataGo 用网络引导的 MCTS。两者都能按时间停止，也都不会把所有可能局面均匀展开到同一深度。整盘时钟模式还会根据走法稳定性、剩余时间等调整每手额度，不一定耗满。

我们已经有 α–β、迭代加深和 time_limit；上次教师比赛设 max_depth=2，完成第二层后便返回。10 秒是保护上限，不是要求思考 10 秒。因此现在首先要解决“让已有搜索继续工作”，再减少重复工作，提高同一时间内的深度。

现有[命令行入口](../../scripts/search_position.py)已有seconds参数，需同时提高depth和nodes才能利用预算。人机页面仍只提供两层／四层选项，四层模式实际至多1秒并允许返回较浅完整层；不能把页面选择四层理解为每次保证完成四层。正式教师比赛则按冻结协议要求完整两层。这些入口的用途与门禁分开，新工作是统一可记录的按时模式，不是补一个从未存在的时间参数。

本轮已做[短时间诊断](../experiments/timed-search-probe/results.md)：固定原参赛权重，九个模型×状态单元、54 次搜索，0.1～3 秒档真实测量。四个已知可避短期入穴错误，在完整四层及3秒档全部选择了避开同一四半步失败的着法；尚无新完整比赛或棋力提高认证。

## 来源边界

| 材料 | 本轮实际依据 | 边界 |
|---|---|---|
| Pikafish | 正式快照 3063a28667d141bfb550124b76a7a74215f31d9a | 固定版本源码阅读，没有运行象棋引擎或声称复现发布棋力 |
| 原版 KataGo | 本机C03快照 864d4448d89141faae3625317779dbe76849f025 | 也定向核对了PUCT、访问／时间限额和动态时钟；围棋规则不迁移 |
| KataGo 斗兽棋实现 | KataGomo AnimalChess2025 正式快照 f7743af9e29bdc27c1dcef17e42086edf07cb076 | 斗兽棋 fork；保留的围棋 README／时钟常数不自动适用 |
| 当前教师 | Dandelion 3.1 V201 模型 + 本项目 teacher_bridge_v2 | 单线程有界两阶段搜索，没有加载完整发布配置 |
| 当前学生 | 已冻结 P-H128／F1-H512，现有 Python search.py | 没有策略头；本轮不改特征、权重或生产搜索 |

版本和许可入口见[资源表](resource-catalog.md)。Pikafish 根 GPLv3、KataGomo 根 MIT；本轮只读参考，没有复制第三方算法代码。源码里的选择性阈值和分数单位都不能直接套到我们的 W−L 浮点评分。

## 皮卡鱼：逐层提高判断质量，优先搜索有希望的分支

### 1. 迭代加深与 α–β

先完成深度1，再深度2、3、4……。每轮已有最佳走法和主变可以指导下一轮排序。例如已经找到一个比较可靠的方案，搜索另一候选时，只要证明对方有一着能让这个候选比当前方案更差，就不必把这个候选的其他回复全部查完。这是 α–β 的核心作用。

**终局、叶子评估和深度固定，且没有选择性删减时，α–β 可以保持同深度 minimax 的最佳分数。** 排序影响花多少工作才能算出结果；并列最佳着的输出顺序可能变化。实际皮卡鱼还叠加缩深、剪枝和延伸，所以它显示 depth=N，不等于每条分支都完整看了N层。

入口：[iterative_deepening](../../reference-sources/pikafish/src/search.cpp#L257)，逐层循环从317行；根走法保存和排序在329／374行。PVS主体在[1333行](../../reference-sources/pikafish/src/search.cpp#L1333)。

### 2. 两种时钟

- **每手固定时限 movetime**：如这一手允许1000毫秒，到期停止。适合我们现在固定预算、便于比较的诊断。
- **整盘剩余时间 time/inc**：结合剩余时钟、每手增益和估计剩余手数，算出软目标 optimumTime 和硬上限 maximumTime。分数下降、最佳着频繁变化时适当多想；唯一合法着或候选稳定时可以少想。

预算解析：[uci.cpp:186](../../reference-sources/pikafish/src/uci.cpp#L186)；时间分配：[timeman.cpp:48](../../reference-sources/pikafish/src/timeman.cpp#L48)；每轮调整：[search.cpp:541](../../reference-sources/pikafish/src/search.cpp#L541)。

硬停止检查在[1963行](../../reference-sources/pikafish/src/search.cpp#L1963)，默认约512次调用检查一次。源码停止后的最佳着处理有额外保护，不能把中断局部结果随意当精确分数；本项目继续保留“最后完整迭代”的简单契约。两者都是协作停止，单次计算不能瞬间抢占；本快照 qsearch 没有同样的直接 check_time 调用，新实现应在普通搜索和补搜都覆盖截止检查。

### 3. 排序和置换表减少重复劳动

皮卡鱼优先考虑 TT 最佳着、较好的吃子、历史上有效的普通着，再考虑较差候选。历史表记录在搜索中帮助截断的着法，和训练数据标签是两件事。入口：[movepick.cpp:31](../../reference-sources/pikafish/src/movepick.cpp#L31)、[301行](../../reference-sources/pikafish/src/movepick.cpp#L301)。

置换表 TT 记录“某完整状态、某搜索深度下的最佳着及分数/上下界”，以后走法次序不同但到达同样状态时可以复用。它不是把某个局面的网络估计永久当真，也不是所有条目都能当精确值。[tt.h:46](../../reference-sources/pikafish/src/tt.h#L46)列出深度、value、eval、最佳着、EXACT／LOWER／UPPER等；[search.cpp:1543](../../reference-sources/pikafish/src/search.cpp#L1543)写入界限。

本项目初版需要完整棋盘、行棋方、总半步、无吃子计数和规则身份；若以后加入重复／追逐判罚，还需足够的历史身份。只缓存棋盘与行棋方会把快到和棋上限的状态与开局状态混在一起。终局距离分还要归一化，或把根距离纳入缓存；中断节点不能写成EXACT。初版宜有界单线程缓存，不复制上游部分键和竞态的性能取舍。

严格验证同深度等价时，只用匹配剩余深度的分值／边界；更深条目先用于排序。成熟引擎通常允许更深条目满足较浅请求，但那会改变严格固定深度截断的结果，必须单独说明。更换排序后也不能要求并列最佳着必然与旧排序相同。

### 4. 深度到头后还处理没结束的战术

皮卡鱼在深度耗尽后进入 quiescence search，通常继续吃子和应将，避免刚吃一子就停在“对手马上能吃回来”的叶子上。[search.cpp:693](../../reference-sources/pikafish/src/search.cpp#L693)、[1577行](../../reference-sources/pikafish/src/search.cpp#L1577)。

斗兽棋必须另定义：**没有吃子，也可能下一着直接入穴。** 对手即将入穴时，不能把“停在此处的静态估分”当合法防守结果，要覆盖即时获胜着及所有合法应对，并先处理真实规则终局／和棋。正常战术节点可研究有界吃子／吃回补搜，但不能把“没有捕获”等同安全。陷阱、鼠阻跳河和防穴不是象棋“应将”代码的直接替换。

### 5. NNUE 怎样配合搜索

皮卡鱼每走子登记变化、压入累加器状态；真正需要评价时才做增量更新，撤销时弹栈。被终局或TT提前截断的节点可免去网络调用。见[搜索走子／撤销](../../reference-sources/pikafish/src/search.cpp#L626)、[累加器push](../../reference-sources/pikafish/src/nnue/nnue_accumulator.cpp#L79)、[按需更新](../../reference-sources/pikafish/src/nnue/nnue_accumulator.cpp#L94)。

我们当前比赛的NumPy评价器每次仍提取特征并全量稀疏求和，没有把完整搜索中的增量栈接上。已有[旧增量实验](../experiments/incremental-comparison/results.md)验证算术正确，但Python完整路径慢约3%～6%。所以先测实际搜索热点，再决定增量、规则原生实现、量化或SIMD，不能仅凭模型小预言速度。

### 6. 哪些成熟策略暂缓

| 策略 | 作用 | 当前迁移判断 |
|---|---|---|
| PVS | 其他候选先窄窗探测，有机会超过最佳时重搜 | 完整α–β／排序／TT后加入；当前W−L连续浮点，不能照搬整数alpha+1 |
| Aspiration window | 围绕前轮分数开窄窗，失效时扩窗 | 后续单独验证；分数不稳定时可能重搜更贵 |
| LMR | 后序着先少搜几层，有希望才恢复深度 | 暂缓；穴边低等级防守子不能因排序靠后被轻易缩深 |
| Null move | 假设自己不走，探测优势是否仍成立 | 暂缓；斗兽棋不能合法pass，残局被迫走动可能推翻假设 |
| SEE／futility／razoring／ProbCut | 根据交换或分数推断某分支无需完整搜索 | 暂缓；当前高置信叶子错误、兽穴风险及陷阱越级捕获会破坏简单阈值 |
| Singular extension | 某一着明显独一无二时额外加深 | 需要可靠TT和独立验证，后置 |
| 多线程／ponder | 多核搜索或在对方思考时预搜 | 先完成单线程预算与正确性，后置 |

相关上游入口：PVS [1333](../../reference-sources/pikafish/src/search.cpp#L1333)，aspiration [352](../../reference-sources/pikafish/src/search.cpp#L352)，null [933](../../reference-sources/pikafish/src/search.cpp#L933)，ProbCut [987](../../reference-sources/pikafish/src/search.cpp#L987)，singular [1157](../../reference-sources/pikafish/src/search.cpp#L1157)，LMR [1288](../../reference-sources/pikafish/src/search.cpp#L1288)。

## KataGo：用 policy／value 引导 MCTS，把计算分配给候选

原版KataGo也已核对：[预算字段](../../../references/research/sources/katago-original/cpp/search/searchparams.h#L146)、[完整搜索与截止](../../../references/research/sources/katago-original/cpp/search/search.cpp#L529)、[PUCT选择](../../../references/research/sources/katago-original/cpp/search/searchexplorehelpers.cpp#L38)。该原版同时支持累计访问、新增模拟、秒数、整盘钟和提前停止回调，每约0.1秒重新分配时间；不是固定完整层数搜索。下面用项目已固定的斗兽棋fork说明实际接口，二者版本分开。

CNN同时输出走法先验和W/L/D。MCTS逐次沿树选择分支，综合该分支的估值、先验和已有访问量，探索有希望或仍不确定的候选；到新叶子时调用网络或规则终局，再向上更新统计。不是每次都随机下到整盘结束，也不需要把所有候选展开到统一层数。

本地fork的选择式可理解为 Q + C×P×sqrt(N)/(1+n)，实际还使用统计weight等修正。[searchexplorehelpers.cpp:9](../../reference-sources/katago-animalchess/cpp/search/searchexplorehelpers.cpp#L9)；叶子调用和备份：[search.cpp:868](../../reference-sources/katago-animalchess/cpp/search/search.cpp#L868)。最终通过访问/weight衍生的选择值确定走法，可结合温度和LCB；本项目桥接默认温度0、LCB关闭。

预算有三种：maxVisits根累计访问、maxPlayouts本次新增模拟、maxTime本次秒数，另有外部取消；任何启用上限到达即可停止。[searchparams.h:84](../../reference-sources/katago-animalchess/cpp/search/searchparams.h#L84)、[search.cpp:384](../../reference-sources/katago-animalchess/cpp/search/search.cpp#L384)。它也有整盘钟与动态分配，但本fork的[timecontrols.cpp:184](../../reference-sources/katago-animalchess/cpp/search/timecontrols.cpp#L184)仍用棋盘面积、棋子数估计围棋式剩余手数，不能照搬斗兽棋。

当前NNUE只有value，没有CNN的policy。它也可以接MCTS，比如先用均匀或手工先验，但完整复刻KataGo还要建立先验、PUCT、统计备份和缓存/批量调度。这会同时改变多个条件。现在已有α–β能利用冻结NNUE，先沿这条线推进更容易回答这次问题。

## 本次教师“64”和三秒究竟是什么

[teacher_bridge.cpp:98](../../engine/teacher_bridge.cpp#L98)每次stageSearch新建Search，maxVisits=maxPlayouts=64，maxTime=30秒，单线程默认参数。[teacher_bridge_v2.cpp:24](../../engine/teacher_bridge_v2.cpp#L24)先搜source选棋子，再另建一次搜索选target；完整一着是两个阶段，访问上限口径合计至多128，**不是完整64层，也不是每个完整走法各64次**。生成root标签只用第一阶段。

每请求开头清NN缓存，请求内部仍可复用；模型进程常驻，不跨棋步复用Search树。发布配置则声明16搜索线程、批量推理、graph search和ponder等；配置名、源码版本及实际启用状态需分开，不把本次桥接对手等同完整发布参数下的强度。[发布配置](release-text/dandelion-3.1/engine2024.cfg)仅作对照。

上一轮学生均值约13.48毫秒/手，教师请求约3.15秒，后者含原生搜索、状态恢复、传输与审计。双方节点也不是同一种计算单位；差距说明学生有明显额外时间空间，不能当230多倍等价算力，也不能推出多想三秒就一定打赢教师。

## 建议的施工顺序

1. **冻结现有权重，建立按时搜索实验入口。** 延续最后完整迭代，给节点上限和最大深度双保险，记录各轮耗时、深度、节点、PV、停止原因及超时量。已证实必败时也可考虑明确的早停，避免本轮已−9996还继续耗满3秒。固定深度旧协议保留；新时间协议允许合法的完成层低于最大深度，不能沿用“非depth2/4一律拒绝落子”的门禁。
2. **加入上一轮PV／最佳着排序与有界TT。** 先做同深度完整结果等价，记录命中／截断，再测同预算能否更快完成关键第四层。不改网络评分，不按未经验证的子力价值删着。
3. **单独研究防穴／战术补搜。** 完整时间基线之后，加明确的危急节点和补搜上限。用这些旧局面开发，评估是否降低短期漏防和已预想送子后的误估；不能只补吃子。
4. **用新的独立开局检验实战。** 同权重比较旧depth2与新时间策略、成对换边；先定义预算/停止和证据口径，再对教师做有界比赛。结论看胜负、失子和入穴失误，不能只看搜索深度。
5. **按热点再推进原生增量与更复杂策略。** PVS、aspiration、量化、C++／Rust等分别验证；整盘自适应时间放在固定每手实验之后。模型重训留给搜索后仍存在的明确叶子问题。

本轮第一项只完成旧代码的时间可行性测量和方案，新的正式按时对局协议／人机时间选项、TT和补搜尚未实现。先把搜索的潜力发挥出来，随后仍按共同搜索比较特征，这与论文主线相容；不能只给某一种特征专享更好的搜索，再把收益归给特征。
