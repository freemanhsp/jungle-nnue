# 新下载资源审查与项目接入

日期：2026-11-29。当前论文主线仍是不同特征设计下的 NNUE 比较；本次下载与阅读没有冻结规则、标签、F2 或实验协议，没有运行第三方引擎、模型或训练。

本文保留初次下载与调查结果。随后用户新增资料包补回五项，当前状态、模型版本差异与简化游戏边界见 [补回资源审查](recovered-resource-review.md)。

## 问题 1：这次要验证什么，下载是否全部成功？

用户的问题是：新下载包能否完成整个清单，哪些资料值得重点研究，如何接入现有框架。

清单含 59 个顶层任务：11 个源码仓库、42 个文件、5 个发布请求和 1 个数据集。发布资产是子任务，不能与父任务重复计算。59 项已全部遍历：22 项成功、37 项失败，其中源码 11/11、普通文件 10/42、发布请求 0/5、数据集 1/1。发布子资产有一个 SHA256 文本成功，但对应引擎未完整下载，不算发布请求成功。实得有效载荷约 12.72 GB，失败项的部分文件不计入。实际版本、校验与失败明细见 [资源清单](resource-inventory.json)；原始逐轮报告留在外层 references/research/。

11 库源码已通过官方 ZIP 下载，完整 commit 经 GitHub commits API 核实。普通文件 10 项成功、32 项失败；失败文件都在不可连接的 Leiden 旧站，包括另一个已取得论文的出版副本、Jungle Checkers 学位论文、Bagheera 页面、27 个源码文件和 retrograde.tgz。不能声称已取得逆向程序或完整四子残局库。

原包未修改。项目内的 [下载器副本](../../scripts/research_download/README.md) 修正默认目录、证书兼容、已有认证、有限重试、发布 API 下载、数据版本与校验、分组报告和 Windows 启动器；支持多次续跑。首次普通源码克隆失败，但官方 ZIP 回退可用；发布 CDN 和大数据连接的稳定性另见清单，不把已取得元数据算作完整资产下载。

## 问题 2：哪些资料值得优先分析？

| 优先级 | 资源 | 解决的实际问题 | 边界 |
|---|---|---|---|
| 第一 | KataGomo 的 AnimalChess2025 分支、数据卡及 NPZ | 现成局面和标签能否复用，输入怎样编码规则与历史 | 是 CNN policy/value + MCTS 系统，须适配到 NNUE；默认分支不是斗兽棋实现 |
| 第一 | MistyJungle | 小型手工教师候选、可记录分数/深度/节点的搜索、有限残局验证 | 规则与附件不完全一致；源码包含可选 learned residual，教师配置必须显式固定 |
| 第一 | 2013 复杂度论文与 2014 残局论文 | 论文相关研究、求解声明边界、小残局评价的依据 | 后者研究至四子，不是完整 16 子游戏已求解；无合法着法的裁决也有差异 |
| 第二 | gaieepo/doushouqi | C++ Position/Game 分离、do/undo、Python 接口、Bagheera 派生源码 | AlphaZero 训练路线增加工作量，暂不采用；未找到根许可证，不能视为已获复用许可 |
| 第二 | netcan/AnimalChess | Rust 棋盘、alpha-beta/MCTS、Python policy/value 桥接的比较参考 | nightly/旧依赖、规则与训练配方需另核对，不作为当前实施基础 |
| 按问题读 | 200 局棋谱与 Mistboard 报告 | 对战协议、重复和棋、跳河规则对比较结果的影响 | 作者运行记录，未在本机复现；不是我们的棋力或通用训练标签 |
| 按问题读 | Dandelion 发布元数据、GUI 源码 | 定位权重、模型配置和引擎包 | latest 实际 tag v3 是小象棋，不能当斗兽棋最新版；斗兽棋 v4.0 单独定位 |
| 已有主参考 | Pikafish、nnue-pytorch、scikie demo | NNUE 稀疏训练、推理、增量更新与现有规则审查 | 保留首批固定快照；此次下载的新版本不自动覆盖它们 |
| 暂缓深读 | 原版 KataGo、Stockfish、KataGomo 默认分支 | 当专用分支或 NNUE 接口需要追溯上游时再读 | 不需要同时维护所有上游构建或把它们加入毕业实验 |

## 问题 3：KataGo 数据能否直接用来训练我们的方法？

回答：有实际复用价值，已有两份完整分片的格式证据；需要先建立筛选与状态适配，不能直接把所有输入或目标列作为 NNUE 训练数据。

数据集为 sigmoid/katago-animalchess-2025，固定 revision b327bb2a17fffb306b01514adc2115dba9f681e4。完整 selfplay.zip 已下载，12,633,119,439 字节的大小与官方 SHA256 均匹配，见 [完整归档验证](dataset-verification.json)。目录中有 2327 个 NPZ 与 117 份 cfg，NPZ 容器解出约 13.02 GB；没有全量展开内部数组。数据卡声明 Apache License 2.0，但介绍很少，只指向代码 commit 230d8f55e21554b0cb8be7c4acbe9cad3ed9f0b6 的输入定义。当前斗兽棋源码快照是 f7743af9e29bdc27c1dcef17e42086edf07cb076。数据卡指针不等于已确认精确生成程序的构建版本；两者均记录，不能混写成同一个 pin。本次下载并逐字节比对了旧版本的 nninputs.cpp/h 与 trainingwrite.cpp/h，四文件与内层当前快照完全一致；可从内层入口阅读这些格式定义，但没有据此认定其他生成代码和参数也一致。

从已下载前缀取得两个完整成员，外层成员解压大小和 CRC 已核验，NPZ 数值数组被实际读取，未使用 pickle。样本统计见 [sample-analysis.json](sample-analysis.json)，样本成员来源见 [sample-extraction.json](sample-extraction.json)。它们各有 50,000 行，合计 100,000 行，仅代表两个样本。

| 数组 | 实测 shape | 解释 |
|---|---|---|
| binaryInputNCHWPacked | N×48×11，uint8 | V201 的空间输入，9×9 填充、每 plane 的 81 bit 补齐到 11 byte，大端位序 |
| globalInputNC | N×64，float32 | 阶段、规则、历史计步的变换、和棋效用等输入 |
| policyTargetsNCMove | N×2×82，int16 | 两个阶段的策略目标；不能当成局面标量分数 |
| globalTargetsNC | N×64，float32 | 终局/不同时间跨度的价值目标、对局 hash、步数与权重 |
| scoreDistrN / valueTargetsNCHW | N×282 / N×5×9×9，int8 | 上游辅助训练数组，NNUE 比较未必需要 |

每个分片容器约 5.8 MB，但全部内部数组展开为 102,751,536 字节。下载 ZIP、解出 NPZ、展开数值数组是不同体积，不能把压缩包大小当训练内存或全量展开空间；后续应逐分片流式读取，只保留研究所需字段。

实测有 54,969 条 stage=0，45,031 条 stage=1。后者是“已选棋子，待放置”的中间状态，不是本项目通常的一步走棋局面；候选适配首先保留 stage=0。空间 planes 1–16 为行棋方/对方棋种，17–21 为地形，22–35 为循环规则的部分历史，38 包含中间动作位置。先还原棋盘、棋种、方位与共享上下文，再由同一个状态分别生成 F1/F2，不直接照搬 CNN planes。

样本同时含四种吃子/跳河规则、DRAW/COUNT/WEIGHT 三种裁决和五种循环规则。实际归档第一个训练目录中的 selfplay.cfg 的 maxVisits=200、随机初始棋子概率=0.9、noResultRandRadius=1.0；当前源码配置示例写 400 visits，不能把它当作这批数据实际设置。随机配置意味着数据并非普通初始局面自对弈的单一分布。归档跨多个训练阶段，随后读取了全部 117 份 cfg 的相关字段：89 份配置 maxVisits=200、cheapSearchVisits=50，28 份为 400/150；四种 scoring、三种裁决、五种循环与随机初始局面参数一致，validationProp 均为 0。分布见 [config-analysis.json](config-analysis.json)。这些配置字段不等于每一行都用了最大访问数；正式数据应保留训练阶段、实际访问数、权重与生成配置来源。

特别需要核对的字段：

- globalTargetsNC 的 0–2 是最终价值目标，16–18 是即时 MCTS 价值目标，57 是行棋方视角的原始 NN win-loss；三者不能混称教师 centipawn。两份样本的 DRAW 规则行共有 47,607 条，最终三元目标均是纯 win/loss/noresult；COUNT/WEIGHT 则实际出现软三元目标。
- 源码将无赢家但有裁决分数的终局映射为 win/loss/noresult 混合，列名 noresult 在此分支用于相关和棋目标。需结合 rules、play.cpp 的映射解释，不能照原版围棋的字段名理解。
- globalInputNC[25] 是行棋方视角的和棋效用参数，样本覆盖约 -1 至 1。即时搜索目标会受该参数影响。若用搜索监督，必须给两种特征相同的必要上下文或重新标注固定效用，不能让 F2 额外看到任务条件。
- globalInputNC 的 2–4 包含搜索前已知的结果标志；它们是派生计算，不能混入声称只比较棋盘特征的基础输入。
- globalTargetsNC[41:47] 保留对局 hash，可用于对局级划分。两份样本有 504、1047 个不同 hash，交集为 0；仅此不能证明所有文件互斥，正式划分仍须全局检查对局、同局面和增强族。
- 计步输入含指数变换，部分历史仅编码有限位置摘要，不足以无条件恢复所有完整重复或 17-5 历史。实际游戏规则状态不能假装已从 NPZ 完整恢复。

源码入口：[输入定义](../../reference-sources/katago-animalchess/cpp/neuralnet/nninputs.cpp)、[数组定义](../../reference-sources/katago-animalchess/cpp/dataio/trainingwrite.h)、[目标写入](../../reference-sources/katago-animalchess/cpp/dataio/trainingwrite.cpp)、[终局映射](../../reference-sources/katago-animalchess/cpp/program/play.cpp)。旧指针的四个源码文件缓存路径和校验另见资源清单。

## 问题 4：MistyJungle 能作为教师或对手吗？

回答：它比当前 scikie demo 更值得进一步核验，但还不是已经通过项目适用性验证的教师。

重点文件为 [engine.rs](../../reference-sources/misty-jungle/jungle_rust/src/engine.rs)、[Python 接口](../../reference-sources/misty-jungle/jungle_rust/src/lib.rs) 和 [CLI](../../reference-sources/misty-jungle/jungle-engine/src/main.rs)。

静态源码显示棋盘 7×9、红/黑各八种棋子；dog<wolf 的等级约定与 Leiden 派生实现不同。水岸禁止互吃、狮虎两轴跳河、任意鼠阻挡。PROGRESS_LIMIT 实际为 200，README 中更早版本的对战不能当当前版本的运行事实；未看到与附件完全一致的 7-3/17-5 实现。

评估既有 eval_hand，又有可选 eval_net。若选择可解释手工教师，应明确 no-net/no-tablebase 配置并记录评估版本。best_move_scored_stats 返回搜索分数、实际节点和最后完整深度；root_move_values 独立全窗口搜索各候选，提醒我们剪枝界限值不能直接当精确排序标签。

源码有 tablebase 的构造、保存、探测与 sample_set_labels；构造位置把 progress 设为 0、movenum 设为 1。它不能无条件当作带完整重复和计步规则的真值。优先用途是核验小型规则/搜索闭环及明确受限残局任务，而不是承诺完整残局求解或直接替代我们规则层。

## 问题 5：新证据如何影响论文方向？

回答：保留特征比较主线，先验证现成数据适配是否省工作。教师用于提供监督信号，不要求我们训练一个更大的教师；自对弈 CNN/MCTS 不必成为本项目主线。

下一步值得讨论的两个选项：

1. **现成数据监督**：筛选单一规则、完整阶段和可解释标签，先用 DRAW 终局目标考察小闭环；即时 MCTS 或原始 NN 目标作为需固定效用/上下文的其他候选。研究结论限于指定分布的评估表示，棋力另测。
2. **固定手工搜索监督**：先核验 Misty 的规则与输出，再在统一状态和预算上标注。F2 若含教师同类的子力/距离信息，要避免只证明复制公式，保留独立结果或局面族评价。

两种路线都复用规则状态、F1/F2、分组划分、训练导出和增量校验；若导师要求棋力，再增加统一搜索下的对弈。CNN 数据可提供局面或辅助监督，但不会自动让我们得到能赢普通人的 NNUE。

2014 [Endgame Analysis of Dou Shou Qi](papers/2014_Endgame_Analysis_of_Dou_Shou_Qi.pdf) 明确只构建到四子的 tablebase，称其为走向理论求解的初步工作；论文将 stalemate 判和，与附件“无合法着法判负”冲突。2013 [复杂度论文](papers/2013_Complexity_and_Retrograde_Analysis.pdf) 的复杂度结论针对广义/可变规模游戏，不能直接给固定 7×9 实例贴 PSPACE-hard 标签。本次资料仍不能支持“完整斗兽棋已证明百分百和棋”的说法。

200 局 JSONL 的实际解析得到 KataGo 82 胜、0 负、118 和，胜局都由入穴结束，和局都标 repetition；合计 28,354 ply，200 条 move 数与 plies 一致，200 个不同游戏编号和不同走法序列。该统计验证文件内记录，不验证走法合法性或重现作者的对战。报告称预算为 KataGo 1000 visits/4 线程、Misty 500 万节点/1 线程，并使用独立裁判；配套修正过老虎横向跳河。不同计算预算不能直接拿来归因于某个特征设计，0.705 是此记录中的得分率，不是本项目 Elo。

## 问题 6：怎样接入现有目录和开发框架？

已导入四个新源码快照，约 12.82 MB、461 个文件，加上原有三库，共七库。所有快照有完整 commit、逐文件 SHA256、排除记录与许可入口，默认 rg 搜索仍排除 reference-sources/；按索引定向读取。正式导入不等于采用其实现。

| 位置 | 内容与职责 |
|---|---|
| reference-sources/ | 四份选定新源码 + 原有三份稳定 NNUE 参考，随主仓库交付 |
| docs/references/ | 论文、小型可搜索文本、资源与样本清单、本次分析；主仓库离线入口 |
| scripts/research_download/ | 原包的可维护下载器和有限样本检查器；不加入训练包 |
| scripts/import_reference_archive.py | 已核验官方 ZIP 的首次离线导入；不伪造 Git 克隆，也不覆盖已有不同快照 |
| 外层 references/research/ | 全部 ZIP、未选源码、原始 HTML、棋谱、发布资产、数据与下载依赖，按需下载 |
| 将来的 artifacts/data/ | 经过适配/筛选的数据产物；原始源版本、规则、标签和划分配置需可追溯 |
| 将来的 src/jungle_nnue/ 与 engine/ | 项目自己的状态、特征、训练、推理与搜索，按已确认规范实现 |

完整下载缓存不进主 Git，也不要求每个设备都拷贝。克隆主仓库可以阅读选定源码和结论；需要大数据或发布包时再运行同一个下载器。数据适配、训练和对弈尚未实现，此表后两项是下一阶段职责安排。

本轮验证范围：实际网络下载及文件格式检查、完整版本解析、离线快照逐文件校验、两分片数值检查、200 局文件统计、ZIP 导入的四个独立风险用例及原有同步回归。未安装训练环境、运行第三方引擎、训练或测量棋力；Windows/WSL 实机仍未验证。
