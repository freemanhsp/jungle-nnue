# 全部本地资源描述表

更新日期：2026-12-05。范围：内层主仓库已归档的资料、artifacts中的补充数据，以及当前外层 references/ 实际存在的源码、数据、发布包和下载记录。正文按资源编目，同一份资料的 ZIP、解压目录、内层副本和提取文本不重复算作独立研究成果。

2026-12-05新增[2025年6月皮卡鱼PSQT选读](2026-12-05-pikafish-2025-06-psqt.md)：官方标签Pikafish-2025-06-23／2b6cf79，8个源码与许可文件99,886字节，确认独立PSQT16桶／2048维前层及评分相加。独立目录reference-sources/pikafish-2025-06-23，不替换S01，不计入下方七份完整源码快照，不参与常规同步；[来源清单](../../reference-sources/pikafish-2025-06-23/.reference-provenance.json)保存Git对象及SHA-256。只作历史核对，没有运行或训练。

2026-12-05新增[Misty本机运行审查](2026-12-05-misty-native-review.md)：S05已从原源码离线构建、两普通状态协议及合法着检查通过；E03仍是不可在Mac直接执行的Linux原资产。完整规则兼容和棋力对照未完成。

2026-12-03新增[补充数据取得表](2026-12-03-supplementary-data.md)：OpenML44,819二子记录、Mistboard58章节/6,944记谱半步和20个教学测试局面。原文65份/1,977,122字节保存在Git忽略的artifacts/data/jungle-extra-data/，来源/MD5/SHA256已核对；重放及标准标签适配未完成。通过下载脚本可跨设备恢复，不能把原始数量视为有效标准训练规模。

后续训练、规则搜索和开发对弈已推进，当前事实见[项目状态](../status.md)。最新[0018](../experiments/teacher-interface/results.md)已在Mac离线构建S04，加载M02并通过14状态/1,024转移与两阶段MCTS验证；[0019](../experiments/cnn-common-search/results.md)完成冻结小CNN的12局共同搜索。其他资源的运行状态分别列出；下表用途仍是研究建议，“文件完整”不能直接解释为适用或已证明人类棋力。

## 1. 怎样理解位置与查验状态

正文中的路径以主项目 jungle-nnue/ 为基准；本文件中的链接已经相对定位，可直接打开。

| 位置 | 保存什么 | 换设备时如何取得 |
|---|---|---|
| reference-sources/ | 七份固定版本源码快照 | 纳入主仓库 Git；取得包含这些提交的仓库即可阅读 |
| docs/references/ | 论文、文本、配置、棋谱、索引和核验记录 | 已纳入主仓库本地提交；取得包含这些提交的仓库即可阅读，外层大发布包和数据仍单独准备 |
| ../references/repos/ | 首批三个可更新 Git 克隆 | 外层缓存，按需重新克隆；内层阅读不依赖它们 |
| ../references/research/ | 十一份源码 ZIP/解压副本、完整数据、样本、HTML、旧下载日志 | 本机缓存；需要运行或研究时单独准备 |
| ../references/jungle-chess-recovered-resources/ | 五份补回的原始资料 | 本机缓存；完整发布程序和权重尚不随主 Git 交付 |
| scripts/、tests/ | 项目自维护的资料工具及其测试 | 主仓库交付；这些工具不代表算法已经实现 |

查验分开看四件事：**完整性**检查大小、哈希、版本或压缩容器；**内容阅读**核对代码、字段或论文的具体含义；**运行验证**需要实际编译、执行、加载模型或复现对局；**项目适用性**需要确认规则、状态、标签、许可和实验协议。已阅读可以同时处于适用性待调查状态。

完整性和已有阅读结论以清单、来源记录及审查文档为证据。本轮补充存在性与导航核对，没有为了编目重复完整数据哈希计算、工具回归或第三方运行。

## 2. 原始需求与 NNUE 学习资料

| 编号 / 资料 | 本地入口 | 内容和用途 | 已查验 | 仍待调查或限制 |
|---|---|---|---|---|
| O01 项目初始规划 | [PROJECT_SEED.md](original/PROJECT_SEED.md) | 最初选题、候选特征、训练路线、时间规划及公开资源线索；用于追溯出发点 | 原件迁移哈希一致；已有方案审查 | 历史规划，不是冻结的实验协议；目录、超参数和预期数字不能当实现事实 |
| O02 斗兽棋规则附件 | [规则说明](original/斗兽棋规则说明.md) | 地形、吃子、鼠/象、跳河、陷阱与循环裁决；规则讨论的起点 | 原件哈希一致；与候选源码进行了部分对照 | 坐标、例外优先级、7-3/17-5 与历史口径仍待确定；外链棋盘图未归档 |
| O03 NNUE 原理资料，65 页 | [PDF](original/NNUE.pdf) / [逐页文本](text/NNUE.txt) | 稀疏输入、特征变换、累加器、训练、量化及历史架构；理论和实现学习的主入口 | 原件与提取文本哈希、页数、重新提取字节一致性已核对 | 原创来源与再分发许可未确认；图表和部分公式回看 PDF；不是我们的配方或训练证据 |
| O04 NNUE 入门资料，7 页 | [PDF](original/NNUE介绍.pdf) / [逐页文本](text/NNUE介绍.txt) | NNUE 基础概念与快速评估机制；适合先建立概念 | 原件与文本哈希、页数和重复提取一致性已核对 | 来源与许可待确认；概念说明不能替代当前源码行为 |

当前目标和待定范围以 [project.md](../project.md) 为准，原件不因新理解而改写。

## 3. 七份内层正式源码快照

七份共 **851 个源文件、29,403,263 字节，约 29.40 MB**，不含 provenance 文件及文件系统开销。均有完整 commit、逐文件 SHA256、排除与许可入口记录；此前工作区及 Git 暂存内容核对通过。S04已完成规则/输入差分及0018原生加载，其他快照仍保持各自静态阅读/未运行边界；没有修改快照。

| 编号 / 仓库与固定版本 | 阅读入口 | 主要用途 / 优先级 | 已阅读与许可观察 | 仍待调查 |
|---|---|---|---|---|
| S01 Pikafish，3063a28667d1 | [README](../../reference-sources/pikafish/README.md)、[累加器](../../reference-sources/pikafish/src/nnue/nnue_accumulator.cpp) | NNUE 推理、动态攻击关系、增量更新与搜索接入；主参考 | 已定位 FullThreats、评估/搜索接口；根 GPL v3，组件复用另审 | 中国象棋规则和网络不能直接给斗兽棋评分；发布网络的完整数据/配方未还原 |
| S02 nnue-pytorch，33f19756ec2d | [README](../../reference-sources/nnue-pytorch/README.md)、[模型](../../reference-sources/nnue-pytorch/model/nnue.py) | 稀疏训练、标签映射、损失、导出；主参考 | 已核对 score/outcome 混合目标、关系特征和验证设置；根 GPL v3 | 加载器面向国际象棋；斗兽棋接口需要适配；完整生产流程仍缺 nettest |
| S03 scikie/doushouqi-engine，272378eb0b19 | [README](../../reference-sources/doushouqi-engine/README.md)、[特征](../../reference-sources/doushouqi-engine/src/nnue_features.py) | 查看小型 NNUE 流程和已有问题；对照参考 | 静态检查发现训练/推理特征、标签视角、划分和激活不一致；README 声称 MIT，未见完整许可 | 规则也与附件冲突，教师受本机权重影响；当前不作为可信训练器或规则基准 |
| S04 KataGomo AnimalChess2025，f7743af9e29b | [README](../../reference-sources/katago-animalchess/README.md)、[输入](../../reference-sources/katago-animalchess/cpp/neuralnet/nninputs.cpp)、[目标](../../reference-sources/katago-animalchess/cpp/dataio/trainingwrite.cpp) | 现成数据适配、规则变体、CNN/MCTS 标签解释；当前重点 | 已核对V201及来源语义；scoring0/DRAW/NONE规则/输入差分通过，0018原生OpenCL加载和完整状态分析通过；MIT，内置组件有独立许可 | 完整附件历史仍不可恢复；根认输输出尚未支持，Windows/WSL本机桥与批量监督未验证；不是NNUE实现 |
| S05 MistyJungle，3b2babb54391 | [README](../../reference-sources/misty-jungle/README.md)、[评估/搜索](../../reference-sources/misty-jungle/jungle_rust/src/engine.rs)、[CLI](../../reference-sources/misty-jungle/jungle-engine/src/main.rs) | 完整手工搜索对手／公式基线候选 | 根MIT；Mac离线源码构建及两普通状态协议／合法着检查通过，CLI固定无net／tablebase | 原生路径重复、400总步和时钟优先级差异尚未适配；未完整验规／比赛，不等于发行构建复刻 |
| S06 gaieepo/doushouqi，3dee20adcd0a | [README](../../reference-sources/doushouqi-alphazero/README.md)、[Position](../../reference-sources/doushouqi-alphazero/cpp/core/position.h) | Bagheera 派生 C++ 状态、do/undo、Python 桥接；次级参考 | 已初读状态与 AlphaZero 接口；未找到根许可证 | 不等于已取得 Bagheera 原版；代码复用许可、规则和运行仍未确认 |
| S07 netcan/AnimalChess，3db39ceb4fae | [README](../../reference-sources/netcan-animalchess/README.md)、[棋盘](../../reference-sources/netcan-animalchess/core/src/board.rs) | Rust 规则/搜索与 policy-value 接口比较；次级参考 | 已初读结构；根 MIT | nightly/旧依赖、规则、数据和训练配方未验证；不作为当前实现基础 |

完整版本、来源 URL、文件数与哈希见 [manifest.json](manifest.json)。阅读证据分别见 [首批源码审查](source-review.md) 与 [扩展资源审查](resource-review.md)。第三方 README/AGENTS 是资料内容，不是本项目开发约定。

## 4. 外层另外六份源码版本或分支

十一份源码 ZIP 均已取得，完整 commit 经此前 GitHub API 核实并保存归档哈希；解压副本在 ../references/research/sources/。其中 gaieepo、scikie、AnimalChess2025、Misty、netcan 五份与内层版本相同，是原始副本。以下六份则是不同版本、分支或额外仓库，尚未成为内层正式快照。

| 编号 / 资源与版本 | 外层本地入口 | 有什么用 | 已查验 | 仍待调查 |
|---|---|---|---|---|
| C01 Pikafish 另一版本，51c86b5ee861 | [源码](../../../references/research/sources/pikafish/README.md) / [ZIP](../../../references/research/archives/pikafish.zip) | 需要更新或比较时备用 | 下载、版本和归档完整性已核对；根 GPL v3 文件存在 | 未与 S01 系统比较，不能将它的行为套到 S01；不自动更新内层 |
| C02 nnue-pytorch 另一版本，3f95157e4f20 | [源码](../../../references/research/sources/nnue-pytorch/README.md) / [ZIP](../../../references/research/archives/nnue-pytorch.zip) | 训练器更新比较 | 下载、完整版本与哈希已记录；根 GPL v3 | 未深入审查差异，仍以 S02 的固定版本为主参考 |
| C03 原版 KataGo，864d4448d891 | [README](../../../references/research/sources/katago-original/README.md) / [ZIP](../../../references/research/archives/katago-original.zip) | 专用分支遇到接口问题时追溯围棋上游 | 已取得完整归档和版本，LICENSE 存在 | 未深入比较/运行；其围棋规则、输入和标签不能直接移用 |
| C04 KataGomo 默认分支，43c334a3540d | [README](../../../references/research/sources/katagomo-main/README.md) / [ZIP](../../../references/research/archives/katagomo-main.zip) | 作者项目背景、其他棋类和入口线索 | 已定位默认分支与 AnimalChess2025 不同，完整版本已记录 | 本次归档主要为说明资料，不是斗兽棋实现；许可证逐项复用未审查 |
| C05 Dandelion GUI 源码，18366bf53902 | [README](../../../references/research/sources/dandelion/README.md)、[animal.py](../../../references/research/sources/dandelion/animal.py) / [ZIP](../../../references/research/archives/dandelion.zip) | GUI、FEN、引擎调用及规则选项的参考 | 已取得版本，初步定位接口；根 GPL v3 | 源码 pin 不等于两个发布包的精确构建源码；未运行，不需复刻 GUI 才能做教师接口 |
| C06 Stockfish，7a41728ab05c | [README](../../../references/research/sources/stockfish/README.md) / [ZIP](../../../references/research/archives/stockfish.zip) | Pikafish/NNUE 的上游追溯 | 已取得版本与归档；根 GPL v3 | 暂未深入阅读，不是斗兽棋教师或必需构建依赖 |

十一份 ZIP 的全部来源和版本见 [source-versions.json](source-versions.json)。外层 ../references/repos/ 另有首批 S01–S03 的 Git 克隆；它们是更新缓存，日常阅读用内层固定快照。

## 5. 斗兽棋论文、演示与学位论文

| 编号 / 资料 | 本地入口 | 内容和用途 | 已查验 | 仍待调查或限制 |
|---|---|---|---|---|
| P01 2013 Complexity and Retrograde Analysis，8 页 | [PDF](papers/2013_Complexity_and_Retrograde_Analysis.pdf) / [文本](text/2013_Complexity_and_Retrograde_Analysis.txt) | 复杂度、残局逆向分析、相关研究 | 文件哈希、提取页数已查；已核对复杂度结论的对象 | 广义/可变规模结论不能直接证明固定 7×9 实例的复杂度，更不是完整求解证明 |
| P02 2013 配套演示 | [PDF](papers/2013_Complexity_presentation.pdf) | 阅读论文时辅助理解图示与研究流程 | 文件完整性已核对 | 尚未逐页深入审查；无单独文本副本，具体技术以论文正文为主 |
| P03 Endgame Analysis of Dou Shou Qi，5 页 | [PDF](papers/2014_Endgame_Analysis_of_Dou_Shou_Qi.pdf) / [文本](text/2014_Endgame_Analysis_of_Dou_Shou_Qi.txt) | 标准斗兽棋至四子残局、真值评价、特征/决策树先例和求解边界 | 已核对正文范围、二子特征/决策树与 stalemate 判和口径；哈希与文本已记录 | 没取得论文的完整残局数据库；其裁决与附件有差异，二子特征结论不能直接推广，不能声称完整斗兽棋已求解 |
| P04 Bas van Boven，Solving Jungle Checkers，60 页 | [PDF](papers/2014_Solving_Jungle_Checkers.pdf) / [文本](text/2014_Solving_Jungle_Checkers.txt) | 本科论文结构、alpha-beta/证明数搜索、残局存储和验证方式 | 原件/文本哈希、60 页标记核对；读了规则、残局和结论 | 7×7、每方四子的简化游戏；报告五子库和 3000 亿节点搜索，仍未求解初始局面；体积/结果不可移用到完整斗兽棋 |

P03 与 P04 研究不同规则对象，“四子”与“五子”不能直接比较求解程度。PDF 文本不保留全部图表与公式排版；学术引用应回看原件。下载来源已记录，论文/网页的再分发授权尚未完成核查。

## 6. 六份技术网页的离线副本

六份均保留外层 HTML 与内层可搜索文本，原始 HTML/文本哈希和提取方式已记录。以下“已阅读”均是本地阅读；文章中的作者实验没有在本机复现。

| 编号 / 网页 | 文本入口 | 用途 | 已阅读到什么 | 仍待调查 |
|---|---|---|---|---|
| W01 KataGo 对 Misty 对战报告 | [文本](web-text/katago_vs_misty.txt) | 对战预算、裁判、规则与评价指标参考 | 有配套 200 局记录；报告使用 Dandelion 4 的 b10c384 网络 | 手头完整包是 3.1/2.1Pro，不是该网络的运行复现；报告预算不等于公平的特征实验 |
| W02 Misty 引擎研究报告 | [文本](web-text/misty_jungle_engine.txt) | 手工评估、learned eval、残局叶节点的对比；负结果与实验写法 | 初读搜索和作者报告的得失，已定位相关源码 | 棋力、残局准确率、性能数字是作者结果，未本机复现；网页版本也不等于当前源码配置 |
| W03 Mistboard 斗兽棋规则页 | [文本](web-text/mistboard_rules.txt) | 对战裁判规则与本项目附件的比较 | 已读鼠/象、水岸、跳河、重复/终局等约定 | 不是已选定的项目规范，完整历史口径和引擎一致性仍待核对 |
| W04 hzyhhzy 棋类研究/下载目录 | [文本](web-text/katagomo_research_archive.txt) | 区分研究声明、源码、发布包、数据；寻找准确分支和下载入口 | 已定位斗兽棋入口与 latest 小象棋差异 | 目录声明不等于每个资源已下载、能运行或已求解 |
| W05 Stockfish Features | [文本](web-text/nnue_features.txt) | feature_set、feature_blocks 与稀疏特征组织 | 已保存并初读概念，可配合 S02 | 内容带上游历史背景；与 S02 当前实现的逐项对应未全面审查 |
| W06 Stockfish NNUE 原理 | [文本](web-text/nnue_principles.txt) | 输入、累加器、训练、量化和架构历史的技术参考 | 已取得可搜索长文，与源码阅读互补 | 不保证所有章节对应当前版本；原始 O03/O04 的来源关系未确认，不能强行视为同一文档 |

外层 HTML 在 ../references/research/reports/，可在文本遗漏图表或链接时回看。W01/W02 是作者技术报告，不能写成我们的实验结果或独立求解证明。

## 7. 现有数据、样本、生成配置与棋谱

| 编号 / 资源 | 本地入口 | 可以用来做什么 | 已查验 | 仍待调查 |
|---|---|---|---|---|
| D01 sigmoid/katago-animalchess-2025 完整自弈数据 | [selfplay.zip](../../../references/research/datasets/katago-animalchess-2025/selfplay.zip)、[验证记录](dataset-verification.json) | 候选局面与监督标签；先做少量适配闭环 | 固定 revision b327bb2a17fffb306b01514adc2115dba9f681e4；12,633,119,439 字节，完整 SHA256 与官方元信息一致；目录有 2327 NPZ、117 cfg | 未全量展开数组或检查每行合法性；混合规则、软目标、效用和历史需适配，不是已经清洗好的 NNUE 数据 |
| D02 两份完整 NPZ 样本 | [03FB68C6F5EC64F9.npz](../../../references/research/samples/03FB68C6F5EC64F9.npz)、[1F4A349056982E75.npz](../../../references/research/samples/1F4A349056982E75.npz)、[初始统计](sample-analysis.json)、[适配报告](../experiments/data-adaptation/README.md) | 开发字段解释、筛选和 F1/F2 共同观察转换 | 100,000 行观察解码通过；45,031 行 stage=1，22,713 行同种多子；五个外部规则候选合计 5,436 行 | 只代表两个早期分片；有规则/历史缺口，候选分组统计已完成，正式训练划分尚未建立 |
| D03 数据卡与元信息 | [数据卡](../../../references/research/datasets/katago-animalchess-2025/README.md)、[归档验证](dataset-verification.json) | 来源、声明许可、格式代码指针和版本追溯 | 数据卡声明 Apache 2.0，指向 230d8f55e21554b0cb8be7c4acbe9cad3ed9f0b6 | 介绍简略，不提供完整配方；许可声明和代码指针不足以确认所有标签语义或权重复用许可 |
| D04 全部 117 份生成 cfg 与一份原始配置 | [配置统计](config-analysis.json)、[selfplay.cfg](dataset-selfplay.cfg) | 记录训练阶段、规则分布与标注预算 | 已读取 117 cfg 的相关字段：89 份 200/50 visits，28 份 400/150，validationProp 全 0 | 最大配置值不是每行实际访问数；需要另设计独立划分；示例源码配置不能当真实生成配置 |
| D05 数据卡旧 commit 的四份格式源码 | [来源记录](resource-inventory.json)、[旧输入](../../../references/research/dataset-generation-source/cpp/neuralnet/nninputs.cpp)、[旧写入](../../../references/research/dataset-generation-source/cpp/dataio/trainingwrite.cpp) | 核对旧数据与内层当前输入/标签定义 | nninputs.cpp/h、trainingwrite.cpp/h 与 S04 对应四文件逐字节一致 | 四文件相同不能证明整套生成程序、构建或参数相同；旧代码版本与当前源码 pin 分开记录 |
| D06 KataGo 对 Misty 的 200 局 JSONL | [棋谱](matches/katago-vs-misty-2026-09-21.jsonl)、[解读](resource-review.md) | 棋谱格式、终局原因和对战报告的交叉核对 | 已解析 200 局：82 胜、0 负、118 和；28,354 ply，记录长度和编号检查通过 | 未核验每步合法性或重现对战；不是可直接用于我们训练的标签集，也不是本项目 Elo |

D02 的来源记录 [sample-extraction.json](sample-extraction.json) 保留从未完成下载前缀取得完整成员时的 partial_source=true，这是历史取得方式；D01 后来已完成整体校验，不能把该标记理解成现在整套数据仍未下载完。

D01 完整 SHA256：`6dd2f24d4573ea60774b5e3b268bfa142d2a35f1a4a536e462a421de864494e1`。当前只需逐分片读取研究所需字段，不必为了拥有数据而全量展开。

## 8. 发布程序、已有权重与配套说明

### 8.1 三份完整发布资源

| 编号 / 发布资源 | 原包位置 | 内容与用途 | 已查验 | 仍待调查 |
|---|---|---|---|---|
| E01 KataGo AnimalChess 2.1Pro，AnimalChess20250216 | [58.69 MB ZIP](../../../references/jungle-chess-recovered-resources/engines/Dandelion_KataGo_Animalchess_2.1Pro.zip) | Windows 引擎/GUI、较小 CNN 权重、CPU/GPU 配置；早期教师/对手候选 | 包大小、随包哈希、ZIP 全部成员 CRC；读取模型头、配置、说明和 GUI 的 GTP 调用 | 没有官方资产哈希对照；未加载模型或运行；不是 V201 的同一输入语义 |
| E02 Dandelion 3.1，v3.1 | [197.63 MB ZIP](../../../references/jungle-chess-recovered-resources/engines/Dandelion-3.1.zip) | Windows 引擎/GUI、V201 主模型、两个旧模型与配置；优先教师/对手候选 | 完整包CRC/官方记录SHA256一致；M02主权重已在S04原生Mac OpenCL加载，14状态/视角/计步/历史与有界成本通过，见0018 | Windows发布程序/GUI未运行；未复现发布参数或人类棋力，不能代替W01的Dandelion 4 |
| E03 Misty v0.0.7 二进制 | [jungle-engine](../../../references/jungle-chess-recovered-resources/engines/misty-jungle-v0.0.7/jungle-engine) | 手工搜索基线/教师运行候选；492,600 字节 | SHA256 与此前官方记录一致；file 确认为 Linux x86-64 动态链接 ELF | 当前机器为 macOS arm64，不能直接运行该二进制；Windows/WSL/Linux 依赖和协议仍未实测 |

“教师”表示标签来源：可以调用已有引擎，不要求再训练一个大教师。CNN 权重不能直接转换为 NNUE 权重。源码、程序、模型格式和规则都必须对应；持有发布包不代表已具备已验证的标签管线。

### 8.2 原包里的四份 CNN 权重

以下是 ZIP 内部成员，尚未独立导出或放入 artifacts/；只有压缩模型头已读取，没有加载推理。完整定位与头部记录见 [补回清单](recovered-resources.json)。

| 编号 / 容器和成员 | 模型格式 / 输入数 | 作用 | 未确认事项 |
|---|---|---|---|
| M01 E01：Dandelion_KataGo_Animalchess_2.1Pro/b10c192nbt.bin.gz | 格式 11；空间 40、全局 28；animalchess1-b10c192n-s87982080-d183728196 | 较早较小模型候选 | 精确训练来源、运行规则和输出适配 |
| M02 E02：3.1/resource/engine/b10c384nbt.bin.gz | 格式201；空间48、全局64；animalchessV3-b10c384n_sgd-s233204736-d263512651 | [0018](../experiments/teacher-interface/results.md)已验证新完整状态NN/MCTS，提取54,910,859字节权重，保留在artifacts；可作后续教师候选 | 未确认是D01的精确生成权重；尚未生产/训练新监督，也未证明发布棋力 |
| M03 E02：3.1/resource/others/weights_old/b10c192nbt.bin.gz | 格式 11；40/28；animalchess-b10c192n-s134199808-d414840670 | E02 CPU 启动说明建议替换使用的旧小模型 | 与 M02 容量、格式、训练来源不同；不能把默认 CPU/GPU 启动当相同模型对照 |
| M04 E02：3.1/resource/others/weights_old/b10c384nbt.bin.gz | 格式 11；40/28；animalchess-b10c384n-s120759296-d414840670 | 旧大模型备查 | 未运行或与 M01/M02/M03 比较，当前不必同时研究四份 |

S04 的 [版本映射](../../reference-sources/katago-animalchess/cpp/neuralnet/modelversion.cpp) 将模型格式 11 对应到 V7 输入，将 201 对应到 V201 输入。四份都属于 CNN，不是 NNUE 网络；文件名相似不能混淆版本。

### 8.3 已提取到内层的八份配置/说明

| 编号 / 资料 | 本地入口 | 用途与已查验 | 待调查 |
|---|---|---|---|
| R01 E01 的 GPU/CPU cfg，两份 | [GPU](release-text/katago-2.1pro/engine2024.cfg) / [CPU](release-text/katago-2.1pro/engine2024_cpu.cfg) | 引擎参数、线程和 GTP 日志；按 ZIP 原始字节归档，来源成员与哈希已记 | 运行时 GUI 参数可能覆盖配置；未验证预算与硬件适配 |
| R02 E02 的 GPU/CPU cfg，两份 | [GPU](release-text/dandelion-3.1/engine2024.cfg) / [CPU](release-text/dandelion-3.1/engine2024_cpu.cfg) | 同上，增加 loopRule=SEVENTHREE 等候选口径；原始字节已核对 | 不足以定义完整规则；CPU 启动还更换模型，不能只替换 cfg 作比较 |
| R03 E01 使用说明 | [文本](release-text/katago-2.1pro/readme.txt) | 模型、快捷键、默认规则和作者训练/棋力声明；已提取并阅读 | 高和棋率和训练规模是作者声明，未复现，不是求解证明 |
| R04 E02 使用说明 | [文本](release-text/dandelion-3.1/readme.txt) | 默认判规、最长步数、CPU 启动替换和输出显示；已阅读 | 明确固定模型/规则后才能研究输出语义和运行接口 |
| R05 E02 判规与作者说明，两份 | [规则](release-text/dandelion-3.1/rules.txt) / [作者](release-text/dandelion-3.1/authors.txt) | 循环/裁决选项和作者项目入口；已提取并阅读 | 声明与源码/实际运行的完整对应尚未验证，复用授权仍需按对象核对 |

四份 cfg 保留原始字节；四份说明转为 UTF-8/LF，并记录原始成员和提取件各自的哈希。所有发布权重/程序的具体复用授权仍待确认，不能从源码许可自动推断。

## 9. Leiden 逆向分析源码小归档

| 资料 | 本地入口 | 内容与用途 | 已查验 | 仍待调查 |
|---|---|---|---|---|
| A01 retrograde.tgz，10,240 字节 | [内层归档](archives/retrograde.tgz) / [补回审查](recovered-resource-review.md) | Makefile、convert.cc/h、constants.h、main.cc、output_writer.cc/h、history.h，共八文件；学习残局位置编码和逆向传播 | 哈希、全部成员可读取、大小与路径检查；已读 Makefile/核心片段；7×9、默认 USED_PIECES=2 | 包内无已生成残局库；缺 ../core 与 ../interface，不能保证可编译；声明 All Rights Reserved，未确认代码复用授权 |

A01 不是 P04 的简化游戏五子库，也不是 Bagheera 27 个文件的完整替代。当前没有已可直接使用且符合本项目规则的完整残局数据库。

## 10. 我们已经整理出的核验、分析和设计文档

这些是本项目的阅读记录、元数据与候选设计，区别于外部原件和实际算法结果。每份都可直接作为继续调查的入口。

| 文档 / 记录 | 本地入口 | 作用与状态 |
|---|---|---|
| 主归档清单与快照来源记录 | [manifest](manifest.json)、[源码布局](../../reference-sources/README.md) | 原件/文本哈希、来源、七库 commit、许可入口和排除策略；不是适用性通过证明 |
| 扩展源码版本记录 | [source-versions.json](source-versions.json) | 十一份 ZIP 的精确版本、根目录与哈希；与内层首批 pin 分开 |
| 初次下载结果与补回记录 | [初次清单](resource-inventory.json)、[补回清单](recovered-resources.json) | 初次 59 项为 22 成功/37 失败；补回五项后本地可得 27/59，仍缺 32；两种状态不混写 |
| 完整数据验证 | [dataset-verification.json](dataset-verification.json) | 整体大小/哈希、成员数、配置与 NPZ 数；不表示已检查每条训练样本 |
| 样本来源与统计 | [sample-extraction.json](sample-extraction.json)、[sample-analysis.json](sample-analysis.json) | 两个成员的历史取得方式、CRC/哈希、数组 shape 与阶段/规则统计；不是全量统计 |
| 生成配置记录 | [config-analysis.json](config-analysis.json)、[dataset-selfplay.cfg](dataset-selfplay.cfg) | 117 cfg 字段分布及一份原始配置；不是完整训练协议 |
| 首批源码审查 | [source-review.md](source-review.md) | 标签目标、关系特征、推理/训练一致性与 scikie 实现问题；静态证据 |
| 扩展资源审查 | [resource-review.md](resource-review.md) | 新四库、真实数据字段、监督路线与目录接入；保留初次调查背景 |
| 补回资源审查 | [recovered-resource-review.md](recovered-resource-review.md) | 发布模型版本、CPU 替换、简化游戏/求解边界与源码依赖；未运行 |
| Pikafish 完整执行链路 | [pikafish-strategy.md](pikafish-strategy.md) | 固定 S01 的特征、整数网络、双视角增量、刷新、规则、搜索与迁移边界；训练配方仍有缺口，未运行 Pikafish |
| 原方案审查 | [plan-review.md](../experiments/plan-review.md) | 原始规划的目标、标签、公平对照和实施顺序缺口；建议未全部定案 |
| 实验候选路线 | [design-options.md](../experiments/design-options.md) | 初始问题与当前回答、监督/F2/容量/评价取舍；不是冻结的实验计划 |
| 新资源对方向与流程的影响 | [resource-impact.md](../experiments/resource-impact.md) | 基于当前已取得资源的候选监督优先级、特征文献先例与下一步产物；保持主线，已补充后续适配结论入口 |
| 有限数据适配执行记录 | [报告](../experiments/data-adaptation/README.md)、[统计](../experiments/data-adaptation/summary.json)、[规范](../specs/katago-v201-adapter.md) | 固定格式观察还原、候选数量、来源/标签/上下文、部分历史缺口和对局/镜像族分析；未建立正式训练集 |
| 论文问题与范围说明 | [research-questions.md](../experiments/research-questions.md) | 研究贡献、追加棋力要求时的复用、求解声明，以及 LLM/多模态问题；后者不在本课题范围 |
| 当前目标、状态与规范入口 | [project.md](../project.md)、[status.md](../status.md)、[specs](../specs/README.md) | 实际状态入口；已有数据/特征/训练和首次冻结测试，完整规则/真实增量/搜索进展以状态文档为准 |

## 11. 资料维护工具和下载包

| 工具 / 支撑材料 | 本地入口 | 用途 | 已验证与限制 |
|---|---|---|---|
| 用户原下载脚本包 | [原 ZIP](../../../references/jungle_research_downloader.zip)、[原 README](../../../references/jungle_research_downloader/README.md) | 59 项初始下载目标的来源；原包保留 | 它是脚本包，不是已下载资料；项目实际使用下方维护副本 |
| 自维护扩展下载器 | [说明](../../scripts/research_download/README.md)、[脚本](../../scripts/research_download/download_resources.py)、[来源](../../scripts/research_download/bundle-provenance.json) | 分类下载、续跑、固定数据版本、有限重试与校验 | 已实际遍历 59 项，验证过完整文件离线复用；Windows/WSL 实机未测；配置在脚本，CSV 是索引 |
| 参考同步 / ZIP 导入工具 | [同步说明](sync.md)、[同步脚本](../../scripts/sync_references.py)、[导入脚本](../../scripts/import_reference_archive.py) | 固定源码版本、状态核验、保护已有修改与首次 ZIP 导入 | 已有 10 个 Git 与 4 个 ZIP 本地用例通过；不等于第三方代码测试通过 |
| PDF 文本提取 | [脚本](../../scripts/extract_pdf_text.swift)、[说明](../../scripts/README.md) | macOS PDFKit 逐页提取，可搜索且不修改原件 | O03/O04 重提取字节一致，P01/P03/P04 有文本与页数；图表/公式可能缺失，不是跨平台 PDF 工具 |
| NPZ 有限格式检查器 | [inspect_research_npz.py](../../scripts/research_download/inspect_research_npz.py) | 用标准库读取 V201 数值数组，统计有限分片 | 实际读 D02 的 10 万行；不反序列化 pickle；不是生产训练读取器 |
| V201 语义适配审计 | [audit_dataset.py](../../scripts/audit_dataset.py)、[包内模块](../../src/jungle_nnue/data/katago_v201.py) | 流式读取、观察还原、候选过滤、分组统计和样例 | 标准库实现；9 个小用例及两个分片 100,000 行观察检查通过；不恢复完整 GameState |
| 跨设备工作区初始化 | [init_workspace.py](../../scripts/init_workspace.py)、[setup.md](../setup.md) | 从内层仓库重建外层导航与可选目录 | Mac 首次/重复执行、路径改名/空格、保留已有文件等已验证；Windows/WSL 尚未实机验证 |
| 补回原资料包与来源清单 | [原 ZIP](../../../references/jungle-chess-recovered-resources.zip)、[README](../../../references/jungle-chess-recovered-resources/README.md)、[manifest](../../../references/jungle-chess-recovered-resources/manifest.json)、[SHA256SUMS](../../../references/jungle-chess-recovered-resources/SHA256SUMS.txt) | 五份原始文件的取得说明与整体交接 | 五份原件、外层/内层 ZIP 已核验；本机未重新联网确认来源声明 |
| 工具测试约定与入口 | [tests/README.md](../../tests/README.md) | 区分工具验证、算法验证和慢实验；按独立风险选择测试 | 14 个参考工具测试已有通过记录；本轮文档整理未新增或重跑测试 |

下载 SDK 环境在 ../references/research/.download_tools/，记录为 Python 3.12.10、modelscope 1.40.3、modelscope-hub 0.7.2；这是下载环境，不是训练环境。原始 CSV/日志、release_metadata.json 和重试记录保留在外层，它们用于追溯获取过程，不是论文实验日志。

旧 ../references/research/releases/ 中的 `.part` 文件仍是不完整缓存；E01–E03 的完整文件在补回目录，不要误用旧缓存。Misty 的 65 字节 SHA 文本只是校验信息，不能单独当已取得引擎。

## 12. 尚未取得的资源与适用性调查清单

### 12.1 初始 59 项中仍未取得的 32 项

| 缺口 | 数量 | 当前状态 / 研究必要性 |
|---|---:|---|
| Bagheera 原版 core/interface/engine 源文件 | 27 | 没有完整取得；A01 和 S06 不能当原版完整替代。若采用相关实现才需继续补依赖 |
| Leiden 旧站项目/开发页面 | 2 | 没有本地归档；失败不等于已确认下架，原包只提供部分入口说明 |
| 2014 残局论文的出版副本 | 1 | 未取得，但 P03 已有 arXiv 正文；不影响当前阅读，正式引用可再核对出版信息 |
| Dandelion 4.0 斗兽棋发布 ZIP | 1 | 元数据/官方哈希已记录，只有不完整下载；若严格复现 W01 的模型需要继续取得 |
| Dandelion latest 指向的 Mini Xiangqi v3 | 1 | 未完整取得，而且是小象棋；当前论文无需补齐 |

32 是原清单尚缺文件/任务数，不代表 32 项都值得继续下载。详细 URL 和历史失败记录在 [原清单](resource-inventory.json)，本次没有重新请求这些 URL。

### 12.2 已提及但尚未下载的其他候选

| 候选 | 为什么可能需要 | 当前取舍 |
|---|---|---|
| vondele/nettest | 追溯 nnue-pytorch 完整数据生成、重评分和生产配方 | 需要复现上游完整配方时补；不影响自建小型训练闭环 |
| variant-nnue-pytorch、variant-nnue-tools、Fairy-Stockfish | 研究跨棋类规则、稀疏特征与生成接口 | 2026-12-01已取得前两项及Wiki，入口见第14节；没有据此确认斗兽棋支持或完成外部训练 |
| OpenML 两棋子残局数据 | 小残局真值及格式对照 | 尚未取得；须核对与我们规则、历史状态和标签是否一致 |
| Pikafish Networks、Pika Xiangqi Zero 的完整数据/配方 | 追溯中国象棋发布网络的训练来源 | 当前只有源码中的来源声明；中国象棋权重不能直接用于斗兽棋 |
| official-pikafish/pikafish-nnue-pytorch、Tynab/animal-chess、ynasu87/nnue | 上游训练、其他深度学习路线或理论脉络 | 未取得；私有/公开情况不能默认，当前主线无需先下载全部 |
| 团队旧代码、数据、模型和运行日志 | 可能减少规则或数据工作的成本 | 尚未取得，也未确认能复现；不能算当前条件 |

### 12.3 资料已经到手但仍要调查的核心问题

| 问题 | 重点资源 | 完成后能决定什么 |
|---|---|---|
| 统一规则与历史状态 | O02、S04、S05、W03、R05 | 合法走法、循环裁决、状态接口与数据筛选 |
| NNUE 的 F1/F2 与共同上下文 | O03/O04、S01/S02、D02/D05 | 特征定义、容量公平对照和增量更新范围 |
| 标签来源、视角与和棋效用 | S04/S05、D01–D05、E02/M02 | 用现成结果、搜索监督或其他目标；不必训练大教师 |
| 真值与求解声明边界 | P01/P03/P04、A01 | 是否设置受限残局评价，哪些结论可以写进论文 |
| 运行接口、预算与对局协议 | S05、E01–E03、R01–R05、W01/D06 | 教师和对手是否实际可用，如何记录公平预算 |
| 独立划分与重复样本 | D01/D02/D04、S02/S03 | 对局级/增强族隔离，正式验证和测试集设计 |
| 对象对应的许可与论文引用 | 所有原件、代码、数据、程序和权重 | 能引用、改编或发布哪些内容；阅读归档不等于取得复用授权 |

## 13. 建议阅读顺序与本地查询

当前先读 O04/O03 建立 NNUE 概念，再读 S01/S02 和首批源码审查确认特征/标签机制。实验设计优先比较两条材料路线：D02/D04/D05/S04 的现成数据适配，以及 S05/E02 的固定教师或对手可用性。P03/P04 用于论文相关研究与声明边界，S06/S07/C01–C06 遇到具体问题再深入。

导师追加棋力要求时，规则、状态、特征、数据划分和训练闭环仍可复用，之后补统一搜索和对局评价。

从主项目根目录定向查询：

```sh
rg -n '累加器|HalfKP|量化' docs/references/text
rg -n 'stage|和棋|历史|V201' docs/references/resource-review.md docs/references/recovered-resource-review.md
rg --no-ignore -n 'eval_hand|best_move_scored_stats' reference-sources/misty-jungle/jungle_rust/src
rg --no-ignore -n 'globalTargets|NUM_FEATURES' reference-sources/katago-animalchess/cpp
```

索引维护时先更新来源、版本与查验记录，再更新对应表行；新增文件与更新缓存不自动改变适用性结论。未经运行验证的项目保持该标记，只有保存了实际复现记录后才能升级。

## 14. 2026-12-01 NNUE训练方法补充包

[导入与方法审查](2026-12-01-nnue-training-supplement-review.md)提供全部正式入口、版本、许可边界与方法到本地的对照矩阵。[导入证据](nnue-training-supplement/import-report.json)记录999项原始校验、9份Git tree重建、外层缓存与内层映射。

| 资源 | 正式位置/用途 | 状态 |
| --- | --- | --- |
| Rapfi、当前训练器、引擎固定训练器 | `reference-sources/rapfi/`、`rapfi-trainer/`、`rapfi-trainer-engine-pinned/`；共享模式、蒸馏与快速评价 | 3份源码已导入，关键论文/数据/损失定向阅读；未构建或训练，论文/两训练器版本分开 |
| Fairy数据生成与训练 | `reference-sources/fairy-stockfish-datagen/`、`fairy-stockfish-trainer/`；受限随机自弈、筛选与无王特征 | 2份源码已导入，核心方法已读；不默认支持斗兽棋 |
| Stockfish新训练器与历史tools | `reference-sources/stockfish-nnue-pytorch-2026-12-01/`、`stockfish-datagen/` | 2份源码已导入，新训练器与旧33f19756及外层3f95157同时保留；tools是2023历史分支 |
| 两份训练Wiki | `docs/references/wiki/` | 已导入17个Markdown原文件，文档经验/default与源码分开 |
| Rapfi论文 | [PDF](papers/Rapfi_2503.13178v1.pdf)、[文本](text/Rapfi_2503.13178v1.txt) | 15页，重点§3–5、A.2；原论文结果不等于本地实验 |
| Pikafish官方3网页 | [评价](web-text/pikafish-evaluation.txt)、[NNUE](web-text/pikafish-nnue.txt)、[训练说明](web-text/pikafish-self-learning.txt)；原HTML在web-html | 已导入并提取正文；未取得专用训练器/完整发布配方 |

此包11.94MB，内层原文件约27.68MB，不含新斗兽棋大数据或强模型。上游1MB的small.binpack按现有规则仅留外层；其余来源文件及源码provenance随主仓库传递，外层无需作为日常阅读前提。
