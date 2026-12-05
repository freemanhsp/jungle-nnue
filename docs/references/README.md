# 本地参考资料索引

更新日期：2026-12-05。

补充 [2026-12-04 BrainKing直接下载证据](2026-12-04-brainking-download.json)：用户要求移除robots检查后取得10份棋谱／403半步；现行1.4.1已整合到 [包内维护入口](../brainking-collector.md)。后续 [2026-12-05抽查](../experiments/2026-12-05-brainking-sample-inspection.md)核对20份来源记录，结束提示／胜负字段与项目规则适配仍有缺口。下方首次访问检查保留其历史截点。

新增[2025年6月皮卡鱼PSQT核对](2026-12-05-pikafish-2025-06-psqt.md)：官方Pikafish-2025-06-23／2b6cf79明确有psqt＋positional、16个PSQT桶与2048维前层。8个指定源码／许可文件按Git blob与SHA-256核对，独立保存在reference-sources/pikafish-2025-06-23；不替换正式2026快照、不混用训练结论。此前“无独立PSQT”限于3063a286版本。

新增[皮卡鱼静态评分、搜索分与qsearch](2026-12-05-pikafish-static-evaluation.md)：正式3063a286快照的NNUE评分／子力与计步缩放／correction history逐项区分。qsearch是普通深度耗尽后的搜索机制，本项目穴前延伸按斗兽棋重定义，不是补合法规则或另加完整手工评价；只读五文件来源核对通过。

新增[Misty完整手工引擎本机审查](2026-12-05-misty-native-review.md)：Linux发布资产保持原样，3b2babb源码快照已离线构建成Mac arm64程序，两次协议／普通合法着检查通过。路径重复和棋、400总步限制与裁判优先级仍有差异，尚未完整同规则接入或新比赛；它与本项目的简单手工对手分开命名。

新增[搜索与时间预算对照](2026-12-05-search-strategy-review.md)：定向核对Pikafish、原版KataGo和斗兽棋fork，说明α–β／PVS／TT／静态搜索、PUCT／访问限额、软硬时钟和NNUE增量；明确当前教师64的两阶段语义及实际桥接／发布配置差异。配套[54次冻结模型诊断](../experiments/timed-search-probe/results.md)已完成，生产搜索改造尚未实施。

后续[Mistboard终局尾部恢复](../experiments/2026-12-03-mistboard-terminal-recovery.md)完成32份独立入穴终局的行棋方归一化，保留原FEN／差异并新增3,080非终局候选，总5,810；原始33处差异仍记录，只有1份非终局冲突继续隔离。未生产标签或训练。

新增[补充数据取得](2026-12-03-supplementary-data.md)：OpenML44,819二子记录、Mistboard58章节/6,944记谱半步和20个教学测试局面已下载，共65份原文/约1.89MiB。随后[来源适配](../experiments/2026-12-03-supplementary-data-adaptation.md)完成全部Mistboard走法重放，25份最终字段一致并产出2,730候选，33份行棋方矛盾隔离；OpenML与教学棋盘保留来源／未知历史契约。尚未联合历史划分或批量标注；原文和大输出在Git忽略的artifacts。

新增[BrainKing公开索引实测证据](2026-12-03-brainking-access-check.json)：1个索引页发现12个棋谱ID，尚无完整棋谱或标签；实时robots仍禁止历史正文自动访问。原始网页与SQLite在Git忽略的`artifacts/data/brainking/`，具体命令、CA处理与边界见[本地审查第9节](../experiments/2026-12-03-data-label-production-assessment.md)。

新增[Pikafish 特征系统完整源码核对](2026-12-02-pikafish-feature-system-audit.md)：覆盖位置／关系静态表、中心镜像、双视角乘积、平方与 skip、32 原始专家及 fallback、整数导出、关系事件和 Finny。689／45,547 与专家映射已离线复算，33 源文件 hash 核验；新旧版本差异和未公开训练范围单列，没有运行引擎或新训练。

新增[NNUE训练方法补充包审查](2026-12-01-nnue-training-supplement-review.md)：已导入Rapfi及两版训练器、Fairy训练器/生成器、Stockfish训练器/历史生成器、两份Wiki、Rapfi论文和Pikafish网页。999原始校验项与9份本地重建Git tree通过，已有快照保留；包用于方法研究，没有新增斗兽棋训练大数据或强模型权重。

最新[0018原生教师验证](../experiments/teacher-interface/results.md)已使用固定KataGomo快照与Dandelion 3.1主V201权重分析14个新完整状态，Mac OpenCL、计步/历史、WLD与两阶段MCTS通过。其他发布程序与模型的未运行边界保持，具体来源见下方资源表。

[其他仓库的纯模型评价核对](2026-11-30-model-only-evaluation.md) 检查 KataGo-AnimalChess 的作者损失图、指标权重与来源绑定缺口，区分 NNUE 误差检查和 Misty 对战报告，并记录原始网络值与搜索值的后续对照入口。没有运行外部网络或取得同口径模型排名。

[Pikafish训练目标专项核对](2026-11-30-pikafish-training-objective.md) 区分引擎的标量估值/搜索、Stockfish训练器的评分与结果混合，以及Pikafish发布网络尚缺的实际配方；澄清结果预测与局面价值的关系，列出本项目硬W/L/D＋CE的差异和需补资料。

完整的人读索引见 **[全部本地资源描述表](resource-catalog.md)**：汇总内层归档和外层缓存的内容、用途、位置、已查验范围、待调查问题及缺失资源。判断当前拥有哪些资料时先读该表；manifest 与下载记录用于核对具体来源和版本。

来源、路径、校验值、页数与下载状态见 [manifest.json](manifest.json)。清单中的所有 `local_path` 均相对于主项目根目录。正式参考源码快照位于 `reference-sources/`，随 Git 管理；外层 `../references/` 仅作可选本机暂存。下载顺序与交接方式见 [下载清单](download-plan.md)。

[同步脚本说明](sync.md) 提供批量克隆、更新与固定版本导入命令。外层 `../references/repos/` 保留 Git 克隆以便更新，内层快照提供稳定阅读与交付。

首批三个仓库的标签与特征阅读见 [源码审查](source-review.md)。2026-11-29 新下载包的状态、优先级、规则与数据格式、框架接入见 [新资源审查](resource-review.md) 和 [资源清单](resource-inventory.json)。已补充 KataGo-AnimalChess、MistyJungle、gaieepo/doushouqi 和 netcan/AnimalChess 四份源码快照；数据与发布包的完整状态以新清单为准。

[Pikafish 完整执行链路与迁移分析](pikafish-strategy.md) 深入固定快照的 K6H4/FullThreats、整数网络、双视角/刷新缓存、规则和 Alpha-beta/PVS 搜索；说明可迁移机制及发布模型训练配方缺口。对应 [增量计算对照](../experiments/incremental-comparison/README.md) 使用本项目既有模型，未运行第三方引擎。

[Pikafish 特征信息与斗兽棋迁移候选](pikafish-features.md) 专门回答输入包含什么、原 F2/共享 F2 简化了什么，以及如何迁移带位置的攻击/同方几何关系与局面条件化。2026-11-30 用户澄清重点为特征设计；文中候选尚未实现或训练。

随后新增的实际资料包补回三个发布包/引擎、逆向分析源码归档和一篇学位论文，见 [补回资源审查](recovered-resource-review.md) 与 [核验清单](recovered-resources.json)。原清单保留最初下载结果，当前可得性须结合补回记录。论文、配置与说明已整理到内层，发布二进制仍在外层且未直接运行；主V201权重经0018源码构建已运行，原始补回审查保持当时记录。

## 已有资料

| 主题 | 原件 | 可搜索文本 | 定位 |
|---|---|---|---|
| 项目初始规划 | [PROJECT_SEED.md](original/PROJECT_SEED.md) | 原件本身 | 历史规划，当前目标见 project.md |
| 斗兽棋规则 | [斗兽棋规则说明.md](original/斗兽棋规则说明.md) | 原件本身 | 初始需求，规则仍有待定项 |
| NNUE 原理与实现 | [NNUE.pdf](original/NNUE.pdf) | [NNUE.txt](text/NNUE.txt)，65 页 | 稀疏特征、累加器、训练、量化与历史架构 |
| NNUE 入门 | [NNUE介绍.pdf](original/NNUE介绍.pdf) | [NNUE介绍.txt](text/NNUE介绍.txt)，7 页 | 基础概念与机制说明 |

文本通过 macOS PDFKit 提取，逐页保留 `--- Page N ---` 标记；图表和部分公式需查看 PDF。原始 PDF 不提供本项目的训练数据、超参数或实验日志。提取方法见 [脚本说明](../../scripts/README.md)。

从主项目检索本地资料：

```sh
rg -n '累加器|HalfKP|量化' docs/references/text
rg -n '7-3|17-5|陷阱' docs/references/original/斗兽棋规则说明.md
```

## 正式源码快照配置

下表列首批三个仓库，新四库见资源审查；七份正式快照均有固定版本与文件校验。下表是默认收录配置，实时状态以 manifest、实际文件和 `sync_references.py status` 为准。固定 commit 见 manifest，具体阅读入口见源码审查；运行效果与完整适用性仍待验证。

| 候选 | 来源 | 相对主项目的收录路径 | 用途 | 优先级 |
|---|---|---|---|---|
| Pikafish | https://github.com/official-pikafish/Pikafish | `reference-sources/pikafish/` | NNUE 推理与搜索接口 | 首批启用 |
| nnue-pytorch | https://github.com/official-stockfish/nnue-pytorch | `reference-sources/nnue-pytorch/` | 稀疏特征训练与导出 | 首批启用 |
| doushouqi-engine | https://github.com/scikie/doushouqi-engine | `reference-sources/doushouqi-engine/` | 斗兽棋规则与搜索候选 | 首批启用 |

后续按具体问题选择资料，不要求一次取得全部候选。索引需补充每个主题对应的实际源码文件、固定 commit、许可和规则差异。缓存的网络获取方式根据当时可用条件确定，优先准备源码和文档；模型与数据单独安排。

正式快照随主仓库传递，组织约定见 [reference-sources/README.md](../../reference-sources/README.md)。初始化脚本只生成外层导航和可选暂存目录，不自动下载源码。三个快照已在 2026-11-29 纳入主仓库本地提交，同步主仓库即可迁移到其他设备。

本次整理没有重新验证种子文档中的公开来源声明。第三方实现和学习资料不能作为本项目已实现、已验证或已取得效果的证据。

## 新资料的离线入口

- [扩展资源审查](resource-review.md)：原始问题、资源优先级、实际数据字段、规则冲突与项目接入。
- [资源清单](resource-inventory.json) 与 [完整源码版本](source-versions.json)：成功、失败、来源与校验。
- [2013 复杂度论文](papers/2013_Complexity_and_Retrograde_Analysis.pdf) 与 [文本](text/2013_Complexity_and_Retrograde_Analysis.txt)，8 页。
- [2014 残局论文](papers/2014_Endgame_Analysis_of_Dou_Shou_Qi.pdf) 与 [文本](text/2014_Endgame_Analysis_of_Dou_Shou_Qi.txt)，5 页。
- [2013 演示](papers/2013_Complexity_presentation.pdf)。
- [对战技术报告文本](web-text/katago_vs_misty.txt)、[Misty 引擎报告文本](web-text/misty_jungle_engine.txt)、[规则页文本](web-text/mistboard_rules.txt)。
- [200 局原始记录](matches/katago-vs-misty-2026-09-21.jsonl)、[分片统计](sample-analysis.json)、[实际自对弈配置](dataset-selfplay.cfg)。

新归档仅用于资料阅读；网页、棋谱、论文的再分发许可尚未确认，数据声明与源码许可不能自动授予发布权重的复用许可。
