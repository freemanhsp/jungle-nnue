# NNUE 训练方法补充包：导入与定向阅读

记录日期：2026-12-01。范围：用户新增的离线资料包；已完成完整性核验、参考快照导入与关键材料静态阅读，没有运行外部训练器或新增模型实验。

## 1. 本次资料回答什么问题

此前已知道 Pikafish 的输入与推理，但没有复现其发布模型的训练配方。本包补充的是可检查的训练方法：其他团队如何从棋类自弈数据训练紧凑评价网络、怎样共享特征和组织迭代。它没有补回 Dandelion 的完整训练历史，也没有提供新的斗兽棋大数据或强模型权重。

原包 [README](nnue-training-supplement/README_先读我.md)、[版本声明](nnue-training-supplement/versions.json)、[原始校验表](nnue-training-supplement/SHA256SUMS.txt)逐字节保留。完整映射和导入证据见 [import-report.json](nnue-training-supplement/import-report.json)。

## 2. 导入结果与目录

- 原 ZIP：11,943,955 字节，1,000 个文件，展开内容 28,729,570 字节；SHA-256 为 `de51caf8b8c6373e7837871fee406c1ec0f88728eb497390bfe5aa0896ac7e31`。
- 核对全部 999 条原始 SHA-256、ZIP CRC、路径、重复/大小写冲突、7 份源码及2份 Wiki 的文件数、论文/网页大小与哈希，全部通过。另用原文件、可执行模式和声明gitlink本地重建9份Git tree，全部与versions.json一致。
- 完整解压缓存为 `../references/nnue-training-supplement-2026-12-01/`，保留原布局。原 `SHA256SUMS.txt` 相对于该缓存检查；内层已重新组织，使用导入报告的 `original_to_main_path` 核对，不能直接在内层执行原校验表。
- 内层导入 7 份源码快照、2 份 Wiki、论文/PDF文本、3 份 HTML 和原包元信息，共999份原包文件、27,680,825字节；另新增7份源码 provenance、导入报告及3份网页正文文本。
- 唯一未进入内层的原包文件为 Stockfish `.pgo/small.binpack`，1,048,745字节；它是上游小型 PGO 数据文件，按已有 `*.binpack` 排除规则保留在外层。包的“没有大型训练数据”不等于完全没有数据文件。
- 源码进入 `reference-sources/`，论文、网页、Wiki进入 `docs/references/`，随主仓库传递。外层 ZIP/缓存仍是可选本机副本；已有7份正式快照没有被覆盖。

新源码均生成现有 schema 的 `.reference-provenance.json`，包含逐文件哈希、包内模式、排除内容、来源与声明版本。`sync_references.py status --only <id>` 可检查它们；新项设为 `enabled: false`，避免改变日常默认批量同步范围，定向阅读不受影响。缓存状态显示 missing 指的是 `../references/repos/<id>` 下没有 Git 克隆，并不表示正式快照缺失。

内容与校验表一致，完整原快照重建Git tree也匹配声明值；这验证文件内容/结构/模式，但不能认证提供方声明的commit确实来自上游。没有联网独立验证提交真实性，缺失子模块对象/许可证按实际情况记录，不补造。

## 3. 新资源入口

| 资源/声明版本 | 正式入口 | 用途与边界 |
| --- | --- | --- |
| Rapfi，1387d1131219 | [README](../../reference-sources/rapfi/README.md) | 增量模式评价、搜索和引擎接口；保留根GPL文本及组件许可。Gomocalc/Networks未取得；Trainer固定版另存。 |
| Rapfi当前训练器，3aaf991663bd | [README](../../reference-sources/rapfi-trainer/README.md)、[监督训练](../../reference-sources/rapfi-trainer/trainer/supervised.py)、[损失](../../reference-sources/rapfi-trainer/trainer/loss/supervised.py) | value/policy、教师蒸馏、数据管线；2026版，不能等同2025论文代码；包内无根许可证文件。 |
| Rapfi引擎固定训练器，364119634485 | [README](../../reference-sources/rapfi-trainer-engine-pinned/README.md)、[train.py](../../reference-sources/rapfi-trainer-engine-pinned/train.py) | 与包内引擎Trainer子模块声明对齐；提交日期2025-07-10，仍晚于论文v1；包内无根许可证文件。 |
| Fairy数据生成器，1809b9debe20 | [生成器](../../reference-sources/fairy-stockfish-datagen/src/tools/training_data_generator.cpp) | 浅搜索自弈、受限随机候选、局面筛选；保留根GPL文本，不默认支持斗兽棋规则。 |
| Fairy训练器，8f3167a5ecc7 | [README](../../reference-sources/fairy-stockfish-trainer/README.md)、[model.py](../../reference-sources/fairy-stockfish-trainer/model.py) | 无王变体特征、标量评价/结果混合、序列化；包内无根许可证文件。 |
| Stockfish tools，9a4c7cf4e311 | [README](../../reference-sources/stockfish-datagen/README.md) | 2023历史数据生成分支，不能称2026生产引擎；保留根GPL文本。 |
| Stockfish新训练器，4582ecc6542b | [README](../../reference-sources/stockfish-nnue-pytorch-2026-12-01/README.md)、[NNUE文档](../../reference-sources/stockfish-nnue-pytorch-2026-12-01/docs/nnue.md)、[损失](../../reference-sources/stockfish-nnue-pytorch-2026-12-01/model/nnue.py) | 与旧正式33f19756及外层3f95157不同；另存日期目录，保留根GPL文本。 |
| Fairy训练Wiki，668804196697 | [入门](wiki/fairy-stockfish-trainer/Introduction.md)、[生成](wiki/fairy-stockfish-trainer/Training-data-generation.md)、[技术细节](wiki/fairy-stockfish-trainer/Technical-details.md) | 方法文档，不保证示例/default与新源码一致；未附根许可。 |
| Stockfish训练Wiki，011efa7d60cd | [数据集](wiki/stockfish-nnue-pytorch/Training-datasets.md) | 跨数据源、预训练/补充训练的历史经验；不是斗兽棋配方；未附根许可。 |
| Rapfi论文，arXiv:2503.13178v1 | [PDF](papers/Rapfi_2503.13178v1.pdf)、[文本](text/Rapfi_2503.13178v1.txt) | 15页，§3–5、A.2；区分论文实测与后续源码。 |
| Pikafish官方网页 | [评价正文](web-text/pikafish-evaluation.txt)、[NNUE正文](web-text/pikafish-nnue.txt)、[训练说明正文](web-text/pikafish-self-learning.txt) | 原HTML在 `web-html/`；已提取vp-doc正文。评价页自述针对1c66b9b，与旧正式源码pin不同；没有公开精确训练配方。 |

用户同时提供的 [下载器](../../scripts/research_download/download_nnue_references.py)保持原样，只供联网设备复取固定版本。脚本manifest与包内版本核对；没有执行下载或安装。它不会把输出自动导入主项目；未来更新资料仍需独立版本与导入记录。

## 4. 方法到本地的初步对照

| 问题 | 来源与已看到的实际做法 | 本地对应/差异 | 迁移判断 |
| --- | --- | --- | --- |
| 无王棋类能否使用位置NNUE？ | Fairy技术细节“Input features”：没有固定唯一王时，KING_SQUARES=1，不合并两方棋子平面，编码退化为格子×棋种×所属方。 | 本地F1基础是63×8×2=1008项位置特征，加公共上下文；推理网络和宽度另有差异。 | 支持保留F1作为合理基础；不证明H64、当前训练配置或斗兽棋棋力已合格。 |
| 稀有位置/模式怎样共享学习？ | Rapfi §3.3先指出独立embedding易过拟合、稀有模式缺梯度，再用共享方向卷积学习映射，枚举模式导出codebook；Stockfish NNUE文档“Feature factorization”使用冗余共享因子，训练后折叠。 | 我们已做棋种共享＋自由每格修正、镜像和关系共享，尚未做Rapfi式共享映射。 | 借鉴训练时共享、推理时保持紧凑的思路；不照搬五子棋11格线模式，也不把已做的共享修正当新实验。 |
| 为什么来自另一个神经网络的自弈数据可用？ | Rapfi §4.1使用Katagomo生成约30.8M局面，value/policy监督；A.2先训练ResNet-6b128f，再用其输出蒸馏MixNet，损失75/25混合。 | 我们已有搜索软标签和固定外部教师，但只有value，无policy；原始数据筛为较小同规则子集。 | 神经网络自弈来源本身不是障碍；数据相同不代表表示、训练、监督、搜索系统相同。75/25不是我们的默认系数。 |
| 强模型的loss是否必须很低？ | Rapfi Table2 MixNet Small验证value loss为0.7836；A.2定义三类value交叉熵。论文另做固定节点及同时间棋力比较。 | 0014是硬结果CE，0022/23是教师KL；任务、熵、权重和划分均不同。 | 不能跨项目设“CE必须小于某数字”或认为0.78接近随机；参考数字不能用来证明本地棋力正常。 |
| 如何控制合法随机采集质量？ | Fairy生成器`choose_random_move`可在搜索分数接近的前N候选中随机；生成过滤另检查重复、qsearch/静态差及吃子等。 | 本地前16完整步均匀合法随机、之后20%均匀探索；不是搜索约束随机。 | 可单独比较采集策略，记录自然/重点分布；不把手工分数或随机对局结局当强教师真值。 |
| 是否必须混合结果与搜索标签？ | Fairy `model.py:259`分别用sigmoid标量的两项MSE再混合；新Stockfish `calculate_sf_loss`先混合期望结果后使用可配置幂次误差，无outcome样本使用搜索值。 | 本地三类WLD软CE/KL，0014已证明软标签优于硬标签；新标准outcome来自较弱采集策略。 | 混合是候选，不能直接移植CP尺度、损失或系数；当前先保持已验证软监督。 |
| 是否可以跨数据源训练？ | Stockfish Wiki“Using datasets in practice”记录先用Stockfish数据、再补Lc0数据的经验，并承认原因可能是覆盖或概念学习难度。 | 0022从零用399行标准数据；旧0014软F1没有参与这次初始化。 | 支持做同结构从零/预训练补充对照；Wiki猜测不是已证明的斗兽棋原因。 |
| 为什么平均预测改善还不够？ | Rapfi §5区分value/policy、固定搜索和同时间比赛；高效增量实现允许更大搜索。 | 本地已有共同搜索，但主要Python全量浮点；概率与对局改善尚未一致。 | 保留候选走法/战术诊断及棋力验证；先按实际瓶颈决定原生优化。 |

特别核对：Fairy Wiki写`eval_diff_limit`默认500，而包内新生成器`Parameters`初始化为64000（`training_data_generator.cpp:54`），吃子过滤默认true。它们是不同年代的文档/源码，不能将Wiki经验写成当前源码默认，更不能无理由把500映射成斗兽棋W−L阈值。

Pikafish“self-learning”网页中“主流棋类都使用离线监督”等笼统表述只作为该网页观点；不能据此否定AlphaZero/KataGo的强化学习循环，也不能把训练CE/MSE作为判断是否RL的唯一标准。

## 5. 尚未获得的证据

没有复现Rapfi/Fairy/Stockfish训练、跑它们的棋力实验、验证它们原论文模型、获得Pikafish专用训练器、确认本地包等于Dandelion全训练数据。没有新教师请求、NPZ逐行审计、硬件吞吐实测或NNUE训练。上述矩阵是定向静态方法审计，不是全部源码逐文件审查。

对长期任务书的取舍和下一步建议见 [本地评审](../experiments/2026-12-01-long-term-guidance-assessment.md)，不因参考资源导入自动启动实验。
