# 参考仓库下载清单

当前实际拥有的全部资料见 [资源描述表](resource-catalog.md)；本页保留下载顺序与历史候选背景，不能用候选列表判断某份资料现在是否已取得。

依据：原始 [PROJECT_SEED.md 第 12 节](original/PROJECT_SEED.md#12-已调研的公开仓库数据入口与参考文献)。原文列出候选资源，没有要求一次下载全部仓库。以下优先级是基于当前课题方向的首批整理建议，首批三个仓库已实际下载并导入。2026-11-29 又运行用户提供的扩展包，新增四份正式源码；以下候选优先级保留初次整理背景，最新状态见 [资源审查](resource-review.md)。

## 第一批：已下载并导入这三个

| 仓库 | 地址 | 主要阅读目的 | 正式收录位置 |
|---|---|---|---|
| Pikafish | https://github.com/official-pikafish/Pikafish | NNUE 累加器、增量推理、模型加载和搜索评估接口 | `reference-sources/pikafish/` |
| Stockfish NNUE PyTorch | https://github.com/official-stockfish/nnue-pytorch | 稀疏特征训练、数据管线、损失、checkpoint 和模型导出 | `reference-sources/nnue-pytorch/` |
| scikie/doushouqi-engine | https://github.com/scikie/doushouqi-engine | 斗兽棋规则、Alpha-Beta、NNUE 和样本生成的候选参考 | `reference-sources/doushouqi-engine/` |

第三个仓库已做初步静态阅读，发现规则与附件冲突、训练/推理特征不一致、标签视角与随机划分问题；README 声称 MIT，但未见完整许可证文件。证据见 [源码审查](source-review.md)，当前仅作为阅读参考。

## 第二批：按后续问题补充

| 仓库 | 地址或分支 | 何时值得下载 |
|---|---|---|
| Variant NNUE trainer | https://github.com/fairy-stockfish/variant-nnue-pytorch | 需要研究不同棋类的特征与训练适配时 |
| KataGomo | https://github.com/hzyhhzy/KataGomo ，种子文档指向 `AnimalChess2025` 分支 | 确定需要调查斗兽棋教师、MCTS 或其规则实现时；取得该分支而非默认分支 |
| Stockfish | https://github.com/official-stockfish/Stockfish | 需要追溯 Pikafish 的 NNUE 上游或对照实现时 |
| Fairy-Stockfish | https://github.com/fairy-stockfish/Fairy-Stockfish | 需要审查多棋类规则与引擎结构时 |
| Variant NNUE tools | https://github.com/fairy-stockfish/variant-nnue-tools | 调查变体引擎的数据生成路线时 |

若要继续追溯 nnue-pytorch 的完整数据与训练配方，可补充 https://github.com/vondele/nettest 。它由当前训练器文档指向，尚未加入同步清单或下载。

## 初期暂缓

- `official-pikafish/Networks`：权重不能直接用于斗兽棋，当前需要先读源码。
- `official-pikafish/pikafish-nnue-pytorch`：种子文档注明可能不公开，不能默认可下载；先使用 Stockfish 公开训练器作为参考。
- `gaieepo/doushouqi` 已于 2026-11-29 取得，作为次级接口参考；`Tynab/animal-chess` 仍暂缓：原文列为 AlphaZero 或其他深度学习路线参考，当前 NNUE 主线没有要求先准备它们。
- KataGo-AnimalChess 数据已按用户扩展清单尝试下载并读取有限分片，状态见资源清单；OpenML 两棋子残局数据仍未取得。数据适用性与模型路线均未冻结。
- `ynasu87/nnue`：NNUE 原始脉络资料，论文理论追溯时可补充；本地已有两份 NNUE 学习资料。

## 下载与交接

若下一步要核查斗兽棋的求解范围，优先补充种子文档列出的 Endgame Analysis of Dou Shou Qi（https://arxiv.org/abs/1604.07312）及 OpenML 双棋子残局数据说明。2026-11-29 已取得该论文正文，确认其范围至四子残局；OpenML 数据仍未取得，也没有确认完整初始局面已求解；核查问题与证据边界见 [研究问题](../experiments/research-questions.md)。此项是专题资料候选，不自动加入源码同步清单或启动下载。

推荐使用 [参考同步脚本](sync.md)：从主项目运行 `python3 scripts/sync_references.py`，按 manifest 批量浅克隆到外层，再导出固定版本到内层。重复运行保持已固定版本，`--update` 显式获取新版。后续需要新增仓库时维护 manifest 即可。Windows 使用 `py -3`。

脚本之外，也可以手动下载 ZIP：

1. 可以在仓库页面选择 `Code → Download ZIP` 取得源码归档。默认分支用于首轮参考即可；下载时保存分支、commit 页面地址或 commit SHA，便于确认固定版本。KataGomo 若后续下载，需切换到指定分支。
2. 保留下载原包。可先放到工作区外层的 `references/repos/` 暂存，或任何可读取的本地下载目录。无需手动挑出零散源码文件。
3. 导入前检查归档内容、大小、许可证和版本。正式快照放入主仓库 `reference-sources/`，更新 manifest 和主题到源码文件的索引，并记录排除内容。
4. 完成 Git 提交与同步后，新设备取得主仓库即可获得已收录的快照。额外的本机下载缓存不需要随主仓库同步。

ZIP 本身不一定包含 commit 信息；保留来源页面与版本记录能减少后续对照的不确定性。已有七份正式源码快照，全部外部下载状态见资源清单。KataGo 数据和发布包另有校验记录；没有执行第三方训练、数据生成或引擎验证。
