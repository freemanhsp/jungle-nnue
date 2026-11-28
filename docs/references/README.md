# 本地参考资料索引

来源、路径、校验值、页数与下载状态见 [manifest.json](manifest.json)。清单中的所有 `local_path` 均相对于主项目根目录。正式参考源码快照位于 `reference-sources/`，随 Git 管理；外层 `../references/` 仅作可选本机暂存。下载顺序与交接方式见 [下载清单](download-plan.md)。

[同步脚本说明](sync.md) 提供批量克隆、更新与固定版本导入命令。外层 `../references/repos/` 保留 Git 克隆以便更新，内层快照提供稳定阅读与交付。

首批三个仓库已导入并完成初步静态阅读，重点结论与源码入口见 [源码审查](source-review.md)。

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

以下三个仓库已实际下载、导入，固定版本的文件校验通过。下表是默认收录配置，实时状态以 manifest、实际文件和 `sync_references.py status` 为准。固定 commit 见 manifest，具体阅读入口见源码审查；运行效果与完整适用性仍待验证。

| 候选 | 来源 | 相对主项目的收录路径 | 用途 | 优先级 |
|---|---|---|---|---|
| Pikafish | https://github.com/official-pikafish/Pikafish | `reference-sources/pikafish/` | NNUE 推理与搜索接口 | 首批启用 |
| nnue-pytorch | https://github.com/official-stockfish/nnue-pytorch | `reference-sources/nnue-pytorch/` | 稀疏特征训练与导出 | 首批启用 |
| doushouqi-engine | https://github.com/scikie/doushouqi-engine | `reference-sources/doushouqi-engine/` | 斗兽棋规则与搜索候选 | 首批启用 |

后续按具体问题选择资料，不要求一次取得全部候选。索引需补充每个主题对应的实际源码文件、固定 commit、许可和规则差异。缓存的网络获取方式根据当时可用条件确定，优先准备源码和文档；模型与数据单独安排。

正式快照随主仓库传递，组织约定见 [reference-sources/README.md](../../reference-sources/README.md)。初始化脚本只生成外层导航和可选暂存目录，不自动下载源码。三个快照已在 2026-11-29 纳入主仓库本地提交，同步主仓库即可迁移到其他设备。

本次整理没有重新验证种子文档中的公开来源声明。第三方实现和学习资料不能作为本项目已实现、已验证或已取得效果的证据。
