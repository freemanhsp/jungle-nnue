# 0001：工作区与主仓库组织

日期：2026-11-26。状态：已采用，课题本人已同意按讨论框架搭建。

## 问题

初始工作区只有一个种子资料目录，后续还需要本地查询第三方源码。需要让开发入口、当前事实、原始规划、参考实现与大文件各有明确位置，减少 agent 首次判断的歧义。

## 决定

- `animal-chess/` 作为工作区，主 Git 仓库位于 `jungle-nnue/`，参考缓存位于相邻的 `references/`。
- 工作区 AGENTS.md 负责导航，主仓库 AGENTS.md 负责开发约定；研究目标和真实进展分别维护。
- 使用 `src/jungle_nnue/` 作为最小 Python 包位置。保留 `engine/` 候选目录，具体语言职责和 C++ 构建方式仍待确定。
- 原始种子和附件原样归档。大产物放入 Git 忽略的 `artifacts/`，轻量实验记录进入版本管理。
- 参考缓存由主仓库清单记录来源、版本和用途；尚未下载的资料明确标记。

## 原因与影响

第三方仓库不嵌套在主项目的 Git 树中，项目搜索范围和源码来源更清楚。原始长规划可以保留证据，同时由短文档表达目前认可的目标。不同机器需保持主项目与参考缓存的相邻关系，或同步修改清单路径。

工作区导航文件位于主仓库之外，作为本机入口；主项目 README 和 AGENTS.md 自身仍能独立引导开发。外层导航模板保存在主仓库的 `scripts/workspace-templates/`，新设备可通过 `scripts/init_workspace.py` 重建，无需手动复制旧工作区。脚本保留已有文件。跨设备同步方式见 [setup.md](../setup.md)。

## 原始文件迁移

| 原工作区路径 | 新主仓库路径 |
|---|---|
| `jungle_nnue_codex_seed/PROJECT_SEED.md` | `docs/references/original/PROJECT_SEED.md` |
| `jungle_nnue_codex_seed/docs/references/斗兽棋规则说明.md` | `docs/references/original/斗兽棋规则说明.md` |
| `jungle_nnue_codex_seed/docs/references/NNUE.pdf` | `docs/references/original/NNUE.pdf` |
| `jungle_nnue_codex_seed/docs/references/NNUE介绍.pdf` | `docs/references/original/NNUE介绍.pdf` |

迁移前后 SHA-256 一致，记录于参考 manifest。清空后的种子目录已移除。

`.gitattributes` 为项目文本固定 LF 换行，并为原始资料关闭文本换行转换，避免跨平台检出改变原件校验值。

## 回退

可以按迁移表将四份原件移回原路径，再调整工作区入口。新骨架不改写原始资料，也不固定规则、训练路线或论文结论。
