# 本地参考资料索引

来源、路径、校验值与页数见 [manifest.json](manifest.json)，路径相对于主项目根目录。原始资料保留原文，原始规划不代表已经实现的功能或实验结果。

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
