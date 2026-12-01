# 斗兽棋 NNUE：训练方法参考资源补充包

获取日期：2026-12-01。**这是实际下载的源码与论文、文档快照，不是网址列表。** 用于本地离线阅读与方法核查；不是可直接运行的完整依赖环境，也不包含训练大数据集或额外模型权重。

## 资源核对与用途

旧报告明确本地已有 Pikafish、nnue-pytorch、KataGomo/AnimalChess2025、MistyJungle。旧的完整逐项清单 `docs/references/resource-inventory.json` 未能在本次访问范围内读取，因此不能认定旧包绝对没有 Rapfi 或 Fairy-Stockfish。本包中 Stockfish 训练器可能是重复资源；请核对原清单与版本，保留旧快照，不覆盖。原 12.63 GB 斗兽棋数据包不重复下载。

| 相对路径 | 内容与优先级 |
|---|---|
| `papers/Rapfi_2503.13178v1.pdf` | 2025 Rapfi 原始论文，15 页；必读，重点 §3、§4、§5、附录 A.2 |
| `papers/Rapfi_2503.13178v1.txt` | 从 PDF 抽取，供 Agent 搜索；公式/排版以 PDF 为准 |
| `repos/rapfi-trainer/` | Rapfi 当前独立训练器：数据转换、标签、损失、蒸馏、检查点、模型导出 |
| `repos/rapfi/` | Rapfi 引擎源码：增量评价、Alpha-Beta、特征模式与引擎集成 |
| `repos/rapfi-trainer-engine-pinned/` | 本次 Rapfi 引擎 Git 子模块实际固定的 Trainer 提交，供版本对齐；不同于当前 trainer HEAD |
| `repos/fairy-stockfish-trainer/` | 棋类变体 NNUE 训练器：特征、标签混合、训练、序列化 |
| `repos/fairy-stockfish-datagen/` | Fairy-Stockfish tools 分支：自对弈、搜索标注、随机候选、采样/过滤 |
| `repos/fairy-stockfish-trainer-wiki/` | 官方 Wiki Markdown，含详细生成数据、训练、故障说明 |
| `repos/stockfish-nnue-pytorch/` | Stockfish 官方训练器、网络结构及技术文档 |
| `repos/stockfish-datagen/` | Stockfish 官方 tools 分支：历史训练数据生成实现 |
| `repos/stockfish-nnue-pytorch-wiki/` | Stockfish 官方训练 Wiki：历史生成参数、数据质量、训练流程 |
| `docs/pikafish-*.html` | Pikafish 官方文档的实际 HTML 快照 |

## 离线 Agent 建议阅读顺序

1. Rapfi 论文 §4 与附录 A.2，弄清楚它的原始监督信号（value/policy）、教师 ResNet、蒸馏混合损失、训练规模与固定预算的棋力评估。不要把五子棋的空间模式直接套到斗兽棋。
2. Rapfi 训练器 `README.md`、`dataset/katago.py`、`dataset/raw_npz.py`、`trainer/loss/supervised.py`、`trainer/supervised.py`、`model/mixnet.py`、`model/resnet.py`、`configs/example/`。注意当前源码晚于论文发表，不能将 HEAD 假定为论文的精确版本。
3. Fairy-Stockfish Wiki 的 `Introduction.md`、`Training-data-generation.md`、`NNUE-training.md`、`FAQ.md`，对照数据生成器 `src/tools/training_data_generator.cpp`、`src/tools/validate_training_data.cpp` 与训练器 `train.py`、`model.py`、`serialize.py`，关注浅搜索生成、抽样去重、标签、checkpoint/导出、对弈验证。核验规则适配，不默认支持斗兽棋。
4. Stockfish 的 `docs/nnue.md`、`docs/features.md`、`model/nnue.py`、`data_loader/`、Wiki 的 `Training-datasets.md` 和 `Training-examples.md`，对照混合标签、特征因子分解、多样化局面和训练配置。
5. 对照本地早先下载的 Pikafish、KataGomo/AnimalChess2025 与现有训练代码。先记录差异，再制定可测、可复现、可在个人机器完成的训练方案。此资料包不授权外网访问、模型下载、安装依赖或任何额外大型算力支出。

## 版本和完整性

`versions.json` 保存原始仓库地址、分支、实际提交 SHA、Git tree 和日期；`SHA256SUMS.txt` 保存包内文件的 SHA-256。解压后可使用 `shasum -a 256 -c SHA256SUMS.txt`（macOS）或 `sha256sum -c SHA256SUMS.txt`（Linux）检查。

源码包为去除 .git 历史的工作树快照，保留上游许可和文档（以各仓库实际文件为准）。Rapfi 的 Trainer 子模块固定版本已另外提供；Gomocalc 和 Networks 子模块、额外模型权重、Python/CUDA/C++ 运行依赖没有下载，故不能声称可完整离线构建/训练。Pikafish 专用训练器尝试访问要求认证，未取得。外部 HTML 中引用的网页 UI 资源可能不能离线加载，但页面正文在文件中。资料仅作参考，与本地仓库的执行指令、授权边界分开处理。
