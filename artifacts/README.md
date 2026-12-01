# 数据、模型与运行输出

更新日期：2026-12-02。

最新0026正式F1规模实验产物位于runs/f1-data-scale/v1/（574,382,647字节）和runs/teacher-v2/v1/f1-scale-v1-confirmation/（44,882,723字节），共619,265,370字节，约0.619GB。含采集/教师标签、九模型断点及便携权重、保存预测、一次确认和64盘比赛；后一目录保存原生确认运输，未重复计入前者。大产物全部忽略，轻量曲线/结果/哈希随Git管理，见[整体验收](../docs/experiments/f1-data-scale/results.md)及[大小快照](../docs/experiments/f1-data-scale/storage.json)。确认已观察、权重冻结，不能直接重跑v1覆盖。

此前0022～0024的12次训练／首次确认／32盘共同搜索产物位于runs/standard-training/v1、standard-confirmation/{v1,v2}、teacher-v2/v1/standard-confirmation-{v1,v2}-root及standard-matches/v1，合计40,639,089字节（约40.64MB）。包括12份选定断点和便携权重；GPU／归档失败输出保留。全部被Git忽略，轻量证据见[本轮验收](../docs/experiments/standard-training/round-summary.md)和[存储快照](../docs/experiments/standard-matches/storage.json)。

最新标准分支教师小包位于runs/standard-teacher/v1、v2、v3：完整可达轨迹/91候选、67个64档评分与预算复查、79原生响应/独立复核，共27,373,748字节（约27.37MB）。没有新权重或正式训练划分；产物被Git忽略，轻量证据见[报告](../docs/experiments/standard-teacher/results.md)。

最新外部教师与冻结CNN验证位于runs/teacher-interface/v1（63,360,509字节，约63.36MB）和runs/cnn-common-search/v1（2,776,647字节，约2.78MB）。前者提取本机原模型并保存原生构建/14状态传输；后者只读已有CNN断点，保存75状态前向、成本与12棋谱/复核。合计新增66,137,156字节，没有新训练数据或权重，均被Git忽略；轻量证据随docs/experiments对应目录保存。

最新浅/深交叉对局位于runs/search-depth-matches：cost-v1.json及v1的24份新棋谱、进度、57状态/表、结果和复核，共5,321,393字节，约5.32MB；原8份浅/浅棋谱按哈希引用，没有复制。大产物被Git忽略，轻量结果/成本/分析在docs/experiments/search-depth-matches随Git保存。本轮没有训练权重或训练集。

此前完整深度诊断位于 runs/fixed-depth-decisions/v1：完整来源历史/镜像状态、376张根走法表、运行结果及独立复核，共1,168,210字节，约1.17MB；均被Git忽略。轻量来源、结果、案例和分析在docs/experiments/fixed-depth-decisions随Git保存。本轮没有新权重或训练数据。

新增完整规则/搜索诊断位于 runs/rules-search-baseline：source-check-v1.json（源码差分）、exports-v1（3份冻结便携权重及清单）、v1（24局完整日志、关键局面、结果及复核）。合计8,101,344字节，约8.10MB；均被Git忽略。轻量结果在docs/experiments/rules-search-baseline。未生成新训练数据，旧权重/E证据保持冻结。

大小快照日期：2026-12-02。以下按本机文件清单统计，按文件字节数求和，1 GB = 1,000,000,000 字节；磁盘实际分配空间可能不同。表中路径相对于主项目根目录。

## 当前保存位置

| 路径 | 内容 | 大小 | Git 状态 |
|---|---|---:|---|
| `artifacts/data/` | 从来源抽取的 NPZ 分片、处理后的 JSONL、划分清单与审计 | 2.236 GB | 忽略 |
| `artifacts/runs/` | 模型权重/训练断点、预测、曲线、计时与完整复核记录 | 9.275 GB | 忽略 |
| `../references/research/datasets/katago-animalchess-2025/selfplay.zip` | 外部自弈原始数据压缩包 | 12.633 GB | 位于主仓库外 |

`data/` 与 `runs/` 合计 11,511,000,556 字节，约11.511 GB，其中 `runs/pikafish-stability/` 为 4.764 GB，`runs/pikafish-adaptation/` 为 2.424 GB。这些大小包含中间权重与保存预测，不能当作单个最终模型的大小；外部原始压缩包来自下载，训练没有重新生成该包。

最新 [来源参照诊断](../docs/experiments/source-values/results.md) 复用既有数据与F1预测，新增 `artifacts/runs/source-values/v1/` 共1,016,432字节（约1.02MB），已计入上表；没有新权重或训练数据。匹配行保留在该目录，三份轻量JSON共142,346字节在 `docs/experiments/source-values/` 随Git管理。

此前 [共同预算与首次C评价](../docs/experiments/feature-convergence/results.md) 复用原数据，新增 `artifacts/runs/feature-convergence/budget-v1/` 共39,118,162字节，`confirmation-v1/` 共1,508,420字节，合计约40.63 MB，已计入上表。C已完成首次评价，原始权重和保存预测留在这些目录；轻量结果与复核副本在 `docs/experiments/feature-convergence/` 随Git管理。

此前 [棋种共享与位置对照](../docs/experiments/piece-sharing/results.md) 复用原数据，新增 `artifacts/runs/piece-sharing/v1/` 共55,994,005字节（约55.99 MB），已计入上表；两份轻量JSON合计507,816字节归档到 `docs/experiments/piece-sharing/` 随Git管理。

此前一轮 [数据与监督研究](../docs/experiments/data-supervision-study/results.md) 的文件也是上述总量的子集：

| 路径 | 内容 | 字节数 |
|---|---|---:|
| `artifacts/data/data-supervision-v1/source/` | 新抽取的 160 个 NPZ 分片与来源清单 | 891,392,782 |
| `artifacts/data/data-supervision-v1/prepared/` | Small、Medium、开发 D、保留 C 及划分/审计记录 | 47,664,137 |
| `artifacts/runs/data-supervision/hard-v1/` | 30 次训练的权重、预测和完整运行证据 | 62,526,781 |

该轮三处合计 1,001,583,700 字节，约 1.002 GB。核对大小只读取文件元信息，没有读取保留集内容或重新训练。

## Git 与跨设备保存

[忽略规则](../.gitignore) 排除了 `/artifacts/*`，仅放行本文件 `artifacts/README.md`。截至上述日期，`git ls-files -- artifacts` 只有本文件，`artifacts/data/` 与 `artifacts/runs/` 在当前跟踪及本地可达提交历史中均无记录。

Git 保存代码、`configs/` 中的配置，以及 `docs/experiments/<experiment-id>/` 中适量的版本清单、环境摘要、指标表、校验值与分析。此前 `docs/experiments/data-supervision-study/` 共 12 个文件、340,340 字节（约 340 KB），这些轻量证据已随 Git 管理；它们记录原始产物的位置与哈希，不能替代原始权重和预测。

换机器时，克隆仓库可取得代码、配置和报告。复用现有数据、模型或详细预测，还需另行复制相应的 `artifacts/` 子目录；重新抽取数据需要上述外部原始包，或按来源清单重新取得它。各平台环境分别重建，见 [跨设备说明](../docs/setup.md)。这些本机产物需要单独持久保存与备份，当前尚未建立自动备份。

每次实验使用独立 ID，数据放在 `data/<dataset-id>/`，运行产物放在 `runs/<experiment-id>/`；保留各版本及其轻量索引，区分训练恢复断点与最终选定权重。
