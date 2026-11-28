# 离线观察开发数据规范

版本：`jungle-observation-wld-v1`。日期：2026-11-29。当前任务固定为 [0003 外部规则开发任务](../decisions/0003-offline-development-task.md)，不代表完整 GameState 或正式论文训练/测试数据集。

## 文件与身份

开发产物是 `train.jsonl`、`dev.jsonl` 和 `manifest.json`，放入 artifacts/data/ 下的独立版本目录。配置 [development-v1.json](../../configs/data/development-v1.json) 与轻量来源/统计随 Git 保存。已有输出拒绝覆盖；规则、筛选或来源改变时使用新的数据 ID 和配置，不能沿用原身份覆盖数据。

主 manifest 保存源分片 manifest SHA256、来源 revision、配置、观察适配版本、筛选原因、分组方法、各文件 SHA256/大小/行数/标签和时期分布。CLI 另记录实际 Git HEAD、代码/配置哈希和运行时间。数据文件排序按来源 SHA256 与零起始行号固定，训练随机顺序由独立训练种子控制。

## 每行字段

| 字段 | 含义与边界 |
| --- | --- |
| schema | `jungle-observation-wld-v1` |
| board | 63 个整数，0 为空，±1..8 为行棋方/对方等级；x 向右、y 向下，行棋方兽穴在 (3,8) |
| common_globals | `[globalInput[8..21],globalInput[23],globalInput[24],globalInput[25]]`，共 17 个原始数值；计步变换、非对称优势与效用 |
| history | 顺序对应空间平面 22..35 的 14 个格子列表；当前 NONE 任务全为空，保留格式扩展入口 |
| rules | scoring=0、draw=draw、loop=none；只解释已确认的来源规则，步数上限上下文另存 |
| target_wld | 行棋方 win/loss/draw，三个硬概率值；源 DRAW 主对局的 noResult 在此解释为 draw |
| weight | 原始整行权重，正数；损失按它加权，不把它与和棋效用混淆 |
| group_id | 相同对局或棋盘镜像连接分量中最小 game hash，供划分审计 |
| source | NPZ 名称/哈希、归档成员、零起始行号、训练时期、game hash、原动作 turn index、访问数与目标来源 |

stage=0 在准备时固定，不重复作为可变化输入。source、group_id、target_wld、weight 不是基础局面特征；teacher 预分析、搜索目标和原始 NN 分数也不加入 F1。源 NPZ 保留并由行号/哈希追溯，不在开发 JSONL 重复所有原始训练字段。

规则、标签和共同上下文由同一观察导出。F1/F2 必须从同一行数据提取特征；后续需要完整特殊历史时扩展状态和数据版本，不能把当前空 history 当作“真实历史始终为空”。

## 筛选与划分

准备器核对分片大小/哈希与来源清单，完整读取成员，不截断候选产生过程；复用 V201 解码器校验当前观察。固定完整走棋阶段、规则、当前棋子数量、主对局目标、正权重和未触及生成器上限。出现来源格式错误、NONE 行的非空循环历史或 DRAW 主对局软目标时失败，不静默转换。

相同 game hash 必须成组；同规则相同棋盘及左右镜像族所在对局也必须连接。棋盘族忽略历史/公共上下文，是保守隔离。组 ID 取成员最小 game hash，按 SHA256(seed:group_id) 排序；前 floor(0.8×组数) 为 train，其余为 dev，至少每侧一个组。80% 是组数比例，实际行数不保证恰为 80%。只有一个连接分量时拒绝拆分。

输出必须满足 train/dev 的 game hash 和棋盘镜像族交集均为零。当前没有通过标签挑划分、没有镜像增强或正式保留测试集。后续追加分片可能合并旧组，应重建新数据版本和划分记录。

这不能证明初始摆法可达性、完整来源对局均标准、所有潜在派生关系均已隔离，也不能证明模型泛化或棋力。实现：[development.py](../../src/jungle_nnue/data/development.py)、[grouping.py](../../src/jungle_nnue/data/grouping.py)；准备命令见 [开发闭环](../experiments/f1-development/README.md)。
