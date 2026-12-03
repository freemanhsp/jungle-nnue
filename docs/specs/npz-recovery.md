# 原包全量回收与标准教师接入

更新日期：2026-12-04。

## 目标与状态语义

入口为 `scripts/recover_npz_data.py`，逻辑为 `src/jungle_nnue/data/npz_recovery.py`，冻结配置为 `configs/data/npz-recovery-v1.json`。程序覆盖固定 12.63GB 包的全部 2,327 个 NPZ，建立持久化来源关联图，去重后按批次准备标准教师请求；不自动启动模型训练。

2026-12-04已完成全包扫描／封存、首批2,000条真实标签及标准loader／F1张量接入；实际数量、预算、来源分布与限制见[验收记录](../experiments/2026-12-04-npz-recovery-results.md)。未保护候选池数量不等于已标注数量。

原包单行一般不能恢复原始总计步与无吃子计步。教师只能补目标概率，不能补原历史。本版采用明确的新任务 `standard-board-restart-400-200-v1`：把当前方归一化棋盘作为新的初始状态，`side=1, ply=0, no_capture=0`，scoring0/DRAW/NONE、400/200 上限，`moves=[]`，root/64 教师根 WLD。这是从给定棋盘重新开始的标准规则任务，不声称复原原对局，也不证明从标准开局可达。

stage1 观察在选子时尚未改变棋盘与行棋方，允许解除选子限制后建立新 stage0 任务，原选子格与转换标记保留。其他源规则的库存合格棋盘同样可以建立新任务，原规则与来源效用保留；原终局或搜索标签不沿用。如此得到的是具有明确任务语义的局面监督，后续必须单独检验对自然标准对局的泛化。

## 三阶段与封存门

1. `init / scan`：绑定归档与保护输入，逐片读三组数值数组；全部可解码观察先登记原 game hash 与目标规则下棋盘／镜像族的关联，再筛选库存、双入穴矛盾和公共棋盘。包括 stage1、其他规则、同种多子、终局与重复行的关联证据。
2. `seal`：全部绑定成员完整完成后，压缩联合图、传播最终保护，保存分量和候选数量及封存身份。未封存不可导出正式 TRAIN；封存后禁止追加观察或改变保护资料。运行绑定全部实际语义依赖；本轮仅对经过等价关系核对的查询性能修复，保留旧／新代码及已完成片数的code_lineage，再继续已有索引，不重复解码。算法或任务语义变化仍须新注册表，不自动重绑任意代码。
3. `prepare / enqueue`：按稳定直接棋盘哈希次序选择批次，限制每关联分量的样本数，排除目标终局；重读选中原行、核验成员 SHA256、标量解码与独立终局判定，输出完整请求。入队再次核对封存图、原 game hash、棋盘、来源、group_id 与固定请求，并比较原行核验时保存的完整任务摘要，禁止篡改计步／标签复用等来源声明。之后复用 `produce_labels.py` 的持久化教师队列、核验及导出。

每片图、去重状态、计数与完成标志在同一 SQLite 事务提交。异常／中断只回滚当前片，已完成片不重扫。不能安全解码时停下该片，不能跳过未知关联后称全局隔离已通过。扫描按片记录耗时和数据库尺寸，不全量解包；临时 NPZ 完成后删除。

## 身份、隔离与公共开局

- 原棋局身份始终为 `katago-animalchess:game:<原32hex>`，不因规则、stage 或 restart 改名。
- 棋盘族使用现有 `board_family(board,0,'draw','none')`，包含左右镜像，忽略计数；直接棋盘单独 SHA256 去重，镜像不会默认共享教师标签。
- 所有旧图 game 与 family 均保护，不只取旧 `nontraining_games`。另绑定历次标准结构包、所有搜索池路径与中间态、比赛完整日志、诊断 PV、全部 58 份 Mistboard 完整重放。保护解析只取明确结构字段，未读取旧开发／确认概率或预测。
- 公开名单只由绑定标准包中初始状态逐字段等于项目标准初始状态的完整日志前 16 步产生。具体 family 集合随初始化冻结、可审查；这些棋盘同时不参与关联边和监督候选，原受保护 game hash 仍全局保护。不能据 NPZ 低动作索引、出现频率或可用量临时扩大豁免。
- 每族保存首位所属棋局并做 union-find，足以保留全部关联而无需复制全部重复边；关系匹配固定从当前分片临时表开始，避免SQLite每片扫描累计全表；被保护的族没有统一虚拟棋局节点，避免把无关历史错误连接。

## 存储、资源与可持续使用

默认注册表为 `artifacts/data/npz-recovery/v1/registry.sqlite3`，标签为同目录 `labels.sqlite3`。数组原文保留在外层固定 ZIP，注册表只存去重棋盘、图、原成员／行号与元信息；选中任务再取得原字段。数据库、任务、原生响应、标签均被 Git 忽略；源码、协议、轻量验收证据进入 Git。

默认注册表限额 24GiB、磁盘保留 8GiB，每次扫描最多 3,600 秒，开始前预留512MiB事务空间，提交前再次计算整个运行目录（含日志、暂存和回滚日志），越界则回滚当前片；封存前也预留图更新空间。临时写入仍可能短暂增加空间。`--max-members` 可限制本次片数。预算停止保留进度，重复 `scan` 继续未完成片；无全量完成则不可 `seal`。`status` 读取已提交计数，不重新读数组。初始化使用临时数据库，完整提交后原子发布，强制终止不会把未完成状态发布到正式路径。单扫描进程持有锁；异常终止遗留锁时，`--recover-lock` 只在记录进程已不存在时解除；Windows须核对进程并手动移除旧锁，避免使用不兼容的进程探测。

`prepare --limit N` 从同一固定哈希次序取前 N 个非终局候选，因此使用相同 `--per-component` 时 548／2,000／8,000 是嵌套子集。相同请求再次入队复用缓存。继续取新批次可传上批输出的 `last_state_key` 给 `--after`；分量上限按本批计算，跨批总配额由下一正式采样协议维护。单次选点最多检查一百万个合格候选或300秒，返回实际数量、停止原因和已检查游标；不能把未达到的数量写成已完成档位。每次解包使用独立随机暂存路径，避免并行prepare互相覆盖。当前程序只生产 TRAIN，没有给全包随机切新的开发／确认集。

TRAIN 导出仍需下次实验冻结 manifest、非终局权重、分量等权与共同独立评价材料；本版标注器的 `weight=1` 是接口暂存值，不能直接当作已批准的正式实验权重。

## 连续运行入口

`run_npz_recovery.py` 自动续扫、封存、准备请求、核验专用队列、先做最多64条教师门，再扩展到目标批次，最后独立核验已保存响应并导出。默认扫描累计预算4小时（含等待已有扫描器）、教师累计预算2小时、目标2,000条；实际不足时报告实际数量，预算耗尽保留进度，不把部分扫描当作已封存。每次使用新的运行目录：

```sh
.venv/bin/python -B scripts/run_npz_recovery.py --output artifacts/runs/npz-recovery/v1/pipeline-01 --label-target 2000
```

重复使用同一注册表／标签库及新的输出目录即可续跑；已完成标签复用。控制器等待已经在运行的扫描器退出后接管，扫描和教师以最多5分钟为一段。运行目录中的 `result.json` 持续记录阶段、实际数量、错误和总资源使用；最终训练行位于同目录 `train-labeled.jsonl`。创建该目录下的 `STOP` 文件可在本段结束后停下。正常中断释放锁；强制杀进程遗留的pipeline／worker锁须核对原进程已退出后处理，不能直接启动第二个写入器。

教师门遇到不可重试的正确性错误，控制器停止后续大批标注；期限边界造成的可重试中断在仍有预算且已有进展时续尾。专用标签库中每个已有请求与来源声明都必须通过同一封存图校验，避免把其他来源／旧角色的队列一起导出。

原生进程无响应也会按失败停止，先查本段 `transport/stderr.log`。本轮实测沙箱OpenCL初始化返回 `CL_INVALID_VALUE`，相同代码／权重在本机GPU可访问环境下成功；只对已确认受环境影响的那个请求定点重新入队，保留attempts、错误与审查证据，然后用新输出目录和剩余预算续跑。当前CLI不自动重置不可重试失败，不得把所有无响应或ValueError都改成可重试；本次恢复细节记录在验收报告和opencl-recovery-01.json中。

冻结协议需要本地原ZIP、绑定历史结构资料与教师资产；跨设备需同步相关artifacts，虚拟环境和原生教师分别重建，具体资产按本地SHA核验。本轮尚未做Windows／WSL实机验收。

## 命令

在主项目根目录运行，首次执行：

```sh
.venv/bin/python -B scripts/recover_npz_data.py init
.venv/bin/python -B scripts/recover_npz_data.py scan --seconds 3600
.venv/bin/python -B scripts/recover_npz_data.py status
```

重复 `scan` 即续跑；全部成员完成后：

```sh
.venv/bin/python -B scripts/recover_npz_data.py seal
.venv/bin/python -B scripts/recover_npz_data.py prepare --limit 2000 --output artifacts/data/npz-recovery/v1/tasks-2000.jsonl
.venv/bin/python -B scripts/recover_npz_data.py enqueue --tasks artifacts/data/npz-recovery/v1/tasks-2000.jsonl
.venv/bin/python -B scripts/produce_labels.py --db artifacts/data/npz-recovery/v1/labels.sqlite3 work --max-labels 2000 --seconds 3600 --output artifacts/runs/npz-recovery/v1/labels-batch-01
.venv/bin/python -B scripts/produce_labels.py --db artifacts/data/npz-recovery/v1/labels.sqlite3 verify
.venv/bin/python -B scripts/produce_labels.py --db artifacts/data/npz-recovery/v1/labels.sqlite3 export --output artifacts/data/npz-recovery/v1/train-labeled-01.jsonl
```

教师必须使用已提交干净树；每次 `work` 使用新的输出目录，队列本身续跑。外层 ZIP 路径与数据库路径可以通过全局 `--archive`、`--db` 改写，参数放在子命令前。Windows 使用对应环境 Python；本轮未做 Windows／WSL 实机验证。
