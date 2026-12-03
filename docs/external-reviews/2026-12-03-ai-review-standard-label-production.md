# 斗兽棋 NNUE 标签生产工具：本地实施指南
**版本：1.0 · 2026-12-03**  
**对象：本地 Agent、斗兽棋 NNUE 项目开发者**  
**定位：独立数据工程任务，不要求本轮修改 NNUE 特征或训练目标。**

## 0. 本轮目标与已知现状

建立一条可持续运行、可复用、可追溯的标准教师标签生产流水线，减少每轮研究临时写脚本、重复评分、无法断点续跑的问题。保留现有训练和棋力验证基线，首轮先证明新工具的标签语义一致、可靠、可恢复，再优化吞吐量和数据覆盖。

| 已知事实（项目历史报告） | 数值/状态 |
|---|---|
| 原始资料包 | 12,633,119,439 bytes，2,327 个 NPZ；不重新下载 |
| 历史累计抽取适配 | 362 个 NPZ，截至此前报告；不是全量审计 |
| 跨六时期抽查 | 18 片、821,557 行；外推约 1.06 亿原始行，非实测全包总数 |
| 0014 旧任务训练 | 31,630 行，标签体系不等同于现行标准 |
| 0026 标准扩量 | 548 → 2,057 → 5,750 train 行（32 → 120 → 336 关联分量） |
| 0028 最新 | 约 6,134 个有效局面、400 关联分量；train-only 还是总量需查报告 |
| 0026 教师评分 | 6,187 条响应（1,920 锚点 + 4,267 子节点）；教师耗时 14,021 秒 |
| 历史根评分吞吐 | 约 2.24 秒/调用；九次 NNUE 训练仅 18.21 秒 |
| 当前强教师 | 冻结 Dandelion 3.1 V201 大 CNN + 两阶段 MCTS；Mac 原生 OpenCL |
| 当前监督语义 | 64 visits/阶段，中性搜索上下文，STM 视角 W/L/D 软标签；soft CE、KL；搜索用 W−L |

**重要：** 0028 的结果不支持直接断言特征维度是问题，也不证明增加搜索叶子一定改善棋力。不得把扩容当作唯一有效策略；最终需独立棋力和走法排序验证。本任务优先建设可复用数据基础设施，而非盲目扩大模型。

本指南中的 `datagen` 模块路径及命令均为**建议实现的接口**；本地 Agent 必须先调查真实仓库、复用现有实现，不能假定这些文件已存在或擅自修改现有接口。

---

## 1. 先获取及放置资源

若已下载同批提供的 `jungle_extra_data.zip`，先把它解压为 `jungle-extra-data/`（ZIP 内已按此目录命名），完整保留 `raw/`、`candidates/`、`manifest.jsonl`、`summary.json`。离线机器无需从头执行下载。

同批提供的 `download_jungle_data.py` 使用 Python 3.9+ 标准库，无依赖、支持重复运行复用已下载文件。应在能联网的机器上运行，之后把整个输出目录传给离线 Agent。**无需再下载 12.63 GB KataGo 包和已有 200 局 KataGo–Misty 比赛棋谱。**

### 1.1 推荐下载方式

在脚本所在目录执行：

```bash
# 先下载公开数据和棋谱；默认包括 58 个 Mistboard 章节、OpenML主集、南科大、莱顿参考页
python3 download_jungle_data.py --output jungle-extra-data

# 仅优先下载紧凑残局集、南科大测试文件（用于首次验证）
python3 download_jungle_data.py --output jungle-extra-data --sources openml,sustech,brainking

# 可选：获取重叠的 OpenML 双子残局子集
python3 download_jungle_data.py --output jungle-extra-data --sources openml --openml-subsets

# 小样本试下载（同目录重跑，不带 limit 会继续获取全部章节）
python3 download_jungle_data.py --output jungle-extra-data --sources mistboard --mistboard-limit 3
python3 download_jungle_data.py --output jungle-extra-data --sources mistboard

# 仅导入已合法取得、手工保存或获站方授权的 BrainKing HTML
python3 download_jungle_data.py --output jungle-extra-data --sources brainking \
  --brainking-local-dir /path/to/authorized-archive
```

说明：脚本对公开网页检查 robots.txt，限速（默认同主机最少 2 秒间隔）、限制请求量和单次响应体积；遇到访问限制不绕过。对下载成功的文件记录 SHA256、字节数、URL。失败写入 `summary.json` 与追加式 `manifest.jsonl`；非零退出码不代表全部失败。断点续跑在同一输出目录复用已有文件；损坏缓存应先人工核验后移走，不直接覆盖。局面候选仅含坐标序列，**尚非合法训练样本**。若链接变化或页面只返回 JS 壳，保留失败记录，不猜测或伪造棋谱。

### 1.2 来源清单与使用边界

| 来源 | 地址 | 处理方式 / 局限 |
|---|---|---|
| OpenML 41027 | https://www.openml.org/d/41027 | 44,819 条双子残局、三类结果；ARFF 文件；精确标签仅在来源规则下成立 |
| OpenML 原始 ARFF | https://www.openml.org/data/download/18631418/jungle_chess_2pcs_raw_endgame_complete.arff | 脚本校验行数，若元数据公布 MD5 则校验 |
| OpenML 其他子集 | 40999、41001、41002、41003、41004、41005、41007 | 与综合集重叠；默认不下载，不能累加为独立样本 |
| Mistboard 52 局 | https://mistboard.com/study/4UhOMlsE | 标准棋种的传统引擎较早对局；可能采用老虎仅纵跳、旧和棋计数等规则 |
| Mistboard 6 局 | https://mistboard.com/study/xzzhAld5 | 传统对弈/自对弈测试；并非已有的 200 局 KataGo–Misty 棋谱 |
| 南科大测试局面 | https://github.com/Layheng-Hok/Jungle-Chess/blob/main/database/board_positions.txt | 20 个测试初始局面，规则核对后使用；不是大量逐手棋谱 |
| 南科大测试记录 | https://github.com/Layheng-Hok/Jungle-Chess/blob/main/database/Engine%20Testing%20Record.xlsx | 120 局的测试结果统计，不能假定含有全部逐手走法 |
| BrainKing 规则和统计 | https://brainking.com/en/GameRules?tp=56 | 网站曾显示 11,381 局历史结束对局；此数不是成功收集数量 |
| BrainKing 示例棋谱 | https://brainking.com/en/ArchivedGame?g=1491401 | 可人工查看；**robots.txt 明确禁止 automated ArchivedGame / ShowGame** |
| BrainKing 赛事入口 | https://brainking.com/en/Tournaments?tri=22041 | 赛事、参赛玩家、棋谱链接可作为授权导出线索 |
| BrainKing 联系 | https://brainking.com/en/Contact | 建议向站方申请研究用途批量导出、数据许可与规则说明；不绕过限制，也不扫描 ID |
| 莱顿大学 | https://liacs.leidenuniv.nl/~visjk/doushouqi/ | 匿名人机记录存在，但未发现公开历史棋谱下载入口；仅下载研究页面/论文 |
| Gamerz PBeM | https://www.pbm.com/~lindahl/pbm_list/descriptions/abstract_games_server.html | 曾有 Jungle 玩家对局服务，尚未验证可下载的历史档案；列为线索 |
| 原 KataGo 数据 | https://www.modelscope.cn/datasets/sigmoid/katago-animalchess-2025 | 已有本地副本；分片审计，标签与局面分开；避免再下载 |
| KataGo 并行分析参考 | https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md | 原版接口参考，斗兽棋分支是否完整支持必须本地验证 |
| 斗兽棋分支 | https://github.com/hzyhhzy/KataGomo/tree/AnimalChess2025 | 已有离线源码资源时优先审计；不能假设围棋分析命令直接可用 |

公开可阅读并不等于可任意再发布或用于所有目的。保留元数据、核实数据许可与使用条件；不公开个人身份/账号详情，不向第三方再分发来源原始网页，论文仅报告必要统计和来源。BrainKing 未获站方允许时，**不能将“有 1.14 万局”写成已经拥有 1.14 万局。**

建议保存结构（路径可按实际仓库适配）：

```text
外部资源目录（不提交 Git）
  katago12gb/                 # 已有源包
  jungle-extra-data/          # 本脚本输出
    raw/
    candidates/
    candidate_games.jsonl
    manifest.jsonl
    summary.json
    brainking_access.json
项目/
  artifacts/datagen/
    db/
    shards/
    reports/
    datasets/
  existing NNUE / rules / search / teacher modules
```

---

## 2. 任务总架构

```text
KataGo NPZ / 棋谱 / 传统引擎自对弈 / 搜索叶子 / 残局
          │
          ▼
       数据适配器：保存来源与原始内容
          │
       合法重放：完整状态、规则、必要历史
          │
       候选池：精确去重、关联分组、覆盖统计
          │
       采样器：种子固定、配额明确、保留普通抽样基线
          │
       标注队列：有限预算 + 持久化任务状态
          │
       冻结 V201 教师：64 visits/阶段，STM WDL
          │
       校验/缓存：状态键 + 教师规范键 + 失败记录
          │
       标签库（长期积累，与特征无关）
          │
       版本化数据集（关联分组划分、只读清单）
          │
       F1/P/PT/CAP 等特征编码 → 现有训练器及棋力评估
```

首版建议 Python + SQLite + 分片 JSONL/NPZ；若现有代码更适配其他序列化方式，优先复用。不要为个人项目引入 Web 后端、Redis、Kafka、Kubernetes等服务。标签生产逻辑和训练逻辑是两个独立环节。

---

## 3. 阶段 0：审计现有仓库（必须先做）

**不改代码，先生成一页盘点报告。** 在实际仓库查找 0026/0028、既有教师调用程序、规则引擎、输入组装、17 项公共上下文、数据集序列化、合法走法、历史状态、CPU/GPU 运行方式、既有缓存及测试。

必须回答：

1. 既有接口在哪里？函数名、命令、参数、原始输入输出是什么？
2. 教师是每次启动新进程、常驻循环还是已有批量接口？模型是否每次重新加载？
3. 如何序列化完整状态？选子阶段与落点阶段如何表示？历史和计步信息如何恢复？
4. 现有标签文件是否有模型、规则、搜索配置、视角、访问次数等版本信息？是否可安全复用 824 条等旧标准标签？
5. 生成流程的各阶段耗时：棋谱重建、进程通信、搜索、神经网络推理、数据处理；先复现旧基线，不直接假定瓶颈位置。
6. 原始 12.63 GB 包的访问方式、分片格式、压缩/解压占用，当前已适配成员与未适配成员如何区别？
7. 核对真实训练/测试材料、关联分组规则、已使用位置 ID、确认集冻结条件。
8. 列出可以复用的组件、需要重构的部分和真正缺失的功能。

既有本地材料包括 KataGomo AnimalChess2025、Dandelion V201、规则/历史模块以及先前工程实验报告。没有在报告中找到具体脚本路径时，应通过仓库搜索明确验证，不要虚构路径。

**输出**：`artifacts/datagen/reports/00-audit.md`；固定当前教师模型、二进制、配置、规则实现和数据样本的 SHA256。

---

## 4. 阶段 1：统一状态契约与输入适配

### 4.1 固定现行标准标签协议

保持现有项目权威定义：7×9 棋盘和固定规则（历史账本记录 scoring0/DRAW/NONE，400 完整步或 200 无吃子步和，进入对方兽穴胜、无法合法走子负；以代码/已有测试中计数单位和规则实现为准）。必须复用项目现有跳河、鼠阻挡、水陆捕获、陷阱和鼠象规则。不因外部棋谱擅自改变统一规范。

- 教师：Dandelion 3.1 V201，权重和二进制冻结。
- 搜索：64 visits/阶段，固定中性上下文、效用及其他搜索参数。
- 样本：完整合法且可恢复所需历史的非终局根局面；终局精确标签另存，不混作非终局教师标签。
- 标签：当前行棋方（STM）视角 W/L/D 概率；`W+L+D≈1`。
- 搜索值：`W-L`。注意走完一步后换方，比较兄弟后继时转回同一父局面视角。
- 不把实战最终胜负、旧网络 W−L 数值、source WDL、选子策略、落点策略、残局硬标签冒充标准教师 WDL。
- 明确是否具有选子/落点阶段；NNUE 完整走法边界的根标签应按旧流程生成，推荐完整走法才走完两阶段，不能误用中间状态当下一回合。

### 4.2 统一记录（字段仅为示意，按实际规范实现）

```json
{
  "schema_version": 1,
  "position_id": "sha256:...",
  "state": {
    "board": "...",
    "side_to_move": "red",
    "phase": "full_move_boundary",
    "rule_id": "PROJECT_STANDARD_RULE_ID",
    "history_ref": "game-or-reconstructed-history-id",
    "history_digest": "sha256:...",
    "ply": 45,
    "no_capture_count": 12,
    "public_context": {}
  },
  "provenance": {
    "source": "mistboard",
    "source_game_id": "...",
    "source_raw_sha256": "...",
    "parent_position_id": "...",
    "source_ply": 45,
    "source_url": "..."
  },
  "group_id": "...",
  "tags": ["middlegame", "den_threat"],
  "replay_status": "valid_complete"
}
```

真实状态必须包含所有决定合法性、重复规则、当前教师输入的必要字段，不仅是上述示例列。数据层只保存状态、历史引用、来源等；F1、P、PT、CAP 等特征在消费端生成，避免特征维度改变就重打标签。

### 4.3 每种数据来源的处理方法

**A. 既有 NPZ：** 顺序/流式读取 NPY header 的 shape、字段和行数；做全包低成本统计，不必全量展开。按时期、配置、规则、行类型、上下文分层。验证能否重建完整行棋状态和必要历史。原标签不符合当前教师规范但状态完整者，作为重标候选；状态不完整者进入隔离池，不能偷偷补虚构历史。若能精确匹配现行标签规范，则有证据地直接复用。报告每阶段真实保留率，不把 0.396% 的历史批次率外推至全包。

**B. 人类/引擎棋谱：** 验证棋种、阵营/坐标方向、起始局面和来源规则；使用项目规则逐手重放（绝不能只凭坐标格式断定合法）。不兼容时记录首个失败步和原因；可在规则和上下文一致且可证明的合法前缀内提取局面，不能继续跳过非法步。遇到认输、超时、不一致的和棋裁决等不把来源结果当标准标签；合法前缀仍可成为待重标候选，需保留终止原因。不同来源初始布局须分别验证。

**C. 传统引擎自对弈：** 复用本项目手工评估或已验证的传统引擎，按标准规则从可重放的合法开局生成。配置多个搜索深度、开局合法随机扰动、近优随机择着、不同引擎组合、合法中局续弈；保留每一盘完整轨迹及随机种子。不要随意移动棋子制造无法验证历史的局面。

**D. OpenML 与南科大残局/测试局面：** 先验证来源棋子编号、坐标、行棋方、规则及计数语义。OpenML ARFF 实际只有双方各自的棋子强度与 file/rank 坐标，以及 `class {w,b,d}`；没有显式 STM、历史或回合计数列。其 w/b/d 是来源规则下的白方胜/黑方胜/和，不得当作当前行棋方 W/L/D，也不能默认补齐 STM。OpenML 的确定结果不等于 V201 软标签。若兼容、完整，可单独组成精确残局评估集；若无法恢复必要上下文则留作来源规则专项研究，不能混入严格标准标签。南科大初始局面同理。

**E. 实际搜索叶子/失败局面：** 从固定引擎版本对弈中收集真正调用 NNUE 的完整叶子状态，保存根局面、搜索深度、原走法、PV 等来源信息；应隔离确认集，不能一边看冻结测试败局一边把它/相关后继加回训练。仅使用专门的训练侧失败收集池做困难局面采样。此前搜索叶子没有验证出稳定棋力提升，必须与普通局面做同规模对照。

---

## 5. 阶段 2：任务库与缓存（首版核心）

采用单机 SQLite（WAL），事务化领取、重试、提交；分片原子落盘，避免任意覆盖历史数据集。所有新表与产物放在独立目录，不删除既有实验。

| 实体 | 关键字段与约束 |
|---|---|
| games | source + source_game_id、raw hash、规则、完整走法、起始状态 |
| positions | position_id、完整状态/hash、历史引用、合法性状态 |
| provenance | position_id、来源、game_id、ply、父局面、tags；一个位置允许多来源 |
| groups | 关联分量、组内对局和分支信息 |
| teacher_specs | teacher_spec_id、权重/引擎 hash、规则/配置、visits、视角、阶段、后端及版本 |
| jobs | position_id、teacher_spec_id、priority、status、lease_until、attempts、last_error |
| labels | position_id + teacher_spec_id 唯一；W/L/D、实际 visits、原始响应 hash、耗时、校验状态 |
| dataset_manifest | 不变的版本、训练/开发/确认 group、选中 position IDs、teacher_spec_id、采样种子、数据 hash |
| rejects | 来源、失败原因、首个失败步、未完成或不可恢复状态 |

**状态键** = 规范化完整状态 + 必要历史/计数/视角/阶段/规则。  
**标注任务键** = state_id + teacher_spec_id。  

区分完整状态与棋盘几何 hash：相同棋盘但历史、和棋计数或行棋方不同，不能错误共用教师值。相似棋局的关联分组可采用单独的 group key，但不得替代精确缓存键。

执行流程：

```text
PENDING -> RUNNING（原子领取 + lease） -> DONE（标签与状态在同事务内提交）
                                  -> RETRY（限次）
                                  -> FAILED（保存原始错误）
过期 RUNNING -> PENDING
```

能够暂停、杀进程、重启后自动续做；已成功任务不重新计算。多 worker 下借助唯一键和事务避免重复提交；对标签计算、保存结果和任务完成之间崩溃的场景做故障注入测试。SQLite 不跨多台机器共享网络文件系统；未来多机可以独立生产不可变分片，回主机按状态键与教师规范去重合并。

---

## 6. 阶段 3：教师 Adapter + 性能专项

先封装旧方法，确认在相同状态、同样配置和预算下与旧实现一致。底层从现有仓库真实教师接口适配，下列是接口设计，不是实际 KataGo 协议。

```python
class TeacherAdapter:
    def load(self, teacher_spec): ...
    def evaluate_root(self, complete_state): ...
    def recommend_full_move(self, complete_state): ...  # 需要两阶段时显式调用
    def evaluate_many(self, states): ...
    def close(self): ...
```

根 WDL 输出示例：

```json
{
  "position_id": "...",
  "teacher_spec_id": "...",
  "perspective": "stm",
  "phase": "full_move_root",
  "visits_requested": 64,
  "visits_actual": 64,
  "wdl": {"win": 0.72, "draw": 0.18, "loss": 0.10},
  "value_w_minus_l": 0.62,
  "elapsed_ms": 2200,
  "status": "verified"
}
```

保存原始响应/可追溯摘要。验证概率范围、和为1、输入与返回的身份匹配、实际搜索预算/阶段/视角和配置；无效结果进入失败队列。不得将超时默认为和棋。微小浮点误差的容差/归一化策略必须明确并保存原值，不掩盖实质性问题。

### 6.1 性能测试计划

准备固定的 200–500 个训练侧、合法完整且分布覆盖广的局面；另外保留合法性及方向性测试用例。先重复跑一遍旧流程，得到正常波动区间。每一种配置使用相同局面、教师、访问次数、中性上下文；分别测：

1. 现存方式（基线）；
2. 常驻子进程、模型只载入一次（如果尚未实现）；
3. 1/2/4 并发 worker（按 GPU 显存调整，避免多个模型重复加载导致 OOM）；
4. 如果斗兽棋分支真实支持 parallel analysis 接口，再测试 2/4/8/16 独立搜索任务、GPU batch；
5. 若 Mac OpenCL 已可用则保留；RTX 4070 Laptop 8GB 可作为可选后端，先核查 V201 权重和引擎兼容性、显存和可运行的 build（不得直接假定 CUDA 可用）；
6. 若并行接口不存在，先 wrapper/worker pool，之后再评估 C++ 侧并行搜索共享推理器；不要重写棋类引擎或直接套围棋 JSON 参数。

记录吞吐（成功且通过校验的标签/小时）、p50/p95 延迟、实际 visits、启动耗时、CPU/GPU 利用率、RAM/VRAM 峰值、失败率、同一位置旧/新 WDL 差异。推荐走法如果被使用，检验两阶段合成合法性。不仅用请求数评价速度。

原版 KataGo 参考文档描述了跨局面的并行分析和异步 stdin/stdout JSON 协议；但 AnimalChess2025 实现需通过本地源码检查及 golden cases 证实。GPU 后端、线程或缓存策略变更可能产生搜索波动，采用旧基线重复测量制定容差；不能把数值非完全一致自动认作错误，也不能为了快而放宽到掩盖规则/方向错误。

**历史单根评分 2.24 秒/次，仅供工期规划**：1000次约37分钟、10k约6.2h、24k约14.9h、100k约62h；两阶段及重试可能更慢。任何优化速度必须实测，不得宣称 5× 或 10× 已经实现。

---

## 7. 阶段 4：候选池与质量采样

首先使用既有标准自对弈生成器和可重建的 NPZ 数据，构建低成本候选池；随后导入 Mistboard / 授权取得的 BrainKing 棋谱。先通过规则验证及关联分组，再选要打标签的候选。

### 7.1 基础分层

- 对局阶段：开局/中局/残局（用棋子数量、步数等明确规则定义）。
- 棋子组合、阵营视角、子力差、合法走法数量。
- 吃子/禁走、陷阱、兽穴威胁、狮虎跳河、鼠象克制等战术标签。
- 对局/关联分量、来源、采样策略、模型/引擎配置。
- 对难以确定标签的局面不能直接按教师熵或评分筛掉；难局面可能正是训练所需。

保留均匀随机合法局面作为基线；多样性采样使用固定随机种子、每局锚点上限、来源和阶段配额，避免一盘长棋占据大部分标注预算。之前的方法为每盘最多 8 个元信息锚点，加入实际续着、均匀合法备选及教师推荐走法；先复用验证而不是重复发明。每个候选分支继承关联分量。

### 7.2 数据集和独立评估

- 在标注/采样前冻结 test/confirmation 组；对已用历史数据、共同开局与同源分支做关联检查。不得按单行随机划分。
- 不用确认集选 epoch、调规则、选择训练样本、调采样分布。
- 不把翻转/对称增强后的等价状态放进不同 split。
- 用训练组外新对局评估泛化；精确残局另成一项测试，确认适配后才引用精确标签。
- 可构建 A/B/C/D：约6k普通、约6k多样性、24k普通、24k多样性。统一教师与训练设置，保持固定独立评估组。控制训练步数/样本访问预算；不同规模训练需记录重复 epoch，模型容量与特征不混作数据实验。
- 独立比较普通局面与真实搜索叶子；不预设叶子一定更强。
- 选 200–500 个训练侧代表局面比较 64 vs 256/512 visits 的 WDL/候选走法稳定性；高预算标签独立 teacher_spec，分层标注是新实验变量，不能直接混为64标准。
- 最终不仅报告 soft CE/KL，也报告候选走法排序、陌生战术误判、固定搜索预算下实战胜/和/负或 Elo 置信区间。精确已知测试用例必须保持无规则与方向错误。

---

## 8. 接口与使用方式（建议实现，非当前现成命令）

首版不需要 UI；保持命令可脚本化、离线、可复现。示例命令中实际路径和已有模块需适配：

```bash
python -m datagen audit --project .
python -m datagen import --source mistboard --path /data/jungle-extra-data/candidate_games.jsonl
python -m datagen import --source katago --path /data/katago --limit-shards 18
python -m datagen selfplay --games 100 --workers 4 --seed 20261203
python -m datagen prepare --strict --report
python -m datagen sample --strategy baseline --count 1000 --seed 20261203
python -m datagen label --teacher v201 --visits 64 --workers 1 --resume --limit 1000
python -m datagen status
python -m datagen verify --strict
python -m datagen export --dataset standard_v1 --format npz --seed 20261203
```

不要开发一个巨型脚本；建议按已有代码组织拆分为：

```text
datagen/
  __main__.py
  contracts.py           # 状态/教师规范/标签
  adapters/              # npz、棋谱、selfplay、残局
  validator.py           # 权威规则重放、状态契约
  store.py               # SQLite、分片、原子提交、provenance
  sampler.py             # baseline、diverse、困难样本
  teacher.py             # 封装现有教师
  scheduler.py           # lease、retry、resume
  exporter.py            # group split、不可变清单、兼容训练器
  report.py              # 吞吐、质量、分布、异常
tests/datagen/
```

旧训练器不修改或最多增加经过测试的读取适配器；标签生产工具不能依赖某种具体 NNUE 特征。
每个运行阶段输出统计 JSON 和可读 Markdown：原始行数、合法/缺历史/规则失败/重复/拒绝数、独立分量、选中数、已标注/失败/待重试数、教师版本、真实耗时、硬盘与内存占用。固定配置的复现实验记录、数据清单保存 hash。

---

## 9. 磁盘与计算预算

历史报告：源包12.63 GB、artifacts/data + artifacts/runs 约11.51 GB、教师资源约0.26 GB；实际需由本地 `du` 重新测量，不能视作当前确切值。

- 首阶段不把全量源包解压成稠密数组；按 NPZ 分片流式处理，建立全包统计。
- 候选与标签采用紧凑记录（棋盘、上下文、历史引用、WDL、来源），历史轨迹单独存储、避免每个局面复制整盘历史。
- 原始网页/数据文件、标准标签库、训练缓存分目录；只选择必要教师原始响应长期保存（审计关键字段/hash应保留，完整响应按策略留存）。
- 不预先保存 28,176 维关系特征的 float32 稠密矩阵：100万局面单独一份就约112.7GB；NNUE 特征用稀疏表示或 batch 动态编码。
- 每次任务配置 max_labels、max_wall_time、max_disk_bytes、max_retries；超过预算安全停止并保存进度。
- 不自动清理、删除用户已有数据或确认集；临时产物清理策略应可预览。
- 在当前资源基础上建议预留额外20–30GB供有限规模扩容；100万级可留50GB余量，实际以首批生成后实测字节/候选、字节/标签、每个实验产物和峰值为准。

---

## 10. 实施里程碑与验收门槛

### M0：审计
只读盘点，复现现有 0026/0028 标签逻辑。定位教师调用、状态上下文、旧数据格式和性能瓶颈，列出不可验证处。

### M1：最小可用标注器（优先）
- 现有标准数据或可验证自对弈局面作为输入，最多 1000 个新增标准标签，保留旧标签。
- 测试非法局面、重复、重试、强杀重启、损坏响应、WDL 方向、两阶段边界。
- 通过 100% 状态契约/概率校验；无已知规则/方向错误；成功任务重启时不重复提交。
- 新工具与旧教师调用在既定误差容限内等价；不修改训练目标。

### M2：吞吐优化
按 6.1 固定基准实测。增速未达预期也要报告；保留可用单 worker 后端。验证新后端与既有语义。

### M3：多来源扩量（有界）
- 数据导入器先做 18 片历史样本、Mistboard 已获得棋谱和自对弈小包；后续全包审计仅低成本读取。
- 完成合法重放和来源分布报表，证明候选数据是否丰富、哪些原因导致丢弃。
- 先构建1k混合来源合法样本试验，再根据吞吐量扩至1万–3万，不承诺未经验证的百万规模。
- OpenML 不混入软标签集；BrainKing 未取得授权时保留线索，不阻塞其他工作。

### M4：科研实验
复现实验基线 → 数据分布和规模的2×2对照 → 独立棋力/战术指标判断 → 再决定扩大特征或强化学习。任何新增模型/搜索目标都在单独实验中验证。

---

## 11. 交给本地 Agent 的执行指令（可直接复制）

> 你工作在现有斗兽棋 NNUE 项目中，阅读此指南及已有研究状态账本。当前任务是搭建可持续生产标准教师标签的工具，而不是训练更大的网络。首先完成 M0 仓库审计，复用现有规则、历史、教师 V201 和训练数据读取接口；不要替换固定的规则、标签语义或确认集，也不应虚构实际文件路径或调用协议。在不破坏旧实验的前提下实现 M1：定义完整状态与 teacher spec、SQLite 任务库、去重缓存、持久化重试、断点续跑和兼容导出；仅用可证明合法、完整的状态生成最多1000个新增 V201 64-visits STM WDL 软标签，先用既有教师黄金样例验证方向、阶段、规则一致。实现故障注入和可复现测试，保存原始数据来源及质量报告。随后用固定200–500局面进行 M2 性能对照（旧方式、常驻、并发及可用 GPU 后端），严格区分实测和估算。确认语义正确及吞吐稳定之后再进行 M3，导入随附的候选棋谱、OpenML 与现有 KataGo NPZ，遵照各来源适配边界，输出实际可用规模。授权/网络缺失时不绕过限制、不阻塞其余工作。所有代码、测试、数据数、失败原因、速度、空间和产物路径写入新增报告。保留旧实验，不自动删除资源，不直接进入无上限数据生成，不擅自修改训练模型。遇到不明确的规则契约或历史缺失，隔离并记录，不擅自修补。最终产出可复现的 CLI、示例配置、通过的测试和短操作说明，确保我们后续可以独立运行标签生产，而不需要 Agent 每次重新实现一遍流程。

### 交付清单

- [ ] 实际仓库审计（组件、文件路径、教师协议、原始性能）
- [ ] 完整状态编码与标签规范、版本 hash
- [ ] 数据 adapter / 合法重放 / 候选池 / 分组
- [ ] 可恢复任务队列 / 标注缓存 / 原子提交
- [ ] 可复现的教师性能及语义对照
- [ ] 1000 标签试生产与质量报告
- [ ] 不变的导出数据集清单、group split 与现有训练器兼容测试
- [ ] 面向个人硬件的有界扩容计划

**最终原则：候选局面、标签、训练集、特征编码四者分离。**
