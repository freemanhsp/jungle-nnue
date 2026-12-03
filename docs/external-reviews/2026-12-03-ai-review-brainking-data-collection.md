# BrainKing 斗兽棋棋谱采集与双线推进指南
**2026-12-03 · 毕业论文 NNUE 项目 · v1.0**

配套程序：`brainking_collector.py`。该程序独立运行，仅需要 Python 3.9 及以上，不需要安装第三方库；不需要登录 BrainKing，不需要调用 KataGo，也不直接生产 NNUE 标签。

## 1. 目标和已验证事实

目标是尽可能保留 BrainKing 公开的标准 7×9 Jungle（斗兽棋）人类对局，为已有的 KataGo 12.63 GB 自对弈资源补充不同局面分布。

- 此前站点统计显示约 11,381 局完成的 Jungle 对局。这是站点统计，不是已经下载的棋谱数。
- 实测公开赛事页面可访问，能提取 12 个不同的历史棋谱 ID。
- 此前探索阶段已有单个历史棋谱 HTML 样本，可解析出 53 个半步。它只用于解析测试，不作为本次新增数据。
- 2026-12-03 重新检查 `robots.txt`，`/en/ArchivedGame`、`/en/ShowGame` 明确为 Disallow。它不是 HTTP 强制访问控制，但代表站方不允许一般自动程序抓取这些路径。
- 前次低频测试共发出 3 次 HTTP 请求（robots、规则、赛事），总耗时 27.33 秒；没有发出历史棋谱请求。
- 在本次新脚本的实际测试中，赛事索引返回 12 个 ID；玩家总览页返回 0 个 ID，但提供 24 个实际年份链接。选择页面明确给出的 2006 年索引，取得 7 个棋谱 ID；两批网络测试共 5 个 HTTP 请求、3 个索引页，合并去重后 17 个棋谱 ID。没有访问任何禁止的历史棋谱正文页面。
- 尚未证明全部 11,381 局都能找到公开且完整的索引，也尚未实测获得授权后的连续历史棋谱下载速度及稳定性。
- 新脚本通过真实 HTML 解析、SQLite 重启续跑、重复 ID、错误 ID、无许可 robots 拒绝、许可范围及节流配置（本地模拟）测试。授权模式的实际联网下载仍未测试。

**时间窗口：** BrainKing 创始人在 2026 年 1 月公告，现有游戏服务器预定于 2026 年 12 月 31 日停运。其详细说明提及数据库性能、老旧应用、机器人攻击负担等问题。研究用途应尽量减少额外服务器压力，不应把限制视为待规避的技术障碍。

官方来源：

- 停运公告：https://brainking.com/en/News
- 站长详细说明：https://filip.rachunek.com/en/BrainKing/
- 访问策略：https://brainking.com/robots.txt
- Jungle 规则：https://brainking.com/en/GameRules?tp=56
- 赛事示例：https://brainking.com/en/Tournaments?tri=22041
- 站方联系：https://brainking.com/en/ContactUs
- 站方公开联系邮箱：fencer@brainking.com

## 2. 双线推进

### A 线：先完成允许的低频索引采集和工具准备

当前可以做：

1. 访问站方允许自动访问的公开 Jungle 赛事索引、指定玩家的已结束 Jungle 对局索引。
2. 只提取页面实际出现的棋谱链接 ID、来源索引 URL，按棋谱 ID 去重。
3. 将索引与候选队列持久化，分批运行，不盲目枚举全站 ID。
4. 对用户合法保存或站方提供的本地 HTML，离线解析、保存原始文件与来源。
5. 取得站方**针对历史棋谱自动采集的明确授权**后，按授权的范围、速率和上限启用棋谱下载。如果站方后来公开允许该机器人访问，也可以按新的 robots 规则直接运行。

不要把浏览器可打开、HTTP 200 或低频请求理解成站方授权。程序不会绕开登录、私有对局、验证码、限流、封禁等访问控制。不要修改 User-Agent 冒充浏览器，不并发或换代理规避限制。遇到 401/403/429、5xx、网络错误或重定向，停止本轮请求并检查原因。

### B 线：同时申请数据导出 / 自动采集授权

优先请求匿名化数据库导出：只要标准 Jungle（区分 Big Jungle），包括对局 ID、初始局面或初始布局规范、先手、顺序走法、最终结果、终局原因、规则版本（如果有）、日期。不要请求姓名、邮箱、IP、聊天、私信或私人对局。CSV、JSON、JSONL 或纯文本均可。

如果无法导出，请站长明确决定：

- 是否允许对公开标准 Jungle 的 `/en/ArchivedGame` 进行低频访问；
- 允许的起止时间、范围、每次请求最小间隔和请求预算；
- 是否有推荐的下载方式，是否可以在论文中使用（以及数据集能否进一步分发）。

若站方提供专用导出或 API，应优先使用它，而不是逐页采集。用户自己填写许可文件并不等于具有真实授权；应保留站方明确回复。

**邮件模板（仅草稿，未发送）：**

Subject: Request for Jungle Chess game records for academic research

Dear Filip,

I am an undergraduate student working on NNUE evaluation functions for Jungle Chess (Dou Shou Qi) as part of my graduation thesis. I learned that the original BrainKing server is scheduled to close at the end of 2026.

Could you provide an anonymized export of completed, public standard Jungle Chess games, excluding Big Jungle and any private information? We would only need the game ID, initial position or rules, moves, result, and termination reason if available. CSV, JSON, or plain text would be ideal.

If a database export is not feasible, could you explicitly authorize a low-frequency automated collection of public Jungle game records from the archive? We would follow your preferred request interval, scope, and request limits, stop on errors, and use the data for non-commercial academic research.

Thank you for your time and for maintaining BrainKing over the years.

Best regards,
[Your name / University]

## 3. 安装与快速运行

将脚本放到有联网权限的机器，例如 `~/jungle-research/`。以下是 Mac/Linux/WSL 命令；Windows 可以把 `python3` 换成 `py -3`。

```bash
python3 --version
python3 brainking_collector.py --help
```

使用一个独立数据目录，避免覆盖已存在的 KataGo 或 NNUE 实验数据。

### 3.1 现在即可运行：索引小规模测试

```bash
python3 brainking_collector.py --output brainking-data --delay 10 --max-requests 2 discover --limit 1
```

默认种子为已验证的 Jungle 赛事 `tri=22041`。请求预算包括 robots.txt，因此首次访问一个新索引通常需 2 次请求。脚本会首先核对 robots，然后取得公开索引，把实际的 ID 放入候选队列。**这个命令不会下载任何历史棋谱正文。**

查看状态与计划：

```bash
python3 brainking_collector.py --output brainking-data status
python3 brainking_collector.py --output brainking-data download --limit 10 --dry-run
```

Dry-run 不联网、不请求棋谱；数据库与导出清单会刷新。用 `--dry-run` 检查待处理 ID。

### 3.2 增加真实索引与分批发现

将人工核实的 Jungle 赛事或已完成 Jungle 对局的玩家索引写在 `seeds.txt`（UTF-8，一行一条 URL，# 开头注释）。例如：

```text
https://brainking.com/en/Tournaments?tri=22041
https://brainking.com/en/Profile?p=1&tp=56&u=2118
```

注意玩家总览本身可能没有棋谱明细；完整记录常按年份/页码列出。脚本的 `--follow-pagination` 仅沿同一赛事或同一玩家、同一 Jungle 棋种的页面实际提供的年份和分页链接，不扫描其他棋种、全站用户或虚构 ID。新增页面也必须通过实时 robots 检查。

```bash
python3 brainking_collector.py --output brainking-data --delay 15 --max-requests 11 discover --index-file seeds.txt --follow-pagination --limit 10
```

也可使用重复的 `--index-url '完整 URL'` 参数。从小批开始；务必根据服务器情况减少请求，且不要同时启动多个采集程序。输出目录相同，已完成索引不再重复请求。以前取得的索引可离线提取年份/分页链接。若站方限制访问某索引，程序立即停止并保留进度。

### 3.3 离线导入已有 HTML

当你手工合法保存棋谱，或站方提供 HTML 文件时：

```bash
python3 brainking_collector.py --output brainking-data import-local /path/to/authorized-html
```

支持递归查找 .html/.htm 文件。每盘检查是否为 standard Jungle、棋谱 ID、走法坐标、编号连续和每回合走法数。重复 ID 不会覆盖已接受记录；解析失败写入日志。

这一步不联网。它并不验证棋谱走法在我们项目规则下是否合法。对于官方 CSV/JSON 导出，应另写格式适配器，不要强行把它们当成 HTML。

### 3.4 取得站方明确许可后：历史棋谱下载

默认历史下载命令会检查当前 robots；如果禁止且无实际站方授权，就停止：

```bash
python3 brainking_collector.py --output brainking-data --delay 10 --max-requests 11 download --limit 10
```

若站方**明确给予授权**、允许该自动访问路径及具体速率，创建一个本地 `authorization.json`，如实记录批准信息。以下只是字段示意（故意不能直接用于授权访问，请按实际回复填写；不要自行把未获批准的状态改成 true）：

```json
{
  "granted_by": "",
  "permission_reference": "",
  "expires_on": "YYYY-MM-DD",
  "allowed_path": "/en/ArchivedGame",
  "minimum_interval_seconds": 10,
  "max_requests_per_run": 11,
  "permission_confirmed": false
}
```

可选 `allowed_game_ids`：明确授权仅限指定棋谱时，提供获准的 ID 字符串数组。脚本只处理实际索引发现的 ID，且会过滤授权范围。若站方提出复杂限制（限定来源、每日总额、特殊接口等），需要先将这些限制适配到程序并单独统计，不能假设上面的字段全部覆盖许可条款。

使用许可文件后的命令：

```bash
python3 brainking_collector.py --output brainking-data --delay 15 --max-requests 11 download --limit 10 --authorization-file authorization.json
```

这条命令只在已获得相应许可的前提下使用。脚本会校验许可文件结构、有效期、允许路径及限额，记录许可引用和文件 SHA256；实际许可的真实性仍由操作者确认。实际延时取命令行、站方许可最小间隔、robots Crawl-delay（若有）三者的最大值。请求预算取命令行与授权上限的最小值。403/429 等错误仍立即停止，不做规避；不会尝试登录或访问私人记录。

## 4. 输出格式、断点续跑和安全控制

```text
brainking-data/
  collector.sqlite3      # 公共索引、棋谱任务、来源关联（主状态）
  game_ids.txt           # 导出：去重后的发现 ID（不是已下载数）
  events.jsonl           # HTTP/robots/授权使用/导入错误
  summary.json           # 已完成、待处理、失败与候选数
  raw/
    robots.txt           # 本次实际政策
    indexes/             # 原始公开索引 HTML
    games/               # 已通过解析的原始棋谱 HTML
  candidates/            # 每局 candidate_game_v1 JSON
  candidate_games.jsonl  # 汇总：可导入既有 datagen
```

- 相同目录重启继续操作；已完成索引和棋谱不重复下载。用户 Ctrl+C 时安全停止并导出状态。突然断电发生在文件写入与数据库提交之间时，可能重新获取最后一条未提交任务。
- 失败项保留原因，不无限重试；检查站方政策、页面和网络后，可使用对应子命令的 `--retry-failed` 重新安排失败项。
- 每次成功 HTTP 响应记录时间、URL、字节数、SHA256；候选棋谱记录 raw SHA256 和原始坐标。请求体大小限制为 2 MiB；30 秒默认超时。
- 采集器每个输出目录只允许一个进程。异常退出遗留 `.collector.lock` 时，先确认旧进程已停止（查看其中 PID），才能手工移走锁文件。不要开不同目录并发采集以规避限速。
- 索引页面与棋谱的个人身份等内容仅保留在必要的原始资料中，导出的候选不包含玩家姓名和私信；不对外传播未经许可的原始网页。
- 总量在本地以实际 `summary.json` 与独立 ID / 成功棋谱数为准，不把站点统计或索引数量当作成功采集数量。脚本默认不遍历所有赛事，不承诺全站全量覆盖。

## 5. 与 NNUE 标签生产工具对接

`candidate_games.jsonl` 每行是一条待验证的候选对局：

```json
{
  "schema": "candidate_game_v1",
  "source": "brainking",
  "source_game_id": "实际ID",
  "moves": ["a1a2", "g7f7"],
  "move_encoding": "from_to_coordinates_a1_g9",
  "source_initial_state": "unverified_source_start",
  "legal_replay_verified": false,
  "label_status": "unlabeled_candidate"
}
```

完整文件还有原始来源 URL、走法数、原文哈希、源终局提示等字段。以上走法仅用于解释格式，不是已完成的数据集。

交给本地 NNUE Agent 后：

1. 固定来源规则、先手及坐标方向，确认标准起局；与现有项目规则对照，注意跳河、鼠象、陷阱、水陆捕获、和棋计步等差异。
2. 复用现有规则引擎逐手合法重放，状态必须包含当前方、必要历史、计步和阶段。不假造缺失历史。
3. 按盘和关联局面分组、去重并划分训练和冻结评估集；记录每盘首次失败走法与丢弃原因。
4. 对同一状态规范验证通过的非终局根局面做分层采样，送入冻结的 Dandelion 3.1 V201 教师，复用既有项目 64 visits/阶段、STM W/L/D 软标签协议。
5. 实战胜负（尤其是超时或认输）并非 V201 评价标签。不能直接将棋谱结果替作高质量局面价值。
6. 优先验证 1000 个标签并记录真实吞吐率；再决定规模。保留 BrainKing、KataGo 等来源比例，以便判断真人对局是否真正提高棋力，而不是只增大数据量。

## 6. 规模和参考耗时

假设将来能够合法获得约 11,381 局，每局平均 50–150 半步，理论上约有 56.9 万—170.7 万逐手局面（尚未去重或合法性过滤）；不是已经取得的数据量。

每 10 秒启动一个棋谱请求，纯间隔下限约 31.6 小时；15 秒约 47.4 小时。实际还包括索引发现、政策检查、服务器响应、授权总额、等待时间、失败停止和重启。全量是否可发现未知，勿设置无人监管的大规模任务。在站长要求更慢或提供其他下载方式时以站长要求为准。

磁盘开销按实际 HTML 大小测量。历史样本约 31 KB；即使 11,381 局都达到该大小，原始页面约 0.35 GB（只是单样本推算），加上 JSON、索引和数据库仍远小于已有 12.63 GB 数据包的量级。真正的计算压力是后续教师标注，应持续使用缓存、有限预算与分层采样。

## 7. 交给本地 Agent 的任务

> 读取本指南与脚本，优先使用已允许的公共索引发现模式和离线导入模式。真实测试先使用一个 Jungle 赛事索引，再有界地增加核实过的索引，并保存进度与实际数目。不得对明确排除自动访问的历史棋谱入口进行未授权批量采集。与此同时，等待站方的匿名导出或对低频采集的明确授权。取得数据后复用现有规则引擎合法重放、去重、分组并送往标准教师标签生产工具。不要用棋谱终局胜负冒充 V201 软标签，也不要修改当前 NNUE 训练目标。所有数量区分发现、成功下载、解析、合法重放及真实标注，不编造全量成功。
