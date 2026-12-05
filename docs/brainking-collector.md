# BrainKing 候选采集器

更新日期：2026-12-05。

项目维护入口为 [collect_brainking.py](../scripts/collect_brainking.py)，逻辑位于 [data/brainking_collector.py](../src/jungle_nnue/data/brainking_collector.py)。首次迁入保存另一终端的1.2.0版本；2026-12-05整合Windows工作区已存在的1.4.0改动，保留主分支的包导入和薄脚本结构，不重新下载数据。

1.4.0新增公开Jungle评级分页、玩家ID及个人页种子导出、玩家／年份／对局参与证据、优先高产玩家的索引调度，以及计数匹配后的coverage_deferred与显式恢复。计数匹配只是覆盖启发，不是穷尽证明。原SQLite表和完成记录保留；新表按需创建，使用同一输出目录续跑。

来源为用户提供的 [2026-12-03 原始附件](external-reviews/attachments/2026-12-03-data-labeling/README.md)，作者与程序许可未注明。原件恢复为归档清单的 21,223 字节，SHA-256 为 `18f568ce3398cbe069a196f1ae28df29eb580fcb6fb65111c8fd31b885ed490e`。迁入维护版为 28,439 字节，SHA-256 为 `4092a79be0f98718052565ba3c9996637dd097b41005166a5c8254954dd9c7c2`。历史报告中的附件命令仍表示当时的入口；今后用薄脚本维护运行。

## 新设备与续跑

从主项目根目录运行，使用 Python 3.10 以上版本和标准库：

```sh
python3 -B scripts/collect_brainking.py --version
python3 -B scripts/collect_brainking.py --help
python3 -B scripts/collect_brainking.py --output artifacts/data/brainking status
```

已有采集任务须将示例输出路径替换成原先的输出目录；SQLite、raw、candidates、events 等都沿用该目录。跨设备续跑时，先结束原采集进程，再复制整个输出目录。不要同时运行多个进程写同一目录，也不要仅复制候选 JSONL 后当作采集数据库续跑。程序默认输出为 `brainking-data`，日常命令应显式指定 Git 忽略的 `artifacts/` 路径。

原命令的全局参数仍放在子命令之前，子命令参数保持原样，只替换脚本入口。`status`、`import-local`、`defer-index`、`requeue-index` 不联网；`discover` 与非 dry-run 的 `download` 保留原访问检查和请求预算。

## 已保存的改进与边界

- 超时、连接中断及部分 TLS EOF 支持有界重试，默认两次，初始等待至少 60 秒；每次请求均计入预算。证书校验失败与 HTTP 拒绝、限流、重定向、服务器错误不自动重试。
- ratings与discover保留实际可见分页、玩家覆盖证据和player-first／fifo调度；coverage-first只延后匹配明确个人总数的候选页，resume-coverage-deferred恢复穷尽检查，不能以启发计数宣称来源已全部取得。
- `discover --defer-index-on-network-error` 可将耗尽重试的索引记为 deferred，至少冷却 300 秒，再处理一个待处理索引；本轮两页均失败就停止。`deferred_indexes.jsonl` 保存清单。
- `defer-index --index-url URL` 离线暂存已有未完成索引；`requeue-index --index-url URL` 将 deferred 恢复为 pending。已完成索引受状态检查保护。

本轮仅做离线核验：瞬态重试与请求计数、预算耗尽、证书失败即停、索引延后与持久化恢复，以及真实 CLI 的版本、帮助、状态入口。没有验证真实站点可达性或重新采集。

输出仍为 `candidate_game_v1`，不是已经符合项目规则的训练数据。来源起始状态、坐标、完整走法与终局须另行严格重放，监督标签由后续流程处理。原型仍存在解析失败时不保存成功 HTTP 原文、部分逐页失败可能返回退出码 0 的限制，见 [既有审查](experiments/2026-12-03-data-label-production-assessment.md)。这些限制未在清理任务中改写。
