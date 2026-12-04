# CUDA正式请求交接、持久化与续跑

更新日期：2026-12-04。

入口为 `scripts/run_cuda_label_transfer.py`，逻辑为 `data/label_transfer.py` 和
`data/label_transfer_pipeline.py`。本版消费用户提供的 `jungle-label-request-transfer-bundle-v1`
完整TRAIN请求包，沿用已验收V201、CUDA/FP32和root64，使用独立生产教师配置及标签库。
不需要重复扫描12.63GB原包，来源图与准备证明由Mac生产者负责。

## 交接校验

ZIP只接受tasks、来源封存、Mac教师证据、说明及manifest五个普通文件，总解包上限1GiB。
逐文件核对大小、CRC/读取与SHA256，并重算封存摘要；所有任务流式验证完整状态、
双规则非终局、0/0重新开局、root64、棋盘键、镜像族、候选/分量身份、原历史未知与
stage1解除选子标记。要求严格递增状态键、无重复请求和同来源棋局不跨分量；
来源计数、边界和分量配额与manifest一致，完成后原子发布输入目录。

Mac清单声明本10万条与其1万条批次零重叠，给定after/first/last状态键及旧批次哈希。
WSL核对范围、payload和封存绑定；原注册表逐行准备证明与完整历史保护仍依赖生产者
已核验的交接声明，不把本地状态检查说成重建了完整原包隔离图。

生产库绑定manifest/tasks/seal、计划和完整CUDA教师规格。先在临时库完整入队、
检查来源/角色/分量及唯一请求，再原子发布；中断不留下一个被误认为完整的正式队列。
每个请求记录原任务摘要和序号，评分后再次核对来源摘要，不允许把任意JSONL混入队列。

## 标注与导出

每条教师响应沿用独立状态/PV/WLD审查，标签与done状态同事务提交。
控制器单进程锁，首次做256条门，后续每批最多512条、单段最多600秒。
完成行按批再次独立核验并发布不可覆盖JSONL；只有数据库登记成功的导出
进入exports/manifest.json。中断遗留的未登记文件不计入导出数量，下一次从
已提交标签继续核验和导出。重启核对已登记导出哈希，完整任务结束再检查全部导出。

生产计划 `configs/data/cuda-label-transfer-100k-v1.json` 限定本10万条、
累计教师预算16小时、数据及运行产物上限16GiB、保留磁盘8GiB。
开始每段前预扣该段预算，正常返回按实耗结算；被强杀的段保守收费，避免续跑逃过预算。
已完成行不重算；GPU算完但尚未事务提交时中断，可能重算该次物理计算。

导出保持原candidate/source_game/group/provenance及新CUDA教师身份，增加
transfer_manifest_sha256和原任务序号。TRAIN接口weight=1仍是暂存口径，
后续训练需要独立冻结采样manifest、评价材料与优化权重。

## 命令与中断

```sh
.venv/bin/python -B scripts/run_cuda_label_transfer.py import /path/to/jungle-label-requests-100000-2026-12-04.zip
.venv/bin/python -B scripts/run_cuda_label_transfer.py prepare
.venv/bin/python -B scripts/run_cuda_label_transfer.py run --max-labels 256 --output artifacts/runs/cuda-label-transfer/100k-2026-12-04/gate-01
.venv/bin/python -B scripts/run_cuda_label_transfer.py launch --output artifacts/runs/cuda-label-transfer/100k-2026-12-04/run-01
.venv/bin/python -B scripts/run_cuda_label_transfer.py status
.venv/bin/python -B scripts/run_cuda_label_transfer.py stop
.venv/bin/python -B scripts/run_cuda_label_transfer.py launch --clear-stop --recover-lock --output artifacts/runs/cuda-label-transfer/100k-2026-12-04/run-02
```

生产教师配置为 `configs/experiments/teacher-cuda-production-v1.json`，需先按
[CUDA构建入口](cuda-teacher-dev.md)指定该协议构建本机资产。首次运行必须在已提交
的干净树；长运行使用冻结的独立worktree，共用本机artifacts与虚拟环境。

正常stop在当前批次完成/单段截止后停止，一般数分钟；前台Ctrl+C保留已提交结果，
当前未完成请求作为可续任务记录。强杀后`--recover-lock`只会清理已不存在进程的锁，
旧running租约保持token防护，过期后自然恢复，不把活跃worker当成失效。
若暂时只剩未过期租约，报告waiting_for_claim_lease_expiry并每5秒检查停止请求和租约；到期后自动继续。

后台启动会保存PID、命令、日志和启动时间；每批result.json记录完成量/错误/耗时。
status直接查询SQLite，能看到当前段内逐条提交的最新数量。
本机实测沙箱进程列表看不到在GPU可访问环境启动的PID；进程核对及`--recover-lock`
必须在与后台进程相同的PID环境执行，不能据沙箱中的ProcessLookupError清理外部活跃进程的锁。
当前正式输入、数据库和导出在 `artifacts/data/cuda-label-transfer/100k-2026-12-04/`，
运行记录在 `artifacts/runs/cuda-label-transfer/100k-2026-12-04/`。
