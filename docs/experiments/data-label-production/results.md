# 补充数据与持久化标注器验收

记录日期：2026-12-03。

已经完成补充资料下载和可复用标注器，不需要用户逐条手工标注。标注器用冻结教师给完整局面生成当前走子方的胜/负/和概率，逐条保存任务、原文、来源和审查。没有启动新训练或重开确认集。

## 1. 数据实际取得

取得[OpenML44,819二子记录、Mistboard58章节/6,944记谱半步、20个教学测试局面及XLSX](../../references/2026-12-03-supplementary-data.md)。共65份原文/1,977,122字节，保存到 artifacts/data/jungle-extra-data/；原文SHA256、官方MD5和记谱结构已核对。这些不是已通过标准规则的有效训练行，外部棋谱尚未批量标注。

    python3 -u -B scripts/download_supplementary_data.py --transport curl
    python3 -B scripts/download_supplementary_data.py --verify

首次连接的TLS异常由正常curl下载解决，保持证书验证。已有成功文件校验后跳过，未完成资源继续取得；后一个命令只离线核验。原12.63GB包与既有200盘没有重复下载；没有操作用户另终端的BrainKing任务。

## 2. 标注器能力与边界

[源码](../../../src/jungle_nnue/data/label_production.py)与[SQLite存储](../../../src/jungle_nnue/data/label_store.py)提供 init、prepare-package、enqueue、reuse、work、status、verify、export。只有明确TRAIN的完整请求可进入生产，保留整局/分量，不修改旧开发/确认角色。缓存完整历史、mode、预算和冻结教师身份；来源改写、跨角色或跨冻结分量冲突会拒绝。

新请求默认单阶段root；旧recommend原请求可以复用，但保留两阶段原文与请求身份，始终取第一阶段根WLD，绝不把落点预测作为根标签。终局独立规则生成精确值；非法或未通过独立教师审查的响应不进入成功标签。

默认串行常驻教师。已完成任务原子提交，可退出后换新输出目录继续相同数据库；意外崩溃通过租约恢复，旧token不可提交。正常Ctrl+C释放锁；强杀遗留锁需先确认旧进程退出。崩溃在计算完成与事务提交之间仍可能重复该次物理评分，不能宣称严格一次计算。格式和恢复步骤见[规范](../../specs/standard-label-production.md)。

## 3. 真实验收

实现8133050在干净隔离checkout运行；主工作区同期其他未提交改动保留。严格按[冻结协议](../../../configs/experiments/label-production-check-v1.json)，只读取旧TRAIN的首三条锚点原响应，不遍历旧开发/确认标签。

| 验收项目 | 实际结果 |
|---|---|
| 旧64预算recommend标签复用 | 3条；重新导入命中3条，没有新教师调用 |
| 同三状态32预算评分 | 3次新教师请求；模式和监督保持不变，没有误命中64缓存 |
| 第一次生产/退出 | 完成1条，1次教师请求，约2.502秒 |
| 数据库重开续尾 | 完成余下2条，2次教师请求，约3.743秒 |
| 成功队列再次启动 | 0次教师请求，约0.016秒 |
| 保存响应独立审查 | 6份全部通过，根WLD、历史、视角和缓存身份一致 |
| 最终队列 | done=6；pending/running/failed=0，来源候选3个 |
| 导出 | 64和32预算各3行，分预算/模式，不覆盖已有文件 |

这里是三个独立状态各有两种预算标签，不是六个新局面或更多独立棋局；三个状态均来自同一TRAIN棋局，只验证设施。32预算不进入新训练、不替代正式64路线，没有新的棋力或概率质量结论。

包含准备、两次原生会话启动、评分、复核和导出的累计时间约8.108秒，小于300秒；新持久化文件1,275,097字节，远小于128MiB。机器[原始summary](summary.json)保留运行时路径/全部代码哈希，核心计数时曾包括临时WAL/SHM且未包括最终summary，不能与收尾的[持久化清单](artifacts.json)混用。

九项标签独立风险测试和两个下载离线风险测试通过，覆盖身份、保护角色、事务故障、过期租约/旧worker、重开、有限重试、第一阶段换方及不可覆盖导出。真实验收另证明新进程续尾与空队列零调用，没有为凑数量执行压力测试或重新训练。

## 4. 现在可以使用的命令

从主项目根目录查看本次数据库：

    python3 -B scripts/produce_labels.py --db artifacts/runs/data-label-production/v1/labels.sqlite3 status
    python3 -B scripts/produce_labels.py --db artifacts/runs/data-label-production/v1/labels.sqlite3 verify

未来批量生产顺序：先严格重放来源生成 jungle-label-task-v1，或用 prepare-package 从已绑定SHA256的标准候选包选TRAIN；旧兼容标签先用reuse导入，再enqueue新增任务，work分批续跑，verify后export。各命令参数见 scripts/produce_labels.py 对应子命令的 --help。work必须从已提交的干净树运行，输出目录每批换新名字，数据库保持同一份。

标注任务/SQLite/原始响应/日志/导出在 artifacts，未进入Git；源码、配置、规范、轻量证据进入Git。当前教师只有Mac OpenCL后端已验证，Windows/WSL的队列操作与教师后端实机验证仍待完成。

## 5. 下一步

先做Mistboard坐标、初始摆法、先后手、最终FEN及标准规则严格重放，报告兼容完整棋局和合法前缀，而不是直接把58章节全部送标注。OpenML另核对其论文残局/先后手约定，保留独立来源监督。之后按既有整局/镜像/历史分量规则隔离，才能冻结新的标准教师生产批次。

标注器只解决可靠保存、复用与续跑，不证明“数据扩大必然提高模型”。0028冻结模型的实战错选诊断仍保留，用证据决定后续训练干预。本轮没有自动启动外部方案的6k/24k训练菜单。
