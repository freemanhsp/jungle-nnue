# 持久化标准标签生产接口

更新日期：2026-12-03。

入口为 `scripts/produce_labels.py`，可复用逻辑位于 data/label_store.py 和 data/label_production.py。当前是自动教师标注工具，没有人工标注网页；不改变规则、模型、特征或现有教师二进制。

## 输入与来源

输入为 jungle-label-task-v1 JSONL。每行明确包含 role=train、group_id、request、position、position_sha256 和 provenance。request 包含 id、完整 initial、完整 moves、mode=root/recommend、visits=1..64。新任务默认root；兼容旧两阶段推荐时保留原recommend请求，仅取第一阶段根标签。provenance 至少含 source、source_game_id、candidate_id；original_role 若存在必须为 train。完整历史须由项目规则和独立重放共同还原为声明状态。缺失先后手、初始摆法、计步或历史的外部候选不能直接导入。

prepare-package 只适配已绑定 SHA256 的 jungle-standard-dataset-candidates-v1 来源包，只选 TRAIN，保留整局及既有分量，不读取开发/确认标签，不重新随机切分。它不适配普通棋谱 HTML、NPZ 观察或二子 ARFF。

来源包、棋局、分支、镜像族的联合隔离仍由采样协议负责。存储器发现同请求跨冻结分量、同来源棋局跨角色或修改既有来源元信息时拒绝；不会自动合并分量，也不自动豁免公共开局。source 必须沿用稳定的来源命名空间，不能通过换名重新分配已保护的棋局。

## 教师与标签

教师规格固定原 V201、源码版本、协议、build、二进制、模型、tuner、PV 审查版本和 scoring0/DRAW/NONE/400/200。缓存键为完整请求去掉传输 id，再加完整教师规格的规范 JSON SHA256；保留历史、先后手、计步、mode 和 visits。同棋盘不同历史/预算不能互相替代。

只取第一个选子阶段的根搜索 W/L/D，并转换到当前走子方。已终局由两套规则判断精确 one-hot，无教师调用。原生响应逐条核对完整重放、输入、合法走法、终局、概率、视角与 PV。唯一允许的上游无法移动选子 PV 截断补充沿用已有独立审查：保存原文，在副本补强制认输，只用于审查；不伪造实际观察走法。

reuse 输入 jungle-label-reuse-bundle-v1：相同 teacher_spec、items 中的 TRAIN task、raw_response 和 source_evidence。须来自已核验的冻结教师，记录原协议/构建/原文文件哈希；原响应再次独立审查。响应本身不能证明权重来源，因此不能给不明来源预测随意填写相同规格。兼容旧 TRAIN 可复用，旧开发/确认不进入此工具。

## 持久化与恢复

SQLite 使用 WAL、synchronous=FULL 和事务。任务状态 pending/running/done/failed；完成标签与完成状态原子提交。每次 claim 有唯一 token 和租约；过期 token 即使没有新 worker 也不能完成任务。到期任务可自动恢复，最多三次尝试。旧成功标签不可覆盖；坏响应不成为成功标签。

work 当前串行使用一个常驻教师。正常退出释放 worker.lock；Ctrl+C 保留已完成标签、待办任务和运行证据。进程被强杀时先确认旧进程退出，再删除对应 .worker.lock；等旧租约到期后用相同数据库重新运行，输出目录每轮换新名字。保证已提交标签不重算；崩溃恰好发生在教师算完、事务提交前时，可能重复该次物理计算。

实际教师 work 须在已提交、干净的代码树运行。当前原生后端只在 Mac 验证；SQLite/准备/导出使用标准库，Windows/WSL 实机和对应教师运行后端尚未验证。

## 核验和导出

verify 从已保存响应重新独立审查、复算根 WLD，核对缓存身份、来源状态、SQLite 完整性与标签计数；不重新调用教师。export 先核验，再以不可覆盖的原子文件发布 TRAIN jungle-standard-teacher-row-v1，默认只导出 visits=64/mode=root，可显式选择其他预算或原recommend方式。完整请求、教师规格、来源与分量随行保存，不把recommend响应改写为root响应以命中缓存。

导出行不是一份已经冻结的新训练实验：仍需另建整局/镜像隔离的开发与确认材料，生成实验 manifest，剔除终局并重算分量/锚点/分支权重。不能混合不同预算，也不能把临时 weight=1 当成正式优化口径。

使用步骤和真实核验见[验收](../experiments/data-label-production/results.md)。
