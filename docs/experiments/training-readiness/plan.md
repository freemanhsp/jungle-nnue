# 下一轮训练前施工与停止点

记录日期：2026-12-01。

用户授权推进到新训练前并提供验收清单，本轮只准备，不优化权重。

1. engine/teacher_bridge_v2.cpp、src/jungle_nnue/engine/teacher_v2.py：版本化根评分/完整推荐；旧源码和权重不动。scripts/run_teacher_v2.py执行离线构建、14状态检查和已观察状态的成本/等价试跑。
2. src/jungle_nnue/data/standard_dataset.py、scripts/prepare_standard_dataset.py：24盘完整比赛、元信息锚点、自然/均匀/教师备选、历史族隔离和预指定整盘分组。先配置提交再采集；实际包哈希与成本另提交再评分。
3. src/jungle_nnue/data/standard_dataset_audit.py及standard_readiness_verification.py：独立规则重放、保存请求/响应谱系、PV、WLD视角、组内比较和质量权重核验；确认集不评分，旧D/E不重开。
4. 固定准备清单、大小/哈希/覆盖和限制；检查既有存在性、位置F1和共享捕获接口能读取新行并作前向，不执行训练。
5. 提出具体小规模训练/评价方案，更新状态/规范/索引，语义提交，等待用户评价。

配置位于configs/experiments/teacher-v2-v1.json和standard-dataset-v1.json；所有大产物和完整transport位于artifacts/runs/teacher-v2/v1及standard-dataset/v1，不进入Git。小证据与报告在本目录。Windows/WSL构建未作新实机验证，Python采集不内嵌机器路径。

实际准备已经完成，见[验收清单](review-checklist.md)。采集包评分绑定为standard-dataset-labels-v2.json；训练候选、入口和未执行边界见[提案](training-proposal.md)。
