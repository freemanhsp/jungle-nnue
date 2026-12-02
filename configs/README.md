# 实验配置

更新日期：2026-12-03。

0028已执行并收束，固定顺序与共同预算见[连续协议](../docs/experiments/search-leaf-transfer/protocol.md)：[教师检查](experiments/search-leaf-teacher-check-device-v1.json)、[完整生成](experiments/search-leaf-generation-v1.json)、[TRAIN/dev标签](experiments/search-leaf-labels-v1.json)、[完整关系与容量预检](experiments/search-leaf-preflight-v1.json)、[F1采样训练](experiments/search-leaf-sampling-v1.json)、[同架构特征与容量训练](experiments/search-leaf-features-v1.json)、[唯一新确认](experiments/search-leaf-confirmation-v1.json)、[128盘共同搜索](experiments/search-leaf-matches-v1.json)、[有界汇总恢复](experiments/search-leaf-confirmation-recovery-v1.json)、[统一保存结果分析](experiments/search-leaf-analysis-v1.json)。配置均在对应实际运行前冻结并绑定资产哈希，结果见[最终报告](../docs/experiments/search-leaf-transfer/results.md)；保持历史配置和输出，不直接覆盖重跑。

0021已执行[教师v2](experiments/teacher-v2-v1.json)、[24盘完整采集](experiments/standard-dataset-v1.json)、[实际包/成本绑定v2](experiments/standard-dataset-labels-v2.json)，实际[训练前清单](../docs/experiments/training-readiness/review-checklist.md)已就绪。[四模型训练提案](experiments/standard-training-proposal-v1.json)绑定501非终局行/审计/输入及代码哈希，4×3种子、512更新、10分钟/1GB；此提案及后续确认／比赛已由[0022～0024](../docs/experiments/standard-training/round-summary.md)完成，下方旧配置说明保留各轮历史范围。

[标准分支教师小包](experiments/standard-teacher-v1.json)固定6轨迹、取样/备选走法、教师32/64预算、成本门槛与50MB上限；无新训练，见[施工方案](../docs/experiments/standard-teacher/plan.md)。

原主批645.13秒预测触发停止；[有界子包v2](experiments/standard-teacher-subset-v2.json)保留全部锚点及三个进度的备选，67状态/61新增请求预测463.37秒，64 visits和480秒上限保持。

[分支预算诊断v3](experiments/standard-teacher-stability-v3.json)仅对已观察差最大的3对子分支补6请求32档、60秒上限；复用64档，明确为探索性选择，无新训练。

三个协议已执行并收束：原主批成本停止，子包/诊断全部通过；实际79响应、246.86秒和局面覆盖限制见[结果](../docs/experiments/standard-teacher/results.md)。

[教师接口](experiments/teacher-interface-v1.json)与[64 visits批次](experiments/teacher-analysis-v1.json)固定原V201模型/源码、14状态和原生预算；[冻结CNN成本](experiments/cnn-search-cost-v1.json)与[完整两层12局](experiments/cnn-common-matches-v1.json)绑定已有权重和新开局，已执行并复核。没有新训练配置，后续数据方向仍待另立协议。

[来源参照配置](experiments/source-values-v1.json) 绑定 D、来源分片与三份冻结 F1 预测，限制为既有文件、100 分片/600 MB；只作 W−L 来源诊断，不重训或读取 C。

[路线收束预算](experiments/feature-convergence-budget-v1.json) 固定三组九次4096步及C的两项主比较、家族区间和停止条件；具体九份权重在预算检查后另行冻结。

[棋种共享v1](experiments/piece-sharing-v1.json) 固定五组两档、三个种子、512步及13个检查点，绑定既有数据和历史结果哈希；计划见 [事前协议](../docs/experiments/piece-sharing/plan.md)。

[迁移稳定性v1](experiments/pikafish-stability-v1.json) 绑定20组×3种子、原train/dev、嵌套分量和历史重放/控制哈希，60次已完成。结果及更新/检查预算的局限见 [报告](../docs/experiments/pikafish-stability/results.md)。

当前已有 [V201 有限审计](data/katago-v201-audit.json)、[开发数据](data/development-v1.json)、[F1 短训练](training/f1-development-v1.json) 和 [F2 九次开发比较](experiments/f2-development-v1.json) 配置。数据含义见 [适配规范](../docs/specs/katago-v201-adapter.md)，机器路径由 CLI 传入；环境摘要另存 environments/，不是跨平台依赖锁。

配置应明确规则、特征、数据版本、标签视角、模型结构、随机种子、运行预算以及输出位置。机器路径由运行参数或本地配置传入。

F1/F2 的正式对照配置应在实验目的与控制变量确定后建立；原始 PROJECT_SEED 的规模和超参数是候选值。
