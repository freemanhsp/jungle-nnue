# 维护与复现脚本

更新日期：2026-12-05。

`run_cuda_label_transfer.py import|check|prepare|run|launch|status|stop`消费正式完整TRAIN交接包，流式检查来源与状态、原子入队、分段生产/审查/导出并支持中断续跑。后台启动保存PID和日志，操作边界见[规范](../docs/specs/cuda-label-transfer.md)。

`run_cuda_label_dev.py import|check|build|inspect|run|compare`用于WSL/CUDA教师开发：导入并核验完整开发包、编译固定V201教师、原生状态检查、独立完成TRAIN样本重评分与保存结果对照。依赖、参数、运行预算及独立缓存边界见[规范](../docs/specs/cuda-teacher-dev.md)，本次状态见[记录](../docs/experiments/2026-12-04-wsl-cuda-label-dev.md)。


`collect_brainking.py` 是 [BrainKing 候选采集器](../docs/brainking-collector.md)的项目维护入口，保留已有断线重试与索引延后功能；显式传入原 `--output` 目录可沿用采集 SQLite 续跑。原始外部附件保持冻结，候选仍须规则重放与标准标注后才能训练。

run_misty_matches.py的probe／matches／verify三阶段执行[固定Misty搜索档位协议](../docs/experiments/misty-ladder/plan.md)，要求干净已提交代码及冻结本机引擎／学生资产。probe可用--rustc指定已安装编译器，只离线编译合法着对照入口；完整结果禁止覆盖，STOP文件停止比赛。原生接口当前适用于Mac／Linux／WSL，输出是独立棋力参照，不生成训练标签。

play_jungle_agent.py为[精简棋盘CLI](../docs/playground-agent.md)：复用play_jungle.py本机服务，直接开局／落子／AI／悔棋／回放／文件导出，日常无需浏览器快照；网页同局查看和刷新已实际验收。diagnose_hand_losses.py运行[五败局有界诊断](../docs/experiments/hand-loss-probe/plan.md)，要求干净已提交代码、冻结资产与新输出；v1已完成且禁止覆盖，30次新搜索结果见[报告](../docs/experiments/hand-loss-probe/results.md)。

`adapt_supplementary_data.py --output artifacts/data/jungle-extra-adaptation/v4 --mistboard-only`只重建Mistboard棋谱和候选，对独立证明入穴胜且仅有尾部行棋方差异的记录保留原文／差异并恢复前面非终局候选；其他冲突仍隔离。省略--mistboard-only同时解析OpenML残局和SUSTech测试棋盘。保留未知历史／计数，不调用教师或训练；输出仍未分配角色，接口见[适配规范](../docs/specs/supplementary-data-adaptation.md)。

0028已完成，入口：`check_leaf_teacher.py`直接教师门；`generate_search_leaves.py`生成与隔离；`label_search_leaves.py`只标注TRAIN/dev并准备显式权重；`check_leaf_transfer_preflight.py`做元信息关系oracle和容量成本门；`run_leaf_transfer_training.py --protocol ...`训练，加`--verify`独立恢复并复算。全部真实运行要求干净已提交checkout，范围和预算见[协议](../docs/experiments/search-leaf-transfer/protocol.md)，实际结果见[最终报告](../docs/experiments/search-leaf-transfer/results.md)。

`run_leaf_transfer_confirmation.py --protocol ...`只运行冻结模型的唯一新确认，加`--verify`重放原请求并复算保存概率；`run_leaf_transfer_matches.py probe|run|verify --protocol ...`分别测共同搜索成本、运行预定对局和独立核验棋谱。`PYTHONPATH=src .venv/bin/python scripts/analyze_leaf_transfer.py configs/experiments/search-leaf-analysis-v1.json`只读取哈希绑定的保存结果，生成预定统计、两步证明和离线交互曲线，不调用教师或模型。

`recover_leaf_transfer_confirmation.py --protocol configs/experiments/search-leaf-confirmation-recovery-v1.json`是本次int64汇总失败的严格有界恢复：只接受原已开启目录、原异常日志、全部15份预测及绑定源码差异，无result／verification时恢复摘要；完成后仍用原确认协议独立核验。它不是任意续跑或重新开启确认的入口。本次恢复已完成，禁止覆盖旧产物；边界见[恢复记录](../docs/experiments/search-leaf-transfer/recovery.md)。

正式F1规模入口：`run_scale_preflight.py`完成原包有界审查与原教师实战；`run_f1_scale.py`按阶段协议依次采集、评分、准备、训练、复核、冻结、确认及比赛，`prepare_scale_protocols.py`绑定实际资产并生成后续协议。现有v1输出保持冻结，不能直接重跑覆盖；操作边界见[施工协议](../docs/experiments/f1-data-scale/plan.md)。

`analyze_f1_scale.py`读取保存结果完成六项事前配对统计并导出曲线CSV，`render_f1_scale_curves.py`生成无CDN的离线交互HTML。`diagnose_f1_scale_candidates.py`仅复用九模型的新dev保存预测，移除教师推荐候选后重建完整自然/均匀候选族，保留终局成员以重新判断资格；核对输入及预测哈希，不训练、不推理、不读取确认。该[诊断](../docs/experiments/f1-data-scale/natural-dev-ranking.json)属于事后描述，不改变选点或预定统计检验；重复生成时用`--output`指定新文件。

[download_nnue_references.py](research_download/download_nnue_references.py)为用户提供的2026-12-01固定资料下载器，正文原样保留，仅供允许联网的设备复取补充包，不在本地离线任务执行下载。本轮只核对语法和内置manifest与实际包一致；导入布局、版本与验证边界见[资料审查](../docs/references/2026-12-01-nnue-training-supplement-review.md)，脚本不自动导入主项目或安装依赖。

训练前准备：run_teacher_v2.py构建/检查/成本试跑；prepare_standard_dataset.py依次generate、labels、prepare、stability、audit；check_standard_training_inputs.py只作初始前向，verify_standard_readiness.py追加独立核验。生成默认v1，评分及后续默认绑定v2；输出版本须新建，保留已冻结证据。GPU仅Mac OpenCL实际验证。

run_standard_training.py已按standard-training-proposal-v1.json完成12次训练，verify_standard_training.py核验并冻结权重；confirm_standard_training.py运行固定确认／保存结果复算，GPU设备访问及归档恢复分别记录v2／recovery-v3。run_standard_matches.py依次probe、提交实际成本、run、verify完成32盘共同搜索。已有输出拒绝覆盖，新设备复现需复制冻结资产或另建协议；实际入口／结果见[本轮验收](../docs/experiments/standard-training/round-summary.md)。CPU入口使用.venv/bin/python，平台差异见setup。

`run_standard_teacher.py`按已提交协议生成标准可达分支、成本试跑、有界教师评分和分析；`verify_standard_teacher.py`独立复核完整历史/生成最优值/原生走法/PV/标签计算。只做数据可行性，见[方案](../docs/experiments/standard-teacher/plan.md)。

`run_standard_teacher_subset.py`在原主批成本停止后，按另行提交的v2元信息子包运行/分析/复核；复用原试跑，不改旧协议或按标签挑样本。

`check_standard_teacher_stability.py`对已观察差最大的三对补充32档评分，verify只复核已保存输出/预算换方与排序。属于探索性诊断，预算和入口见同一方案。

`run_teacher_interface.py`离线构建本地V201原生桥、核对完整状态并运行有界GPU试跑；`verify_teacher_interface.py`只复核已保存输入/输出，包含0018认输PV验证修复的单次恢复入口。资源、预算与Mac限制见[结果](../docs/experiments/teacher-interface/results.md)。

`run_cnn_matches.py`按已提交配置分probe/matches执行冻结CNN的前向/成本与12局共同搜索，`verify_cnn_matches.py`用独立规则/PV/终局证明复核；不训练或重新读取D/E。实际完整两层结果与复现命令见[报告](../docs/experiments/cnn-common-search/results.md)和[方案](../docs/experiments/cnn-common-search/plan.md)。

完整深度诊断入口：python3 -B -S scripts/run_decision_diagnostic.py 按已提交协议提取失利状态/完整历史及镜像，并计算所有根走法的完整1至4层排序；python3 -B -S scripts/verify_decision_diagnostic.py --output artifacts/runs/fixed-depth-decisions/v1/verification.json 复核保存证据。输出拒绝覆盖，不训练或追加对局。范围与预算见 [事前方案](../docs/experiments/fixed-depth-decisions/plan.md)。

完整规则/共同搜索入口：check_engine_reference.py（可选本地源码差分）、export_engine_models.py（冻结权重导出）、search_position.py（完整局面选着）、run_engine_diagnostic.py（已提交协议的关键局面/成对比赛）、verify_engine_diagnostic.py（保存棋谱的独立复核）。运行方式与边界见 [事前计划](../docs/experiments/rules-search-baseline/plan.md) 和 [搜索接口](../docs/specs/engine-search.md)。

audit_source_values.py 在冻结 D 上回取生成时原始网络/搜索值并复用 F1 预测；verify_source_values.py 用标准库独立复算保存的误差、切片、WLD 和配对区间。只读现有来源，不训练或打开 C，命令和预算见 [来源参照协议](../docs/experiments/source-values/plan.md)。

`converge_features.py` 分budget/freeze/evaluate执行三组共同预算、生成具体冻结清单和首次C评价；freeze/evaluate及 `verify_convergence.py` 复核可在禁用site-packages下运行。命令和C前提交要求见 [收束协议](../docs/experiments/feature-convergence/plan.md)。

`run_piece_sharing.py` 按已提交协议执行棋种/位置五组两档共30次短训练，包含九次旧控制重放；`verify_piece_sharing.py` 在禁用site-packages下复算保存概率、初值匹配、历史控制和预定开发切片，不读取C。入口见 [协议](../docs/experiments/piece-sharing/plan.md)。

prepare_supervision_study.py 完成历史信号审查和有界扩容的联合隔离；run_supervision_study.py 按已提交协议运行三模型两档与Small输入消融；verify_supervision_results.py 用标准库重算保存的开发概率及分量配对诊断，不打开C或加载模型。命令及范围见 [数据计划](../docs/experiments/data-supervision-study/plan.md)、[训练协议](../docs/experiments/data-supervision-study/training-plan.md) 和 [结果](../docs/experiments/data-supervision-study/results.md)。

explore_stability.py 按提交的20组×3种子协议诊断宽度、分档、共享尾层、正则和嵌套规模；只读取train/dev。verify_stability_results.py 在禁用site-packages下独立重算保存的21轮dev预测、分档CE贡献、选轮、来源/产物哈希与六份精确重放，不加载模型。见 [稳定性探索](../docs/experiments/pikafish-stability/README.md)。

analyze_stability_results.py 在验证结果/数据/各trial哈希后，从保存指标产生分档贡献曲线、种子配对开发差值和各训练规模的常量基线；标准库运行，不训练或载入模型。它是结果解释入口，不能把复用dev升级为确认性证据。

`sync_references.py` 根据参考 manifest 克隆、更新外层仓库并导入内层源码快照。默认一个命令执行两个步骤，`--update` 显式推进版本，`--dry-run` 只预览。参数、清单维护和测试命令见 [参考同步说明](../docs/references/sync.md)。

`init_workspace.py` 用主仓库内的模板初始化外层导航和参考缓存目录，使用 Python 标准库，可重复执行且保留已有文件。默认定位主仓库的父目录，`--dry-run` 只预览。新设备用法见 [跨设备说明](../docs/setup.md)。

`workspace-templates/` 保存外层文件的模板，目录名用 `{{PROJECT_DIR}}` 占位。外层导航需要变更时，先维护这些模板，再核对各设备的现有文件。

`extract_pdf_text.swift` 用于在 macOS 上通过系统 PDFKit 提取 PDF 的逐页文本，不需要下载第三方 PDF 解析库。需要本机 Swift 工具链；首次编译可能需要一些时间。

从主项目目录运行：

```sh
swift -module-cache-path /private/tmp/jungle-nnue-swift-cache \
  scripts/extract_pdf_text.swift \
  docs/references/original/NNUE.pdf \
  docs/references/text/NNUE.txt

swift -module-cache-path /private/tmp/jungle-nnue-swift-cache \
  scripts/extract_pdf_text.swift \
  docs/references/original/NNUE介绍.pdf \
  docs/references/text/NNUE介绍.txt
```

脚本原子替换指定文本输出，不修改 PDF。图表、图片和部分公式的排版可能无法体现在提取文本中，需要回看原件。重新提取后核对页数，并更新 `docs/references/manifest.json` 中提取文本的校验值。

`audit_dataset.py` 调用包内 `data/` 模块完成 V201 观察数据适配检查。传入 NPZ、`--config`（可选）和新的 `--output` 目录，输出统计和少量原始字段样例。无需第三方依赖或联网；命令及已知规则边界见 [数据适配报告](../docs/experiments/data-adaptation/README.md)。

`sample_dataset.py` 按 development-v1 配置从已核验的本机完整 ZIP 中选取固定时期的 NPZ。复用完整包的历史核验记录，核对当前大小并对实际成员检查 CRC/哈希；不展开整包，不重复完整哈希。已有输出拒绝覆盖，来源与 [五期抽样结果](../docs/experiments/f1-development/sampling.md) 可复现。

`prepare_development.py` 从采样目录及其 manifest 准备独立 train/dev。检查来源分片、筛选观察与标签，按对局/镜像族连接分量划分；输出 JSONL 和带哈希的统计，已有输出拒绝覆盖。字段及版本见 [开发数据规范](../docs/specs/dataset-schema.md)。

`train_f1.py` 调用包内训练器，在分组开发集上运行配置规定的短 CPU 训练，保存断点、导出 JSON、逐行比较独立推理，记录指标、基线、耗时和版本；输出目录必须是新目录。`predict_f1.py` 用标准库加载导出 JSON，输入观察 JSONL，逐行向 stdout 输出 W/L/D 概率。用法见 [F1 闭环](../docs/experiments/f1-development/README.md)。

`compare_features.py` 按固定协议顺序运行 F1/F2/容量三个组和约定种子，复用同一训练器，输出完整 trial 和开发比较摘要。`train_f1.py` 的配置可指定 feature_schema，`predict_f1.py` 自动读取 F1/F2 导出身份。`check_capture_reference.py` 调用包内验证器，编译最小适配器与未修改来源捕获子集作有限差分核对。入口与范围见 [F2 开发比较](../docs/experiments/f2-development/README.md)。

`prepare_research.py` 用旧开发材料作隔离锚点，准备 train/dev/test 与嵌套 small-train。`screen_relations.py` 按固定协议运行四组、两档、三种子的有界比较，只建立 train/dev 视图。`evaluate_reserved.py` 检查已提交协议和权重哈希后，使用标准库评估冻结三组的保留 test；check-only 不读取 test。命令和结果见 [共享关系实验](../docs/experiments/shared-relations/README.md)。

`compare_incremental.py` 按已提交协议核对 train/dev 相邻完整走子观察与十二份既有权重，对比四种单/双视角全量/差量计算，保存独立全量差分、撤销/分支核对和三轮计时；不训练或读取 test。入口见 [增量计算对照](../docs/experiments/incremental-comparison/README.md)。

research_download/ 保存用户提供下载包的维护副本，默认下载到外层 references/research/，支持分类续跑、固定数据版本与校验，详见 [下载器说明](research_download/README.md)。

import_reference_archive.py 将已核验官方 ZIP 首次导入内层源码快照，适用于 Git 克隆不可用的环境；要求完整 commit 和归档校验记录，保护已有内容。用法与测试见 [同步说明](../docs/references/sync.md)。

research_download/inspect_research_npz.py 是 V201 分片的有限格式检查器，读取数值数组并统计阶段、规则与目标，不是正式训练数据管线。实际检查记录由 [参考索引](../docs/references/README.md) 导航。

prepare_pikafish_task.py 建立所有历史候选与新来源的保护图，剔除历史关联新行并检查旧train/dev新桥接；experiment_pikafish.py 在提交的固定协议上运行13组×3种子，仅读train/dev，支持相同版本/来源的未完成输出恢复。evaluate_pikafish.py 在另行冻结39份权重后首次评价新test，check-only不打开test；verify_pikafish_results.py 只重算保存预测/曲线与哈希，不载入模型。参数、版本及复现边界见 [迁移实验](../docs/experiments/pikafish-adaptation/README.md)。
