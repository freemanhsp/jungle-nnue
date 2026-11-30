# 首批参考源码审查：标签、特征与训练流程

日期：2026-11-26。范围：本地固定版本的 README 与相关源码静态阅读。已核对快照文件校验；未安装第三方依赖、编译引擎、运行第三方测试、生成数据或训练。以下结论不代表全仓库审计完成或实现已通过本项目验证。

更新日期：2026-11-30。最新 [训练目标专项核对](2026-11-30-pikafish-training-objective.md) 补充期望得分的语义、当前默认2.5次误差、搜索使用方式及Pikafish生产配方缺口；下文初始建议保留为历史审查，不改变已完成实验。

## 已取得的版本

| 仓库 | 固定 commit | 源码文件数 | 有效载荷 | 许可初步观察 |
| --- | --- | ---: | ---: | --- |
| Pikafish | 3063a28667d141bfb550124b76a7a74215f31d9a | 133 | 约 2.00 MB | 根目录 Copying.txt 为 GPL v3；源码有 GPL v3 或以后版本声明 |
| nnue-pytorch | 33f19756ec2decd9c9e4b4abbfacf2ea0264cef8 | 227 | 约 14.29 MB | 根目录 LICENSE 为 GPL v3；部分组件有单独许可声明，复用需逐文件核对 |
| doushouqi-engine | 272378eb0b195bbaf09cd29a57d83db1a5587824 | 30 | 约 0.29 MB | README 声称 MIT，当前快照未发现完整许可证文件 |

三份快照共 390 个源文件，有效载荷约 16.58 MB，不含来源记录文件与文件系统开销。来源、校验与排除内容由 [manifest.json](manifest.json) 和各快照的 provenance 保存。2026-11-26 阅读时快照尚未提交；2026-11-29 将快照与本次审查一起纳入主仓库本地提交。跨设备取得这些内容仍需同步主仓库。

## 1. nnue-pytorch：训练目标可以是搜索评分，也可以结合对局结果

关键入口：

- [model/nnue.py](../../reference-sources/nnue-pytorch/model/nnue.py#L50)：calculate_sf_loss 接收网络输出、score 和 outcome，映射到共同的结果期望尺度后定义损失。
- [model/config.py](../../reference-sources/nnue-pytorch/model/config.py#L42)：lambda=1 表示仅使用评分，lambda=0 表示使用对局结果，中间值表示组合；此固定版本的代码默认值为 1.0。具体训练配方可覆盖默认值，不能将它写成所有 Stockfish/Pikafish 实际训练的参数。
- [training_data_loader.cpp](../../reference-sources/nnue-pytorch/data_loader/cpp/training_data_loader.cpp#L722)：载入 score，并把胜/和/负转换为 1/0.5/0；无对局结果的搜索树样本使用特殊标记，损失退回评分目标。
- [training_data_entry.h](../../reference-sources/nnue-pytorch/data_loader/cpp/lib/training_data_entry.h#L48)：原始记录包含局面、着法、评分、步数和结果。该格式及相关加载器针对国际象棋，不能直接读取斗兽棋。

对具有结果的普通样本，概念上相当于：目标 = lambda × 映射后的搜索评分 + (1-lambda) × 对局结果。这里的映射、特殊样本处理、误差幂次和权重都有明确代码，不能简化成任意原始分数与胜负数字相加，更不能把映射值未经校准称为斗兽棋真实胜率。

训练端读取已经存在的标签，没有要求在每个训练批次调用另一个教师神经网络。搜索系统、已有数据来源都可以提供监督信号；“教师”不必是额外训练的大模型。

当前 [README](../../reference-sources/nnue-pytorch/README.md#L78) 和 [training.md](../../reference-sources/nnue-pytorch/docs/training.md) 将完整训练配方、引擎与数据组织指向外部 vondele/nettest。当前已取得训练代码，但尚未取得该流程仓库和生产数据，不能仅凭训练器反推出标签的完整生成过程。下一步若要追溯上游数据与重评分步骤，应补充该流程源码。

另外，[config.py](../../reference-sources/nnue-pytorch/config.py#L17) 说明未单独指定验证数据时会使用训练数据，代码默认 validation_size=0。工业训练中的运行监控设置不能直接作为论文的独立泛化评价；我们仍需要独立分组的验证集和测试集。

## 2. 动态关系特征有实际实现依据，具体设计仍需适配

[nnue-pytorch 特征配置](../../reference-sources/nnue-pytorch/model/modules/features/__init__.py#L13) 当前默认组合为 Full_Threats、PP_3Wide 和 K32H3。Full_Threats 的实际索引与激活提取在 [C++ 加载器](../../reference-sources/nnue-pytorch/data_loader/cpp/training_data_loader.cpp#L152)，包含棋子间攻击关系；它不是单纯增加固定地形字段。

[Pikafish 架构](../../reference-sources/pikafish/src/nnue/nnue_architecture.h#L38) 同时使用 FullThreats 和 K6H4；[full_threats.h](../../reference-sources/pikafish/src/nnue/features/full_threats.h#L31) 明确有攻击方、被攻击方及其位置的索引，也有新增与移除特征的接口。其 [累加器实现](../../reference-sources/pikafish/src/nnue/nnue_accumulator.cpp#L620) 维护这些变化。

这支持研究位置与交互特征的取舍，但不能直接证明候选斗兽棋 F2 有收益。国际象棋、中国象棋的攻击规则、特征维度和视角不同，也不与“一步可捕获标志”完全等价。当前两个上游均使用较大模型和复杂特征，不能整套复制为本科实验默认设置。

## 3. Pikafish：已确认推理与搜索入口，训练过程仍有信息缺口

[evaluate.cpp](../../reference-sources/pikafish/src/evaluate.cpp#L50) 调用 NNUE 网络，随后做子力与 rule60 等修正；[search.cpp](../../reference-sources/pikafish/src/search.cpp#L1822) 将它用于搜索中的评估。训练模型、快速静态评估与搜索选择走法是分开的。

[README 致谢](../../reference-sources/pikafish/README.md#L128) 声明网络使用 Pika Xiangqi Zero 提供的数据，并注明数据的 ODbL 许可。这只是数据来源声明，不足以证明该版本训练具体使用了哪些标签、混合比例、重评分方法或教师配置。当前源码树中没有找到可还原该发布网络生产过程的完整训练配方。

可参考其稀疏特征、双视角、累加器更新与引擎接口；不能让中国象棋引擎直接给斗兽棋评分，也不能默认 Stockfish 训练器的设置就是 Pikafish 的训练设置。

## 4. doushouqi-engine：能看出流程，但有明确的实现问题

README 的入口为生成 NPZ、训练 PyTorch 模型、导出 NumPy/量化权重，再由引擎加载。实际标签路线有三种：

| 入口 | 实际观察 |
| --- | --- |
| [generate_data.py](../../reference-sources/doushouqi-engine/train/generate_data.py#L54) | 贪心一步选着，加随机探索；局面静态评分转成行棋方视角，再混入固定蓝方视角的结果 |
| [generate_quality_data.py](../../reference-sources/doushouqi-engine/train/generate_quality_data.py#L130) | 使用指定深度 Alpha-Beta 评分，转行棋方视角、加噪声，再按对局进度混入蓝方视角的结果 |
| [generate_balanced_data.py](../../reference-sources/doushouqi-engine/train/generate_balanced_data.py#L95) | 保存选着后的固定蓝方视角评分，加噪声与结果；虽然有 search_depth 字段，所读选着实现直接评估后继局面，没有使用该字段实现多层搜索 |

[train_nnue.py](../../reference-sources/doushouqi-engine/train/train_nnue.py#L109) 用 MSE 拟合 scores。game_result 虽由 Dataset 返回，却没有作为独立损失项使用，结果影响主要来自生成器提前混入 scores。

### 与我们任务直接相关的问题

1. **训练与推理特征不一致。** [get_features](../../reference-sources/doushouqi-engine/src/nnue_features.py#L148) 使用的分支条件实际上始终按蓝红划分棋子，含地形特征，镜像是 180 度旋转。[get_active_features](../../reference-sources/doushouqi-engine/src/nnue_features.py#L181) 却按当前行棋方划分，不含地形，镜像仅翻转行。训练使用前者，[引擎快速评估](../../reference-sources/doushouqi-engine/src/nnue.py#L112) 使用后者；这会改变模型接收的特征语义。
2. **普通与 quality 标签混合视角冲突。** 评分转成当前行棋方视角，结果却保持蓝胜为正；[基本混合](../../reference-sources/doushouqi-engine/train/generate_data.py#L100) 和 [quality 混合](../../reference-sources/doushouqi-engine/train/generate_quality_data.py#L163) 没有按样本行棋方转换结果。例如蓝方最终获胜时，红方样本也加上正的胜负项。另外，基本生成器的行棋方标签与不表达行棋方的训练特征也不一致。
3. **验证集按样本随机拆分。** [train_nnue.py](../../reference-sources/doushouqi-engine/train/train_nnue.py#L94) 直接 random_split；生成数据没有保存 game_id，容易让同一局相邻样本跨训练与验证集。原始棋盘和完整历史也未作为可审计记录保留，不利于规则核验与重提取新特征。
4. **训练与量化推理激活不同。** [model.forward](../../reference-sources/doushouqi-engine/train/model.py#L37) 使用普通 ReLU；[整数推理](../../reference-sources/doushouqi-engine/src/nnue.py#L85) 使用裁剪与平方裁剪。另一条 forward_with_clipping 存在，但所读训练脚本调用的是普通 forward。不能默认导出评分与训练端一致。
5. **规则与原附件冲突。** [can_capture](../../reference-sources/doushouqi-engine/src/move.py#L67) 允许水中鼠直接捕获岸象，原附件明确禁止。所读 Board、走法与搜索核心也未见 7-3、17-5、重复与无进展裁决所需的历史实现；不能把候选当成已符合项目规则的基准。
6. **教师身份受本机文件影响。** [Evaluator](../../reference-sources/doushouqi-engine/src/evaluate.py#L153) 默认尝试加载本机量化 NNUE，存在时与手工分数混合，否则退回手工评估。生成器未明确固定这项选择，实际标签可能随着本机已有权重改变。
7. **最佳权重保存与文档证据有缺口。** 训练脚本用 state_dict().copy() 保存内存中的最佳状态，只复制字典，不克隆张量，后续训练可能改变其内容。数据质量文档中的强度和耗时描述没有在本项目验证，部分多深度与温度策略描述也没有对应当前实现。README 虽声称 MIT，快照没有完整许可证文本。

以上是静态源码证据，不是本次运行得到的报错、棋力或训练结果。保留参考快照作为阅读材料，当前不将其设为可复用训练器、规则基准或可靠教师。

## 对本论文方案的建议

1. 继续围绕斗兽棋局面表示、NNUE 评估与成本开展研究；把“教师模型”明确表述为“监督标签的来源”，不预设需要另训大型网络。
2. 首个训练闭环可采用身份固定、规则明确的评估/搜索评分。保留原始棋盘、状态、独立评分与结果字段，不在生成阶段不可逆地混合；以后需要联合目标时，通过统一视角与尺度的明确配置实现。
3. F1/F2 使用同一批局面、标签和划分。先在开发数据确定特征与容量对照，正式评价保持独立；不沿用候选的按样本随机划分。
4. 参考 FullThreats 的关系编码与变化维护思路，按斗兽棋吃子、水域、陷阱和跳河重新定义。原始特征设计仍未冻结，也不能将移植上游思想本身宣称为原创算法。
5. 模型学习能力、训练/推理一致性、标签质量与最终决策效果分别验证。只有训练误差或候选 README 的强度描述，不能支持棋力结论。

## 资源与离线资料缺口

nnue-pytorch 的 README 声明其完整训练配方数据需要 800+ GB，Docker 构建约 30–60 GB；这些是该仓库文档的规模信息，并非本机实测，也不是我们小型 NNUE 的必需资源。此前本项目约 50 GB 的开发与训练空间预算依赖于自建轻量环境、小模型与十万至百万级局面；若直接采用上游容器或完整训练配方，须重新估算。

当前仍缺：vondele/nettest 的具体配方与数据生成/重评分关联、Pika Xiangqi Zero 数据的字段与生成说明、适用于本项目规则的真实斗兽棋教师或数据。前三份源码已足够支持初步设计讨论，完整标签路线仍待继续查证。
