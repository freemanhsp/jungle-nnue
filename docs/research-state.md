# 研究状态与未检验问题

更新日期：2026-12-03。事实截点：0028已授权，直接教师／生成／完整关系实现与成本门完成，TRAIN/dev标注进行中，新确认尚未评分。

本文件是简短交接入口，配合[项目目标](project.md)、[项目状态](status.md)及[实验索引](experiments/README.md)阅读。真实结果和冻结证据优先于旧计划；外部账本原文见[归档](external-reviews/2026-12-03-ai-review-research-state-ledger.md)，本地意见见[审查](experiments/2026-12-03-research-ledger-assessment.md)。不根据本文件直接启动未冻结的训练。

## 当前研究主线与固定事实

论文主线是适合斗兽棋的NNUE特征、局面估值与实现，用户同时希望模型具有可用棋力。当前没有普通人胜率或Elo证据，手工评价不是人类水平标尺。

- F1已有所属方×动物×具体格子，1008地址、H64、17上下文、65,859参数；不是只数子力。
- 当前监督固定为Dandelion 3.1 V201-64、标准scoring0/DRAW/NONE、STM的W/L/D；训练soft CE，报告KL，搜索用W−L，终局由规则先裁。
- 12.63GB原包在旧任务使用过数万行，仍有未适配成员；5750是当前固定教师任务的训练规模，不是整个原包剩余能力。兼容标准标签复用，不清零上下文后沿用不同目标。
- 当前C为5750有效TRAIN／336分量，dev544／32；旧确认604／32已观察，不再用于模型或方案选择。来源见[0026](experiments/f1-data-scale/results.md)。

## 已得到的答复：有新具体问题才重开研究

| 问题 | 已有答复及范围 | 入口 |
|---|---|---|
| 工程是否基本可运行 | 规则、映射、搜索、训练及独立导出通过多轮核验；改代码仍做针对性回归 | [0015](experiments/rules-search-baseline/results.md)、[0027](experiments/decision-selection/results.md) |
| 教师是否有基本能力 | 有界实战与终局案例通过；不等于所有新标签可靠或人类棋力认证 | [0018](experiments/teacher-interface/results.md)、[0026](experiments/f1-data-scale/results.md) |
| 软监督是否值得保留 | 0014同硬结果评价支持F1来源软训练改善；不是全部任务定理 | [0014](experiments/supervision-feature-study/results.md) |
| 皮卡鱼机制是否已试过 | 旧任务已试完整关系／镜像／双视角／乘积／单头与16头；全组合未通过，部件有线索 | [旧迁移](experiments/pikafish-adaptation/results.md) |
| 优化是否完全不动 | 多轮末端TRAIN误差接近零，dev恶化；存在过拟合 | [0026曲线](experiments/f1-data-scale/results.md) |
| 原包预训练是否默认有益 | 0025确认反转，不能设为默认；不否定全部预训练 | [0025](experiments/nnue-training-method-transfer/results.md) |
| 548→5750能否保证棋力 | 概率均值改善，校正区间含零，64盘未见棋力收益；更大规模未排除 | [0026](experiments/f1-data-scale/results.md) |
| 只换选点是否有效 | 指定11点和KL护栏内三个种子都选epoch8，权重相同 | [0027](experiments/decision-selection/results.md) |
| 排序辅助是否已试 | 32稳定对的一套原型无稳定开发收益，不是所有排序目标无效 | [0027](experiments/decision-selection/results.md) |
| 是否全部由未见位置ID导致 | 21实际PV叶子ID全见过，仍有5个两步必败误估；组合／分布／表达仍未知 | [0027](experiments/decision-selection/results.md) |
| 搜索加深是否能解决全部 | 排除部分短期败着，但共同四层没有普遍补救 | [0017](experiments/search-depth-matches/results.md)、[0027](experiments/decision-selection/results.md) |

“不重开”是避免重复昂贵研究；具体新标签矛盾、接口变更或新代码仍需必要核验，不能用历史通过代替新分布质量检查。

## 当前真正未验证的问题

| 候选问题 | 证据／唯一主要干预 | 当前状态与下一步 |
|---|---|---|
| 新搜索叶子的教师目标能否支撑监督 | 0027只有叶子规则证明／学生评分，未直接给5个必败叶子教师打分 | 小范围新状态目标一致性抽查待实施；不重做总体教师对抗 |
| 普通采样与叶子采样是否不同 | 固定F1／标准标签／预算，在同源新轨迹比较C+O与C+L | 一次有界候选；样本、隔离、权重和资源尚待冻结 |
| 当前标准监督下T是否有增益 | 相同完整架构、H、双视角、镜像、乘积、后层、上下文，只开／关T | P-complete／PT-complete＋预定容量对照；未训练 |
| 材料共享、量化与局部增量 | 完整分析存在，当前核心标准收益未验收 | 作为后续阶段，不扩大本轮变量 |
| 普通人棋力／可靠Elo | 当前手工比赛不能替代 | 模型与共同搜索可靠后设计对应评价 |

采样假设与特征表达可以同时成立；收束采样后应回到特征主实验，不把采样显著性设为必须通过的门。原Pikafish E0～E6是历史候选菜单，当前优先同架构P／PT直接比较，详见[修订计划](experiments/pikafish-feature-redesign/plan.md)。

## 实验连续性维护

新的正式实验完成后补一行：编号／日期、问题、唯一干预、已复用门、有效行与关联分量、主要指标、证据路径、适用范围、收束状态、下一个未检验假设。没有实际运行就保留候选标记，不预造结果。

保持旧TRAIN／dev／确认角色，按联合分支及镜像关联图隔离；种子数量不增加独立棋局量。若采样确认已用于选择后续特征数据，则后续需要新的独立确认；或者开发阶段统一选择，全部模型冻结后再统一一次新确认。

目前已授权按[0028协议](experiments/search-leaf-transfer/protocol.md)连续执行，准备事实见[验收](experiments/search-leaf-transfer/preflight.md)。上方“当前真正未验证”表保留形成协议前的问题；正式训练、一次新确认与比赛结果完成后统一更新。
