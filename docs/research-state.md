# 研究状态与未检验问题

更新日期：2026-12-03。事实截点：0028已执行并收束，15条训练轨迹、唯一新确认和128盘完整共同搜索全部核验，所有权重冻结。

本文件是简短交接入口，配合[项目目标](project.md)、[项目状态](status.md)及[实验索引](experiments/README.md)阅读。真实结果和冻结证据优先于旧计划；外部账本原文见[归档](external-reviews/2026-12-03-ai-review-research-state-ledger.md)，本地意见见[审查](experiments/2026-12-03-research-ledger-assessment.md)。不根据本文件直接启动未冻结的训练。

2026-12-03新增[标签生产与外部局面方案审查](experiments/2026-12-03-data-label-production-assessment.md)：已有常驻教师／完整请求缓存键，需补持久化任务与来源适配。建议最小可恢复工具作为工程支撑，保留新实战错选诊断；原文扩量菜单未冻结，未执行下载、标注或新训练。

## 当前研究主线与固定事实

论文主线是适合斗兽棋的NNUE特征、局面估值与实现，用户同时希望模型具有可用棋力。当前没有普通人胜率或Elo证据，手工评价不是人类水平标尺。

- F1已有所属方×动物×具体格子，1008地址、H64、17上下文、65,859参数；不是只数子力。
- 当前监督固定为Dandelion 3.1 V201-64、标准scoring0/DRAW/NONE、STM的W/L/D；训练soft CE，报告KL，搜索用W−L，终局由规则先裁。
- 12.63GB原包累计32,066条唯一来源记录进入过已执行TRAIN集合；[六分片回收统计](experiments/recovery-audit/results.md)后累计接触381片（368适配审查＋13仅公共输入），仍有1,946片没有数组检查记录。706新增旧候选及其他规则／stage1观察尚未成为标准TRAIN；此前用量见[复盘](experiments/2026-12-03-data-usage-recap.md)。5750是0026固定教师TRAIN，0028每臂6134；两者不是整个原包剩余能力。兼容标准标签复用，不清零上下文后沿用不同目标。
- 旧C为5750有效TRAIN／336分量，dev544／32；旧确认604／32已观察。0028复用C的TRAIN，每臂新增384行／64分量，合计6134行／400分量；新dev730／32、新确认725／32。所有已观察确认不再用于模型或方案选择。来源见[0026](experiments/f1-data-scale/results.md)、[0028](experiments/search-leaf-transfer/results.md)。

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
| 新叶子目标是否与短期证明一致 | 旧5个必败叶子直接教师主类正确；新确认87个两步证明局面主类矛盾0，不代表更深／全域教师资格 | [0028](experiments/search-leaf-transfer/results.md) |
| 普通／叶子采样是否带来收益 | 新增优化质量16%的成对配方，L−O叶子KL和同子力regret主区间均含零；没有可靠收益 | [0028](experiments/search-leaf-transfer/results.md) |
| 当前标准任务的完整T是否有效 | 同完整架构PT−P整体KL为+0.097293，98.75%区间完全大于零；当前配方拟合退化，regret未确认收益 | [0028](experiments/search-leaf-transfer/results.md) |
| 更低拟合误差是否保证棋力 | CAP平均KL最低，128盘共同搜索没有稳定收益；P仍有高置信度错向，因果关系待定位 | [0028](experiments/search-leaf-transfer/results.md) |

“不重开”是避免重复昂贵研究；具体新标签矛盾、接口变更或新代码仍需必要核验，不能用历史通过代替新分布质量检查。

## 当前真正未验证的问题

| 候选问题 | 证据／唯一主要干预 | 当前状态与下一步 |
|---|---|---|
| 新实战错选是否由学生严重误估引起 | 固定P／F1新败局，核对全部合法候选和实际PV叶子的教师排序／稳定性／学生评分 | 下一建议为只读开发诊断；确认案例不能直接归因为比赛失误，后续协议未冻结 |
| 静态拟合与搜索排序为什么分离 | 已有较低平均KL但棋力未改善的事实；目标、罕见错向与搜索边界尚未区分 | 先定位错误，再选一项采样／校准／排序或战术延伸干预，不同时开启新训练菜单 |
| T退化来自稀疏支持、组合泛化还是优化 | 参数近匹配CAP拟合更好，总参数量不是充分解释；仍未控制有效容量 | 当前同架构消融已收束；有具体支持／正则化假设后再另立协议 |
| 材料共享、量化与局部增量 | 完整分析存在，浮点核心和共同搜索已验收，尚无稳定棋力收益 | 部署效率与新特征分开研究，不扩大已完成0028变量 |
| 普通人棋力／可靠Elo | 当前手工比赛不能替代 | 模型与共同搜索可靠后设计对应评价 |
| 标准标签能否长期积累并跨批次续跑 | 已有标签语义／常驻调用／请求去重；缺持久化事务队列，外部采集候选还需来源与规则适配 | [新工具审查](experiments/2026-12-03-data-label-production-assessment.md)建议先做最小单worker队列，不默认开启扩量训练 |

0028已依次收束采样与同架构特征主实验，不把采样显著性设为必须通过的门。原Pikafish E0～E6是历史候选菜单，当前结果不能用于反复重开同样的P／PT比较；保留[修订计划](experiments/pikafish-feature-redesign/plan.md)作为形成协议时的依据。

## 实验连续性维护

新的正式实验完成后补一行：编号／日期、问题、唯一干预、已复用门、有效行与关联分量、主要指标、证据路径、适用范围、收束状态、下一个未检验假设。没有实际运行就保留候选标记，不预造结果。

保持旧TRAIN／dev／确认角色，按联合分支及镜像关联图隔离；种子数量不增加独立棋局量。若采样确认已用于选择后续特征数据，则后续需要新的独立确认；或者开发阶段统一选择，全部模型冻结后再统一一次新确认。

0028／2026-12-03：复用已有教师总体能力门，直接抽查新叶子后依次比较普通／叶子采样及同架构P／PT；每臂6134TRAIN／400分量，725确认／32分量，四项主比较只有PT−P KL区间完全大于零；128盘共同搜索没有可靠棋力收益。已收束，完整证据及限制见[最终报告](experiments/search-leaf-transfer/results.md)和[决策](decisions/0028-search-leaf-transfer.md)。下一问题是固定模型的新实战错选定位，尚未启动新训练或评分。
