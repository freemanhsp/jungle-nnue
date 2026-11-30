# 其他仓库怎样评价纯模型：曲线、源码与证据边界

审查日期：2026-11-30。起始问题：既然最终走法由搜索决定，单独看 NNUE 的局面预测是否还有意义？其他仓库的纯模型输出效果如何？

结论：纯模型评价有必要，用于判断是否学到信号、是否泛化以及错误出现在哪里；它不能单独代替候选走法质量与完整对弈。不能用“还没接搜索”解释掉现有泛化问题，也不能假设搜索一定能修复较差的评价。此前没有在本项目上运行外部发布网络作同口径预测比较，本次仍只有本地静态阅读与作者图片检查。

## 1. 找到了哪些实际材料？

| 资源 | 本次实际看到什么 | 可以得出什么、不能得出什么 |
| --- | --- | --- |
| KataGo-AnimalChess | animalchess3 下保存的训练/验证损失图；网络评价及训练指标源码 | 确认作者留存了纯网络学习曲线；没有取得匹配的原始日志、完整运行配置和发布权重绑定，不能与我们的 CE 直接排名 |
| official-stockfish/nnue-pytorch | 评分/结果监督、损失定义与训练说明 | 说明 NNUE 同样需要训练与评价质量检查；本次材料不足以给出其发布网络在我们任务上的误差或“正常 CE 范围” |
| scikie/doushouqi-engine | 独立 evaluate_model，记录评分 MSE 和 MAE，按验证损失选模型 | 有纯模型评价实现，但不是取得了一份可复核的性能报告；随机按行划分及此前发现的训练/推理不一致限制其参考价值 |
| MistyJungle 作者报告 | 学习残差评价最好的版本仍约低于手工评价 70 Elo | 这是接入搜索后的作者对战报告，不是纯模型准确率；不能当作本项目复现实验 |

源码固定版本沿用 [manifest](manifest.json)：KataGo-AnimalChess f7743af9e29bdc27c1dcef17e42086edf07cb076；nnue-pytorch 33f19756ec2decd9c9e4b4abbfacf2ea0264cef8；scikie 272378eb0b195bbaf09cd29a57d83db1a5587824。Pikafish 专用发布训练配方仍未取得，不能把 Stockfish 训练器当作其已验证配方。

## 2. KataGo-AnimalChess 的曲线具体说明什么？

原图为 [scripts/animalchess3/loss.png](../../reference-sources/katago-animalchess/scripts/animalchess3/loss.png)，尺寸 1200×10800。第二子图标注 lvloss，含 b10c384n.train、b10c384n.val、b10c384n.val_swa0、b10c384n_sgd.train、b10c384n_sgd.val。最后一条验证曲线在后段约为 0.67～0.74；这是读图近似，不是日志精确统计。图上较早的普通 train/val 存在明显差距，后段 SGD 的 train/val 更接近。该观察不能单独归因于优化器，因为训练阶段、数据、权重与其他条件没有固定对照记录。

当前 [指标函数](../../reference-sources/katago-animalchess/scripts/animalchess3/trainsgd/metrics_pytorch.py#L66) 对价值三分类 CE 乘 1.20 和传入权重；[调用部分](../../reference-sources/katago-animalchess/scripts/animalchess3/trainsgd/metrics_pytorch.py#L481) 使用 globalTargets 的 0:3 作为目标，并将行权重与额外 value_weight 一起传入。额外权重由 [数据处理](../../reference-sources/katago-animalchess/scripts/animalchess3/trainsgd/data_processing_pytorch.py#L93) 的采样掩码及逆采样比例产生。[日志累计](../../reference-sources/katago-animalchess/scripts/animalchess3/trainsgd/train.py#L782) 按 batch_size 累计分母。

因此，即便当前代码对应某条日志，它记录的值也不能直接当作本项目的分量等权 CE；数据规则、样本分布、标签及划分同样不同。不能把图上 0.7 简单除以 1.2，就声称已得到与本项目可比的 CE。

还有来源绑定缺口：当前 [view_loss.py](../../reference-sources/katago-animalchess/scripts/animalchess3/trainsgd/view_loss.py) 配置为三个指标与 b10c384n/b10c192n 两个目录，和已存九子图及 SGD 图例不完全一致。本地这段目录没有取得 metrics_train.json/metrics_val.json；不能证明当前绘图与指标代码就是该图的生成版本，也不能将该图视为 Dandelion 3.1/4 发布权重的验收表。

图中另有 pacc1 类策略准确率；当前 [计算入口](../../reference-sources/katago-animalchess/scripts/animalchess3/trainsgd/metrics_pytorch.py#L658) 比较模型最偏好的走法与目标策略最大项是否一致。它不是胜负和分类准确率，不能拿来和本项目的结果准确率比较。KataGo-AnimalChess 的网络是 CNN，不是 NNUE。

## 3. NNUE 与 Misty 的材料如何使用？

Stockfish 训练器的目标和尺度已在 [专项核对](2026-11-30-pikafish-training-objective.md) 说明。不同损失不能直接横比；NNUE 没有通用的“CE 低于多少就能超过普通人”标准。公开原理说明也强调 [评价精度与速度的取舍](../../reference-sources/nnue-pytorch/docs/nnue.md#L262)：更大的网络即使估值更准，也可能因运行较慢而抵消实战收益。

scikie 的 [evaluate_model](../../reference-sources/doushouqi-engine/train/train_nnue.py#L49) 在不计算梯度的条件下统计评分误差；[训练部分](../../reference-sources/doushouqi-engine/train/train_nnue.py#L91) 按行随机划分并使用 MSE。此前的 [源码审查](source-review.md) 已记录特征、激活、视角和划分问题。本次没有运行它，也不将 DATA_QUALITY.md 中的“业余中级”等描述升级为已测人类棋力。

[Misty 报告](web-text/misty_jungle_engine.txt) 给出学习评价接入搜索后的负面结果，其归因为作者的解释，并非本项目对原因的验证。它提醒我们：搜索与评价需要共同验收，不能从网络存在或标签更复杂推断棋力提高。

## 4. 原始数据能帮助做更直接的比较吗？

可以作为后续诊断入口。[computeNNRawStats](../../reference-sources/katago-animalchess/cpp/program/play.cpp#L767) 直接调用神经网络评价，取 whiteWinProb−whiteLossProb；[写入器](../../reference-sources/katago-animalchess/cpp/dataio/trainingwrite.cpp#L464) 将其转到行棋方视角后放入 globalTargets[57]。该字段已列于 [适配规范](../specs/katago-v201-adapter.md)，与 16:19 的搜索三概率不同。

后续可在明确规则、共同样本与来源分组下，对照生成时原始网络值、搜索值和本项目模型值，评价对最终胜负差的误差，并按局面阶段分析。这能帮助判断来源网络本身的误差及搜索估值的变化，但尚未执行。单个 W−L 不能还原三类概率，因此无法据此计算原网络的三类 CE；需要完整输出时仍须运行适配后的对应网络。

生成网络版本、其是否训练过相关材料、完整状态与不同效用的对应也未完全确认。这类历史字段比较只能作为来源诊断，不能自动视为未见数据上的公平模型比赛，更不能当作最优博弈真值或不可超越的性能上限。

## 5. 对本项目评价方式的建议

保留三层证据：局面层用同口径结果误差、校准和相应常量基线；走法层在合法状态下检查候选排序、明显漏着，以及相对经过核验的参考分析的损失；对弈层在共同搜索、规则和预算下比较实际得分与成本。参考引擎的推荐仍是参考，不把有限搜索结果都叫唯一正确走法。

现有 CE 检验属于第一层，仍然有效；它暴露的过拟合和独立确认不足不能忽略。后两层可以解释这些误差如何影响决策。搜索可能发现评估器漏掉的战术，也会使用错误估值，不能预设它必然补救现有问题。

本次仅补充资料事实，不修改已结束实验，不读取 A/B/C 样本或启动新训练、外部模型推理。下一阶段的 [可对弈路线](../experiments/2026-11-30-playing-strength-roadmap.md) 可在教师接口核验中同时记录纯网络与搜索输出，具体诊断材料和协议另定。
