# 首次新保留评价冻结

39 次训练在 89fb8af 的干净工作树完成，约 242.29 秒，全部 20 轮预算执行完毕；按最早 dev 最小值保存。主问题仍为事前完整组合同时超过基础 F1 与近等参数 F1，不依据开发结果更换。

当前 dev 主 CE：F1 0.965367、镜像 0.971155、完整组合 1.108491、近等容量 1.011020。完整组合三个种子都选 epoch0，后续训练未改善 dev，因此本轮所评完整组合是所选初始化状态；不能写成训练后强模型。其余 36 次都选训练后权重。完整 13 组结果见 [开发摘要](development-summary.json)。

全部 dev 和固定前 256 行 train 共 76,284 行独立 CPU/Torch 检查，最大概率差 6.3767e-7、保存重载差 0。保存 dev 66,300 行、曲线最小值、产物/来源哈希独立重算，指标最大差 3.5100e-8；见 [开发复核](development-verification.json)。复核不重新推理或读取 test。

首次新 test 推理前提交 [冻结协议](../../../configs/experiments/pikafish-adaptation-holdout-v1.json)，绑定准备报告、新 test 文件、训练摘要和 39 份所选 checkpoint/JSON/result 哈希。标准库评估器检查 HEAD 一致、工作树干净、权重及数据哈希；check-only 不打开 test。随后各模型在同一 8,322 行/229 分量推理一次，保存全部逐行预测。

主比较按三种子平均的配对分量差，对 combo_full 减 f1、减 f1_capacity 分别进行事前 2000 次 bootstrap；两个95%区间上界都低于0才支持同时收益。其他组完整公开为诊断，不能借新 test 挑组后宣称确认。所有结论限制于来源观察任务，不代表最优值、完整附件规则或棋力。

运行：从主项目执行 scripts/evaluate_pikafish.py，dataset 指向 artifacts/data/pikafish-task-v1/prepared，training 指向 artifacts/runs/pikafish-adaptation/v1，output 指向新的 artifacts/runs/pikafish-adaptation/holdout-v1。完整命令参数见脚本帮助。输出已存在则拒绝覆盖；不重训、不改特征/超参数或选轮规则。
