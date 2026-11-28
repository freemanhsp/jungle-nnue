# 冻结保留测试评估

日期：2026-11-29。适用于 [0007 决策](../decisions/0007-frozen-observation-holdout.md) 的 shared-relations-holdout-v1。源码为 src/jungle_nnue/holdout.py，薄入口为 scripts/evaluate_reserved.py，配置固定数据和九份已选择权重的身份。

评估器只依赖标准库、已验证特征提取和 CPUModel；不导入训练器或 PyTorch，不更新权重。协议必须位于主项目、逐字节匹配 HEAD，Git 工作树必须干净。先核对数据 manifest、旧划分隔离、来源筛选未评估 test 标记，以及九份模型/断点/结果 SHA-256；check-only 到此结束，不打开 test 文件。真正评估再核对 test 大小/哈希、行数/分量数、输入语义、三类硬标签及有限正权重。

每行 CE 为 -ln(max(1e-12,p_true))，准确率取 W/L/D 首个最大概率类，Brier 为三个类别平方差之和。行指标按原权重平均；每分量先按其行权重求 CE，再对分量等权。结果保存每分量 CE、三种子均值及样本标准差、配对差值与冻结重采样区间、常量基线和预定诊断子集。

输出目录必须不存在，使用临时目录完成写入后整体改名，避免覆盖首个结果。保存九份包含完整 source/group_id/target/weight/probability 的 test JSONL、各预测文件哈希、冻结协议副本、代码/Git 和平台版本。结果本身不决定新训练。再次复现可写新的目录，但仍是同一已观察 test 的复现，不能充作新的独立评价。

上线前用九份已保存 full dev 预测核对独立评分：15,300 行的主/行指标最大差异 1.5456e-8，每分量 CE 完全一致；测试文件没有被该验证打开。开发模型已有 CPU/Torch、断点/导出核对，不重复训练或完整档案扫描。
