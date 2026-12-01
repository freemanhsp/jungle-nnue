# 标准教师模型冻结与评价契约

更新日期：2026-12-01。实际协议见0022～0024及各配置。

训练断点schema为jungle-standard-teacher-checkpoint-v1，绑定spec／seed／step／model／manifest_sha256；仅含选定模型，不宣称保存优化器状态可无缝续训。四条件语义为presence-h64、f1-h64、shared-h64、capacity-f1-h72。

便携权重继续采用既有F1或128共享捕获浮点JSON。存在性展开至1008位置索引，保持原函数；provenance精确包含训练协议SHA、condition、seed、step。新PortableEvaluator检查模型文件SHA与provenance，不扩展旧FrozenEvaluator只接受历史模型的契约。

冻结清单jungle-standard-teacher-frozen-models-v1记录全部12断点／便携权重路径及SHA、训练协议／数据／核验／确认结构身份。比赛种子1729在确认前固定。

确认只使用预分配整盘／关联分量。教师目标为当前行棋方选子阶段根WLD，终局由规则精确处理且排除静态模型指标。每盘非终局锚点／分支各半，分量等权。KL为软CE减教师熵；效用为P胜−P负，子局面走法比较需反向换方。高差组限全非终局且效用差≥0.05，预测并列按各并列走法平均教师效用／成功率计分。

新确认结果为jungle-standard-confirmation-v1；恢复报告允许elapsed_seconds为null并显式记录缺失／恢复原因，不补造时间。保存原请求／响应／预测，恢复不重新评分。

共同比赛jungle-standard-feature-matches-v1绑定预定配对、开局、实际成本、完整目标深度和原始棋谱；截断不落子。小分量／相关开局只作探索性比较，不用教师KL、得分率或单例声明普通人棋力。
