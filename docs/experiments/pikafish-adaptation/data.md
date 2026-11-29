# 新保留集如何取得？

数据准备在 a8349b8 的干净工作树执行。沿用本机已校验 12.63 GB 归档，未联网、未重新校验整包 SHA、未展开全部归档。

固定五个未使用相邻时期各前八份，共 40 NPZ、225,708,616 字节；逐成员 CRC/哈希核对。逐行检查新来源 1,919,199 行，筛出 8,597 行。历史 80 份的 3,821,501 行按原过滤重新生成锚，包含旧 test 所属局；不打开历史 test.jsonl 或旧模型输出。早期开发材料也纳入保护。

完整抽样图排除与任何历史锚相连的 275 条新候选，余下 8,322 行/229 对局/229 分量作为新 test。没有新桥接原 train/dev，因此原 11,156 行/335 分量 train 和 1,700 行/62 分量 dev 保持；分量名称按联合图规范化。三组同局、棋盘镜像族、分量交集全部为 0。

图隔离针对已抽样材料，未检索归档其余全部行，不能保证未抽样局面的隐藏连接。新保留集是相同外部来源相邻时期的观察检验，不是其他策略泛化、完整附件规则或棋力检验。准备阶段生成观察和来源统计，不运行任何模型或据 test 选择特征。

完整来源见 [source-manifest.json](source-manifest.json)，准备报告见 [dataset-manifest.json](dataset-manifest.json)。本轮 train/dev/test 留在 artifacts/data/pikafish-task-v1/prepared/。训练配置明确绑定准备报告 SHA，见 [固定训练 JSON](../../../configs/experiments/pikafish-adaptation-v1.json)。

复现命令从主项目运行，依次执行 sample_dataset.py 与 prepare_pikafish_task.py，参数见 [计划](plan.md) 和对应脚本帮助；输出目录存在即拒绝覆盖。旧来源、准备数据及实验不修改。
