# 四模型共同搜索施工与成本门禁

记录日期：2026-12-01。依据[0024](../../decisions/0024-standard-feature-matches.md)。

standard_matches.py复用已验证的共同搜索、完整对局与PV／终局核验接口，新调度支持存在性／位置／共享／容量四条件，旧规则、搜索和评价契约不修改。CLI为scripts/run_standard_matches.py，配置为[standard-matches-v1.json](../../../configs/experiments/standard-matches-v1.json)。

先提交实现／协议，运行probe；将实际cost.json逐字节归档并提交后才可run，入口核对Git成本副本。按冻结成本选择完整2／4层，完成32盘后verify核验全部棋谱与关键声明。新产物放artifacts/runs/standard-matches/v1，轻量成本／结果／核验放本目录。

比赛是共同深度的开发参照，不保证同时间／同节点。仅四个相关开局，也不直接证明新特征泛化或人类棋力；模型与教师目标的概率指标、走法指标和对局成绩分别解释。
