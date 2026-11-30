# 双目标观察与独立 E 准备

更新日期：2026-11-30。依据 [0014](../decisions/0014-supervision-feature-study.md)，实现入口为 scripts/prepare_paired_supervision.py，协议为 configs/data/paired-supervision-v1.json。

旧观察 schema 保持 jungle-observation-wld-v1，新增 paired_schema=jungle-paired-search-outcome-v1。target_wld、weight、棋盘、17 公共值、历史与源身份不改写；search_wld 为当前行的 globalTargets[16:19]，严格拒绝负值、超过 1 或总和偏差超过 1e-5，除以原总和消除 float32 舍入。source_search_wld 保留原值。raw_nn_winloss 只是标量参照，不构造 W/L/D。

metadata 保存生成模式、起始步数、网络更换、预分析五项全局值及平面 39 的单一坐标。mode=5 且当前步数等于起始步数的 hint 行排除；所有候选仍用于保守的关联图。教师信息不进入模型输入。

输入仍为 stage=0、scoring=0/DRAW/NONE、标准棋子数量、主对局、非强制截止、正权重及空同子历史。数值数组只读固定三项，验证 NPY header、dtype、shape、行上限和完整 CRC。历史已审查分片只对满足必要规则／来源条件的行重新进行语义解码，不声称重新逐行审查全容器。小型用例对照原流式候选器验证必要筛选没有漏掉合格行。

E 先由 ZIP 中央目录确定可用时期和首八个未使用成员，再等距选十期；明确名单与全部 282 个历史成员排除项在抽取前提交。单成员 16 MiB、候选 100,000 行上限保持固定。新材料不扩充训练。

关联图包含所有历史来源候选、旧准备材料及新候选，以 game hash 和棋盘／左右镜像相连。E 只保留完全不连接历史的分量；旧训练如连接旧非训练材料则隔离。graph-anchors.json.gz 保留实际边和历史角色供独立重建。分量 ID 为所在分量最小 game hash。

manifest 记录身份、排除、状态核验、门槛与复用指纹。旧硬目标结果只有在顺序、可见输入、标签、权重、来源、分量及训练协议均相同时才可复用。准备阶段不推理 E、不以 E 的结果分布或教师误差选模型；scripts/verify_paired_data.py 只复核保存身份、标签归一化及图隔离。大文件均在 artifacts，轻量证据随后归档。
