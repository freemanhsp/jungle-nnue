# 完整规则与上下文：首轮核验

核验日期：2026-12-01。事前规则/计划记录日期为2026-11-30。

规则、不可变完整状态、快照撤销、严格日志重放和V201上下文已实现于 src/jungle_nnue/engine。7项风险用例检查初始摆法、合法性独立分支、白方方向、计数/终局优先级、重复NONE、撤销/篡改和输入状态边界。

本地Apple clang21编译最小适配器，调用未改动KataGomo快照的 scoring0合法性、NONE走后终局和fillRowV201。258个局面、116,802个起终点候选均一致，17项float32上下文最大差0。包含6个事前关键局面/换方、240步有界随机轨迹及计数上限/禁用案例。证据为 [source-check.json](source-check.json)。

适配器只提供最小Board/History，不调用来源走子状态演化、网络或完整搜索。无合法走法按来源强制pass输棋等价处理。手算测试验证本项目完整走子计数与恢复；不能据此声称民间规则、来源完整引擎或生产棋力已验证。

从主项目复现，输出存在时拒绝覆盖：

    python3 -B scripts/check_engine_reference.py --output artifacts/runs/rules-search-baseline/new-source-check.json

默认测试不编译来源，规则快速测试：

    PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_engine_rules.py' -v
