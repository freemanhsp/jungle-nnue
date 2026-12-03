# 补充外部数据适配接口

更新日期：2026-12-03。

入口为 scripts/adapt_supplementary_data.py，可复用逻辑在 src/jungle_nnue/data/supplementary_adaptation.py。本工具只读取本机资料，解析和严格重放，不联网、不调用教师、不训练、不读取旧开发／确认标签。

## 输入与输出

输入为 download_supplementary_data.py 保存的 jungle-supplementary-acquisition-v1。读取前逐份核对路径归属、HTTP成功、完整状态、字节数和SHA-256；清单身份随输出保存。输出必须使用新目录，禁止覆盖旧结果。原文和归一化大文件均位于Git忽略的artifacts，轻量摘要与规范随Git管理。

输出四类JSONL：mistboard-replays、mistboard-candidates、openml-positions、sustech-positions，以及summary.json。所有候选role=unassigned，不能直接传给只接受jungle-label-task-v1／TRAIN的produce_labels.py。完成联合历史分组、冻结角色和明确采样协议后，再形成正式标注任务。

## Mistboard完整棋谱

只接受唯一明确Moves列表与最终FEN，完整解析每一个记谱项；不能从整页文字宽松提取。FEN须九行七列，并明确行棋方、无吃子计数和完整回合数。来源文件哈希与稳定study/chapter身份绑定。

来源a1～g9坐标按62-((rank-1)*7+file)转为项目索引；红方映射正方，黑方映射负方，标准摆法与项目规则逐子对应。这是整体180度转向，不是只翻转行号。参考契约来自固定本机misty-jungle的engine.rs，不能把其他来源沿用同一变换。

从明确标准开局及0/0计数开始重放，逐步检验合法性、换方、计数与终局。项目Game日志再由独立全目标规则重放核验每步哈希和最终裁判。记录原走法、原FEN、重放日志、错误位置和最终四字段检查，不改原文。

状态为verified、verified_terminal_side_normalized、final_metadata_conflict、illegal_replay或parse_error。四字段一致且完整重放通过的verified记录进入候选文件。2026-12-03用户授权恢复32份尾部行棋方冲突：仅在完整走法通过项目和独立重放、最终棋盘／两计步字段一致、最终裁判明确为入穴胜、来源行棋方等于刚获胜走棋方时，登记verified_terminal_side_normalized并恢复终局之前的非终局候选。

原始source_fen及final_checks保持不变，原文不改；terminal_side_normalization逐项保存来源值、重放值、仅调整行棋方的归一化FEN、独立终局证据和候选范围，并随候选来源传递。归一化FEN不用于重放或替代教师标签。非终局冲突、其他最终字段矛盾、非法走法和终局后继续走棋仍隔离；终局状态不进入候选。

来源因重复或无进展等规则终止，不等于项目标准规则已终局；本工具不复用其胜负标签，不自动继续生成棋步。完整来源走法可停在项目非终局状态，候选再由冻结标准教师另行评分。

候选只取第17步及之后的非终局状态，沿用公共前16步不训练的已有口径，保存完整initial和历史moves。所有成功重放棋谱（包括元信息冲突隔离记录）按post-prefix棋盘／左右镜像族作本批保守连接；local_group_id只是本批分组，不能代表已和旧材料联合隔离。未分配TRAIN/dev/confirmation，无新标签。

## OpenML来源残局

严格校验七列ARFF结构、整数范围、同格冲突与w/b/d类，保留双方原始strength/file/rank、来源类别和行号。动物语义参照本机Leiden系源码与对应论文：0鼠、1猫、2狼、3狗、4豹、5虎、6狮、7象；当前包实际不含狼狗。

论文说明白方先行、坐标底向上，但未取得绑定此次ARFF的实际导出链，不能据此宣称每行的STM和数值rank方向已证明。board_candidate、side、ply、no_capture、history均为null；不凭默认值构造标准完整局面。

来源无走法判和及残局无限期真值与项目标准有界规则不同；source_class保留为来源监督，绝不写成标准教师W/L/D。

## SUSTech测试棋盘

严格读取连续Board编号、全部Builder棋子声明和唯一setNextMovePlayer；未知语句、重复落格及不符合项目静态几何的棋子拒绝。BLUE映射下方正方，RED映射上方负方，整数索引沿用0～62；来源文字坐标和标准开局提供独立锚点。

Board 1明确标为Standard starting position，且逐子和先手与项目标准开局一致时，保存0/0与空历史的完整初始日志。它属于公共标准开局，不自动产生训练行。其他19个测试棋盘保留未知计数和历史，不能填零冒充真实标准对局状态。

本版不把XLSX统计解析为局面标签；统计表没有完整走法，不能算作额外完整对局。

## Leiden与BrainKing边界

Leiden只登记本地retrograde.tgz哈希及成员，不提取执行；该包是源码，不含已生成残局库。简化Jungle Checkers论文也不能混入7×9斗兽棋。

可选--brainking仅对candidate_games.jsonl取得一次只读字节快照，登记行数和哈希；不访问SQLite、不启停采集、不改锁或输出。本版不宣称已适配没有真实原文样本的BrainKing棋谱；若未来取得记录，仍须先独立绑定其初始摆法、方向、完整走法和规则。

## 运行

在主项目目录运行：

    python3 -B scripts/adapt_supplementary_data.py --output artifacts/data/jungle-extra-adaptation/v4 --mistboard-only

--mistboard-only只重建棋谱／候选两份JSONL，其他来源标为not-reprocessed，避免重复产出OpenML大文件；输入原文绑定仍核对。省略该选项可适配全部三类原文。省略--brainking则完全不读取该采集输出。新设备需先取得输入原文；旧输出始终保留，重复运行需换版本目录。metadata_conflict有明确隔离计数，不使其他合格来源失败；parse_error或illegal_replay保存报告后返回失败。

风险测试入口：

    python3 -B -m unittest discover -s tests -p 'test_supplementary_adaptation.py' -v

