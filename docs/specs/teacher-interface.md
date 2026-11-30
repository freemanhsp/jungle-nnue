# 外部教师完整状态与输出接口

规范日期：2026-12-01。依据[0018及验收](../experiments/teacher-interface/results.md)；目前限定本地V201模型的有界开发验证，不是通用引擎服务。

输入为每行一个JSON，字段严格为id/initial/moves/visits。initial使用已有[完整Position](position-format.md)，规则固定400总手/200无吃子、scoring0/DRAW/NONE，ply最多400；moves为完整source→target整数格数组，visits为1至64。Python入口先验证每步合法；原生桥恢复初始棋盘/行棋方/计数及对应Zobrist哈希，再按两阶段重放。选子时棋盘/计数/行棋方保持，落点后总计数加一、吃子时无吃子数归零、否则加一，再换方。不得使用GTP setfen代替这条路径。

原生响应包含id、完整当前棋盘/side/ply/no_capture/stage/selected_source、每个重放转移的selected/completed、history_halfmoves、完整合法棋盘moves和绝对winner（null/0/1/−1）。无棋盘走法的败局映射为−side；本项目不把来源PASS加入完整棋盘走法集合。

global64与spatial48x9x9保存来源fillRowV201的NCHW输入：棋子通道按当前方/对方，但此处坐标仍为绝对棋盘，右两列为填充；来源NNEvaluator在后端处理白方Y翻转。common_globals截取[8..21,23,24,25]，与本项目17个公共输入逐项核对；NONE历史为空。教师输入含来源规则预分析，不能当作F1/CNN输入相同的证据。

非终局输出neural_system.white_wld与side_wld（胜/负/和），来自来源NNEvaluator的规则预分析、softmax和白方视角恢复；不是纯logits。search_stages分别记录选子/落点的chosen_square、white_wld、visits、seconds和半步PV。每段新建搜索，原始确定性SearchParams默认值，仅覆盖visits/playouts、30秒保护和节点表分片；一线程、无随机对称/噪声。两个阶段各收费，64 visits不可当64完整Alpha-beta节点。

chosen_move必须是本项目合法完整走法，chosen_state应等于独立重放后的状态。PV里的−1是来源立即认输，仅允许末尾出现；允许选择走不动的己子后立即认输，不能把该源选择当本项目合法完整移动。原生根若选择认输，当前桥失败退出并保留日志；这一边界尚未扩展。

Mac采用已有clang++/系统OpenCL和合法默认FP32参数构建，未调优；当前只有Mac验证过。模型ZIP/成员与格式名称、源码provenance、二进制、桥、参数、配置与传输文件均记录SHA256；源码和旧实验版本保留。构建/权重/输出在artifacts，只有轻量证据随Git。180秒进程预算、300MB本轮文件上限；退出/超时保留原输出，不将不完整结果当完成。0018认输PV审查修复有单独恢复记录，旧批次墙钟时间缺失明确为null。
