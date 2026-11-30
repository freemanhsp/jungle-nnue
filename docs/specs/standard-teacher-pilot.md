# 标准可达分支与教师试验包

规范日期：2026-12-01。依据[0020](../decisions/0020-standard-teacher-pilot.md)。这是有界开发可行性格式，不是新的训练集。

`jungle-standard-branches-v1`保存generation、paths、candidates和coverage。path保存标准起点的完整Game日志、种子/策略和逐步生成动作；128步上限不是规则终局。candidate保存id/path_id/policy/kind/parent_id、完整position/hash和自包含history。alternative只在父历史后追加一条合法完整走法。唯一评分按完整状态哈希去重，计数不同的同棋盘仍是不同状态。

coverage区分完整状态、棋盘＋行棋方及左右镜像棋盘＋行棋方，记录轨迹循环、共享前缀、全历史与去前缀诊断图。图包含全部候选分支；没有train/dev/test字段。所有标准根相同导致一个保守关联分量，这是结果边界而不是程序错误。

`jungle-standard-teacher-batch-v1`逐请求保存原JSON请求、原生响应、审查、attempt和status。请求/响应仍遵循[0018接口](teacher-interface.md)。状态ok/audit_failed/native_failed/not_run明确区分。native_failed保留stderr异常，不推测所有异常都是认输；不能提供虚构走法。每个attempt保存原始传输/日志与SHA256，超时或初始化失败不假装某个局面非法。

非终局标签读取search_stages[0].values.white_wld并按行棋方换胜负。终局由独立规则结果给出精确WLD，不含教师调用。neural_system包含来源规则预分析；root WLD是特定教师/预算的估计，不是真实对局结果。两备选子局面都换方，比较原走子方的值时使用P(loss)−P(win)。相同子力的两分支标签差只证明该教师在这些局面对位置敏感，不证明某种输入能学好它。

稳定性记录32/64标签的总变差（胜、负、和三概率绝对差之和÷2）、W−L变化和最大类别改变。仅6状态是开发诊断，不外推全域稳定性。此轮没有真实结果标签，因此不计算或宣称准确率、CE改善或棋力。

包、模型、二进制、调参文件、代码、协议和原始传输绑定哈希；所有大产物在artifacts，轻量报告/结果随Git。已有0018/0019源码与结果不修改。
