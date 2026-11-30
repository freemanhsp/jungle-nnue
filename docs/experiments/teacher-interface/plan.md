# 外部教师接口验证方案

方案日期：2026-12-01。

问题：已有外部强模型能否在本机对新的完整局面运行？我们的规则、计步、历史和两阶段走法能否准确传入？每个新局面的NN/MCTS成本是多少？验证通过才考虑后续监督，当前不造训练数据。

固定资源和预算见[0018](../../decisions/0018-teacher-interface.md)与[配置](../../../configs/experiments/teacher-interface-v1.json)。状态输入和来源固定在cases.json；前两项为标准开局与其一手后的白方，另四项取0017深/深威胁清单的前四项（含首次/最后一次），人工例包括吃子、跳河/阻挡、重复、无着和两个计步边界。14项不读取旧D/E。

新增engine/teacher_bridge.cpp是独立原生适配器，src/jungle_nnue/engine/teacher.py负责固定源码核验、离线构建、模型提取、进程预算和独立响应审查；scripts/run_teacher_interface.py是薄CLI。原生程序本身不是通用不可信输入服务，项目Python入口先严格验证请求。当前构建只验证Mac OpenCL，Windows/WSL需使用对应后端另行验证，模型和JSON状态约定可沿用。

命令在主项目执行：

```sh
python3 -B scripts/run_teacher_interface.py prepare
python3 -B scripts/run_teacher_interface.py inspect --name inspect-v1
python3 -B scripts/run_teacher_interface.py gpu --name pilot-v1 --case-limit 2 --visits 8
```

GPU需要系统设备访问，本次限制环境内无法枚举GPU，自动审批已允许只读设备探测。实际运行同样申请系统GPU访问，文件均在artifacts/runs/teacher-interface/v1；不联网。

成功必须同时满足状态/原生哈希恢复、合法全集/终局、白方棋子平面、17公共输入、选子保持状态/落点换方、吃子归零、完整选着、WLD视角、每段PV合法和预算。保存模型/源码/桥/二进制/调优参数/配置/输入输出哈希；独立复核读取已保存输出，不重复GPU推理。

当前不是对模型训练或人类水平的评价；人工胜例可能被来源预分析直接置成胜，不用来证明网络能力。后续CNN只用0014的cnn-h64-soft seed1729、step1024已冻结断点，成本探测后另冻比赛方案。

接口首次运行已通过：原生构建11.26秒；14状态/所有两阶段重放和公共输入一致。GPU两个开局×每阶段8 visits总3.57秒（含初始化），每次完整选着搜索约0.42秒。按这个成本固定[64 visits分析批次](../../../configs/experiments/teacher-analysis-v1.json)：仍只用原14状态，3个终局跳过NN和搜索；180秒预算不变。

64 visits原生批次已返回14项，但首次Python审查拒绝了PV中的认输。定向核对来源gamelogic.cpp确认：PASS在任一阶段合法且立即输，也允许选择没有落点的己子后认输。修订审查只接受末尾显式-1，不把它当我们的棋盘走法；完整选着仍必须是本项目合法source→target，选择认输的根输出当前会失败退出，未测试为通用服务。保留原输出，在新审查提交上恢复结果并复核，不重跑GPU。原审查失败前没保存批次墙钟时间，该字段留null；只报告已保存各段计时，不估造总体用时。
