# 标准开局分支教师核验施工方案

方案日期：2026-12-01。研究问题与停止边界见[0020](../../decisions/0020-standard-teacher-pilot.md)，[配置](../../../configs/experiments/standard-teacher-v1.json)在运行前提交。

本轮已收束，原主批成本停止、子包与预算诊断完成；实际结果和下一步见[报告](results.md)。以下保留实施前方案与分阶段成本修订。

创建src/jungle_nnue/data/standard_teacher.py，负责确定性标准轨迹/子分支、去重/覆盖/关联审查、复用已有教师资产、有界批次、成本门槛与描述性标签分析。创建同目录standard_teacher_verification.py，以已有另一套全起终点规则重放所有历史，独立穷举检查生成手工搜索的最优值、审查原生两阶段/完整走法/PV，再独立换算标签/稳定性/分支差。

scripts/run_standard_teacher.py只转发generate/pilot/main/analyze；verify_standard_teacher.py只复核保存产物，不调用GPU。新规范在docs/specs，实际轻量证据在本目录，完整包/传输在artifacts/runs/standard-teacher/v1。旧模型、旧数据和参考快照不改。三个新增快速用例覆盖共享根导致伪独立、计数去重/视角，以及批次失败后保留前缀/续跑和初始化失败语义；真实6轨迹/教师评分另行执行。

主项目目录下依次执行：

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p test_standard_teacher.py -v
python3 -B -S scripts/run_standard_teacher.py generate
python3 -B -S scripts/run_standard_teacher.py pilot
```

成本门槛proceed=true才执行main。既有Mac OpenCL运行需要本机设备权限；不联网。若成本门槛未过或主要恢复边界失败，报告可行性障碍，不扩大预算。

```sh
python3 -B -S scripts/run_standard_teacher.py main
python3 -B -S scripts/run_standard_teacher.py analyze
python3 -B -S scripts/verify_standard_teacher.py
```

验收先看覆盖和失败，再看标签分布、相同子力分支差、32/64预算变化和成本。没有自动训练步骤；下一轮应根据真实覆盖/关联/预算问题确定生成策略及新的隔离协议。

实际v1成本门槛未通过，main未运行。新增standard_teacher_subset.py和run_standard_teacher_subset.py读取已冻结/独立复核的v1证据，按v2元信息保留67状态，预测463.37秒；固定协议另提交后运行：

```sh
python3 -B -S scripts/run_standard_teacher_subset.py run
python3 -B -S scripts/run_standard_teacher_subset.py analyze
python3 -B -S scripts/run_standard_teacher_subset.py verify
```

完整生成/试跑复核只运行一次；子包再以全起终点规则复核追加61请求及原试跑响应、PV与标签，不重新调用教师。单独一项子包测试检查所有锚点保留/仅预定进度的备选评分，避免按观察标签筛选。

同日子包执行后新增小型预算诊断：18对同子力分支的64档差中，最大三对另取32档，合计6个新增请求，60秒封顶。它们按已观察分数选择，明确为探索性稳定性诊断，不称独立确认；不重算64档，不改变原6状态的元信息稳定性试跑。总教师时间与文件仍在原660秒/50MB包络内。新增standard_teacher_stability.py及薄入口只组装既有教师与独立复核函数，真实保存输出核验替代重复的转发/算术单元用例。

```sh
python3 -B -S scripts/check_standard_teacher_stability.py run
python3 -B -S scripts/check_standard_teacher_stability.py verify
```
