# 跨设备教师标签回收

更新日期：2026-12-05。

入口为scripts/import_labeled_transfer.py；复用逻辑在src/jungle_nnue/data/labeled_transfer.py。按已提交的jungle-labeled-transfer-import-v1配置，从ZIP流式回收TRAIN标签，不改原包或原请求，不重新查询全量注册表。

校验包括安全且唯一的ZIP成员、完整CRC／SHA-256、原任务清单与封存身份、逐行任务／来源／完整状态／公共观察／真实教师请求键、非终局与WLD单纯形。原候选ID、来源game／group、请求、教师规格与标签内容保持原样。CUDA构建身份与Mac不同，不能改写成Mac规格。相同模型、源码、目标、WLD顺序、规则及审查器只证明这些语义字段相同，不证明跨后端输出数值一致。

导入行与自然TRAIN、dev的候选／game／group和棋盘镜像族不重合；与旧重启TRAIN的候选及状态不重合。旧新TRAIN共享来源分量允许但单独计数，不能称为新的独立棋局。重复／冲突行失败，不静默覆盖标签。

输出按原传输顺序排列完整池，嵌套小池按固定SHA-256哈希选择并保留完全相同的行。先写临时目录，通过全部验证后原子发布；完整输出存在时拒绝覆盖。manifest记录源文件、输出哈希、教师身份、分布及小池取法。大包与标签放在artifacts；Git保留配置与轻量证据。

当前返回包只有最终训练行，没有原生响应、CUDA构建文件及远端生产计划正文。输出明确ready_for_exploratory_training=true、native_labels_independently_reaudited=false，不将运输与字段校验写成完整教师认证。原生响应和设备验证证据补回后方可进一步核验；这一局限必须进入实验报告。
