# 扩充观察数据与保留测试

日期：2026-11-29。manifest 版本 2，行格式仍为 [观察 v1](dataset-schema.md)，规则和标签不改变。执行边界见 [0005](../decisions/0005-shared-relations-screening.md)。

复用原开发准备器的完整筛选函数，核对全部抽取成员和全部行。旧 train/dev 的对局与棋盘左右镜像族先加入图，再加入新候选，按完整连接分量切分。含旧对局的整个分量强制 train，未见分量按哈希排序以约 70/15/15 分配。旧行仅作锚点，不重复导入新数据。图统计包含旧锚点，不能将其中总行数当新样本数。

输出 train.jsonl、dev.jsonl、test.jsonl、small-train.jsonl、manifest.json；small 取 full train 独立分量的固定哈希前缀约三分之一，完整保留该分量各行，dev/test 相同。各侧记录行/局/分量数、标签/时期/棋子数分布及文件大小/哈希，报告两两对局/棋盘族交集和旧材料交集。任一交集非零即失败。

训练/开发程序只能读取 train/dev；test 的模型输出与误差在正式协议冻结后另行执行。允许准备阶段检查 test 的来源、隔离、标签分布及格式，不用这些记录反选划分或候选。原始来源分片和旧版本保持不变。

隔离限于已抽取的新候选和已保存旧材料构成的图，未知来源对局中的隐藏连接未被证明不存在。额外状态和严格附件规则仍需新版本。实现 [research.py](../../src/jungle_nnue/data/research.py)，入口 [prepare_research.py](../../scripts/prepare_research.py)。
