# 棋盘信号诊断格式与边界

日期：2026-11-30。此版本仅供 [尺度/早期实验](../experiments/pikafish-signal/results.md)，复用 [迁移v1](pikafish-adaptation.md) 的特征、尾层和参数命名，不修改旧模型格式。

SignalNetwork支持原single（gain必须1）及pika_tail。后者在原双视角裁剪乘积除4之后、加入context投影之前乘正的有限常量gain。gain不参与训练，不消耗初始化随机数；gain1的输出和全部参数梯度与PikaNetwork完全相同。棋子mask置零保留hidden_bias、context和真实头号；不是独立训练的上下文控制。

专用PyTorch断点schema为jungle-signal-diagnostic-v1，字段为schema、spec、gain、state、selected_step、provenance。它保存所选权重和尺度，使用signal_diagnostics.load_checkpoint恢复。没有优化器状态，不作训练续跑格式；没有生产JSON/独立CPU/量化导出。不得删除gain后伪装成旧迁移模型。

数据入口只读manifest/train/dev；诊断行由独立生成器从train均匀抽样，权重由完整train分量确定。probe通过autograd.grad取得梯度，不写参数.grad、不调用optimizer.step；实际更新统计来自真实训练批次。前向无随机层，诊断不消耗训练shuffle或Torch RNG。

probabilities.jsonl.gz按检查点、train/dev顺序保存完整概率矩阵，行顺序由provenance.row_order_sha256绑定；result包含全部指标、probe、最新一批梯度/更新、最早密集/粗选择、初始/末尾权重摘要、小批次顺序摘要及产物哈希。选点只用dev分量等权CE，严格较小才替换；不满batch照原训练器处理。

旧模型源文件不变。诊断入口要求配置已提交且工作树干净、数据及旧结果哈希匹配，并核对九条原模型在整轮位置的曲线。完整15次、配对控制和复核详情见结果文档。
