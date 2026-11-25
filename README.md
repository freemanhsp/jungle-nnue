# 基于 NNUE 的斗兽棋局面评估方法研究与实现

本项目是本科毕业设计的研究与实现仓库。当前建立最小 Python 包、引擎候选目录、配置与实验组织入口，规则引擎、特征、训练和推理尚未实现。

- [当前状态](docs/status.md)
- [规范入口](docs/specs/README.md)
- [实验组织](docs/experiments/README.md)

项目使用 Python 3.10+，包源码位于 src/jungle_nnue/，依赖和打包配置维护在 pyproject.toml。engine/ 暂作引擎候选位置，具体语言职责仍待确定。大数据、权重与运行输出放在 Git 忽略的 artifacts/。

算法与实验路线将在论文目标确认后确定；当前没有可运行的训练、搜索或算法测试入口。

原始种子、规则附件、NNUE PDF 与逐页可检索文本已归档，入口见 [本地参考资料](docs/references/README.md)。

已建立参考源码同步工具，使用外层 Git 缓存和内层固定版本快照。命令与限制见 [同步说明](docs/references/sync.md)，需要 Python 与 Git。测试入口见 [tests/README.md](tests/README.md)。真实参考库尚未下载，工具已有 10 个通过的本地 Git 集成测试，不访问外部网络。
