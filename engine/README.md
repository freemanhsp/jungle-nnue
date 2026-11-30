# 引擎目录

更新日期：2026-12-01。

Python规则基准已建立于 [src/jungle_nnue/engine](../src/jungle_nnue/engine/)，完整状态、走子/撤销、日志与来源上下文见 [0015](../docs/decisions/0015-rules-search-baseline.md)。共同搜索与冻结模型接入已建立，24局预定诊断与独立复核已完成，实际状态见 [项目状态](../docs/status.md)。

本目录保留给后续C++等原生推理/搜索实现；当前没有原生源码或构建入口。采用原生实现时对照Python规则/推理基准，再建立实际构建入口。

规则与编码依据统一维护在 [docs/specs](../docs/specs/README.md)，避免两端各自定义不一致的棋子、坐标和特征语义。
