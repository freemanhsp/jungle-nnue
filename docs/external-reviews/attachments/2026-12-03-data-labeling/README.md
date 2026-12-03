# 局面采集与标准标签生产：随附程序

收录日期：2026-12-03。更新日期：2026-12-03。来源：用户提供的外部 AI 材料，具体作者、生成模型和程序许可未注明。

两份指南移入外部评审目录并改为英文日期名；随附脚本保留原英文文件名，以保持指南中的命令对应关系。四个原件共 89,363 字节，正文和程序逐字节保留。路径、大小、SHA-256 与原路径见 [归档清单](archive-manifest.json)。

| 原文件 | 当前入口 | 用途 |
|---|---|---|
| `BrainKing棋谱采集与双线推进指南.md` | [BrainKing 采集指南](../../2026-12-03-ai-review-brainking-data-collection.md) | 索引发现、离线 HTML 导入与外部数据获取建议 |
| `斗兽棋NNUE标签生产工具_本地实施指南.md` | [标准标签生产指南](../../2026-12-03-ai-review-standard-label-production.md) | 状态适配、持久化标注、性能与扩量计划 |
| `brainking_collector.py` | [BrainKing 参考程序](brainking_collector.py) | 独立采集器原件，未成为项目正式 CLI |
| `download_jungle_data.py` | [补充资源下载参考程序](download_jungle_data.py) | 其他来源下载与候选棋谱解析原件 |

本次只归档和静态审查，未执行程序、联网、下载数据或生产标签。指南中所称外部测试、站点统计、访问政策和停运时间属于原作者的报告，本仓库没有重新核验。指南中的 `datagen` 命令是建议接口，不是本项目已有入口。

两脚本都输出待验证候选；格式同名不保证字段、来源身份与解析检查一致。具体问题和实施建议见 [本地审查](../../../experiments/2026-12-03-data-label-production-assessment.md)。后续采用其思路时，原件保持冻结，项目实现放入 `src/jungle_nnue/data/` 与薄脚本入口；完整网页、数据包、SQLite 和运行输出按项目约定放在 Git 忽略的外层参考缓存或内层 `artifacts/`。
