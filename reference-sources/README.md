# 参考源码快照

更新日期：2026-12-01。

2026-12-01新增7份固定训练方法源码快照，原7份保留，共14份。新资源、两份Wiki、论文/网页与逐文件记录见[补充包审查](../docs/references/2026-12-01-nnue-training-supplement-review.md)。新项默认不参与批量同步，按manifest ID定向查询。

本目录用于保存选定第三方仓库的固定版本源码快照，随主项目 Git 管理。此前已导入 Pikafish、nnue-pytorch、doushouqi-engine，以及 KataGo-AnimalChess、MistyJungle、gaieepo/doushouqi、netcan/AnimalChess，共七份固定源码快照；该批资源入口见 [资源审查](../docs/references/resource-review.md)。KataGo来源V201已由0018用于原生教师，其余项目不因存在源码而视为已运行；首批阅读结果见 [源码审查](../docs/references/source-review.md)。

使用 [同步脚本](../docs/references/sync.md) 可以先克隆到外层，再导入本目录。脚本为每份快照生成 `.reference-provenance.json`，记录源 commit、逐文件校验、Git 模式和实际排除内容；符号链接以原目标文本保存，子模块另行列出。

下载优先级见 [下载清单](../docs/references/download-plan.md)，来源、版本和收录状态见 [manifest.json](../docs/references/manifest.json)。

默认以仓库为单位保留源码、文档、测试、配置示例、构建文件、README 和许可证。导入时记录来源仓库、commit 或可核对的版本、快照文件校验值以及排除内容；不带第三方 `.git` 历史、虚拟环境、编译产物、模型权重或训练数据。检查实际体积后再决定是否需要裁剪，并记录裁剪范围。

阅读与导入不代表采用该实现作为本项目代码。各仓库仍需核对实际许可、规则差异和接口。

主项目 `.ignore` 排除此目录中的第三方子目录，避免默认搜索扫描所有参考库；主项目 `.gitignore` 不排除此目录。快照保留的第三方 `.gitignore` 仍可能隐藏上游已跟踪文件（如配置示例或汇编源码）。提交导入时，逐项确认 provenance 的 `files` 已进入 Git 暂存区；遗漏项按清单使用 `git add -f -- <文件路径>`，并核对暂存内容的 SHA256，保持上游文件原样。定向搜索示例（相应源码导入后）：

```sh
rg --no-ignore -n 'Accumulator' reference-sources/pikafish/src
```

外层 `../references/` 可用于本机暂存原始下载和额外资料，不是已收录源码的唯一存放位置。
