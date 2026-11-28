# 基于 NNUE 的斗兽棋局面评估方法研究与实现

本项目是本科毕业设计的研究与实现仓库。当前已建立目录、文档和参考资料，以及有限分片的数据适配检查；规则引擎、特征提取、训练和推理尚未实现。

## 从这里开始

- [项目目标与待定范围](docs/project.md)
- [真实进展与下一步](docs/status.md)
- [Agent 开发约定](AGENTS.md)
- [测试取舍与运行入口](tests/README.md)
- [规则和接口规范入口](docs/specs/README.md)
- [本地参考资料索引](docs/references/README.md)
- [全部资源的内容、用途与查验状态](docs/references/resource-catalog.md)
- [首批源码的标签与训练流程审查](docs/references/source-review.md)
- [参考资料下载清单](docs/references/download-plan.md)
- [新资源优先级、数据适配与项目接入](docs/references/resource-review.md)
- [已执行的数据适配、筛选统计与路线结论](docs/experiments/data-adaptation/README.md)
- [扩展资料下载器](scripts/research_download/README.md)
- [参考仓库克隆与更新脚本](docs/references/sync.md)
- [重要决策](docs/decisions/README.md)
- [实验组织方式](docs/experiments/README.md)
- [研究问题、工作复用与课题范围](docs/experiments/research-questions.md)
- [Windows/WSL 与新设备初始化](docs/setup.md)

## 目录

```text
jungle-nnue/
├── src/jungle_nnue/  # Python 包；data/ 为观察数据适配与审计
├── engine/          # 引擎实现候选位置
├── tests/           # 本地工具、数据适配测试与测试约定
├── scripts/         # 维护与复现脚本
├── configs/         # 有限数据审计配置；尚无训练配置
├── docs/            # 目标、状态、规范、决策、实验和资料
├── reference-sources/ # 随 Git 交付的第三方源码快照
└── artifacts/       # 数据、权重和运行输出
```

正式参考源码快照收录到 `reference-sources/`，随主仓库交付；相邻的 `../references/` 可暂存原始下载和额外本机资料。已取得 Pikafish、nnue-pytorch 与 doushouqi-engine 的固定版本快照，并完成初步静态阅读。2026-11-29 又补充四份正式源码、完整训练数据的下载校验与小分片格式审查，见 [新资源审查](docs/references/resource-review.md)。选定源码、小型资料与审查已纳入主仓库本地提交，同步主仓库即可取得；完整数据及下载缓存留在外层，其他设备可用下载器另行准备。尚未运行第三方训练或引擎。

取得主仓库后，可以运行 `python3 scripts/init_workspace.py` 重建外层导航与可选缓存目录；Windows 可使用 `py -3 scripts/init_workspace.py`。模板随主仓库管理，脚本保留已有文件。外层导航和暂存不影响独立阅读与开发主项目。

## 开发环境

所有项目命令从本目录运行。`pyproject.toml` 提供最小 Python 包配置，Python 版本下限暂定为 3.10；尚未选择训练、测试依赖与锁定方式。具备 Python 与所需构建依赖后，可以使用：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

以上为包安装方式，尚未在独立虚拟环境验证；安装可能需要联网取得构建依赖。当前数据适配 CLI 可直接从源码运行，只使用标准库；尚无训练 CLI 或搜索程序。

Windows 原生环境、WSL 和 Mac 分别建立虚拟环境；PowerShell 的命令与同步方式见 [跨设备说明](docs/setup.md)。

## 有限数据适配

已取得本机分片后，可运行：

```sh
python3 -B scripts/audit_dataset.py \
  ../references/research/samples/03FB68C6F5EC64F9.npz \
  ../references/research/samples/1F4A349056982E75.npz \
  --output artifacts/runs/data-adaptation/new-audit

PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_katago_v201.py' -v
```

不依赖 NumPy、PyTorch 或联网；输出目录必须是新目录。输入路径可换成设备上的实际文件位置；初始化脚本不自动提供大数据。两份分片 100,000 行已完成观察解码，筛出多个外部规则候选；17-5/7-3 的适用性缺口及进入训练的条件见 [结论报告](docs/experiments/data-adaptation/README.md)。

PDF 文本提取脚本及其 macOS 使用方法见 [scripts/README.md](scripts/README.md)。原始文件校验值和资料版本见 [manifest.json](docs/references/manifest.json)。

## 参考源码准备与工具测试

```sh
python3 scripts/sync_references.py
python3 scripts/sync_references.py --update
python3 -B -m unittest discover -s tests -p 'test_reference_sync.py' -v
```

前两行分别用于固定版本同步与显式更新，需要 Git 和可访问源仓库的网络条件。第三行运行本地 Git 集成测试，不访问外部网络。Windows 可将 `python3` 换成 `py -3`。共七份参考源码已导入，固定版本见 manifest；新增 ZIP 导入验证可运行 `python3 -B -m unittest discover -s tests -p 'test_reference_archive.py' -v`。Windows/WSL 实机执行仍待验证。
