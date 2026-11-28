# 跨设备开发与工作区初始化

主项目的源码、开发约定、规范、资料原件、提取文本、参考清单和外层导航模板都在主仓库内。独立取得主仓库后即可读取和开发，不要求复制整套旧工作区。Git clone 迁移的前提是主仓库已有提交并能从另一台机器访问；当前已建立本地提交，尚未设置远程仓库或推送。

## 每台设备首次准备

在专用于本项目的父目录下取得主仓库，建议保留相邻布局：

```text
任意路径/animal-chess/
├── AGENTS.md
├── README.md
├── .ignore
├── jungle-nnue/       # 取得的主仓库
└── references/       # 可选本机下载暂存
```

进入主仓库后运行初始化脚本：

```sh
# macOS 或 WSL/Linux
python3 scripts/init_workspace.py
```

```powershell
# Windows PowerShell，已安装 Python 启动器时
py -3 scripts/init_workspace.py
```

脚本以自身所在的主仓库定位父工作区，生成外层 AGENTS.md、README.md、.ignore 与参考目录说明，并建立缓存目录。它不需要联网或第三方 Python 依赖，可重复运行，保留已有文件；不同于模板的文件会报告差异，不自动覆盖。加 `--dry-run` 可只预览。

模板位于 `scripts/workspace-templates/`，文件扩展名为 `.template`。模板中的项目目录名由脚本替换，主仓库换名后也可以初始化。参考缓存仍约定位于主仓库旁边的 `references/`。

## 日常同步

| 内容 | 同步方式 | 何时需要更新 |
|---|---|---|
| 主项目代码、文档、配置、模板 | Git 提交与同步 | 日常开发 |
| 外层导航文件 | 首次运行初始化脚本 | 通常一次；模板变动或布局调整时核对差异 |
| 已收录的第三方源码快照 | 随主项目 Git 同步 | 正式导入或参考版本更新时 |
| 本机额外下载与外部文档缓存 | 按需要单独复制或重新取得 | 首次需要额外资料时 |
| 数据、模型与原始运行产物 | 单独传输或使用已安排的存储 | 运行或复现实验需要时 |
| 虚拟环境、编译输出和缓存 | 在当前设备重建 | 首次安装或依赖、平台变化时 |

主要会变化的目标、开发约定、规范和实验记录都在主仓库里。外层只维护位置与导航，通常无需频繁修改。模板变更应先提交到主仓库，再按初始化脚本报告核对其他设备的外层文件。

参考源码是阅读资源，当前不是安装、构建或运行的前置依赖。正式收录后，它随主仓库提供离线查询。首批三个参考库的源码快照与初步审查已纳入主仓库本地提交，见 [参考索引](references/README.md)，同步主仓库即可跨设备查询。

## 参考资料如何跨设备传递

已采用 [参考源码快照决策](decisions/0002-reference-source-snapshots.md)：正式源码快照收录到主仓库 `reference-sources/`。选定仓库的源码、文档、测试和构建配置保留为固定版本，并记录许可、来源和版本。第三方 Git 历史、大数据、模型权重、虚拟环境和编译产物另行处理。

正式快照与已有 PDF、Markdown 原件及提取文本完成 Git 提交与同步后，其他设备只需取得主仓库即可查询这些资料。获取资料的首次网络下载可以在具备下载条件的设备完成，后续从主仓库取得已收录快照。

外层 `../references/` 是可选本机暂存，不属于主 Git 仓库，可用于存放原始下载包和额外资料。它不承担正式源码的跨设备交付。

[参考同步脚本](references/sync.md) 以外层 `references/repos/` 保存可更新的 Git 克隆，以内层 `reference-sources/` 保存固定版本快照。需要首次准备源码时运行 `python3 scripts/sync_references.py`，需要推进版本时添加 `--update`。已具备内层快照的新设备可以直接阅读，无需再次联网下载。

`manifest.json` 记录来源、路径和版本；`init_workspace.py` 只生成外层导航与空暂存目录，不自动下载或导入参考源码。下载与导入由 `sync_references.py` 单独执行。首批三个真实参考库已完成下载与快照导入；尚未执行第三方训练或引擎验证。

## Python 环境

每种设备和操作系统分别建立 `.venv`，不直接复制 Mac、Windows 或 WSL 的虚拟环境及编译产物。数据处理与独立 CPU 推理只需标准库；小型 F1 训练使用可选 training 依赖（NumPy/PyTorch）。Mac CPU 环境已验证安装，[版本快照](../configs/environments/macos-arm64-cpu.json) 不作为 Windows/WSL 的锁文件。

macOS 或 WSL/Linux：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[training]'
```

Windows PowerShell：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[training]'
```

使用虚拟环境内的解释器运行命令即可，无需为 PowerShell 激活脚本修改执行策略。安装构建依赖可能需要网络。

WSL 开发和训练建议把主仓库及频繁访问的数据放在 WSL 的 Linux 文件系统中，例如 `~/workspaces/animal-chess/`。Windows 原生环境与 WSL 分别准备各自的环境和构建产物。具体 GPU 配置在训练路线确定后安排。

## 平台差异

- 当前初始化脚本使用 Python 标准库，已在 Mac 验证；Windows/WSL 实机执行仍待验证。
- 现有 PDF 提取脚本依赖 macOS PDFKit。它是资料维护工具，不是训练或运行依赖。PDF 和提取文本已在主仓库中，Windows/WSL 可以直接使用，不需要重新提取。
- `.gitattributes` 固定项目文本的 LF 换行，并保留原始资料字节。源码和配置路径应使用可跨平台的路径处理。
- 后续模型、数据与结果通过路径参数和版本清单关联；设备相关路径与依赖选择单独处理。
