# 克隆、更新与导入参考源码

脚本入口：`scripts/sync_references.py`。需要 Python 3.10+ 和 Git，不需要安装项目或其他 Python 包。它读取同目录文档中的 `manifest.json`，路径以主项目根目录为基准，运行时不依赖当前工作目录。

## 两个位置的职责

| 位置 | 内容 | 用途 | 是否随主项目 Git 交付 |
|---|---|---|---|
| 外层 `../references/repos/<id>/` | 保留 `.git` 的浅克隆 | 下载、检查版本、后续更新 | 否 |
| 内层 `reference-sources/<id>/` | 从具体 commit 导出的源码与文档快照 | 固定版本阅读、跨设备交付 | 是，需正常提交与同步 |

一个命令可以完成两个步骤，外层与内层分别维护。首次导入后清单记录具体 commit，重复运行保持该版本，显式更新才获取新版。

## 常用命令

从主项目目录运行：

```sh
# 首次下载启用的仓库，并导入固定版本快照；也可重复运行
python3 scripts/sync_references.py

# 只预览清单与路径，不联网、不写文件
python3 scripts/sync_references.py --dry-run

# 显式获取新版本并更新快照与版本清单
python3 scripts/sync_references.py --update

# 只处理指定仓库
python3 scripts/sync_references.py --only pikafish nnue-pytorch

# 分别执行下载与导入
python3 scripts/sync_references.py fetch
python3 scripts/sync_references.py import

# 查看本机缓存与快照状态，核对快照文件校验值
python3 scripts/sync_references.py status
```

Windows PowerShell 将 `python3` 换成 `py -3`，其他参数相同。`--timeout` 设置单条 Git 命令的超时秒数，默认为 300。批量处理会继续完成其他仓库；任一仓库失败时最终返回非零退出码，并保留已成功完成的结果。

`fetch --update` 只推进外层缓存及清单的目标 commit，内层快照在随后 `import` 时更新。常规 `fetch` 恢复清单中的固定版本。已有有效内层快照且外层缓存缺失时，常规同步不会为了阅读而重新下载；需要外层克隆时明确运行 `fetch`。

## 增加仓库

在 `manifest.json` 的 `repositories` 数组追加配置，示例：

```json
{
  "id": "katagomo",
  "source_url": "https://github.com/hzyhhzy/KataGomo",
  "local_path": "reference-sources/katagomo",
  "enabled": false,
  "ref": "AnimalChess2025",
  "commit": null,
  "status": "not_downloaded",
  "license_status": "not_reviewed",
  "purpose": "Candidate Jungle teacher and rules reference"
}
```

- `enabled` 为 true 时参与默认批量处理，false 时可用 `--only <id>` 单独选择。
- `ref` 为分支或标签名；null 表示远端默认分支。
- `commit` 是固定版本的完整 SHA，首次下载会记录，显式更新会推进。`local_path` 固定采用 `reference-sources/<id>`。
- 来源、用途、许可审查和规则验证结果继续维护在参考索引和清单。成功导入只表示已取得快照，脚本不会把 `license_status` 或实验适用性自动标为已审查。

## 导出内容与可重复性

脚本直接读取 Git 的已提交对象，保留原始文件字节，记录逐文件 SHA-256、Git 文件模式、源 commit 和排除清单。快照内的 `.reference-provenance.json` 保存完整记录，manifest 保存摘要。第三方 `.git` 历史不会进入快照。

默认排除根目录训练数据、模型、生成物和明显权重文件。小型测试样本和 `src/data/` 等源码目录仍保留。排除模式在 manifest 的 `reference_sync.exclude_patterns` 中维护，也可在单个仓库中设置 `exclude_patterns` 覆盖全局规则。

单文件默认限额为 10 MiB，每份快照默认限额为 100 MiB，限额仅用于导入，不是网络下载大小估计。超限时停止该快照导入并报告文件，保留外层缓存。根据实际内容调整限额或排除范围后可重新导入。

克隆采用浅历史，关闭自动 Git LFS 大文件取得，不递归下载子模块。子模块的路径与 commit 记录在排除清单中，需要其源码时另行加入参考配置。普通 Git 对象中的大文件仍可能参与克隆。符号链接以原始目标文本保存，并记录原 Git 模式；参考快照用于阅读，完整工作副本位于外层。

缓存有本地改动、源地址与配置不符、内层快照文件被改动，或目标是未登记的手工目录时，脚本保留现有内容并报告错误。更新导出采用临时目录替换，记录成功后再清理旧的受管理快照。脚本不自动提交、推送或运行第三方代码。

已有 ZIP 可继续按下载清单交接审查；脚本的自动导入需要外层 Git 克隆，不会将 ZIP 内容伪装为已经核对的 Git commit。

## 验证

工具集成测试通过本地 Git 仓库验证下载、版本恢复、更新、排除、离线导入、重复执行和保留本地改动，不访问外部网络：

```sh
python3 -B -m unittest discover -s tests -p 'test_reference_sync.py' -v
```

2026-11-26 首次取得三个真实参考库，外层缓存与内层固定版本一致，快照文件校验通过。初步阅读结果见 [源码审查](source-review.md)；第三方程序和 Windows/WSL 实机运行仍未验证。

## 官方 ZIP 的首次离线导入

Git 克隆不可用时，扩展下载器可保存官方 ZIP 及 source-versions.json。后者记录经过 GitHub commits API 核实的完整 commit、ZIP 根目录和 SHA256，不以短 SHA 冒充完整版本。选定条目先配置到 manifest，再从主项目运行：

```sh
python3 -B scripts/import_reference_archive.py --id katago-animalchess --archive ../references/research/archives/katago-animalchess.zip --versions ../references/research/source-versions.json
```

导入器核对 manifest、版本记录、归档 SHA256 和根目录，检查路径及大小限制，校验 ZIP CRC，生成与同步工具兼容的 provenance。仅初始化缺失快照；已有一致快照可重复执行，有本机改动或不同快照时拒绝覆盖。Git 模式由 ZIP 保存的权限推断，符号链接保存为目标文本，归档不提供完整 Git 历史或已下载子模块的保证。

导入后，默认 sync_references.py 可以验证并跳过已存在的固定快照，新设备不必重新下载外层 ZIP；--update 仍按原 Git 同步路径显式推进。新版审查不能直接用初次 source-versions.json 替代。

```sh
python3 -B -m unittest discover -s tests -p 'test_reference_archive.py' -v
```

四个离线用例覆盖：字节保留与重复导入、归档/版本不一致、路径穿越与大小写冲突、已有修改保护。
