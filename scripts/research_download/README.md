# 斗兽棋研究资料下载器

由用户提供的 jungle_research_downloader.zip 导入。原包保留在外层 references/，本目录维护跨设备副本，来源见 [bundle-provenance.json](bundle-provenance.json)。需要 Python 3.10+；只下载，不构建或运行第三方引擎、GUI 或训练代码。

从主项目运行：

```sh
python3 -B scripts/research_download/download_resources.py --list
python3 -B scripts/research_download/download_resources.py
python3 -B scripts/research_download/download_resources.py --only files --attempts 1
python3 -B scripts/research_download/download_resources.py --only releases
python3 -B scripts/research_download/download_resources.py --only dataset
```

Windows 将 python3 换成 py -3，或用 download_all.bat；macOS/WSL 可用 bash scripts/research_download/download_all.sh。启动器转交参数与退出码，Windows 不强制暂停。Windows/WSL 实机尚未验证。

默认输出是主项目父目录的 references/research/，与执行目录无关，项目可以改名；--output 可更改位置。59 个配置项来自 download_resources.py 内 REPOS、FILES、BAGHEERA、RELEASES、DATASET；resource_manifest.csv 是生成索引，修改 CSV 不会改变任务。新增资源后运行 --list 核对。

逐轮报告为 download_report_<分类>_<时间>.csv，失败继续后续任务，有失败返回 1。release-asset 是子任务，统计 59 项时不能与父 release 重复计数；找不到公开 v4 另记 NOT_LISTED。

重复运行复用完成文件，未完成文件保留 .part 或 SDK 分段。普通文件检查类型，发布资产检查大小及元数据提供的 SHA256，源码 ZIP 将完整 commit 和归档 SHA256 保存到 source-versions.json。默认两次外层尝试，每次 curl 可再重试一次，每次传输最多 300 秒；--attempts、--file-timeout 可调整。Git 克隆最多 60 秒，失败回退官方 ZIP。已有源码缓存不会自动推进；正式版本更新用项目 sync_references.py --update，或下载到新的 --output 目录再审查导入。

公开 API 复用环境 GITHUB_TOKEN 或已登录的 gh；不将凭据写入日志或清单。无认证可运行，可能遭遇匿名限流。macOS 的 python.org Python 缺默认 CA 文件时，进程内使用 /etc/ssl/cert.pem，保留 TLS 验证，不改全局配置。

数据集默认固定 b327bb2a17fffb306b01514adc2115dba9f681e4。selfplay.zip 为 12,633,119,439 字节，约 11.77 GiB；下载后核对固定 SHA256，记录 dataset_verification.json。--dataset-revision master 显式请求新版，其他版本只记录实测校验。默认四路，--dataset-workers 可设 1 至 16；--dataset-timeout 默认为每文件 3600 秒，含 SDK 重试。已有 MODELSCOPE_DOWNLOAD_* 环境参数优先。分段合并可能同时保留分段和最终 ZIP，应预留约两倍归档空间，不全量解压数组。

无 modelscope CLI 时在输出目录 .download_tools/modelscope_venv/ 安装官方 SDK，默认 SDK 缓存也在 .download_tools/。下载依赖不进入训练环境。

选定源码的 ZIP 离线导入见 [同步说明](../../docs/references/sync.md)，资料与审查入口见 [参考索引](../../docs/references/README.md)。大包与数据留在外层，主 Git 保存选定源码、必要资料与版本、分析记录。

小样本检查：

```sh
python3 -B scripts/research_download/inspect_research_npz.py ../references/research/samples/03FB68C6F5EC64F9.npz ../references/research/samples/1F4A349056982E75.npz --output ../references/research/samples/sample-analysis.json
```

检查器只支持此次 V201、9×9 填充的有限 NPZ 分片，用标准库读取数值数组，不执行第三方代码或反序列化 pickle。统计不等于生产数据适配或棋力验证。此次两份样本在完整成员的 CRC 核验后取得，归档整体完成状态另看下载清单。
