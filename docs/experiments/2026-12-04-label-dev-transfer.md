# 跨设备教师标注辅助开发资料包

记录日期：2026-12-04。

## 用途与传递方式

另一台 Windows＋WSL＋4070 电脑需要少量真实局面、原输出和教师权重来开发标注接口。源码、项目文档、正式参考源码及已有合成测试通过主仓库 Git 同步；本机大产物单独传递。本次已制作辅助开发包，不要求复制12.63GB原包或约15.6GB注册表。

资料包位于 [jungle-label-dev-2026-12-04.zip](../../artifacts/transfers/label-dev/2026-12-04-v1/jungle-label-dev-2026-12-04.zip)，共13个文件、64条已完成 TRAIN 请求。实际大小54,993,653字节，约55.0MB／52.4MiB。ZIP的SHA-256为：

    3e7186144141e32c8fce77f1cd38c21a52e3347dd6f087efd8daba5ea687e9f8

完整文件大小、哈希和验收结果见[轻量证据](2026-12-04-label-dev-transfer.json)。ZIP与解压目录位于Git忽略的artifacts；报告和轻量证据随Git保存。

## 包内内容

| 文件或目录 | 内容与用途 |
|---|---|
| fixtures/tasks.jsonl | 64条完整请求，含棋盘、状态、来源、候选ID和group_id，用于解析与任务持久化开发 |
| fixtures/mac-transport-requests.jsonl | 对应Mac原生传输请求，保留原传输ID |
| fixtures/mac-transport-responses.jsonl | 逐条匹配的原始响应，用于输出解析与错误定位 |
| fixtures/mac-baseline-labels.jsonl | 候选ID、request_key、transport_id、group_id、target_wld和teacher_spec的对应关系 |
| teacher/b10c384nbt.bin.gz | 同一教师模型权重，约54.91MB |
| teacher/下四份Mac规格与构建文件 | 原Mac教师规格、OpenCL FP32配置、资产清单和构建清单，用于版本对照 |
| evidence/下两份记录 | 原生批次及扩大批次启动证据 |
| README.md、manifest.json | 中文使用说明及逐文件大小／SHA-256 |

## 抽取与核验

样例来自08058ceda2d31b0063104fdbabaef7874d786249冻结代码的pipeline-03/teacher-1原生批次；该批完成115条任务、记录116次物理请求。本次只抽取其中64条已完成TRAIN请求与对应响应，并与扩大批次任务清单、只读SQLite快照核对。

- 64个候选唯一，任务均为done／TRAIN，原教师规格一致；完整请求身份与原生请求一致，传输ID单独对应。
- 原生响应原文与标签库保存的completion逐字节一致；请求通过checked_task状态检查。
- 权重SHA-256与原教师规格一致，ZIP CRC和全部打包文件哈希通过。
- 本次新增教师调用0、训练0；没有修改生产队列或读取旧开发／确认材料。

开发包生成脚本和逐字节相同的transfer-summary.json留在本机资料包目录；本次未新增通用生产交接程序。

## B电脑的开发边界与后续交接

B电脑可用样例开发局面解析、输出解析、任务存储和教师运行接口。原Mac构建文件中的可执行文件及路径仅作版本证据；WSL需重新构建教师，CUDA后端与4070速度尚未实测。使用相同权重并不代表请求缓存身份相同：后端、精度和二进制变化须记录新的教师规格，再以独立目录和标签库运行开发对照。

这64条已经有标签。B上的调试重评分不计为新增训练数据，也不加入正式pending队列。当前Mac累计10,000条批次继续按原协议运行，资料包没有停止该批或改变任务归属。

正式生产采用离线批次交接：在Mac批次边界冻结已完成／剩余清单并明确归属后，导出独立待标注请求；B本地完成后回传标签与规格证据，A核验并入库。该交接、归属与回收入口仍待实现，不能把本开发包当作已经交出的生产任务。B仅消费完整认证请求时，无需接收原包或全量注册表。
