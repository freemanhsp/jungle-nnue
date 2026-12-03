# 新增补充数据取得与边界

取得/核验日期：2026-12-03。

已实际取得65份资源原文，合计1,977,122字节（约1.89 MiB）。来源、原文 SHA256、取得时间和离线核对见 [证据](2026-12-03-supplementary-data.json)。原文件位于主项目 Git 忽略的 artifacts/data/jungle-extra-data/，没有进入 Git；跨设备重新运行下载命令即可取得。

| 来源 | 实际取得/核对 | 可用于什么 | 进入标准训练前的缺口 |
|---|---|---|---|
| [OpenML41027](https://www.openml.org/d/41027) | 44,819行、六个棋子等级/坐标字段和w/b/d类；官方MD5一致，metadata licence=Public | 二子残局的来源监督与独立规则参照 | 无显式先后手/完整历史/计步；须先确认论文约定及标签视角，不能直接当V201根软标签 |
| [Mistboard52章节](https://mistboard.com/study/4UhOMlsE)与[6章节](https://mistboard.com/study/xzzhAld5) | 58个章节原文，严格Moves列表解析共6,944个记谱半步 | 人类/社区对局分布的候选来源；具体对局参与者性质仍须核对 | 初始摆法、颜色/坐标、历史规则和最终FEN须重放核验；历史跳河及和棋规则差异仍保留，未声称58盘都符合标准规则 |
| [SUSTech教学项目](https://github.com/Layheng-Hok/Jungle-Chess/tree/main/database) | board_positions.txt含20个Board段；XLSX完整、ZIP CRC通过 | 手工测试局面和引擎测试统计 | 不是完整棋谱和现成软标签；源码位置须适配，许可尚未核验 |

65份原文包括：OpenML metadata/ARFF两份、Mistboard实时robots一份/两个study页/58个章节、教学文件两份。Moves列表的解析只验证记谱结构，不验证合法性或残局/棋力结论。

首次 urllib 取得教学文件成功，OpenML/Mistboard发生TLS握手异常。curl的正常HTTPS下载随后成功，证书验证始终开启；最终63次入口请求取得剩余原文，无错误。首次4次入口尝试及3个HEAD诊断另有记录，总计70次工具层入口调用；重定向不作为新的工具层调用计数。实际新原文小于64 MiB上限，没有重新下载12.63GB原包和已有200盘记录。

## 重复下载与离线检查

在主项目目录运行：

    python3 -u -B scripts/download_supplementary_data.py --transport curl

已有成功文件按取得清单核对 SHA256 后复用，未取得的继续下载；Mistboard每轮重新核对robots。原文先保存后解析，解析失败可本地复盘，错误退出码为非零。默认80次入口请求、64 MiB、每站3秒、单请求30秒，可以用参数调整，但本次没有扩大授权上限。

    python3 -B scripts/download_supplementary_data.py --verify

该命令不联网，检查保存原文、ARFF和记谱列表，更新本机verification.json。下载为按完整资源续跑，不是HTTP字节区间续传。同输出目录只运行一个进程；强杀遗留download.lock时先确认旧进程退出再删除锁。

下载实现为 [supplementary_download.py](../../src/jungle_nnue/data/supplementary_download.py)，外部附件原脚本保留；本轮没有启动或操作用户正在运行的BrainKing数据库。

下一步应先建立Mistboard的来源状态/坐标和严格重放适配，统计标准兼容的完整棋局及合法前缀，再联合历史材料分组，才能交给[标注器](../specs/standard-label-production.md)。OpenML单独做二子来源契约核对，不以文件行数替代标准有效训练行数。本轮未批量标注外部棋谱或训练新模型。

## 2026-12-03 后续适配结果

上方为下载阶段记录。随后[来源适配](../experiments/2026-12-03-supplementary-data-adaptation.md)完成58章节全部6,944步的规则／独立重放；25份最终四字段一致，产出2,730条非终局候选，33份最终行棋方矛盾保留并隔离。44,819条来源残局及20个测试棋盘均已结构化，未知先后手／历史／计数按来源实际区别保留，尚未联合历史分组或生产新标签。

同日用户授权后[恢复32份入穴终局尾部差异](../experiments/2026-12-03-mistboard-terminal-recovery.md)，保留原FEN／历史并新增3,080非终局候选，总5,810；仅剩1份非终局冲突隔离。上段的33份隔离为初次适配截点。
