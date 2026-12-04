# Misty能否作为棋力参考

记录日期：2026-12-05。

更新日期：2026-12-05。后续已完成[原生Misty四档96局对照](../experiments/misty-ladder/results.md)：77完整合法着集合／32真实探针及全部保存记录核验通过。P优化100毫秒合计9胜3和20负、宽F1为10胜2和20负，同P旧两层1胜4和27负；最高档全部落败。原生内部重复与计时差异仍保留，名称为“原生Misty＋项目外部裁判”，不宣称内部规则完全相同。以下内容保留首次构建／烟测时的事实与候选建议。

可以。Misty是独立的手工评价＋完整搜索引擎，比本项目几行手工公式更适合作为互补对手；它能提供与CNN教师、小F1、旧搜索不同的参考。本轮已经从本地固定源码离线构建并运行成功，但还没有完成同规则接入或新对弈，不能称其为已验收的正式棋力基线。

## 本地文件与实际构建

用户提供的../references/jungle-chess-recovered-resources/engines/misty-jungle-v0.0.7/jungle-engine只有一个492,600字节的Linux x86-64动态ELF，Mac arm64不能直接运行。SHA256为4493c1749286e96d1b9b0dc852509b89d1b6e84bafd7e66932ee610de14de376，与缓存发布元数据一致，原件保持不动。

[源码快照](../../reference-sources/misty-jungle/README.md)固定commit 3b2babb5439104ad991016abf12c1e6edb689dcb，根[MIT许可](../../reference-sources/misty-jungle/LICENSE)。源码与发布都自称0.0.7，但现有release记录没有精确tag→commit绑定，因此本轮名称为“3b2babb源码快照本机构建”，不声称发行资产复刻。

仅复制未修改的main.rs、engine.rs、来源记录和MIT到忽略的artifacts/runs/misty-snapshot-native/source/，使用已安装rustc 1.99.1、edition2021、opt-level2离线编译，没有下载依赖或解析含PyO3／wasm的完整Cargo workspace。产物artifacts/runs/misty-snapshot-native/jungle-engine为590,384字节的Mac arm64 Mach-O，SHA256为61e8b8201e5430c5ff1a1a7d6c2e7fe36ef3c7777214d7760ba1c39bc1461bcf。

构建与两次烟测约1.76秒。两个真实状态均调用go depth 2 movetime 100 nodes 10000，实际完成二层，166／175节点，分别返回项目象A3→A4和狮A9→B9，均属于项目合法着。完整stdin／stdout、编译命令和源码副本保留在产物目录；[轻量证据](2026-12-05-misty-native-evidence.json)保存版本和哈希。这只验收两个普通状态，未做特殊规则集合对照、长比赛或作者棋力复现。

## 为什么值得参考

[CLI源码](../../reference-sources/misty-jungle/jungle-engine/src/main.rs:184)实际传入net=None、tablebase=None：它使用手工评价，不需神经权重或残局库。完整搜索包括α–β、迭代加深、TT、静态补搜、PVS、LMR、killer和history；不能把它等同于只搬几项公式。

[手工评价](../../reference-sources/misty-jungle/jungle_rust/src/engine.rs:565)使用动物价值表0／65／22／30／40／50／75／90／100，子力贡献为其两倍；距敌穴一格内奖400，否则按距离奖励，敌陷阱扣该子的价值。鼠价值较高、穴前奖励更突出。原生score cp是手工单位，不是胜率、W−L或KL。

## 接入前必须明确的差异

| 项目 | 当前项目 | 原生Misty | 影响 |
|---|---|---|---|
| 重复 | NONE，不因重复判终局 | 当前搜索路径重复即作为和棋处理 | 不传reps也不能消除差异 |
| 总半步 | 400上限 | 没有对应上限 | 不能完全表达当前任务 |
| 无吃子 | 200，按项目裁判优先级 | 200，但无合法着／吃光与时钟优先级不同 | 临界状态可能有不同结果 |
| TT身份 | 完整状态＋剩余深度，单次调用 | 主要棋盘与行棋方 | 不直接移植为项目缓存契约 |
| 走法历史 | 完整状态和历史保留 | position的moves后缀被忽略 | 每手传最新FEN |

普通捕获、鼠水陆、陷阱和狮虎跳河的源码规则大体对应当前scoring0，但没有对整个合法着集合做运行证明。FEN为高行到低行、R/C/D/W/P/T/L/E以及r／b行棋方。烟测采用数字格索引保持相同、项目白方映射原生red／大写、项目黑方映射原生black／小写；格名不同：项目square0是A9，Misty为A1。因此原生a7a6在页面是A3→A4，不能直接显示原生UCI字符串。

## 建议路线

若目标是比较成熟传统引擎，用完整Misty进程最忠实；先明确原生重复假设、计数和裁判差异，再实现单独命名的规则适配版，保留原快照及修改证据。不能只在外部用我们的裁判，就宣称其内部搜索也遵守相同任务。

若目标是隔离“手工叶子与NNUE”差异，可以只移植Misty公式到本项目共同规则／搜索，成本小；应叫“Misty公式共同搜索基线”，其棋力不是完整Misty棋力。

建议以后保留两种不同用途：完整外部引擎评实战；共同搜索下的公式基线评叶子选择。当前教师、小F1、P旧两层、自己的手工对手也继续有用。[五败局复盘](../experiments/hand-loss-probe/results.md)针对的是我们自己的手工对手，没有把两者混淆。
