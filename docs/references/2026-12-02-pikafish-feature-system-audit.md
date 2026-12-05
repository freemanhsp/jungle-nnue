# Pikafish 特征系统完整源码核对与版本对照

审查日期：2026-12-02。更新日期：2026-12-05。性质：固定版本的静态源码审计，不是训练结果。

起始问题：**皮卡鱼到底把什么信息交给 NNUE，如何编码、组合和快速更新？迁移到斗兽棋时，哪些可以保留，哪些必须重建，哪些可以暂缓？** 用户要求先把上游系统分析完整，再选择实施范围。本文件整理上游事实；逐项迁移及施工安排见[特征改造计划](../experiments/pikafish-feature-redesign/plan.md)。

初读建议先看第 1、2、5、7、11 节，再按需要核对公式与表格。英文缩写：P 是棋子位置输入，T 是棋子之间的关系输入，STM 是当前行棋方；本文的“头／专家”是按条件选用的后层网络参数。

## 1. 结论与证据边界

Pikafish 并非简单地把棋子数量、等级和攻击圈拼成一段统计向量。它同时使用**条件化的棋子位置、绑定两端棋种与格子的关系、双视角共享累加、通道乘积、平方与线性后层、材料专家，以及配套的增量和缓存**。部分信息通过 ID 选择表达，部分通过网络组合表达，部分在搜索或评分后处理完成。

正式分析版本是随本仓库管理的 `3063a28667d141bfb550124b76a7a74215f31d9a`，来源见[清单](manifest.json)与[快照记录](../../reference-sources/pikafish/.reference-provenance.json)。外部设计稿采用 `1c66b9b21cf2f280ce3b3ffa80c1c6609f2b29ff`；本地 Git 缓存有该对象，版本比较单列在第 10 节。没有联网更新，也没有改第三方源码。

本轮审阅 NNUE 全部文件及其攻击、局面维护、搜索接线与评分依赖。33 个关键源文件逐字节 SHA-256 与快照记录一致；独立算术重建得到 P 基础表 689、T 词表 45,547 和 225 种材料组合的原始专家映射。证据见[机器清单](pikafish-feature-audit/static-tables.json)。并行只读复核独立确认了 689、45,547、逐攻击者及棋种对数量；字典序列化哈希由主审计程序生成，没有声称第二程序独立核对了该哈希。

“完整”指该固定版本中**特征及其消费、更新的公开实现范围**，不包括未公开训练配方、发布权重的实际数值、筛选收益的历史实验或游戏最优解。没有编译或执行 Pikafish，没有加载它的发布权重，没有读取本项目训练／开发／新确认数组。未知事项明确列出，不能靠推测补成事实。

## 2. 全系统清单：每一机制放在哪里

下列 A 编号也用于迁移计划，以便逐项检查是否遗漏。

| 编号 | 上游机制 | 信息或作用 | 正式版关键数值／边界 |
|---|---|---|---|
| A01 | 棋种合法格与 PSQ | 所属方、棋种、格子；两方将帅都包含 | 基础 689 项；不是全局合法性证明 |
| A02 | 己将锚定 | 位置输入依己将位置条件化 | 6 个学习桶；不再乘敌将桶 |
| A03 | 全盘视角／镜像 | 翻色、纵翻、左右规范化 | 每视角独立选择，P/T 同步变换 |
| A04 | 中心镜像编码 | 两将居中时决定左右规范化 | 64 位维护状态；不作为额外输入向量 |
| A05 | 前表材料条件 | 本方车、马／炮是否存在 | 4 个 P 权重块；T 不分该块 |
| A06 | 四元关系 | 源棋种、源格、目标格、目标棋种 | T 共 45,547 项，含同色与异色 |
| A07 | 静态筛选／部分反向去重 | 限定关系词表 | 140 个有效带色棋种对；不是所有关系无向化 |
| A08 | 当前占用攻击 | 遮挡、炮架、马腿、象眼等改变 T 激活 | 只保留占用目标；不调用全合法走法 |
| A09 | 双视角共享累加 | P/T 对同一隐通道求和，双方共享权重 | 每视角 1024 个 i16 通道，偏置一次 |
| A10 | 裁剪与乘积 | 每视角两半通道交互 | 1024→512；两视角拼接共 1024 |
| A11 | 平方／线性／skip 后层 | 非线性交互和直接输出通路 | 1024→32→32→1，拼接宽 64／128 |
| A12 | 材料专家与 fallback | 不同材料使用不同后层参数 | 32 原始桶，文件实际存 1～32 头 |
| A13 | 整数／导出契约 | 数值范围、字节布局、版本与加载检查 | i8 权重、i16 前表、i32 后层；非浮点等价复刻 |
| A14 | DirtyPiece／DirtyThreats | 棋盘变化生成位置与关系增删 | 远处射线／腿眼也变化；事件非净集合差 |
| A15 | 栈／刷新／Finny | 延迟重建、前向与反向追补、撤销 | 缓存只保存偏置＋P，随后重提 T |
| A16 | 非零块／SIMD／查表 | 让同一数学计算更快 | 不增加棋局信息，也不同时跑全部专家 |
| A17 | 标量输出／搜索接线 | 原始估值→缩放→搜索→显示 WDL | 材料、计步、修正历史不都是 NNUE 特征 |
| A18 | 训练来源与未知项 | 决定权重如何学习 | 实际配方未取得；通用训练器不能替代证据 |

```mermaid
flowchart TD
    S[规则局面与占用] --> P[P：689×6×4 条件位置表]
    S --> T[T：45,547 条筛选后的棋子关系]
    P --> A[同一套权重生成双方 1024 通道累加器]
    T --> A
    A --> M[各方半通道乘积得到 512；STM 在前拼接 1024]
    M --> H[按材料选一个后层：32 / 32 / 平方线性拼接 / skip]
    H --> V[单个整数局面分数]
    V --> E[材料及计步缩放；搜索修正与分数回传]
    S --> E
    E --> B[根节点选择走法]
```

## 3. K6H4 位置输入：689、六王桶、四材料块

### 3.1 棋种与静态允许格

来源：[K6H4 定义](../../reference-sources/pikafish/src/nnue/features/k6h4.h#L78)、[PSQOffsets 生成](../../reference-sources/pikafish/src/nnue/features/k6h4.cpp#L32)。采用 `square=9*rank+file`，file A～I 对应 0～8，rank 0～9。大写表示规范化后的己方，小写表示对方。R 车、A 士、C 炮、P 兵、N 马、B 象、K 将帅。

按 `AllPieces` 顺序、每种允许格升序分配连续 PSQ 地址：

| 棋子 | 规范化后的允许格 | 数量 | 基础 PSQ 地址 |
|---|---|---:|---|
| R | 全盘 | 90 | 0～89 |
| A | D0、F0、E1、D2、F2 | 5 | 90～94 |
| C | 全盘 | 90 | 95～184 |
| P | 第 3／4 排 A、C、E、G、I；第 5～9 排全列 | 55 | 185～239 |
| N | 全盘 | 90 | 240～329 |
| B | C0、G0、A2、E2、I2、C4、G4 | 7 | 330～336 |
| K | D0、E0、D1、E1、D2、E2 | 6 | 337～342 |
| r | 全盘 | 90 | 343～432 |
| a | D7、F7、E8、D9、F9 | 5 | 433～437 |
| c | 全盘 | 90 | 438～527 |
| p | 第 0～4 排全列；第 5／6 排 A、C、E、G、I | 55 | 528～582 |
| n | 全盘 | 90 | 583～672 |
| b | C5、G5、A7、E7、I7、C9、G9 | 7 | 673～679 |
| k | D／E／F 列×第 7～9 排 | 9 | 680～688 |

己方 343 项＋对方 346 项＝689。己将的 F 列已经经左右镜像规范化，因此只占 6 项；**不能在规范化之前把真实合法的 F 列王拒绝掉**。没有忽略己方王；全盘最多 32 枚棋子，P 活跃列表容量为 32。

车、炮、马地址直接为本行起始偏移＋square。兵的压缩公式为：

```text
P，rank=3/4：185 + 5*(rank-3) + file/2
P，rank=5..9：195 + 9*(rank-5) + file
p，rank=0..4：528 + 9*rank + file
p，rank=5/6：573 + 5*(rank-5) + file/2
```

这里整除只用于已筛选的偶数列。其余小格集合按表列格子的 square 升序编号，机器证据保留全部具体格子。源码的无效 PSQOffsets 默认零初始化，合法 R/A0 的地址也为零；移植时必须单独验证占格或设无效哨兵，不能用“地址为零”检测无效。静态允许格不保证任意组合可从标准开局到达。

### 3.2 己将桶与全局镜像

来源：[王位表及镜像选择](../../reference-sources/pikafish/src/nnue/features/k6h4.h#L102)、[IndexMap](../../reference-sources/pikafish/src/nnue/features/k6h4.h#L139)。己将距本方底线的行 j=0、1、2：

| 己将列 | 桶 K | mirror |
|---|---|---|
| D | 2j，即 0／2／4 | false |
| E | 2j+1，即 1／3／5 | 敌将在 D 为 false，在 F 为 true，在 E 用中心比较 |
| F | 2j，即 0／2／4 | true |

敌将既参与普通 PSQ，又参与镜像选择，但不额外引入敌将位置桶。两个视角分别决定镜像，结果不必相同。

```text
WHITE，无镜像：(x,y)       WHITE，镜像：(8-x,y)
BLACK，无镜像：(x,9-y)     BLACK，镜像：(8-x,9-y)
BLACK 同时执行棋子颜色 pc ^= 8；P/T 的两个端点使用相同变换。
```

这保留全盘左右关系，不能替换成每颗棋子独立取 `min(x,8-x)`；BLACK 也不是无条件转 180 度。

### 3.3 双将居中的 64 位比较：完整细节

来源：[编码生成](../../reference-sources/pikafish/src/nnue/features/k6h4.h#L153)、[最终比较](../../reference-sources/pikafish/src/nnue/features/k6h4.cpp#L43)、[放／移／删子维护](../../reference-sources/pikafish/src/position.h#L327)。这段编码只选择规范化方向，不作为新一组网络输入。

正式基准 `B=0xa4a9285316e9d3a7`。其位段由低到高：

| 位段 | 累计部分 | B 内偏移值 |
|---|---|---:|
| 0～6 | 车格子编码和 | 39 |
| 7～13 | 炮格子编码和 | 39 |
| 14～20 | 马格子编码和 | 39 |
| 21～34 | 兵格子编码和 | 6327 |
| 35～37 | 象格子编码和 | 2 |
| 38～39 | 士格子编码和 | 1 |
| 40～42 | padding | 0 |
| 43 | 低部向数量部分进／借位的 guard | 1 |
| 44～46 | 车左右数量差 | 2 |
| 47～49 | 炮左右数量差 | 2 |
| 50～52 | 马左右数量差 | 2 |
| 53～56 | 兵左右数量差 | 5 |
| 57～59 | 象左右数量差 | 2 |
| 60～62 | 士左右数量差 | 2 |
| 63 | 累计状态中王是否居中 | 1 |

这些基准偏移不是当前棋子数量／子力分数。非中央列的棋子先取 `r=WHITE?rank:9-rank`，`f=min(file,8-file)`，`x=(3-f)*10+r`，x 为 0～39。非王格子码 q：车／炮／马为 x，士为 r/2，象在最外 A／I 列为 2、其余为 r/4，兵为 `82*x+(x*x)%41`。单子贡献为：

```text
左翼 A..D： +(2^数量段起始位 | q << 格子段起始位)
右翼 F..I： -上述值，按 unsigned 64 位补码
中央 E：0
王在 E：贡献 0；王在 D/F：贡献 2^63
```

王在 E 的“单枚贡献”是零；初始 B 已有 bit63=1，离开 E 后加 `2^63` 回绕将该位翻成零。不能照源码注释里的示意图误读成 E 列王单枚加 `2^63`。

每色累计 `M_c=B+Σ本色单子贡献 mod 2^64`；中心镜像判定：

```text
mid(c) = bit63(M_c) && bit63(M_other)
         && (M_c < B || (M_c == B && M_other < B))
```

仅两王都居中才启用，先比较本方，恰等 B 才比较对方，两方都等 B 固定不镜像。高位左右数量差优先于低位位置码。兵二次项比旧线性编码多保留一些位置区分：旧 `5+8=6+7`，新 q 和分别 1114、1110；对 x=0～39 的 820 个允许重复无序二元组合，算术复核无 q 和碰撞，但这不构成所有合法棋盘无碰撞证明。

初始化见[position.cpp](../../reference-sources/pikafish/src/position.cpp#L175)，放子加、删子减、移子减旧加新；吃子分别维护双方，撤销恢复棋子及编码，null move 不改棋子编码。任意棋子移动都有可能改变中心镜像，不能只在王移动时检查。

### 3.4 材料块与最终 P 地址

来源：[材料块](../../reference-sources/pikafish/src/nnue/features/k6h4.cpp#L83)、[权重块指针](../../reference-sources/pikafish/src/nnue/nnue_feature_transformer.h#L232)。

```text
H = 2*I(己方还有车) + I(己方还有马或炮)，H=0..3
local_P = 689*K + PSQ(normalized_piece,normalized_square)
global_P_row = 4134*H + local_P
总行数 = 689*6*4 = 16,536
```

`make_index` 返回块内地址；全局地址是展平权重数组的解释。H 只看存在性，既不看敌方材料也不看精确数量。精确数量用于后层专家；T 是另一张数组，不随 H 或 K 再分块。

## 4. FullThreats 关系输入：完整筛选与激活

### 4.1 关系含义

来源：[静态表](../../reference-sources/pikafish/src/nnue/features/full_threats.cpp#L38)、[运行时全量提取](../../reference-sources/pikafish/src/nnue/features/full_threats.cpp#L129)。关系键为 `(attacker_piece,from,to,target_piece)`，两端棋种均含颜色。遍历双方全部实际棋子，取占用感知攻击格与全部占用格交集，规范化后查表，只保留有效 ID。

所以 T 表达**被筛选过的占用格攻击／同方控制联系**。它包括友子目标，但没有把友子变成假想敌子再检查捕获；也不包含全部空格控制、完整合法性、自将检查、全部将军边、连续战术、必然回吃或“吃子一定有利”。Full 不是“把所有棋局知识写全”。

### 4.2 ValidPairs 全部组合

来源：[16×16 矩阵](../../reference-sources/pikafish/src/nnue/features/full_threats.cpp#L41)、[棋子编号](../../reference-sources/pikafish/src/types.h#L189)。0 是空，8 保留；其行列全部 false。下表列出其余 14×14 矩阵**所有 true 的目标**，未列的均 false；总计 140 个 true。

| 源 | 同色目标 | 异色目标 |
|---|---|---|
| R | R A C P N B K | r a c p n b |
| A | R A C N | r c p n |
| C | R A C P N B K | r a c p n b |
| P | C P N B | a c p n b |
| N | R A C P N B K | r a c p n b |
| B | R C P N B K | r c p n |
| K | 无 | 无 |
| r | r a c p n b k | R A C P N B |
| a | r a c n k | R C P N |
| c | r a c p n b k | R A C P N B |
| p | c p n b | A C P N B |
| n | r a c p n b k | R A C P N B |
| b | r c p n b k | R C P N |
| k | a c n b | C P N |

具体边界：R→r **保留**；P→r 排除；己 K 的出向关系全部排除；敌 k 保留部分出向关系；全部异色棋子→将帅目标排除，部分友子→己将控制保留。该人工矩阵的训练收益和历史选择动机未由源码证明，不能补写成必然最优设计。

### 4.3 静态词表如何得到 45,547

四维表先填哨兵 45,547，再按源棋种 `AllPieces`、源格升序、目标棋种 `AllPieces`、目标格升序赋 ID。两端先满足第 3 节 ValidBB，棋种对满足 ValidPairs。兵用有色候选攻击，炮用四个邻格作假想炮架产生同线距离至少 2 的候选，其余用空盘 PseudoAttacks。

接着做部分反向去重：

```text
same_type && type != KNIGHT
&& (type != PAWN || (opposite_color && same_file)
                 || (same_color && same_rank))
```

满足条件只分配规范化后 `from>to` 的方向。马保留双向，因为马腿阻挡可能不对称；兵只在上述特定条件去反向；不同棋种保留方向。不能改成全体关系无向化、按棋子等级排序或一律只保留源 ID 小的一端。

独立复算的最终 ID 数量矩阵如下；零表示没有最终 ID：

| 源\目标 | R | A | C | P | N | B | K | r | a | c | p | n | b | k | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R | 765 | 85 | 1530 | 935 | 1530 | 119 | 102 | 765 | 85 | 1530 | 935 | 1530 | 119 | 0 | 10030 |
| A | 8 | 4 | 8 | 0 | 8 | 0 | 0 | 8 | 0 | 8 | 8 | 8 | 0 | 0 | 60 |
| C | 1208 | 67 | 604 | 738 | 1208 | 95 | 80 | 1208 | 67 | 604 | 738 | 1208 | 95 | 0 | 7920 |
| P | 0 | 0 | 126 | 86 | 126 | 2 | 0 | 0 | 15 | 126 | 16 | 126 | 19 | 0 | 642 |
| N | 508 | 30 | 508 | 318 | 508 | 40 | 36 | 508 | 30 | 508 | 318 | 508 | 40 | 0 | 3860 |
| B | 16 | 0 | 16 | 4 | 16 | 8 | 4 | 16 | 0 | 16 | 16 | 16 | 0 | 0 | 128 |
| K | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| r | 765 | 85 | 1530 | 935 | 1530 | 119 | 0 | 765 | 85 | 1530 | 935 | 1530 | 119 | 153 | 10081 |
| a | 8 | 0 | 8 | 8 | 8 | 0 | 0 | 8 | 4 | 8 | 0 | 8 | 0 | 8 | 68 |
| c | 1208 | 67 | 604 | 738 | 1208 | 95 | 0 | 1208 | 67 | 604 | 738 | 1208 | 95 | 120 | 7960 |
| p | 0 | 15 | 126 | 31 | 126 | 19 | 0 | 0 | 0 | 126 | 86 | 126 | 2 | 0 | 657 |
| n | 508 | 30 | 508 | 318 | 508 | 40 | 0 | 508 | 30 | 508 | 318 | 508 | 40 | 54 | 3878 |
| b | 16 | 0 | 16 | 16 | 16 | 0 | 0 | 16 | 0 | 16 | 4 | 16 | 8 | 4 | 128 |
| k | 0 | 0 | 24 | 24 | 24 | 0 | 0 | 0 | 12 | 24 | 0 | 24 | 3 | 0 | 135 |

合计同色 23,072、异色 22,475，总计 45,547。所有 140 个有效棋种对最终都有至少一个 ID。字典的紧凑 JSON 键顺序为 `[源棋子编号,源格,目标格,目标棋子编号]`，SHA-256 为 `a6a5c4e67f268a75d1654f5dc57ad5fe4701acdf9385a5b74333a4861fa0eb63`。这是重建字典哈希，不是发布模型指纹。

### 4.4 当前占用攻击的全部棋种规则

主要实现：[attacks.h](../../reference-sources/pikafish/src/attacks.h#L111)。

| 棋种 | T 所用的当前几何 | 与合法走法的区别 |
|---|---|---|
| 车 | 正交射线，含第一占用目标后停止 | 友子也可成为控制目标 |
| 炮 | 第一占用格为炮架，越过后到第二占用格停止 | 不含无炮架的普通不吃子移动；炮架和目标均可为友子 |
| 马 | 八个日字候选，长轴邻格马腿被任意色子占据则阻挡 | 反向入向检查使用 KNIGHT_TO，不能用普通马攻击代替 |
| 象 | 斜两格，象眼被占则阻挡，不能过河 | 未作自将或局面历史检查 |
| 士 | 九宫内斜一步 | 仅攻击几何 |
| 将帅 | 九宫内正交一步 | 此调用不是飞将射线 |
| 兵 | 本色前一步，过河后加左右，不后退 | 另有 PAWN_TO 反向表 |

飞将、应将、钉住与自将合法性分别由[checkers／legal](../../reference-sources/pikafish/src/position.cpp#L473)、[xattacks_by](../../reference-sources/pikafish/src/position.h#L260)、[movegen](../../reference-sources/pikafish/src/movegen.cpp#L79)处理。FullThreats 没调用这些完整合法性过滤。

炮架、马腿、象眼的身份没有作为四元关系中的第三枚棋子字段；其占用只决定关系激活。空盘候选存在也不代表当前可激活，更不代表完整局面可达。运行时先同时规范化两端、BLACK 翻转两端颜色，再查静态表。源码提取注释提到升序，但实现按源格／目标格遍历，**没有按最终 ID 排序**，下游不能依赖该注释。

## 5. 从稀疏输入到局面分数：完整网络

### 5.1 共享双视角累加器与乘积

来源：[FeatureTransformer](../../reference-sources/pikafish/src/nnue/nnue_feature_transformer.h#L78)、[标量转换](../../reference-sources/pikafish/src/nnue/nnue_feature_transformer.h#L407)、[整数类型](../../reference-sources/pikafish/src/nnue/nnue_common.h#L58)。每个视角 v：

```text
A_v = bias + Σ P 权重行 + Σ T 权重行
bias：1024×i16
P 权重：16536×1024×i8；T 权重：45547×1024×i8
A_v：1024×i16；两方使用同一套 bias/P/T 权重
Z_v[j] = floor(clip(A_v[j],0,255)*clip(A_v[j+512],0,255)/512)
j=0..511；Z_v 范围 0..127，u8
Z = concat(Z_STM, Z_opponent)，长度1024
```

P/T 是两张独立权重数组，贡献相加，不是先运行两个网络再平均；偏置只加一次。两方累加器各 1024，不是每方 512，也不是两方共 1024；乘积后才各 512。乘的是同一视角前后半通道，随后拼接两方，不是直接把己方向量乘敌方向量。

该相乘对输入组合引入交互，但不保证任何指定战术一定被学会。旧本地 `clip(0,2)` 后乘积除 4 属于浮点尺度适配，不能直接叫上游整数逐位复现。

### 5.2 后层的每条路径

来源：[NetworkArchitecture](../../reference-sources/pikafish/src/nnue/nnue_architecture.h#L40)、[平方激活](../../reference-sources/pikafish/src/nnue/layers/sqr_clipped_relu.h)、[线性裁剪](../../reference-sources/pikafish/src/nnue/layers/clipped_relu.h)。三个 affine 的权重为 i8，偏置与输出为 i32，激活为 u8。数学标量链：

```text
lin_k(x) = clip(x >> k, 0, 127)
sqr_k(x) = min(127, (int64(x)*x) >> (2*k+7))

z0 = affine(1024→32)(Z)
h0 = concat(sqr_7(z0), lin_7(z0))              # 64
z1 = affine(64→32)(h0)
h1 = concat(sqr_6(z1), lin_6(z1))              # 64
fwd = affine(128→1)(concat(h0,h1)) + z0[30]-z0[31]
q = trunc_toward_zero(fwd * (600*16)/(128*64*2))
raw_nnue = trunc_toward_zero(q/16)
```

平方对**有符号原始 z** 求平方，负值也可能得到正激活，不能写成 `ReLU(z)^2`。最终层同时消费 h0 和 h1，不能简写成只消费最后 32 个神经元。skip 来自第一 affine 最后两个原始输出之差，不是第二层 residual，也没有先裁剪。乘积中的除法是非负向下取整；末端有符号除法向零截断，Python 的负数 `//` 不能直接替代。

后层第一 affine 使用非零块索引加速；正常评估只执行选中的一个专家。诊断 trace 可列出所有存储专家，不代表每个搜索叶子执行全部头。

### 5.3 网络规模与数值契约

上游前表共 62,083 行、63,572,992 个 i8 权重，偏置 1024 个 i16。每专家 35,009 个可训练参数：32,800＋2,080＋129；整数权重与偏置有效载荷 35,204 字节。前表有效载荷 63,575,040 字节，加 s 个专家为 `63,575,040+35,204*s`，不含文件头、组件 hash、描述、对齐和缓存。不能把整个网络叫 65,859 参数，也不能只凭稀疏 ID 数推算训练内存。

前表用 i16 维护和增减，后层用 i32、输出缩放乘法用 i64；迁移时需要检查实际活跃数、权重界和溢出，不可因上游使用 i16 就省掉本地范围核验。SIMD 使用饱和缩窄、pack 和移位优化，最终要用同一整数 oracle 验证。

## 6. 32 个原始材料专家与文件 fallback

来源：[layer_stack](../../reference-sources/pikafish/src/nnue/network.cpp#L111)。以 STM 为己方，uR／vR 是两方车数 0～2，uN／vN 是马＋炮数 0～4，S=uN+vN：

| 条件 | 原始桶 |
|---|---|
| uR=vR | `8*uR + 4*I(uN=vN) + min(floor(S/2),3)` |
| uR=2、vR=1 | `24+I(S>=4)` |
| uR=1、vR=2 | `26+I(S>=4)` |
| uR>0、vR=0 | `28+I(S>=4)` |
| uR=0、vR>0 | `30+I(S>=4)` |

四维 3×3×5×5 共 225 种组合，全部映射保存在机器清单，原始 0～31 都可选到。这里用精确车数及双方马炮数，不是前表的己方存在性四桶，也不是按总棋子数平均分档。

加载文件时还有 `layerStackFallback[32]`：允许实际只存 1～32 个代表专家。要求每个代表 f[s]=s，其数量恰等 stored；每个非代表必须直接指向代表，即 f[f[s]]=f[s]，不能有链或循环。代表按升序映射为密集存储索引。源代码支持 32 个原始桶不等于实际发布文件必定存 32 份独立网络；本轮没有加载权重，**实际 fallback 内容未知**。

## 7. 增量更新、撤销、刷新与 Finny 缓存

### 7.1 DirtyPiece 与 DirtyThreats

来源：[差分类型](../../reference-sources/pikafish/src/types.h#L291)、[局面维护](../../reference-sources/pikafish/src/position.h#L327)、[关系更新](../../reference-sources/pikafish/src/position.cpp#L757)。位置差分包含移动棋子、from／to、被吃棋子及吃子格等；关系事件编码为 u32：

| 位 | 内容 |
|---|---|
| 31 | add／remove 标志 |
| 20～23 | 源棋子 |
| 16～19 | 目标棋子 |
| 8～15 | 目标格 |
| 0～7 | 源格 |

原始 DirtyThreats 容量 64、每视角 T 活跃容量 64、每视角增／删列表各 64 是不同约束。容器固定数组并带 assert，不会自动扩容；这些源码常量不是斗兽棋上界证明。

put 先改棋盘再生成新增，remove 先生成移除／发现关系再删棋子，普通 move 在旧格删除、更新棋盘、新格增加。吃子先 remove 源，再 swap 目标；目标格前后都占用，swap 使用 `ComputeRay=false` 处理关系身份替换，不能当成先腾空再堵塞。

更新必须涵盖：

| 变化来源 | 受影响关系 |
|---|---|
| 移动／被吃棋子 | 自身出向关系，及其他子到该格的入向关系 |
| 车射线阻塞格 | 远车与射线另一侧目标，端点可能都未移动 |
| 炮射线格 | 已有炮架时目标变换；无炮架时炮架增删导致后续目标变换 |
| 马腿／象眼 | 源与目标都未移动的跳子关系也可能改变 |
| 仅占用身份替换 | 处理入向车／炮及非射线身份，不重复制造通路腾空事件 |

`KNIGHT_TO` 是反向马攻击；`between` 排除源、包含目标，`ray_pass` 排除两端，端点约定不能混用。Dirty 列表尚未过视角／ValidPairs／镜像筛选，可有抵消事件，**不是去重后的最终边集差**。最终按权重增减形成净变化。

### 7.2 撤销与延迟计算

来源：[AccumulatorStack](../../reference-sources/pikafish/src/nnue/nnue_accumulator.cpp#L79)、[搜索 push/pop](../../reference-sources/pikafish/src/search.cpp#L628)、[do／undo_move](../../reference-sources/pikafish/src/position.cpp#L569)。

搜索在 move 前 push、保存 blockBefore、注册 dirty 并标记未计算；需要评分时才寻找可复用累加器。撤销恢复棋盘和旧 StateInfo，再 pop 回旧累加器，不重新生成逆向 dirty。null move 只换行棋方，没有普通棋子变化；它是搜索优化，不能加入斗兽棋合法棋谱作为“停一手”。

复用路径包括向已计算祖先追溯并正向补差、双方共享可用后缀一次读取原始 dirty；无可用祖先时先刷新当前局面，还可交换增删方向反向补齐前面的兼容状态。不能把实现概括为每步都重新提取全盘，也不能假设每个状态都会立刻做完整 NNUE。

### 7.3 刷新条件与缓存内容

来源：[requires_refresh](../../reference-sources/pikafish/src/nnue/features/k6h4.cpp#L104)、[缓存结构](../../reference-sources/pikafish/src/nnue/nnue_accumulator.h#L58)、[实际刷新](../../reference-sources/pikafish/src/nnue/nnue_accumulator.cpp#L856)。某视角须刷新：己将移动，或该视角材料块改变，或 mirror 改变。敌将移动本身不是当前视角必刷条件，除非改变镜像；吃掉最后一车／马炮可能改变被吃方材料块。

T 自身不分 K/H 桶，主要全局失效因素是 mirror；但**当前共享累加器遇到任何上述刷新都会重提当前 T**，不能把理论上最小失效范围当成实际刷新行为。

每线程 Finny 共 `4材料块×12王／镜像缓存状态×2视角=96` 条：原始合法王格 9 类，E 列镜像再加 3 类。12 是缓存分类，6 是学习桶，不能混成特征维度。每条记录偏置＋P 累加、旧棋盘数组与占用 bitboard；不包含搜索分数或长期缓存的完整 T。

实际刷新顺序：找到相应 Finny 条目，比较缓存棋盘与当前棋盘更新 P，保存新的 P 缓存，然后对当前 T 全量提取并加到本次组合累加器。偏置、P 与 T 不应重复加入。

## 8. 整数导出、非零块与硬件布局

来源：[网络读写](../../reference-sources/pikafish/src/nnue/network.cpp#L313)、[版本／读字节](../../reference-sources/pikafish/src/nnue/nnue_common.h#L64)、[权重排列](../../reference-sources/pikafish/src/nnue/nnue_feature_transformer.h#L161)、[NNZInfo](../../reference-sources/pikafish/src/nnue/nnz_helper.h)。

文件为小端，版本 `0x6A448AFA`；头部有完整网络结构 hash 和描述长度／文本。接着检查 LayerStackTableHash=`0x5A7AB1E5`、raw=32、stored 与 fallback 合法性。分别校验 transformer 和各存储后层的组件 hash、读取数据、要求精确 EOF。前表按 bias、T 权重、P 权重存储；各 affine 保存偏置和权重，激活无学习参数。

正式 P hash=`0xab005cef`，T hash=`0x2c41eaea`；transformer hash 为 `ROTL32(T_hash,1) XOR P_hash XOR (1024*2)`，复算 `0xf383813b`。完整网络结构 hash 还 XOR 后层架构与 LayerStackTableHash。源码后层结构 hash 对平方激活／部分局部尺度有 TODO，**结构 hash 不是所有语义的完整替代物**；迁移还应记录 schema、固定源码、尺度与权重内容哈希。

加载时将通道按 SIMD pack 和 paired widening 顺序重排，保存时逆排列；affine 也有对应 scrambled 访问。整数数学 ID 与权重逻辑次序不能直接用运行时内存位置解释。

NNZInfo 记录**变换后输出的非零块**，不是原始 P/T ID；用于跳过首 affine 的全零块。AVX／SSE／NEON／RVV／LSX 等分支、成对平方线性激活、预取、对齐、i8 成对加减和 bitboard magic／PEXT 查表都属于同一运算的加速，不能当新特征。Magic 表初始化枚举相关占用 mask 的子集，车炮使用射线，马象使用腿眼；几何由 attacks.h 定义。

## 9. 网络之外：输出、规则、搜索与显示概率

### 9.1 实际返回的标量如何处理

来源：[evaluate.cpp](../../reference-sources/pikafish/src/evaluate.cpp#L60)、[搜索修正](../../reference-sources/pikafish/src/search.cpp#L80)。当前正式版无 optimism 入参。先得到 NNUE 标量，再做：

```text
se：STM 简单材料差
se_norm = trunc(se*1024/(abs(se)+1024))
n_norm  = trunc(nnue*1024/(abs(nnue)+1024))
corr = trunc(se_norm*n_norm/512)
v = nnue + trunc(nnue*corr/65536)
v += trunc(total_material*v/80030)
v -= trunc(v*rule60_count/244)
最后限制在非将死评分范围
```

材料权重来自当前 types／Position，不能把相同常数用于斗兽棋。搜索还可加入 pawn、minor、双方 nonpawn、continuation 的 correction history，按 cv/131072 修正并限制将死范围；这不是 transformer 的特征 ID。当前静态 evaluate 断言无将军，应将由搜索链处理。

P/T 没有单独总步数、完整历史、搜索树、教师 PV 或 policy。计步缩放、重复／长将规则、终局、时间预算和迭代加深在外围。扫描正式 NNUE／evaluate 未见独立 PSQT 加分项或显式 tempo 参数；也不能把历史文档中的 optimism 描述套在本版本。

### 9.2 UCI WDL 显示不是三分类神经输出

来源：[win_rate_model／to_cp／wdl](../../reference-sources/pikafish/src/uci.cpp#L530)。显示模型用加权材料 `10R+5N+5C+3B+2A+P`，限制 17～110、除以 65 得 m，两个三次多项式：

```text
a(m)：[220.59891365,-810.35730430,928.68185198,79.83955423]
b(m)：[61.99287416,-233.72674182,325.85508322,-68.72720854]
W(v)=round(1000/(1+exp((a-v)/b)))
L(v)=W(-v)；D(v)=1000-W(v)-L(v)
显示 centipawn=round(100*v/a)；显示 WDL 顺序 W,D,L
```

这是局面分数的经验显示变换，涉及搜索分数及材料，不是网络输出 W/L/D 三个 logit，也不是训练标签定义。本地 soft W/L/D 教师、交叉熵与 W−L 搜索效用是斗兽棋适配，不应声称原样复制了 Pikafish 训练目标。

## 10. 两个本地版本的完整相关差异

| 项目 | 外文版本 1c66b9b | 正式版本 3063a286 |
|---|---|---|
| 位置类名 | HalfKAv2_hm | K6H4 |
| 689／合法格／AllPieces | 相同 | 相同 |
| 六王桶、四材料存在性、IndexMap | 相同 | 相同 |
| 全局展平 P 地址 | `689*(4*K+H)+PSQ` | `4134*H+689*K+PSQ` |
| 兵格子码 | x，8 位 | `82*x+x²%41`，14 位 |
| 象格子码 | x，shift29，7 位 | 压缩 0／1／2，shift35，3 位 |
| 士格子码 | x，shift36，7 位 | r/2，shift38，2 位 |
| 车／炮／马格子码、数量部分 | 不变 | 不变 |
| padding | 无 | 3 位 |
| BalanceEncoding | `0xa4a92a74e989d3a7` | `0xa4a9285316e9d3a7` |
| 中央王贡献与累计标志 | 同一语义 | 同一语义 |
| P hash | `0x7f234cb8` | `0xab005cef` |
| T 维数／ValidPairs／反向条件 | 45,547；规则不变 | 45,547；规则不变 |
| T hash | `0x2e6b9d04` | `0x2c41eaea` |
| transformer hash | `0x23f47eb0` | `0xf383813b` |
| 前表／后层通道 | 1024／32／32 | 1024／32／32 |
| 后层材料选择 | 16 原始桶 | 32 原始桶＋存储 fallback |
| 刷新记录 | Position 当场设置 DirtyPiece.requires_refresh | 保存 blockBefore，累加器按需核验 |
| 攻击几何 | 同规则 | 同规则，RayPass 存储转置及部署改动 |

旧位段基准：车／炮／马 39、兵 76、象／士 39，计数段及 guard 与新版本一致。旧对象入口为本地缓存内 `git show 1c66b9b:src/nnue/features/half_ka_v2_hm.h`、对应 cpp／architecture／network；必须在该缓存执行 Git，不误认为正式快照文件路径。

尺寸相同不证明 ID、镜像、权重、状态布局或导出兼容。FullThreats 静态规则虽相同，归一化受中心镜像演进影响，不能概括为仅改名。原2026-12-02审查未取得2025-06-23标签，2048宽度当时未核验。2026-12-05按用户要求取得官方2b6cf79的8个选读源码／许可文件，确认前层2048、独立PSQT16桶、psqt＋positional与optimism／complexity；来源和完整边界见[历史PSQT核对](2026-12-05-pikafish-2025-06-psqt.md)。不将该历史版本混入本表的两个2026提交或原参数冻结。

## 11. 对迁移判断有直接影响的事实

| 常见理解 | 源码核对后的准确说法 |
|---|---|
| 皮卡鱼就是位置＋攻击数量 | 关系绑定两端身份和格子，且网络与条件化也改变表达 |
| 同方控制就是一定能回吃 | 只表达特定占用攻击几何；真实回吃取决于进攻者、规则与后续局面 |
| 固定兽穴使所有条件化都无意义 | 活动王位轴可退化，材料条件、镜像和双视角仍是不同机制 |
| 复制 45,547 表就能使用 | 该表依赖象棋几何和筛选；斗兽棋必须重建词表及权重 |
| 16／32 是 NNUE 深度 | 是后层材料专家选择；正常评估仅执行一头 |
| 复刻输入就等于复刻整个发布引擎 | 还差数值、缓存、搜索和训练配方；棋力须独立检验 |
| 当前 F1 只统计数量 | 本地 F1 已有所属方、动物、位置与计步上下文 |

## 12. 已知缺口、来源目录和可重复核验

训练层另见[Pikafish 训练目标专项审查](2026-11-30-pikafish-training-objective.md)及[训练补充包](2026-12-01-nnue-training-supplement-review.md)。README 的数据致谢指向 Pika Xiangqi Zero／ODbL，但不提供本次发布权重的真实标签混合、损失、样本筛选、初始化、训练量和超参数。通用 Stockfish 训练器只证明一种可用训练方式，不证明 Pikafish 照此训练。源代码 GPL-3.0-or-later，见[许可](../../reference-sources/pikafish/Copying.txt)；后续复制源码／再发布需依具体复用记录许可，本轮只分析。

完整源入口：

| 范围 | 文件入口 |
|---|---|
| P 定义、表、桶、镜像 | [k6h4.h](../../reference-sources/pikafish/src/nnue/features/k6h4.h)、[k6h4.cpp](../../reference-sources/pikafish/src/nnue/features/k6h4.cpp) |
| T 定义、静态词表、激活与差分 | [full_threats.h](../../reference-sources/pikafish/src/nnue/features/full_threats.h)、[full_threats.cpp](../../reference-sources/pikafish/src/nnue/features/full_threats.cpp) |
| 攻击几何与占用查表 | [attacks.h](../../reference-sources/pikafish/src/attacks.h)、[attacks.cpp](../../reference-sources/pikafish/src/attacks.cpp)、[bitboard.h](../../reference-sources/pikafish/src/bitboard.h)／[cpp](../../reference-sources/pikafish/src/bitboard.cpp) |
| 局面、差分、终局／走法边界 | [types.h](../../reference-sources/pikafish/src/types.h)、[misc.h](../../reference-sources/pikafish/src/misc.h)、[position.h](../../reference-sources/pikafish/src/position.h)／[cpp](../../reference-sources/pikafish/src/position.cpp)、[movegen.cpp](../../reference-sources/pikafish/src/movegen.cpp) |
| 前表、网络与逐层计算 | [transformer](../../reference-sources/pikafish/src/nnue/nnue_feature_transformer.h)、[architecture](../../reference-sources/pikafish/src/nnue/nnue_architecture.h)、[layers](../../reference-sources/pikafish/src/nnue/layers) |
| 栈、Finny 与非零块 | [accumulator.h](../../reference-sources/pikafish/src/nnue/nnue_accumulator.h)／[cpp](../../reference-sources/pikafish/src/nnue/nnue_accumulator.cpp)、[nnz_helper.h](../../reference-sources/pikafish/src/nnue/nnz_helper.h) |
| 文件与评分接线 | [network.h](../../reference-sources/pikafish/src/nnue/network.h)／[cpp](../../reference-sources/pikafish/src/nnue/network.cpp)、[common](../../reference-sources/pikafish/src/nnue/nnue_common.h)、[misc](../../reference-sources/pikafish/src/nnue/nnue_misc.cpp)、[evaluate](../../reference-sources/pikafish/src/evaluate.cpp)、[search](../../reference-sources/pikafish/src/search.cpp)、[uci](../../reference-sources/pikafish/src/uci.cpp) |

在主项目根目录可复算静态证据，输出到临时文件后比较：

```sh
python3 -B docs/references/pikafish-feature-audit/recompute_static_tables.py > /tmp/pikafish-static-tables.json
cmp docs/references/pikafish-feature-audit/static-tables.json /tmp/pikafish-static-tables.json
```

程序只读固定源码、检查来源 hash 并进行独立几何／算术转译，不运行模型或训练。它验证静态表的解释与数值，不等于编译后的原引擎动态对拍。未解决事项：筛选的真实训练收益、发布 fallback／权重值、64 活跃／dirty 上界形式证明、全部合法棋盘可达性、原引擎 make/unmake 全面执行验证，以及斗兽棋迁移收益。所有这些都保留在后续计划中，不能写成此次已验证成果。
