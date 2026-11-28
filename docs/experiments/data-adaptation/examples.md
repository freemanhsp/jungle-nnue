# 数据适配局面样例

从 verified-audit/examples.jsonl 确定性摘取。大写为行棋方，小写为对方；y 向下增加。这些样例用于检查字段解释，不代表全量分布、可达性或棋力。

## stage1_excluded_example

来源：03FB68C6F5EC64F9.npz，零起始行号 0。

```text
    a b c d e f g
y0: . . d . . c .
y1: . l . . p . .
y2: . . L . . . .
y3: . . . . . . .
y4: . . . t . . .
y5: W . . . r . .
y6: . . . T . . P
y7: . . C . R . .
y8: . D . . . . .
```

stage=1；scoring=2；draw=weight；loop=twoone。

最终 win/loss/noResult：[1.0, 0.0, 0.0]；即时搜索目标：[0.8905113339424133, 0.0639786496758461, 0.045510001480579376]。

game hash：`83882de0e00d508bb6322e8e5c7b7fd2`；原始动作 turn index：53。

行棋方效用：-0.8597341775894165；部分历史（63 格索引）：`[[], [], [], [], [], [], [], [], [], [], [], [], [], []]`。

## nonstandard_inventory_example

来源：03FB68C6F5EC64F9.npz，零起始行号 34。

```text
    a b c d e f g
y0: t . . . . . l
y1: c . . . . d .
y2: e . w . p . .
y3: . . . . . . r
y4: . . . . . . .
y5: L . . . . . .
y6: . R P . W . E
y7: . . . . . C .
y8: L . . . . . T
```

stage=1；scoring=3；draw=weight；loop=repeatend。

最终 win/loss/noResult：[1.0, 0.0, 0.0]；即时搜索目标：[0.9812828898429871, 0.009014037437736988, 0.009703055955469608]。

game hash：`6268c925ca6cade0a265d79f3d3392df`；原始动作 turn index：7。

行棋方效用：0.2350892871618271；部分历史（63 格索引）：`[[], [], [], [], [], [], [], [27], [], [], [], [], [], []]`。

## scoring0-draw-seventhree

来源：03FB68C6F5EC64F9.npz，零起始行号 6860。

```text
    a b c d e f g
y0: . . . . . . .
y1: . t p . . d .
y2: e . . . . . .
y3: . . . . . . .
y4: . . . . . . .
y5: . . . . . . l
y6: . R P D E . .
y7: . W . . . . .
y8: . . . . . T .
```

stage=0；scoring=0；draw=draw；loop=seventhree。

最终 win/loss/noResult：[0.0, 0.0, 1.0]；即时搜索目标：[0.029063180088996887, 0.46582841873168945, 0.5051084160804749]。

game hash：`23f72068d7b917b1b648f1dc62fd3f15`；原始动作 turn index：26。

行棋方效用：0.6200065016746521；部分历史（63 格索引）：`[[43], [], [], [], [], [], [], [9], [], [], [], [], [], []]`。
