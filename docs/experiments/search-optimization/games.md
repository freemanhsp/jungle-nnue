# 搜索优化32盘速查

记录日期：2026-12-05。

来自已核验完整棋谱；黑／下方先手，前16半步是随机开局，表中步数只计引擎实际走子。完整原记录在 `artifacts/runs/search-optimization/v1/`，结果范围见[报告](results.md)。

| 棋谱ID | 黑方 | 白方 | 结果 | 实际半步 | 吃子 |
|---|---|---|---|---:|---|
| pair0-opening0-swap0 | P-time | P-depth2 | P-depth2胜（den） | 76 | P-depth2：4；P-time：5 |
| pair0-opening0-swap1 | P-depth2 | P-time | P-time胜（den） | 60 | P-time：5；P-depth2：4 |
| pair1-opening0-swap0 | F1-time | F1-depth2 | 和棋（no_capture） | 184 | 0 |
| pair1-opening0-swap1 | F1-depth2 | F1-time | F1-time胜（den） | 140 | F1-time：4；F1-depth2：1 |
| pair2-opening0-swap0 | P-time | hand-time | 和棋（no_capture） | 220 | hand-time：2；P-time：1 |
| pair2-opening0-swap1 | hand-time | P-time | P-time胜（den） | 30 | hand-time：2；P-time：2 |
| pair3-opening0-swap0 | P-time | small-time | small-time胜（den） | 130 | P-time：2；small-time：3 |
| pair3-opening0-swap1 | small-time | P-time | P-time胜（den） | 64 | P-time：1；small-time：1 |
| pair0-opening1-swap0 | P-time | P-depth2 | P-time胜（den） | 217 | P-depth2：3；P-time：2 |
| pair0-opening1-swap1 | P-depth2 | P-time | P-time胜（den） | 158 | P-time：2；P-depth2：2 |
| pair1-opening1-swap0 | F1-time | F1-depth2 | 和棋（no_capture） | 206 | F1-time：1；F1-depth2：1 |
| pair1-opening1-swap1 | F1-depth2 | F1-time | F1-time胜（den） | 54 | F1-time：1 |
| pair2-opening1-swap0 | P-time | hand-time | hand-time胜（den） | 20 | 0 |
| pair2-opening1-swap1 | hand-time | P-time | hand-time胜（den） | 35 | hand-time：1 |
| pair3-opening1-swap0 | P-time | small-time | P-time胜（den） | 131 | P-time：3；small-time：2 |
| pair3-opening1-swap1 | small-time | P-time | P-time胜（den） | 42 | P-time：4；small-time：1 |
| pair0-opening2-swap0 | P-time | P-depth2 | P-time胜（den） | 33 | P-depth2：2；P-time：3 |
| pair0-opening2-swap1 | P-depth2 | P-time | P-time胜（den） | 46 | P-time：3；P-depth2：2 |
| pair1-opening2-swap0 | F1-time | F1-depth2 | 和棋（no_capture） | 242 | F1-depth2：3 |
| pair1-opening2-swap1 | F1-depth2 | F1-time | F1-time胜（den） | 40 | F1-time：2 |
| pair2-opening2-swap0 | P-time | hand-time | hand-time胜（den） | 56 | P-time：2；hand-time：6 |
| pair2-opening2-swap1 | hand-time | P-time | P-time胜（den） | 50 | hand-time：3；P-time：1 |
| pair3-opening2-swap0 | P-time | small-time | P-time胜（den） | 41 | P-time：2；small-time：2 |
| pair3-opening2-swap1 | small-time | P-time | small-time胜（den） | 47 | small-time：4；P-time：2 |
| pair0-opening3-swap0 | P-time | P-depth2 | P-time胜（den） | 59 | P-depth2：1；P-time：2 |
| pair0-opening3-swap1 | P-depth2 | P-time | P-time胜（den） | 32 | P-time：2；P-depth2：1 |
| pair1-opening3-swap0 | F1-time | F1-depth2 | 和棋（no_capture） | 234 | F1-depth2：1 |
| pair1-opening3-swap1 | F1-depth2 | F1-time | F1-time胜（den） | 28 | 0 |
| pair2-opening3-swap0 | P-time | hand-time | hand-time胜（den） | 28 | P-time：1；hand-time：2 |
| pair2-opening3-swap1 | hand-time | P-time | hand-time胜（den） | 57 | hand-time：3 |
| pair3-opening3-swap0 | P-time | small-time | small-time胜（den） | 382 | P-time：3；small-time：4 |
| pair3-opening3-swap1 | small-time | P-time | P-time胜（den） | 236 | P-time：3；small-time：2 |
