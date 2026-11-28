# F1 离线开发闭环

日期：2026-11-29。阶段：开发验证，正式 F1/F2 比较尚未冻结。规则口径与复用边界见 [0003 决策](../../decisions/0003-offline-development-task.md)，顺序与文件职责见 [施工计划](plan.md)。

## 已完成

- 数据适配基础已提交为 9f0697a；开发规则决策为 4caef2d。Git 作者 freeman，3345393465@qq.com，没有推送。
- [五期抽样](sampling.md) 共十份分片、57,380,709 字节；实际逐行检查 490,397 行，格式/观察错误 0。
- stage=0、scoring=0、DRAW、NONE、当前棋子数量及主对局筛选后有 1,856 行，54 个独立对局；win/loss/noResult 为 404/394/1,058。当前候选无跨对局棋盘族连接，不代表追加数据后仍无连接。
- [来源清单](source-manifest.json) 与 [审计记录](source-audit.json) 保存实际来源、字段分布、配置/代码版本和哈希。
- [开发集清单](dataset-manifest.json) 已记录 1,623 行/43 对局的 train，以及 233 行/11 对局的 dev；两侧共享对局与棋盘镜像族都为 0。80% 按组数划分，行数比例因此不同。train 的赢/输/和为 360/364/899，dev 为 44/30/159；没有按标签重选种子或划分。

## 接下来

开发集已保留棋盘、共同上下文、部分历史字段和完整行来源，下一步运行小型 F1 保存/导出/独立 CPU 推理闭环。dev 只有 11 局且和棋比例较高，指标用于开发排查，不能作为正式泛化结论。不设置正式测试集，不从行数或 loss 推断棋力。

## 复现抽样

从主项目根目录运行，输出必须是新目录：

```sh
python3 -B scripts/sample_dataset.py \
  ../references/research/datasets/katago-animalchess-2025/selfplay.zip \
  --output artifacts/data/katago-none-development-v1/source

python3 -B scripts/audit_dataset.py \
  artifacts/data/katago-none-development-v1/source/npz/*.npz \
  --config configs/data/development-audit.json \
  --output artifacts/runs/f1-development/source-audit

python3 -B scripts/prepare_development.py \
  artifacts/data/katago-none-development-v1/source \
  --output artifacts/data/katago-none-development-v1/prepared
```

CLI 路径可以按设备调整。Windows 可将 python3 换为 py -3，审计入口要求显式传入多个 NPZ 文件（PowerShell 的通配符展开行为不同）。采样和审计不需要训练依赖或联网。
