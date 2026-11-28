# F1 离线开发闭环

日期：2026-11-29。阶段：开发验证，正式 F1/F2 比较尚未冻结。规则口径与复用边界见 [0003 决策](../../decisions/0003-offline-development-task.md)，顺序与文件职责见 [施工计划](plan.md)。

## 已完成

- 数据适配基础已提交为 9f0697a；开发规则决策为 4caef2d。Git 作者 freeman，3345393465@qq.com，没有推送。
- [五期抽样](sampling.md) 共十份分片、57,380,709 字节；实际逐行检查 490,397 行，格式/观察错误 0。
- stage=0、scoring=0、DRAW、NONE、当前棋子数量及主对局筛选后有 1,856 行，54 个独立对局；win/loss/noResult 为 404/394/1,058。当前候选无跨对局棋盘族连接，不代表追加数据后仍无连接。
- [来源清单](source-manifest.json) 与 [审计记录](source-audit.json) 保存实际来源、字段分布、配置/代码版本和哈希。
- [开发集清单](dataset-manifest.json) 已记录 1,623 行/43 对局的 train，以及 233 行/11 对局的 dev；两侧共享对局与棋盘镜像族都为 0。80% 按组数划分，行数比例因此不同。train 的赢/输/和为 360/364/899，dev 为 44/30/159；没有按标签重选种子或划分。

## 实际结果与下一步

四步开发闭环已完成。实现为 d520bad，实际 12 轮训练、断点/独立 CPU 验收通过；[结果与问题回答](results.md) 记录指标、过拟合迹象和成本，[原始结果](training-result.json) 及 [独立复核](training-verification.json) 已归档。

下一步明确正式 F2 假设与公平对照，再决定追加数据和正式划分。当前 dev 只有 11 局且和棋比例较高，已用于查看曲线，不能作为正式测试集；不从行数或 loss 推断棋力。F1 的 [特征语义](../../specs/features.md) 与 [模型格式](../../specs/model-format.md) 已固定为开发 v1。

## 训练与推理

安装主项目 training 依赖后，从主项目根目录运行；输出目录必须是新目录：

```sh
.venv/bin/python -B scripts/train_f1.py \
  artifacts/data/katago-none-development-v1/prepared \
  --config configs/training/f1-development-v1.json \
  --output artifacts/runs/f1-development/f1-none-v1

python3 -B scripts/predict_f1.py \
  artifacts/runs/f1-development/f1-none-v1/model.json \
  artifacts/data/katago-none-development-v1/prepared/dev.jsonl
```

Windows 使用 `.venv\Scripts\python.exe`，命令参数相同。第二条仅需标准库。复现时按 CLI 调整本机路径，既有产物不覆盖。原始断点、JSON 模型、train/dev 的两套逐行预测及 result.json 均保存在 artifacts/。Git 只记录小型配置、规范、环境摘要及结果证据。

固定配置：1008 棋子位置特征、17 公共输入、H=64、65,859 参数，CPU 两线程，种子 1729，Adam lr=0.003，batch=256，12 epoch。没有超参数搜索、dev 选 epoch、类别重采样或数据增强。每个 batch 按原行权重平均交叉熵；指标也按行权重报告 CE、accuracy、三类平方误差之和 Brier，权重与样本数量另记。

记录 epoch=0 与每轮完整 train/dev 指标，最终使用固定第 12 轮。基线为 train 加权标签先验和恒判和棋；恒判和棋的 CE 依赖记录的 1e-12 概率下限，不代表它是概率校准模型。训练步吞吐量与独立 Python 推理耗时分开记录，后者不代表 C++、量化或增量推理性能。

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
