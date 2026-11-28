# 共享捕获关系筛选

日期：2026-11-29。[0005](../../decisions/0005-shared-relations-screening.md) 开发筛选、[0006](../../decisions/0006-align-group-training.md) 共同权重修订及 [0007](../../decisions/0007-frozen-observation-holdout.md) 首次保留测试均已完成，原 F1/F2 和两版各 24 次训练完整保留。[开发结果](results.md) 未见可靠共享优势；[冻结测试报告](holdout-results.md) 记录共享主 CE 均值改善，但相对基础 F1 区间含零，尚未满足事前收益条件。

[扩充数据](data.md) 为 train 11,156 行/335 分量、small 3,705/111、dev 1,700/62、test 2,105/64，已采样关联图隔离交集为零。目标是检查统一选权重后，一个跨位置共享的关系编码是否有预测收益及更好的有限数据表现。

## 施工与提交边界

1. 数据工具：复用观察筛选，新增旧材料隔离、train/dev/test 和嵌套 train 两档，核对边界后提交；抽取/准备实际数据，轻量结果另归档。
2. 特征与模型：增加 128 个共享捕获关系索引和版本化导出，手算编码/共享与模型接口验证后提交。
3. 训练与开发比较：统一按 dev 分量等权 CE 保存权重，固定四组×两档×三种子的配置及入口，验证选择/隔离后提交。
4. 执行与分析：记录所有 24 次实际结果、覆盖、成本和选择依据；正式协议先冻结，保留测试只有在冻结后才使用。

原始分片、数据、权重与预测均在 artifacts/，主仓库保存配置、来源/划分/运行摘要及可读分析。新 test 不用于开发推理、特征覆盖筛选或案例选择。

## 数据复现入口

```sh
python3 -B scripts/sample_dataset.py ../references/research/datasets/katago-animalchess-2025/selfplay.zip --config configs/data/research-v2.json --output artifacts/data/katago-none-research-v2/source
python3 -B scripts/prepare_research.py artifacts/data/katago-none-research-v2/source --legacy artifacts/data/katago-none-development-v1/prepared --output artifacts/data/katago-none-research-v2/prepared
```

归档参数可替换为本机实际路径；主代码不依赖外层固定位置。Windows 使用相应 Python 入口，实际跨平台运行尚未核验。准备需先有原开发材料作为隔离锚点。

## 固定开发比较入口

```sh
.venv/bin/python -B scripts/screen_relations.py artifacts/data/katago-none-research-v2/prepared --output artifacts/runs/shared-relations/screening-v1
```

[固定配置](../../../configs/experiments/shared-relations-screening-v1.json)、[共享特征](../../specs/shared-captures.md) 与 [选择规则](../../specs/training-selection.md) 已建立。四组参数为 65,859/130,371/74,051/74,091；选择规则和相关模型用例通过，两版各 24 次训练现均已完成。

上述 v1 已完成，[逐行训练结果](row-weighted-results.md) 记录 19/24 次选 epoch0 的共同问题。按 [0006](../../decisions/0006-align-group-training.md) 另立 [v2 分量等权训练配置](../../../configs/experiments/shared-relations-screening-v2.json)，相同四组/数据/种子/预算统一对齐优化目标，原结果保留。复现 v2：

```sh
.venv/bin/python -B scripts/screen_relations.py artifacts/data/katago-none-research-v2/prepared --protocol configs/experiments/shared-relations-screening-v2.json --output artifacts/runs/shared-relations/screening-v2
```

[v2 开发结果](results.md) 记录 full 主 CE 0.965367/0.985121/0.980720/0.967763，所有 full 模型选中训练后权重，仍无共享特征可靠收益；small 共享三个模型均选 epoch0，不能支持学习效率。将 full 三组的权重与测试指标先冻结，再检验保留 test；本开发摘要没有 test 推理结果。

## 冻结保留测试入口

[0007 决策](../../decisions/0007-frozen-observation-holdout.md)、[冻结配置](../../../configs/experiments/shared-relations-holdout-v1.json) 与 [评分规范](../../specs/reserved-evaluation.md) 固定 full 的 F1-H64、共享-H64、F1-H72 三组及九份所选权重。先提交并确认工作树干净，才运行：

```sh
python3 -B -S scripts/evaluate_reserved.py artifacts/data/katago-none-research-v2/prepared --screening artifacts/runs/shared-relations/screening-v2 --check-only
python3 -B -S scripts/evaluate_reserved.py artifacts/data/katago-none-research-v2/prepared --screening artifacts/runs/shared-relations/screening-v2 --output artifacts/runs/shared-relations/holdout-v1
```

check-only 不打开 test 文件。评估不重新训练、只用标准库独立 CPU 推理，已有输出拒绝覆盖。首次结果产生后不再用 test 调整候选。跨设备须准备匹配哈希的数据与 v2 输出；主仓库里的轻量摘要不包含完整模型和大数据。

首次测试已在干净提交 6ecd54d 上完成；[轻量结果](holdout-result.json) 和 [保存预测复核](holdout-verification.json) 随 Git 管理。重新运行属于同一已观察 test 的复现，须使用新的输出目录，不提供新的独立检验。
