# 入口、版本与复现边界

所有命令在主项目根目录运行。独立数据/评价/复核只用Python标准库；训练使用已安装training依赖的虚拟环境。Windows原生Python入口替换为py -3和虚拟环境Scripts中的python.exe，WSL沿用Linux路径；本轮只在Mac arm64实际执行。

旧source、legacy与previous的准备方式见 [扩充数据](../shared-relations/data.md) 与 [早期开发集](../f1-development/README.md)。完整外层归档不随Git传输，各设备需已核验的同版本本机副本，入口见 [资源索引](../../references/resource-catalog.md)。

以下是本轮实际命令，已有目录均受保护，不能在当前已有产物上覆盖。复现应使用独立检出/新产物目录；不能把复现已观察test重新称为独立发现。

## 数据准备

准备报告含Git HEAD及代码哈希。要复现冻结报告的逐字节身份，应使用a8349b8的干净检出并恢复相同父数据清单；之后使用89fb8af的训练检出。若改版本生成新manifest，须在训练前绑定新哈希并明确记为复现版本，不伪造旧来源。

~~~sh
python3 -B -S scripts/sample_dataset.py \
  ../references/research/datasets/katago-animalchess-2025/selfplay.zip \
  --config configs/data/pika-reserve-v1.json \
  --verification docs/references/dataset-verification.json \
  --output artifacts/data/pikafish-task-v1/source

python3 -B -S scripts/prepare_pikafish_task.py \
  --old-source artifacts/data/katago-none-research-v2/source \
  --new-source artifacts/data/pikafish-task-v1/source \
  --legacy artifacts/data/katago-none-development-v1/prepared \
  --previous artifacts/data/katago-none-research-v2/prepared \
  --output artifacts/data/pikafish-task-v1/prepared
~~~

## 固定训练与复核

训练版本89fb8af，协议与工作树须匹配HEAD且干净。未完成运行可加--resume，但要求HEAD/协议/数据/代码/已完成产物全部相同；换版本后不能接续旧目录。已完成目录拒绝重复覆盖。

~~~sh
.venv/bin/python -B scripts/experiment_pikafish.py \
  artifacts/data/pikafish-task-v1/prepared \
  --output artifacts/runs/pikafish-adaptation/v1

python3 -B -S scripts/verify_pikafish_results.py \
  artifacts/runs/pikafish-adaptation/v1 \
  artifacts/data/pikafish-task-v1/prepared \
  --output artifacts/runs/pikafish-adaptation/v1/dev-verification.json
~~~

## 首次新test与保存预测复算

首次评价版本238ed47，协议绑定本机已完成39份所选权重；另一设备重新训练不保证逐字节相同，需先提交自己的权重冻结记录才能评价，不修改原记录。--check-only只核对协议和权重身份，不打开test。当前官方输出已存在，不能重复首次评价；可直接复核保存预测，但复核输出须是新文件。

~~~sh
python3 -B -S scripts/evaluate_pikafish.py \
  artifacts/data/pikafish-task-v1/prepared \
  --training artifacts/runs/pikafish-adaptation/v1 \
  --output artifacts/runs/pikafish-adaptation/holdout-v1

python3 -B -S scripts/verify_pikafish_results.py \
  artifacts/runs/pikafish-adaptation/v1 \
  artifacts/data/pikafish-task-v1/prepared \
  --holdout artifacts/runs/pikafish-adaptation/holdout-v1 \
  --output artifacts/runs/pikafish-adaptation/holdout-v1/verification.json
~~~

最终复核重新读取保存预测/曲线/哈希，不载入任何网络，不增加模型推理。证据摘要随Git，完整数据、权重、预测在artifacts；新设备仅克隆Git不会自动取得这些大产物。
