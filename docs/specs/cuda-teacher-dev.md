# WSL/CUDA 教师开发与跨后端对照

更新日期：2026-12-04。

本机64条root64/FP32真实评分、独立核验及续跑已完成；教师计算较同样本Mac保存结果快6.48倍。
具体速度口径、数值差异和生产交接边界见[实际运行记录](../experiments/2026-12-04-wsl-cuda-label-dev.md)。

## 范围与身份

入口为 `scripts/run_cuda_label_dev.py`，原生构建为 `engine/cuda/CMakeLists.txt`，
配置为 `configs/experiments/teacher-cuda-dev-v1.json`。复用固定斗兽棋 KataGo
`f7743af9` 源码、V201 权重和 v2 完整状态桥；新增 Linux/CUDA 构建，
采用 GPU0、FP32/NCHW、batch 上限4、单评估线程和单搜索线程。
root/64、对称变换0、scoring0/DRAW/NONE/400/200 与当前搜索默认值保持一致。

源快照许可为 MIT，来源和完整文件清单沿用快照 `.reference-provenance.json`。
权重来源由开发包 manifest、Mac 教师规格与原资产记录绑定；本入口仅使用该固定权重做本地开发。
`teacher_bridge.cpp` 的 OpenCL 头与 tuner 写入分支增加编译条件；
Mac 的 OpenCL 分支继续保留。同步这些实现变更后，原冻结 Mac 构建的代码哈希会不匹配，
需另行重建和冻结新身份，不能修改旧证据中的哈希来绕过校验。

CUDA 的 protocol/build/binary/model、编译器、架构、cuDNN 版本与库哈希共同进入独立教师规格。
OpenCL tuner 字段为 null，不引用 Mac tuner，不命中原 Mac 缓存。
构建路径、库路径、版本与日志保留在本机 artifacts，不写个人路径到配置。

## 开发包

`jungle-label-dev-bundle-v1` 包包含64个已经完成的 TRAIN 请求，
原 Mac 请求/响应、基线根 WLD、权重和来源证据。导入时核对所有成员名称、
文件大小、SHA256 与 manifest；拒绝重复、越界和符号链接成员，完成后原子发布。
逐条核对候选/分量/传输ID、完整请求键、状态重放和 Mac WLD，并独立审查 PV。

这些行只是开发重评分，不是新的生产待办。独立标签库绑定整个包的 manifest 哈希
及 CUDA 教师规格，拒绝已含正式任务的库或来自其他包/教师的库。
导出每行标记 `development_only=true`，新增生产标签数量始终为0。
原全包注册表及 Mac 的当前生产队列不参与此入口。

## 环境与命令

本次环境目标为 WSL2/Linux x86_64、Python3.12、CUDA Toolkit12.8、cuDNN8.9.7、
CMake和GCC；RTX4070 Laptop 使用架构89。标注不需要安装 PyTorch。
安装依赖需要约720MB下载，虚拟环境、包缓存和编译产物分别留在本机。
Ubuntu 缺少 ensurepip 时可用系统 pip 的 `--python` 安装到不含pip的虚拟环境：

```sh
python3.12 -m venv --without-pip .venv
python3.12 -m pip --python .venv install --no-deps 'numpy>=2,<3' nvidia-cudnn-cu12==8.9.7.29
.venv/bin/python -B scripts/run_cuda_label_dev.py import /path/to/jungle-label-dev-2026-12-04.zip
.venv/bin/python -B scripts/run_cuda_label_dev.py build --cudnn-root .venv/lib/python3.12/site-packages/nvidia/cudnn --architectures 89
.venv/bin/python -B scripts/run_cuda_label_dev.py inspect --name inspect-01
```

构建日志和身份位于 `artifacts/runs/teacher-cuda/v1/`。
inspect 只检查64个完整状态/走法/输入，不初始化模型、不生成新概率。
实际评分继续要求已提交的干净代码树；每次输出目录必须新建，数据库可以续跑：

```sh
.venv/bin/python -B scripts/run_cuda_label_dev.py run --limit 4 --seconds 120 --output artifacts/runs/teacher-cuda/v1/dev-01
.venv/bin/python -B scripts/run_cuda_label_dev.py run --limit 64 --seconds 600 --output artifacts/runs/teacher-cuda/v1/dev-02
.venv/bin/python -B scripts/run_cuda_label_dev.py run --limit 64 --seconds 30 --output artifacts/runs/teacher-cuda/v1/dev-resume
```

默认开发库为 `artifacts/data/label-dev/cuda/labels.sqlite3`，正常中断和租约恢复沿用持久化标注器。
失败保留原文、尝试和错误；CUDA不可访问、模型不兼容或非法响应不能成为成功标签。
完成后复核保存响应与导出；重复运行应命中已完成缓存，教师调用为0。
compare 从保存结果报告神经前向/根WLD差异、主类差异和两端实际计算耗时，不调用模型。

## 验收边界

验收顺序为包与Mac原文核验、CUDA编译、64状态inspect、4条评分、全部64条评分、
新进程续跑零调用和独立响应核验。首轮评分总预算750秒，正确性失败停止评分分支。
结果与限制记录到有日期的实验报告；正式待办的拆批、租约交接、全量来源权限与回收合并
仍需单独实现。本开发包不提供正式生产交接权限，数值差异按真实结果记录。
