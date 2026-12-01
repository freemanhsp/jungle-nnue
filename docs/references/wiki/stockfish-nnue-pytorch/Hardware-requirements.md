# Hardware requirements

GPU training requires at least:

- 10 GB of system RAM.
- 13 GB of GPU VRAM. This is very tight however.
- A supported NVIDIA or AMD/ROCm GPU and its driver.

`run_docker.sh` supports NVIDIA, AMD/ROCm, and CPU development containers. CPU is useful for correctness checks; native Apple Silicon MPS setup is described in the repository README. See [[Developing and testing with Docker|Developing-and-testing-with-Docker]].

## Storage and datasets

The complete set of binpacks listed in [the threats training recipe](https://github.com/vondele/nettest/blob/master/threats.yaml) requires 800+ GB of storage. Allow additional space for checkpoints, caches, and other outputs. Fast storage helps data loading and caching.

Training can also use a single small binpack, which requires much less disk space but produces weaker networks. Adjust the recipe's dataset selection to suit your storage and training goals. The full recipe's dataset size is not a minimum requirement for every training run. See [[Training workflows|Basic-training-procedure-(training-workflows)]].

## Training and engine testing

Memory use depends on architecture, batch size, and loader settings. Choose settings that fit your GPU, especially with 8 GB VRAM. Running multiple training jobs requires additional memory.

Engine testing requires additional system RAM and CPU resources. Running matches alongside training can reduce training throughput because both compete for CPU and memory bandwidth. Size concurrency for the resources available after accounting for training.
