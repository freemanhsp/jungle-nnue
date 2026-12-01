# Direct training with train.py

For complete reproducible training workflows, use [[Training workflows|Basic-training-procedure-(training-workflows)]]. Direct invocation is useful for trainer development and experiments. Set up the container and run the checks described in [[Developing and testing with Docker|Developing-and-testing-with-Docker]] first.

## Run a small experiment

From the repository root on the host:

```bash
./run_docker.sh NVIDIA /absolute/path/to/data
```

Inside the container, inspect the current CLI and run a small training job:

```bash
python train.py --help
python train.py /data/training.binpack \
    --validation-datasets /data/validation.binpack \
    --accelerator cuda --gpus '0,' \
    --threads 4 --num-workers 4 --batch-size 16384 \
    --epoch-size 1000000 --validation-size 100000 \
    --max-epochs 2 --default-root-dir /data/runs/experiment
```

This is a development example, not a recipe for a competitive network. Use `--accelerator cpu` in a CPU container. ROCm uses the PyTorch `cuda` accelerator name as well. Apple Silicon MPS requires native setup outside Docker; see the repository README.

Positional paths are training datasets; multiple paths are interleaved. `--validation-datasets` selects separate validation data; repeat the option for additional validation datasets. Without separate validation data, training data is reused. Validation is disabled by default (`--validation-size 0`).

`--epoch-size` controls positions per epoch, `--batch-size` controls positions per batch, and `--max-epochs` limits the run. GPU memory use and throughput depend on batch size, architecture, and loader settings. Benchmark `--threads` and `--num-workers` on your hardware. CUDA can use multiple devices through `--gpus`; consult the current help for distributed training options.

Specify `--features`, `--l1`, and other model options to match the target engine and recipe. Dataset filtering and loss settings affect both learning and validation loss; compare engine results when assessing network strength. See [the workflow configuration guide](https://github.com/vondele/nettest#external-tools-and-data) for recording datasets and trainer and engine revisions.

## Restart training

Use `--resume-from-model /data/model.pt` to initialize weights while starting fresh trainer and optimizer state. Use `--resume-from-checkpoint /data/model.ckpt` to restore a training checkpoint. When resuming a checkpoint, set `--max-epochs` to the desired total epoch count.

Keep the architecture and feature options consistent with the saved model. A `.nnue` contains quantized inference weights and does not preserve optimizer state; convert it to `.pt` before using it as an initial model.

## Convert a checkpoint

```bash
python serialize.py --help
python serialize.py /data/model.ckpt /data/model.nnue
```

Supply the same model options used during training where required. Conversion quantizes weights and coalesces virtual features, so it is lossy. Check compatibility with Stockfish using the evaluation cross-check described in the Docker development guide. For automated conversion, optimization, and engine testing, see [the workflow guide](https://github.com/vondele/nettest#execution-of-a-recipe).

## Monitor training

Checkpoints and TensorBoard events are written under `--default-root-dir`. See the Docker development guide for viewing events from the host. Validation loss helps compare runs with the same data and loss settings; engine matches are needed to assess playing strength. Use multiple seeds when evaluating changes affected by training variance.
