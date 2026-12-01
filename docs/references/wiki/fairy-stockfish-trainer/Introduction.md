If you are new to NNUE, you might want to start reading about NNUE itself in the [Fairy-Stockfish wiki](https://github.com/fairy-stockfish/Fairy-Stockfish/wiki/NNUE).

## What you need
* A CUDA capable GPU: https://developer.nvidia.com/cuda-gpus
* Training data generator: https://github.com/fairy-stockfish/variant-nnue-tools
* Training code: https://github.com/fairy-stockfish/variant-nnue-pytorch

**Note:** If you are already familiar with official Stockfish training, be aware that Fairy-Stockfish uses a HalfKAv2 based genalized NNUE architecture, and a generalized `bin` training data format (with 512 instead of 256 bit) incompatible with the official Stockfish trainer. For deeper technical insight into the differences between the training data and NNUE networks in Fairy-Stockfish compared to official Stockfish, see the [technical details](./Technical-details).

## Steps

### Variant choice
Before starting the training, please check if any of the limitations mentioned in the [FAQ](./FAQ#which-variants-are-supported) apply to the variant you want train.

### Training data generation
The first step in the training of NNUE networks is the generation of training data. The training data generator code is based on Fairy-Stockfish and is available at https://github.com/fairy-stockfish/variant-nnue-tools. You can download it from the [releases](https://github.com/fairy-stockfish/variant-nnue-tools/releases). Alternatively, building the training data generator code yourself from source works the same way as [compiling Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish/wiki/Compiling-Fairy-Stockfish).

See the page on [training data generation](./Training-data-generation) in this wiki for more details.

### NNUE training
In order to run NNUE training for specific variants, the code requires minor adjustments to specify board size, piece types, etc. The reason for that is that the training code is variant-agnostic and other than those minor adaptations has no knowledge of the rules of the variants. The training data generator writes the required settings files for the training code when specifying the variant and the target directory in `trainer_config yourvariant /your/target/directory`.

After that you can run the main `train.py` script to train an NNUE network with generated training data. As a final step of the training the generated network needs to be transformed to the format compatible with Fairy-Stockfish using the `serialize.py` script.

See the page on [NNUE training](./NNUE-training) in this wiki for more details.

There are demos for running the training online using Kaggle or Colab, see
* https://www.kaggle.com/fabianfichter/variant-nnue-demo
* https://colab.research.google.com/drive/1ve1Q807qAki7m7k4ZG17oP48wORFhbQZ?usp=sharing

for detailed usage of Kaggle notebook, see [Training through Kaggle GPU](https://github.com/fairy-stockfish/variant-nnue-pytorch/wiki/Training-through-Kaggle-GPU) section.

### Testing
In order to test a trained NNUE network, there are several options depending on the variant.
* [cutechess](https://github.com/cutechess/cutechess) is both available as a GUI and a command line client and can run engine matches for a large number of variants.
* [variantfishtest](https://github.com/ianfab/variantfishtest) is a simple variant-agnostic testing script that can be used for testing of arbitrary variants in Fairy-Stockfish.
* [fairyfishtest](https://github.com/fairy-stockfish/fairyfishtest) is another python script similar to variantfishtest and also can be used for all variants supported by Fairy-Stockfish. It is mainly used for testing four-player variants like bughouse.

### Upload
When a trained NNUE network performns well in testing, you can upload it via [this form](https://forms.gle/8Am9LTqXQJo43ps79) to make it available [here](https://drive.google.com/drive/folders/1m5PpiI3Kjzk_ow7F5RkwKnbO0Td-qb9J?usp=sharing). After that, please also update the [list of current strongest NNUE networks](https://fairy-stockfish.github.io/nnue/#current-best-nnue-networks) by raising a pull request against the [NNUE page in the website repository](https://github.com/fairy-stockfish/fairy-stockfish.github.io/blob/main/nnue.markdown#current-best-nnue-networks), so that others can easily find the network you trained.

## Limitations
* Both the training data generation tool as well as this repository only support the `bin` format and no `binpack`.
* Many of the helper scripts/functionality in this repository are not maintained and likely broken since they rely on chess-specific code. The essential functionality of generating `bin` training data and using it for NNUE training of HalfKAv2 networks with the `train.py` and `serialize.py` scripts is working though.

See the [FAQ](./FAQ) for more info on supported variants and common pitfalls.