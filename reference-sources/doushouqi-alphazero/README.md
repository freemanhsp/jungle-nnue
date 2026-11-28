# Dou Shou Qi (斗兽棋)

AlphaZero-style self-play training system for Jungle Chess. C++ handles the game engine and MCTS tree search; Python handles the neural network and training loop. The two sides communicate via pybind11 — C++ calls back into Python for batched GPU inference, avoiding the need for ONNX or libtorch.

## Architecture overview

```
┌─────────────────────────────────────────────────────────┐
│  Python                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ network.py   │  │ train.py     │  │ selfplay_cpp  │  │
│  │ ResNet model │  │ replay buffer│  │ .py           │  │
│  │ policy+value │  │ SGD training │  │ eval_fn       │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  │
│         │                 │                  │          │
│─────────┼─────────────────┼──────────────────┼──────────│
│         │          pybind11 boundary         │          │
│─────────┼─────────────────┼──────────────────┼──────────│
│  C++    │                 │                  │          │
│  ┌──────┴───────┐  ┌──────┴───────┐  ┌──────┴───────┐  │
│  │ doushouqi_cpp│  │ MctsGame     │  │ NNThread     │  │
│  │ .so module   │  │ suspendable  │  │ batches leaf  │  │
│  │ GIL mgmt     │  │ PUCT search  │  │ positions    │  │
│  └──────────────┘  └──────┬───────┘  └──────────────┘  │
│                           │                             │
│                    ┌──────┴───────┐                     │
│                    │ Game engine  │                     │
│                    │ move gen,    │                     │
│                    │ do/undo,     │                     │
│                    │ draw detect  │                     │
│                    └──────────────┘                     │
└─────────────────────────────────────────────────────────┘
```

**Self-play data flow:**
1. Python calls `doushouqi_cpp.play_games(eval_fn, ...)`
2. GIL released — 1 NN thread + N MCTS threads start in C++
3. MCTS threads run game engine + tree search, suspend at leaf nodes
4. NN thread collects leaves, acquires GIL, calls `eval_fn(batch)` (PyTorch on GPU/CPU)
5. Results flow back to MCTS threads via lock-free queues
6. Completed games return to Python as numpy arrays → replay buffer → training

This design is inspired by [c4a0](https://github.com/advait/c4a0), an AlphaZero implementation for Connect Four that uses the same callback pattern via Rust/PyO3.

## Project structure

```
doushouqi/
├── cpp/
│   ├── core/                  # Game engine
│   │   ├── pieces.h            # Piece IDs (0-15), strength, capture rules
│   │   ├── location.h          # Square constants (A9=0 .. G1=62)
│   │   ├── terrain.h           # Terrain map (floor, water, traps, dens)
│   │   ├── movement.h          # Precomputed move lookup tables
│   │   ├── zobrist.h           # Zobrist hashing for position keys
│   │   ├── move.h              # Move struct {piece, from, to, enemy}
│   │   ├── position.h/cc       # Board state, move generation, do/undo
│   │   └── game.h              # Game wrapper with draw detection
│   ├── inference/
│   │   └── state_encoder.h     # Board → tensor encoding (23×9×7)
│   ├── mcts/
│   │   ├── node.h              # MCTSNode: N, W, P, children, parent
│   │   ├── search.h            # MctsGame: suspendable MCTS per game
│   │   └── search.cc
│   ├── selfplay/
│   │   ├── thread_queue.h      # Thread-safe queue with close semantics
│   │   ├── selfplay.h          # NNThread + MctsThread pipeline
│   │   └── selfplay.cc
│   ├── pybind_module.cc        # Python extension: play_games(), GIL mgmt
│   ├── interface/              # CLI display and move I/O helpers
│   └── reference/              # Piece-square evaluation tables
├── python/
│   └── doushouqi/
│       ├── config.py           # Hyperparameters (network, MCTS, training)
│       ├── network.py          # ResNet policy+value network (PyTorch)
│       ├── selfplay_cpp.py     # Python driver for C++ self-play
│       └── train.py            # Training loop, replay buffer, checkpointing
├── web/
│   ├── server.py               # FastAPI WebSocket server
│   └── static/                 # Browser GUI (canvas board renderer)
├── play.cc                     # CLI + JSON protocol entry point
├── CMakeLists.txt              # Builds doushouqi_cpp.so + play binary
└── Makefile                    # Legacy: builds play binary only
```

## Build

### Prerequisites

- C++17 compiler (clang++ or g++)
- CMake ≥ 3.18
- Python ≥ 3.11 with [uv](https://docs.astral.sh/uv/)

### Build the C++ extension

```bash
# Install Python dependencies
cd python
uv sync
uv pip install pybind11
cd ..

# Build
mkdir build && cd build
cmake .. \
  -Dpybind11_DIR=$(cd ../python && uv run python -c "import pybind11; print(pybind11.get_cmake_dir())") \
  -DPYTHON_EXECUTABLE=$(cd ../python && uv run python -c "import sys; print(sys.executable)") \
  -DCMAKE_OSX_ARCHITECTURES=arm64   # macOS Apple Silicon only; omit on Linux
make -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)
```

This produces:
- `build/doushouqi_cpp.cpython-*.so` — Python extension module
- `build/play` — standalone CLI binary

### Run tests

```bash
cd python
PYTHONPATH=../build uv run --extra dev pytest tests/ -v
```

## Usage

### Training

```python
from doushouqi.train import training_loop

training_loop(num_iterations=100, checkpoint_dir="checkpoints")
```

Or run directly:

```bash
cd python
PYTHONPATH=../build uv run python -m doushouqi.train
```

Each iteration: generates self-play games via C++ → trains the network → saves a checkpoint.

### Self-play only

```python
from doushouqi.network import DoushouqiNet
from doushouqi.selfplay_cpp import run_selfplay

net = DoushouqiNet()
result = run_selfplay(
    net,
    device="cuda",         # or "cpu", "mps"
    num_games=100,
    num_simulations=800,
    max_batch_size=64,
)
# result["states"]:   numpy [N, 23, 9, 7]
# result["policies"]: numpy [N, 1008]
# result["values"]:   numpy [N]
```

### Interactive CLI

```
./build/play
```

Commands: `Ea4` (move), `moves`, `undo`, `random`, `perft N`, `play` (random game), `reset`, `board`, `quit`.

Move notation: `<Piece>[x]<file><rank>`. Piece symbols are uppercase for White (`R C W D P T L E`) and lowercase for Black (`r c w d p t l e`). Files `a`-`g`, ranks `1`-`9`.

### JSON protocol

```
./build/play --json
```

Reads/writes one JSON object per line. Designed for subprocess communication (web server, evaluation).

```jsonc
{"cmd": "init"}                     // Reset to initial position
{"cmd": "state"}                    // Query current state
{"cmd": "move", "move": "Ea4"}     // Apply move
{"cmd": "undo"}                     // Undo last move
{"cmd": "perft", "depth": 4}       // Perft node count
{"cmd": "quit"}                     // Exit
```

State response:

```jsonc
{
  "type": "state",
  "board": [13, 16, 16, ...],      // 63-element array (piece ID or 16=empty)
  "turn": 0,                        // 0=White, 1=Black
  "move_count": 12,
  "is_won": false,
  "winner": null,                   // 0, 1, or null
  "is_draw": false,
  "draw_reason": null,
  "is_terminal": false,
  "legal_moves": [
    {"piece": 14, "from": 42, "to": 35, "enemy": 16, "notation": "Ea4"}
  ],
  "captured": [3, 8],
  "half_moves_since_capture": 5
}
```

### Web GUI

```bash
cd web
uv run --with fastapi --with 'uvicorn[standard]' uvicorn server:app --port 8000
```

Open `http://localhost:8000`. Click a piece, then click a highlighted square to move.

## Key design decisions

### State encoding (23 × 9 × 7)

- 16 piece planes (one-hot per piece on board)
- 1 turn plane (all ones — current player's perspective)
- 6 terrain planes (floor, water, white trap, black trap, white den, black den)

When it's Black's turn, the board is rotated 180° and colors are swapped so the network always sees from the current player's perspective. Implemented identically in C++ (`state_encoder.h`) and cross-validated against the Python reference.

### Action space (1008)

`action_index = piece_id × 63 + to_square`, with the same perspective flip as state encoding.

### Batched NN inference via pybind11

Instead of embedding a NN runtime (ONNX, libtorch) in C++, inference stays in Python. The C++ side releases the GIL during MCTS work and only acquires it for batched evaluation calls. This gives us:

- No C++ NN dependency to build/install per platform
- Native PyTorch device support (CUDA, MPS, CPU) with no extra work
- Batched inference amortizes GIL acquisition overhead

### Multi-threaded MCTS pipeline

Adapted from [c4a0](https://github.com/advait/c4a0)'s producer-consumer architecture:

- **MctsGame**: one game with a suspendable MCTS tree. Runs one simulation at a time, pausing at each leaf node for NN evaluation.
- **NNThread** (1 thread): drains leaf positions from MCTS threads, batches them into a single `eval_fn` call, dispatches results back.
- **MctsThreads** (N-1 threads): receive NN results, expand leaves, backpropagate, select next leaf or make a move.

## Engine internals

### Pieces

Even IDs = White, odd IDs = Black. Strength = `piece_id >> 1`.

| ID | Piece     | Str | Symbol |
|----|-----------|-----|--------|
| 0  | W Rat     | 0   | R      |
| 2  | W Cat     | 1   | C      |
| 4  | W Wolf    | 2   | W      |
| 6  | W Dog     | 3   | D      |
| 8  | W Panther | 4   | P      |
| 10 | W Tiger   | 5   | T      |
| 12 | W Lion    | 6   | L      |
| 14 | W Elephant| 7   | E      |

Black pieces are ID+1 with lowercase symbols.

### Rules summary

**Capture**: higher strength captures lower (or equal). Rat captures Elephant (only from land). Elephant cannot capture Rat. Pieces in enemy traps have strength 0.

**Movement**: Rat enters water. Lion and Tiger leap over water (blocked by rats in the path). Others cannot enter water. Cannot enter own den.

**Win**: move into opponent's den, or capture all opponent pieces.

**Draw**: threefold repetition, or 100 half-moves without capture.

### Coordinate system

```
     a  b  c  d  e  f  g
9    0  1  2  3  4  5  6      ← Black side
8    7  8  9 10 11 12 13
7   14 15 16 17 18 19 20
6   21 22 23 24 25 26 27      ← Water rows
5   28 29 30 31 32 33 34
4   35 36 37 38 39 40 41
3   42 43 44 45 46 47 48
2   49 50 51 52 53 54 55
1   56 57 58 59 60 61 62      ← White side
```

`index = row × 7 + col`. Row 0 = rank 9 (Black's back rank).

### Perft from initial position

| Depth | Nodes   |
|-------|---------|
| 1     | 24      |
| 2     | 576     |
| 3     | 12,240  |
| 4     | 260,099 |

### Architecture notes

`Position` is a lightweight board snapshot — no heap allocation, branchless move generation via precomputed lookup tables, Zobrist hashing. `Game` wraps `Position` with history for draw detection (capture clock, key counts).

## Origin

Core engine from the [Bagheera project](https://liacs.leidenuniv.nl/~visjk/doushouqi/) (Leiden University, Jonathan K. Vis, 2013). Modified: fixed elephant-captures-rat bug in `can_capture()`, fixed duplicate move generation in `position.cc`, added `Game` wrapper with draw rules, JSON protocol, web GUI, and AlphaZero training pipeline.
