# 斗兽棋引擎 (Dou Shou Qi Engine)

一个类似Stockfish的斗兽棋引擎，使用Alpha-Beta搜索算法和NNUE神经网络评估。

## 特性

- 纯引擎，无GUI
- UCI协议支持
- Alpha-Beta搜索算法 + 置换表优化
- 手工评估函数 + NNUE神经网络评估
- 自我对弈训练数据生成
- PyTorch模型训练支持

## 安装

```powershell
uv sync
```

### 训练NNUE（可选）

```powershell
uv sync --extra train
```

## 使用方法

### 启动引擎（UCI模式）

```powershell
uv run src/main.py
```

### UCI命令示例

```
uci                  # 显示引擎信息
isready              # 检查引擎状态
position startpos    # 设置初始局面
position fen <fen>   # 设置指定局面
position startpos moves A7A6 B2B3  # 执行走法
go depth 6           # 搜索6层深度
go movetime 1000     # 搜索1秒
go infinite          # 无限搜索（用stop停止）
stop                 # 停止搜索
quit                 # 退出引擎
```

### 调试命令

```
d / display          # 显示当前棋盘
eval                 # 显示评估分数
perft <depth>        # 计算节点数
move <move>          # 执行走法（如：move A7A6）
help                 # 显示帮助
```

## NNUE训练

### 1. 生成训练数据

```powershell
uv run train/generate_data.py --output data/training_data.npz --games 500
```

### 2. 训练模型

```powershell
uv run train/train_nnue.py --data data/training_data.npz --output models --epochs 20
```

### 3. 完整训练流程

```powershell
uv run train/run_training.py --games 500 --epochs 15
```

训练完成后，模型会保存到 `models/nnue_quantized.bin`，引擎会自动加载使用。

## 运行测试

```powershell
uv run pytest tests/ -v
```

## 棋盘表示

```
  A B C D E F G
9 L . # X # . T   <- 蓝方
8 . D . # . C .
7 R . P . W . E
6 . ~ ~ . ~ ~ .   <- 河流
5 . ~ ~ . ~ ~ .
4 . ~ ~ . ~ ~ .
3 e . w . p . r   <- 红方
2 . c . # . d .
1 t . # x # . l
  A B C D E F G
```

## 符号说明

- **蓝方（大写）**：E(象)、L(狮)、T(虎)、P(豹)、W(狼)、D(狗)、C(猫)、R(鼠)
- **红方（小写）**：e(象)、l(狮)、t(虎)、p(豹)、w(狼)、d(狗)、c(猫)、r(鼠)
- **地形**：~(河流)、#(陷阱)、X/x(兽穴)、.(空地)

## FEN格式

```
L.#X#.T/.D.#.C./R.P.W.E/.~~.~~./.~~.~~./.~~.~~./e.w.p.r/.c.#.d./t.#x#.l w - -
```

格式：`位置信息 当前走子方 水中鼠方 局面哈希`

## 开发计划

详见 [ENGINE_PLAN.md](ENGINE_PLAN.md)

## 许可证

MIT License
