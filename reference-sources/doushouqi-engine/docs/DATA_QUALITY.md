# NNUE训练数据质量分析

## 问题：当前数据生成方式的缺陷

### 原始方法 (`generate_data.py`)

```
弱点：
1. 只搜索1层（贪心）选择走法
2. 用静态评估分数作为标签
3. 85%弱AI + 15%随机 = 低质量对局
4. 学到的是"弱者的错误模式"
```

**类比：**
> 让两个刚学棋的小孩子对弈100局，然后让AI学习这些对局。
> AI学到的不是"如何下好棋"，而是"新手会犯什么错误"。

---

## 改进方案对比

| 方面 | 原始方法 | 改进方法 |
|------|----------|----------|
| **搜索深度** | 1层（贪心） | 4-6层 |
| **标签来源** | 静态评估 | 多深度搜索加权 |
| **结果权重** | 固定权重 | 按进度动态调整 |
| **探索策略** | 15%随机 | 温度采样 |
| **开局多样性** | 无 | 开局库 |

---

## 详细对比

### 1. 走法选择

```python
# 原始方法（弱）
move = self._select_move(board, moves)  # 只看1层

# 改进方法（强）
for depth in [2, 4, 6]:
    score = alpha_beta(board, depth)
# 选择最优走法，加上温度采样
```

### 2. 标签计算

```python
# 原始方法（不准确）
score = Evaluator.evaluate(board)  # 手工评估，可能错

# 改进方法（更准确）
evaluations = []
for depth in [2, 4, 6]:
    score = alpha_beta(board, depth)
    evaluations.append(score)
final_score = 0.2*eval[0] + 0.3*eval[1] + 0.5*eval[2]  # 加权
```

### 3. 游戏结果权重

```python
# 原始方法
weight = (i + 1) / n  # 开局权重低
final = score * 0.7 + result * 1000 * 0.3 * weight

# 改进方法
progress = (i + 1) / n  # 开局更相信搜索，残局更相信结果
search_weight = 1.0 - progress * 0.6
result_weight = progress * 0.6
final = score * search_weight + result * result_weight
```

---

## 数据质量对比

### 原始方法生成的数据

```
10局游戏，258个局面
- 评估分数作为标签（可能不准）
- 对局质量：业余初学者水平
- 学到的：新手常见的错误模式
```

### 改进方法生成的数据

```
10局游戏，约200个局面
- 深度搜索评估作为标签（更准确）
- 对局质量：业余中级水平
- 学到的：正确的棋理和策略
```

---

## 推荐的训练流程

### Phase 1: 基础训练（快速验证）

```powershell
# 用原始方法快速生成数据，验证模型结构
uv run train/generate_data.py --games 100 --output data/quick_test.npz
uv run train/train_nnue.py --data data/quick_test.npz --epochs 5
```

### Phase 2: 高质量训练（正式训练）

```powershell
# 用改进方法生成高质量数据
uv run train/generate_quality_data.py --games 500 --depth 4 --output data/quality_data.npz

# 训练更多轮
uv run train/train_nnue.py --data data/quality_data.npz --epochs 30 --batch-size 256
```

### Phase 3: 迭代增强（可选）

```
1. 用训练好的模型替换评估函数
2. 用更强的模型自我对弈
3. 生成新数据再训练
4. 重复迭代
```

---

## 时间成本对比

| 方法 | 10局时间 | 500局时间 | 数据质量 |
|------|----------|-----------|----------|
| 原始 | 1秒 | 50秒 | ⭐ |
| 改进(depth=4) | 30秒 | 25分钟 | ⭐⭐⭐ |
| 改进(depth=6) | 2分钟 | 2小时 | ⭐⭐⭐⭐ |

---

## 总结

### 何时用原始方法？
- 快速测试模型结构
- 验证代码正确性
- 计算资源有限时

### 何时用改进方法？
- 正式训练
- 追求高质量模型
- 有足够计算资源

---

## 理想的数据来源（未来可做）

1. **人类高手对局** - 最佳，但斗兽棋缺乏记录
2. **强AI自我对弈** - Stockfish式迭代训练
3. **MCTS搜索** - AlphaZero式训练
4. **开局库** - 减少重复对局
5. **残局表** - 精确的残局评估
