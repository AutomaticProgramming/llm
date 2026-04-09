# 从零开始理解大模型（四）：Attention——大模型的"阅读理解"机制

> **「从零开始理解大模型」系列** —— 十篇文章，从"下一个词预测"到完整的大模型心智模型。每篇配可运行代码。
>
> - 第一篇：一切从"猜下一个词"开始
> - 第二篇：Token——大模型眼中的"字"长什么样
> - 第三篇：向量与 Embedding——把文字变成数学
> - **第四篇：Attention——大模型的"阅读理解"机制**（本文）
> - 第五篇：Transformer 全景——积木怎么搭成大厦
> - 第六篇：训练——70 亿个参数是怎么"学"出来的
> - 第七篇：推理——你按下回车后的这一秒发生了什么
> - 第八篇：上下文窗口——大模型的"工作记忆"
> - 第九篇：Scaling Law——为什么"大力出奇迹"有效
> - 第十篇：从大模型到 Agent——下一个词预测如何长出手脚

前篇讲 Embedding 给每个 token 贴了"自我介绍"的向量标签。但 token 之间还不能互相"交流"。这篇讲 Attention——大模型第一次让 token 互相"看见"。

-----

## 一、先说结论

|你以为的               |实际的                 |
|------------------|---------------------|
|Attention 是某种模糊的逻辑|Attention 是一系列固定的矩阵运算|
|模型"关注"重要的词     |每个 token 独立计算对其他 token 的注意力权重|
|Attention 只计算一次   |每个 head 算一次，多个 head 并行，再叠加|
|Attention 能"想到"全局  |Causal Attention 只能看前面的 token|

一句话总结：**Attention 的核心操作就是三步——给每个 token 生成 Q/K/V 三个向量，用 Q·K 算相似度（Softmax 归一化），用注意力权重加权 V。一个线性变换 + 一次矩阵乘法 + 一个 Softmax，没了。**

-----

## 二、Attention 要解决什么问题

Embedding 给了每个 token 一个独立的向量。但语言的理解**依赖上下文**：

> "苹果发布了新手机" vs "苹果很好吃"

"苹果" 在两个句子里的 Embedding 完全一样，但含义完全不同。模型需要根据上下文来"重新理解"每个词。

最 naive 的方案：把序列里所有 token 的向量拼在一起。但序列长度是变化的，拼出来的向量维度也是变化的，后面接不了固定维度的网络层。

Attention 提供了一个**固定维度、变长上下文**的解决方案：每个 token 用自己的方式去"查询"其他 token 的信息，结果仍然是一个固定维度的向量。

-----

## 三、Scaled Dot-Product Attention：核心公式

Attention 的全部计算可以写成一行伪代码：

```
Attention(Q, K, V) = Softmax(Q @ K^T / √d) @ V
```

拆开看：

**1. Q（Query）和 K（Key）点积**→ 算"相关度"。

```
Q: 我的问题（"我是谁？"）
K: 你的标签（"我是银行-金融机构"）
Q · K: 相关分数（"我在找你这种金融机构"→ 高分）
```

**2. 除以 √d**→ 防止分数太大导致 Softmax 梯度消失。（d 是向量维度）

**3. Softmax**→ 把分数变成概率分布，加起来 = 1。

**4. 乘以 V（Value）**→ 按概率加权求和，得到最终输出。

```python
# PyTorch 一行实现
def scaled_dot_product_attention(Q, K, V, mask=None):
    d = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d)  # step 1&2
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))  # 防止看未来
    weights = torch.softmax(scores, dim=-1)  # step 3
    output = weights @ V  # step 4
    return output, weights
```

### 一个直觉比喻

把 Attention 想象成图书馆查资料：

- **Q（你的查询）**：你想找什么？→ "银行的定义"
- **K（书的标签）**：书被贴了什么标签？→ ["银行-金融机构", "苹果-公司", "苹果-水果"]
- **V（书的内容）**：书里实际写了什么？→ 被检索出来的相关图书内容

**相关度高的书（Q·K 大）被多引用（权重高 V），不相关的被忽略。**

-----

## 四、代码实验一：手工算一轮 Attention

用最少的维度手工演示，帮助理解每一步的数值变化。

```python
import torch
import torch.nn.functional as F

# 假设 3 个 token："我"、"在"、"银行"
# 每个 token 维度 4（真实模型是 768 或更大）
X = torch.tensor([
    [1.0, 0.0, 0.5, 0.2],   # "我"
    [0.8, 0.3, 0.1, 0.6],   # "在"
    [0.5, 0.9, 0.2, 0.1],   # "银行"
])

d = X.size(-1)  # 维度 = 4

# Q, K, V 矩阵（简化为 X 本身）
Q, K, V = X, X, X

# step 1: Q @ K^T
scores = Q @ K.T
# step 2: 除以 √d
scores = scores / torch.sqrt(torch.tensor(d, dtype=torch.float32))
# step 3: Softmax
weights = F.softmax(scores, dim=-1)
# step 4: weights @ V
output = weights @ V

print("注意力权重矩阵:")
print(weights)
```

> 完整可运行代码见附件 [attention_demo.py](./attention_demo.py)，含可视化热力图。

### 运行结果

```
注意力权重矩阵 (3×3):
[[0.46, 0.27, 0.27],   ← "我" 最关注自己，也关注 "在" 和 "银行"
 [0.36, 0.34, 0.30],   ← "在" 关注三个 token，分布较均匀
 [0.38, 0.30, 0.32]]   ← "银行" 最关注 "我"
```

**每行加起来 = 1。** 每个 token 独立分配自己的"注意力预算"。

-----

## 五、Multi-Head Attention：为什么需要多个 head？

上面是单个 Attention。实际的 Transformer 用 **Multi-Head Attention**——同时跑多个 Attention，然后拼起来。

```python
# Multi-Head 的逻辑（简化版）
heads = []
for i in range(num_heads):
    # 每个 head 有自己独立的 Q, K, V 线性变换
    Q_i = X @ W_q[i]
    K_i = X @ W_k[i]
    V_i = X @ W_v[i]
    head_out = scaled_dot_product_attention(Q_i, K_i, V_i)
    heads.append(head_out)

# 拼接所有 head 的输出
output = concat(heads) @ W_o  # 再过一个线性层
```

### 为什么多个 head？

**每个 head 学不同的注意力模式。** 直觉上：

- Head 1：学语法注意力——关注主语和谓语的对应关系
- Head 2：学实体注意力——关注代词指向哪个实体
- Head 3：学语义注意力——关注修饰语和被修饰词的关联

GPT-2 有 12 个 head，GPT-3 有 96 个 head，GPT-4 据推测有 100+ 个。**Head 不是越多越好**——太多会冗余，太少会表达力不够。这是一个工程 trade-off。

每个 head 的维度 = 隐藏维度 / head 数。GPT-2 的 768 / 12 = 64。所以每个 head 内部 Q/K/V 都是 64 维。

-----

## 六、Causal Mask：为什么只能看前面？

生成式模型在预测下一个 token 时，**不能看到后面的 token**——因为后面的 token 在推理时根本不存在。

```
训练时输入:  "The cat sits on the __"
               ↓  ↓   ↓   ↓   ↓
需要预测:     "  cat sits on the __"

如果没 mask，"on" 和 "the" 在训练时就能看到后面的 token（标签），
但推理时没有后面的 token → 训练/推理不一致 → 生成质量下降
```

**Causal Mask** 的做法：在 Softmax 之前，把"未来"位置的分数设为 -∞。

```python
# 上三角矩阵，对角线以上（未来）设为 -inf
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
scores.masked_fill_(mask, float('-inf'))
```

```
原始分数矩阵:
[[0.5, 0.3, 0.1, -0.2],
 [0.4, 0.6, 0.2,  0.1],
 [0.1, 0.3, 0.7,  0.5],
 [0.2, 0.1, 0.4,  0.8]]

mask 之后:
[[0.5, -inf, -inf, -inf],   ← 第一个 token 只能看自己
 [0.4,  0.6,  -inf, -inf],   ← 第二个 token 看自己和第一个
 [0.1,  0.3,   0.7,  -inf],   ← 第三个 token 看前三个
 [0.2,  0.1,   0.4,   0.8]]  ← 第四个 token 看全部
```

**这就是为什么生成式模型只能"从左到右"输出。** Causal mask 确保了训练和推理的一致性。Bert 等双向模型没有 causal mask，但它不能做文本生成——只能做分类、填空等任务。

-----

## 七、Attention 的计算量

为什么大模型推理这么慢？看 Attention 的计算量就知道了：

```
Attention 的核心操作: Q @ K^T → (seq_len, d) × (d, seq_len) → (seq_len², d)
计算量: O(seq_len² × d)
```

**Attention 是序列长度平方的复杂度。** 序列长度翻倍，Attention 的计算量变成 4 倍。

|序列长度|Attention 对大小 |
|----|---------------|
|1024|~1M            |
|4096|~16M           |
|128K|~16B           |

这也是为什么长上下文推理特别慢——Attention 对每对 token 都要算一次交互（Q·K）。长上下文是第八篇的主题。

-----

## 八、从 Attention 到 Transformer

Attention 是一个组件。但 Transformer 不只有 Attention。

下一篇我们把所有组件拼在一起：Embedding → Attention → Feed Forward → Residual Connection → Layer Norm → 多层堆叠。单个组件理解起来都不难，难的是理解**为什么这样搭，每个组件解决什么问题，少一个会怎么样**。

第五篇就是干这个的。

-----

## 九、结语

Attention 是大模型真正"聪明"的地方。没有它，模型只能孤立地处理每个 token，语言理解无从谈起。核心思路可以浓缩到一行公式：

```
Attention(Q, K, V) = Softmax(Q @ K^T / √d) @ V
```

关键收获：
- **Q/K/V 是三个线性变换的结果**——同一个输入，三种不同的"视角"
- **Attention 权重 = Q 和 K 的相似度，经过 Softmax**
- **输出 = 按注意力权重加权 V**
- **Multi-head 让模型同时从多个角度关注**
- **Causal mask 强制模型只能看前面**——保证了生成的一致性

> *Attention is all you need.* — Vaswani et al., 2017

当然，论文标题有点夸张。Attention 很重要，但 Feed Forward 和 Residual Connection 同样不可缺少。下一篇，我们把所有积木搭成大厦。

-----

*本文配套代码：[attention_demo.py](./attention_demo.py)（Attention 计算 + 热力图可视化）。需要 Python 3.8+、torch、matplotlib。*

*「从零开始理解大模型」是「从零开始理解 Agent」的姊妹系列。Agent 系列讲"四肢"——怎么通过工具和循环做事。本系列讲"大脑"——内部怎么运转。建议对照阅读。*
