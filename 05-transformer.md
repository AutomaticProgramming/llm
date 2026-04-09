# 从零开始理解大模型（五）：Transformer 全景——积木怎么搭成大厦

> **「从零开始理解大模型」系列** —— 十篇文章，从"下一个词预测"到完整的大模型心智模型。每篇配可运行代码。
>
> - 第一篇：一切从"猜下一个词"开始
> - 第二篇：Token——大模型眼中的"字"长什么样
> - 第三篇：向量与 Embedding——把文字变成数学
> - 第四篇：Attention——大模型的"阅读理解"机制
> - **第五篇：Transformer 全景——积木怎么搭成大厦**（本文）
> - 第六篇：训练——70 亿个参数是怎么"学"出来的
> - 第七篇：推理——你按下回车后的这一秒发生了什么
> - 第八篇：上下文窗口——大模型的"工作记忆"
> - 第九篇：Scaling Law——为什么"大力出奇迹"有效
> - 第十篇：从大模型到 Agent——下一个词预测如何长出手脚

前四篇分别讲过了 Token、Embedding 和 Attention。但这都是"积木"——这篇讲怎么把它们**搭成大厦**。完整的 Transformer 长什么样？每个模块为什么存在？少一个会怎样？

-----

## 一、先说结论

|你以为的                 |实际的                  |
|--------------------|----------------------|
|Transformer 是一个神秘的黑盒 |它就是 6 种模块按固定顺序堆叠   |
|层数越多越智能            |超过某个阈值后收益递减          |
|每个模块都很关键           |是的——去掉任何一个，模型几乎学不到东西  |
|架构是精心设计的           |大部分来自经验，少部分来自理论        |

一句话总结：**Decoder-only Transformer = Embedding →（Attention + Residual + LayerNorm + MLP + Residual + LayerNorm）× N → LM Head。所有大模型都是这个模板的变体。**

-----

## 二、整体结构：30 秒看懂

GPT-2（以及所有现代 LLM）的架构极其简单——就是一个 Decoder-only Transformer：

```
输入文本
  │
  ▼
┌─────────────────────┐
│  Token Embedding     │  ← 查表：ID → 向量
│  + Position Encoding │  ← 位置信息
└─────────┬───────────┘
          │ X (batch, seq_len, hidden_dim)
          ▼
┌─────────────────────┐    ┌─────────────────┐
│  Decoder Block      │    │  共 N 层串联      │
│  ┌───────────────┐  │    │  GPT-2:  N=12  │
│  │  Multi-Head   │  │    │  GPT-3:  N=96  │
│  │  Attention    │  │◄──┤  (重复 N 次)     │
│  └───────┬───────┘  │    │                 │
│  │ + Residual │  │    └────────┬────────┘
│  │ + LayerNorm  │             │
│  └───────┬───────┘             ▼
│  │  MLP    │          ┌─────────────────┐
│  │  (FFN)  │          │  LM Head        │
│  └───────┬───┘          │  linear + softmax│
│  │ + Residual │          └────────┬────────┘
│  │ + LayerNorm  │                 │
│  └───────────────┘                 ▼
                              下一个 token 概率
```

**整个模型就是：一个 Embedding 层 + N 个相同 Decoder Block + 一个 LM Head。**

没有 RNN，没有 CNN，没有复杂的控制流。就是同样的 Block 重复 N 次——和 ResNet 的思路一模一样。

-----

## 三、Decoder Block 详解

每个 Decoder Block 包含 4 个核心操作，按固定顺序执行。下面以 GPT-2（pre-norm 架构）为例：

```python
class DecoderBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        self.attn = MultiHeadAttention(hidden_dim, num_heads)
        self.mlp = MLP(hidden_dim)
        self.ln_1 = LayerNorm(hidden_dim)
        self.ln_2 = LayerNorm(hidden_dim)

    def forward(self, x, mask):
        # === 第一层子层: Self-Attention ===
        x = x + self.attn(self.ln_1(x), mask)  # pre-norm: 先 LayerNorm
        # === 第二层子层: Feed Forward (MLP) ===
        x = x + self.mlp(self.ln_2(x))
        return x
```

### 1. Multi-Head Self-Attention

上篇详解过了。Q = K = V = 当前层的输入 x（所以叫"Self"-Attention——自己对自己关注）。每个 token 独立计算对其他 token 的注意力。

```python
# 等价于上一篇的 Attention，只是 Q=K=V
Q = x @ W_q   # (batch, seq_len, hidden_dim)
K = x @ W_k
V = x @ W_v
attn_out = Softmax(Q @ K^T / √d) @ V
```

### 2. Residual Connection（残差连接）

```python
x = x + attn_out
```

**直接把输入加到输出上。** 直觉：Attention 不是"替换"原来的信息，而是在原来信息上"叠加"新信息。

为什么要这样？两个原因：

- **梯度流**：没有残差，深层网络（比如 96 层）的梯度传到前面就已经消失（梯度消失），模型学不到东西。加了残差，梯度可以"跳过"中间层直接回传。
- **信息保留**：Attention 的输出可能只改变了原来嵌入的某些维度。残差确保原始信息不被抹掉。

### 3. Layer Normalization（层归一化）

```python
x = x / (std + eps) * weight + bias  # 归一到零均值、单位方差，再缩放
```

LayerNorm 和 BatchNorm（图像领域）类似，但它是在**每个样本的每个特征维度上**做归一化，不是跨批量。作用：让不同层之间的数值分布保持稳定，防止某些层的输出爆炸或消失。

GPT-2 用的是 **post-norm**（Attention 之后做归一化），但后来发现 **pre-norm**（Attention 之前做归一化）训练更稳定。现代 LLM 基本都采用 pre-norm。

### 4. MLP（多层感知机 / Feed Forward Network）

```python
class MLP(nn.Module):
    def __init__(self, hidden_dim):
        intermediate_dim = hidden_dim * 4  # GPT-2 的惯例
        self.fc1 = nn.Linear(hidden_dim, intermediate_dim)
        self.fc2 = nn.Linear(intermediate_dim, hidden_dim)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.fc1(x)      # 升维：768 → 3072
        x = self.act(x)      # 非线性激活
        x = self.fc2(x)      # 降维：3072 → 768
        return x
```

**MLP 是整个模型里最"笨"的模块。** 它不看其他 token，只看自己。那为什么需要它？

- **Attention 做的是"信息检索"**——从上下文中捞相关 token
- **MLP 做的是"知识存储"**——把 Attention 捞回来的信息，经过非线性变换，"写入"到新的表示里

有研究（[Géromin et al. 2020](https://arxiv.org/abs/2004.10802)、[Dai et al. 2021](https://arxiv.org/abs/2108.07735)）发现 **MLP 里实际存储了模型的大部分知识**——Attention 负责检索信息，MLP 负责推理和回忆知识。所以 MLP 的维度通常是 hidden_dim 的 4 倍（GPT-2: 768 × 4 = 3072），给存储留够容量。

-----

## 四、代码实验一：手写一个微型 Transformer

从零搭建一个可运行的 Transformer，参数量极小（约 100 万），但可以跑起来。

```python
import torch
import torch.nn as nn
import math

class TinyGPT(nn.Module):
    def __init__(self, vocab_size=1000, hidden_dim=256, num_layers=4,
                 num_heads=8, max_seq_len=512):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embed = nn.Embedding(max_seq_len, hidden_dim)

        self.layers = nn.ModuleList([DecoderBlock(hidden_dim, num_heads)
                                     for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        # weight tying
        self.lm_head.weight = self.token_embed.weight

    def forward(self, input_ids):
        batch, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device)

        x = self.token_embed(input_ids) + self.pos_embed(pos_ids)

        # causal mask
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

        for layer in self.layers:
            x = layer(x, mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits
```

> 完整可运行代码见附件 [tiny_transformer.py](./tiny_transformer.py)，含训练脚本（用莎士比亚文本训练一个微型语言模型）。

这个模型的参数量：
- Token Embedding: 1000 × 256 = 256K
- Position Embedding: 512 × 256 = 128K
- 每层 Attention 参数: 4 × 256² = 262K，4 层 = 1M
- 每层 MLP 参数: 256 × 1024 × 2 + 1024 + 256 = 526K，4 层 = 2.1M
- LM Head: 与 Embedding 共享，无额外参数

**总计约 250 万参数。** 可以训练，可以生成——效果当然不好，但架构和 GPT-4 完全一样。

-----

## 五、GPT-4、Llama、Qwen 的架构差异

说了半天，所有模型架构都一样？不完全：

|模块       |GPT-2           |GPT-4 (推测)     |Llama-3       |Qwen2         |
|---------|---------------|--------------|-------------|-------------|
|归一化方式    |Post-Norm       |Pre-Norm       |RMSNorm       |RMSNorm       |
|位置编码    |Learnable       |RoPE (推测)     |RoPE        |RoPE + Yarn  |
|激活函数    |GELU           |GELU          |SiLU (SwiGLU) |SiLU (SwiGLU) |
|Attention  |标准 MHA        |推测 MQA / GQA  |GQA          |GQA          |
|FFN 膨胀系数  |4×             |未知           |~3.5× (SwiGLU) |~3.5× (SwiGLU) |

几个关键差异：

**RMSNorm vs LayerNorm**：RMSNorm 去掉了"减均值"这一步，只做"除标准差"。少一个操作，效果差不多甚至更好。

**SwiGLU vs GELU**：SwiGLU 是 `x * sigmoid(x) * W`，比 GELU 多了可学习参数，表达能力更强，但多了一倍的 MLP 参数。

**GQA (Grouped Query Attention)**：GPT-2 是标准 MHA——每个 head 有独立的 Q/K/V。GQA 把 K/V 分组共享，减少了 KV cache 的内存占用。GPT-3 是完整的 MHA，GPT-4 和 Llama-3 用 GQA。**GQA 是工程优化，不改算法本质。**

**本质架构没变。** 仍然是 Embedding → Attention → MLP → LM Head 这条流水线。变的是细节优化。

-----

## 六、参数分布：Transformer 里谁最"胖"？

以一个 7B 参数的 Llama-3 为例：

- **Attention 里的 Q/K/V/O 投影**：4 × 768 × 4096 ≈ 12.6M × N 层 ≈ 400M（~6%）
- **MLP 的 W1/W2**：2 × 14336 × 4096 ≈ 117M × N 层 ≈ 3.8B（~54%）
- **Embedding**：128256 × 4096 ≈ 524M（~7%）
- **归一化和掩码**：几乎零成本
- **其余**：位置编码、LM Head 等

**MLP 占了约一半参数。** 这印证了前面的说法：MLP 是知识存储的主力。Attention 更像"路由器"——参数不多，但决定信息怎么流动。

-----

## 七、从"架构"到"训练"

你现在有了 Transformer 的完整结构认知。但一堆随机初始化的矩阵，怎么知道该做什么？

答案是 **训练**——给模型看海量文本，让参数自己学出规律。

下一篇讲训练：70 亿个参数怎么从随机初始化变成能写代码、做翻译、回答问题的智能系统。前向传播、反向传播、梯度下降、学习率调度……这些概念会一一登场。

-----

## 八、结语

Transformer 没有魔法。就是：

- **Embedding**：查表，把 ID 变向量
- **Attention**：每个 token 查询上下文
- **MLP**：单 token 的非线性变换，存储知识
- **Residual**：信息传递，梯度流动
- **LayerNorm**：分布稳定，训练不崩

重复 N 次 → LM Head → Softmax → 下一个 token 概率。

> *Simplicity is the ultimate sophistication.* — Leonardo da Vinci

最强大的 AI 架构，核心就是两个操作交替执行：Attention（信息检索）和 MLP（知识处理），反复堆叠几十到几百次。

下一篇，我们进入训练——这个让几百万行代码、几十 TB 数据和几十亿参数协调运作的过程。

-----

*本文配套代码：[tiny_transformer.py](./tiny_transformer.py)（微型 Transformer + 训练脚本）。需要 Python 3.8+、torch、transformers。*

*「从零开始理解大模型」是「从零开始理解 Agent」的姊妹系列。Agent 系列讲"四肢"——怎么通过工具和循环做事。本系列讲"大脑"——内部怎么运转。建议对照阅读。*
