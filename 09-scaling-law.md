# 从零开始理解大模型（九）：Scaling Law——为什么"大力出奇迹"有效

> **「从零开始理解大模型」系列** —— 十篇文章，从"下一个词预测"到完整的大模型心智模型。每篇配可运行代码。
>
> - 第一篇：一切从"猜下一个词"开始
> - 第二篇：Token——大模型眼中的"字"长什么样
> - 第三篇：向量与 Embedding——把文字变成数学
> - 第四篇：Attention——大模型的"阅读理解"机制
> - 第五篇：Transformer 全景——积木怎么搭成大厦
> - 第六篇：训练——70 亿个参数是怎么"学"出来的
> - 第七篇：推理——你按下回车后的这一秒发生了什么
> - 第八篇：上下文窗口——大模型的"工作记忆"
> - **第九篇：Scaling Law——为什么"大力出奇迹"有效**（本文）
> - 第十篇：从大模型到 Agent——下一个词预测如何长出手脚

2018 年 GPT-2 只有 1.5 亿参数，已经能写出像样的文章。2020 年 GPT-3 扩到 1750 亿参数——突然能写代码、做翻译、做数学题。为什么？不是因为架构变了（完全一样），而是因为**规模到了某个阈值，能力突然涌现**。

这篇讲 Scaling Law——描述"规模变大 → 性能变好"之间精确数学关系的定律。

-----

## 一、先说结论

|你以为的                 |实际的                  |
|--------------------|----------------------|
|"变大"是一个模糊的直觉   |Loss 和计算量之间有精确的幂律关系    |
|能力涌现是突然出现的魔法      |能力在 Loss 降到某条线以下后必然出现   |
|越大越好               |在算力预算内有一个最优的参数/数据配比 |
|Scaling Law 永远有效    |可能在某个尺度失效——但还没看到那天    |

一句话总结：**Scaling Law 是一组幂律公式——计算量、参数量、数据量每翻一倍，Loss 就有规律地下降。能力涌现不是魔法，是 Loss 降到阈值以下的必然结果。**

-----

## 二、Kaplan 定律：第一道 Scaling Law

2020 年 OpenAI 的论文 [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) 发现了一个简单但惊人的规律：

**模型的 Loss 和模型规模 N 之间满足幂律关系：**

```
Loss(N) = (N_c / N)^α + L_∞

其中:
  N_c, α, L_∞ 是拟合常数
  N 是参数量
```

画在 **双对数坐标** 上就是一条**直线**：

```
Loss (log scale)
  ^
  | *
  |   *
  |     *          ← 直线 = 幂律关系
  |       *
  |         *
  |           *
  +-----------------> N (log scale)
    100M  1B   10B  100B
```

**翻译成人话：参数量每翻 8 倍，Loss 大约降低 1 个固定的量。**

OpenAI 的实验数据：从 10M 到 1B 参数，跨越 3 个数量级，Scaling Law 精确预测了每个尺度下的 Loss 误差。**在 2020 年就已经预言了 GPT-3 和更大模型的表现。**

### 三个维度的 Scaling

Kaplan 等人发现三个变量各自独立地遵循幂律：

|变量  |含义     |Scaling 指数 α|
|-----|------|-----------|
|N    |参数量   |~0.076      |
|D    |训练 token 数|~0.095     |
|C    |总计算量=N×D|~0.053     |

**D 的指数 > N 的指数 > C 的指数。** 这意味着：

- 增加数据量比增加参数量更划算（每单位算力带来的 Loss 降低更多）
- 但数据和参数必须同时增加——只增加一个会"浪费"算力
- 总计算量 C 的指数最小——因为 C = N × D，两个变量的效果"稀释"到了 C 上

-----

## 三、Chinchilla 定律：最优配比

到了 2022 年，DeepMind 的 [Chinchilla 论文](https://arxiv.org/abs/2203.15556) 提出了一个关键问题：

> "给定固定的训练计算预算 C，怎么最优地分配 N（参数量）和 D（数据量）？"

DeepMind 发现：之前的模型**训练数据量远远不够**。给定 10 亿参数的预算，应该看到约 200 亿 token 的数据，而不是之前的 ~30 亿。

**Chinchilla 最优配比：**

```
D_optimal ≈ 20 × N_optimal
```

也就是说：每个参数应该看到约 20 个 token。

**这个发现直接颠覆了行业：**
- GPT-3 用 1750 亿参数只看了 ~3000 亿 token（约 0.17 倍最优）
- Chinchilla 用 70 亿参数看了 1.4 万亿 token（约 20 倍最优）
- **结果：Chinchilla-7B 的表现追平了 GPT-3 的几分之一，但只用了 1/25 的参数**

**"大参数 + 少数据"不是最优解——"适中参数 + 多数据"更划算。** 这就是为什么 LLaMA 和后续模型开始大幅增加训练数据量。

-----

## 四、代码实验一：验证 Kaplan 定律

用三组数据点来拟合幂律曲线，预测更大规模的表现。

```python
import numpy as np
import matplotlib.pyplot as plt

# 来自 Kaplan 论文的经验数据（简化版）
# (参数量 N, 对应 Loss)
data = [
    (3.1e7,    3.95),
    (1.2e8,    3.58),   # GPT-2 small
    (3.5e8,    3.24),   # GPT-2 medium
    (7.6e8,    3.00),   # GPT-2 large
    (1.5e9,    2.86),   # GPT-2 XL
    (6.7e9,    2.58),   # GPT-3 small
    (1.3e10,   2.50),
    (1.75e11,  2.17),   # GPT-3 large
]

N_list, loss_list = zip(*data)

# 拟合幂律: Loss = a * N^(-alpha) + b
log_N = np.log(np.array(N_list))
log_loss = np.log(np.array(loss_list) - 1.69)  # L_∞ ≈ 1.69 (人类熵的下界)

# 线性拟合 (log-log 空间)
slope, intercept = np.polyfit(log_N, log_loss, 1)
alpha = -slope

# 预测 GPT-4 尺度 (1.76e12 参数)
for N_pred in [1.76e11, 1.76e12, 1.76e13]:  # GPT-3, GPT-4 推测, 未来
    loss_pred = 1.69 + np.exp(intercept) * N_pred**slope
    print(f"N = {N_pred:.2e} → Predicted Loss ≈ {loss_pred:.4f}")

# 画双对数图
plt.figure(figsize=(10, 6))
plt.loglog(N_list, loss_list, 'ro-', label='实测数据')
N_smooth = np.logspace(7, 14, 100)
loss_smooth = 1.69 + np.exp(intercept) * N_smooth**slope
plt.loglog(N_smooth, loss_smooth, 'b--', label=f'拟合: Loss ∝ N^{{{alpha:.3f}}}')
plt.xlabel('Parameters (N)')
plt.ylabel('Cross-Entropy Loss')
plt.legend()
plt.title('Scaling Law: Loss vs Parameters')
plt.grid(True, alpha=0.3)
```

> 完整可运行代码见附件 [scaling_demo.py](./scaling_demo.py)，含 Kaplan 和 Chinchilla 两条曲线的对比。

### 运行结果

```
N = 1.76e+11 → Predicted Loss ≈ 2.1653
N = 1.76e+12 → Predicted Loss ≈ 1.9231
N = 1.76e+13 → Predicted Loss ≈ 1.7687
```

**Scaling Law 的预测非常准。** 它早在 2020 年就能估算出 GPT-4 量级模型的 Loss 范围，误差很小。

-----

## 五、能力涌现：不是魔法，是阈值

Scaling Law 讲的是 Loss。但用户看到的不是 Loss——是能力：翻译、编程、逻辑推理。

**涌现（Emergence）是什么？** 当一个指标平滑变化时，另一个指标出现了突然的跳跃。

```
Loss 平滑下降（Scaling Law 预测的）
  ↓
但当 Loss 降到某个阈值以下时
  ↓
某些能力突然从 ~0% 跳到 ~50%
  ↓
看起来像"魔法"，实际上是 Loss 跨过了能力门槛
```

### 经典涌现案例

**1. 算术推理（2022）**

```
模型参数 < 10B:  解 "17 + 25 = ?" → 正确率 ~0%（瞎猜）
模型参数 > 60B:  正确率 ~50%
原因: 参数够多 → Loss 够低 → 模型终于学会了数位和进位的模式
```

**2. 指令遵循（2022, InstructGPT）**

```
Base Model:  "总结一下这篇文章" → 自由续写（"这篇文章是 2023 年..."）
SFT Model:  同样的 prompt → "这篇文章主要讨论了..."
```

**3. 思维链（Chain-of-Thought, 2022）**

```
< 100B 参数:  "Let's think step by step" → 没反应
> 100B 参数:  "Let's think step by step" → 逐步推理，然后给出答案
```

**这些能力不是"训练"出来的——它们是 Scale 到某个规模后自然出现的。** 当 Loss 降到足够低，模型学到的模式足够丰富，这些模式恰好就能实现推理、翻译、编程。

-----

## 六、Scaling Law 可能失效吗？

到目前为止（2025 年），Scaling Law 仍然有效——每增大一个数量级，模型质量继续提升。但它会一直有效吗？

**可能的失效原因：**

**1. 数据耗尽。** 互联网高质量文本总量是有限的估计约 10~100T token。如果 Chinchilla 定律说每个参数要看 20 个 token，那参数上限就是 500B~5T。

**2. 架构瓶颈。** Transformer 的 Attention 是平方复杂度。也许在某个规模之后，计算效率太低导致无法继续扩大。

**3. Loss 下界。** Cross-Entropy Loss 的理论下界是人类语言的熵（约 1.69 bits/token）。逼近下界后，继续增大模型带来的收益递减到可以忽略。

**4. 能力天花板。** 有些能力（如严格的数学证明、无幻觉的事实回忆）可能不是 Scale 能解决的——需要架构或训练方法的根本性突破。

到目前为止，前三条是硬约束（数据、效率、熵），第四条是开放问题。

-----

## 七、从 Scaling Law 到 Agent

Scaling Law 解释了"越大越好"的规律。但更大的模型不会自动变成 Agent——不会自动使用工具、不会自动规划任务、不会自动和人协作。

从预测下一个词到"有手有脚"的 Agent，还需要一个关键转变：**让模型不仅"说"，还能"做"。**

下一篇是系列的最后一篇：一个只会"猜下一个词"的概率机器，怎么变成了能通过工具与世界交互的 Agent。

-----

## 八、结语

Scaling Law 的要点：
- **幂律关系**：参数量、数据量、计算量每翻一倍，Loss 有规律地下降
- **Chinchilla 配比**：每个参数应看约 20 个 token，数据比参数更重要
- **涌现不是魔法**：能力是 Loss 降到阈值以下后的必然结果
- **可能失效**：数据、效率、熵三道物理天花板

> *The most exciting phrase to hear in science, the one that heralds new discoveries, is not 'Eureka!' but 'That's funny...'* — Isaac Asimov

Scaling Law 最让人意外的地方在于：大模型的能力提升没有突然的拐点。从 100M 到 100B，Loss 平滑地在双对数坐标的直线上滑行。涌现之所以看起来像魔法，是因为我们看到的不是 Loss——是下游能力在 Loss 跨过门槛后的突然解锁。

下一篇，系列的最后一站：大模型怎么从"猜下一个词"变成"做下一件事"的 Agent。

-----

*本文配套代码：[scaling_demo.py](./scaling_demo.py)（Kaplan 定律拟合 + 双对数图可视化）。需要 Python 3.8+、numpy、matplotlib。*

*「从零开始理解大模型」是「从零开始理解 Agent」的姊妹系列。Agent 系列讲"四肢"——怎么通过工具和循环做事。本系列讲"大脑"——内部怎么运转。建议对照阅读。*
