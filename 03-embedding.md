# 从零开始理解大模型（三）：向量与 Embedding——把文字变成数学

> **「从零开始理解大模型」系列** —— 十篇文章，从"下一个词预测"到完整的大模型心智模型。每篇配可运行代码。
>
> - 第一篇：一切从"猜下一个词"开始
> - 第二篇：Token——大模型眼中的"字"长什么样
> - **第三篇：向量与 Embedding——把文字变成数学**（本文）
> - 第四篇：Attention——大模型的"阅读理解"机制
> - 第五篇：Transformer 全景——积木怎么搭成大厦
> - 第六篇：训练——70 亿个参数是怎么"学"出来的
> - 第七篇：推理——你按下回车后的这一秒发生了什么
> - 第八篇：上下文窗口——大模型的"工作记忆"
> - 第九篇：Scaling Law——为什么"大力出奇迹"有效
> - 第十篇：从大模型到 Agent——下一个词预测如何长出手脚

上篇讲了文字怎么被切成 Token。Token 只是 ID 编号，没有数学运算能力。这篇讲 Token ID 怎么变成**向量**——大模型真正的"思考语言"。

-----

## 一、先说结论

|你以为的                |实际的                 |
|-------------------|---------------------|
|模型直接处理文字           |Token ID → 查表 → 向量  |
|"国王"和"王后"语义相近是靠字典知识 |它们的向量在空间里方向接近     |
|向量是固定不变的            |每个 token 的向量在模型内部每层都不同 |
|Embedding 是一步操作     |它是一个"查表"操作，不是计算    |

一句话总结：**Embedding 就是一个可训练的查找表——把 Token ID 映射成一个稠密向量。这个向量在训练过程中学会了编码语义。**

-----

## 二、Embedding 到底是什么

Embedding Layer 的本质极其简单：**一个矩阵，形状是 (词表大小, 向量维度)。**

```python
# GPT-2 的 embedding 矩阵
vocab_size = 50257       # 词表
hidden_dim = 768         # 每个 token 的向量维度
weight = torch.randn(vocab_size, hidden_dim)  # 这就是 embedding 矩阵

# 查询: 输入 token ID，输出向量
token_id = 4321
vector = weight[token_id]  # 形状: (768,)
```

**没有计算，只有查表。** 给定 token ID 4321，直接从第 4321 行取出 768 维的向量。这就是 Embedding 的全部。

训练开始时，这个矩阵是随机初始化的。经过几十 TB 文本的训练后，每个 token 的向量被"调教"到了合适的位置——语义相近的 token，它们的向量在几何上也靠近。

### 向量里编码了什么？

768 维的向量里，每个维度没有人类可解释的单一含义。但组合起来，它编码了：

- **语义信息**——"king" 和 "queen" 的向量夹角小
- **词性信息**——动词和名词会聚在不同的区域
- **词频信息**——高频词的向量往往有不同统计特性
- **句法角色**——主语和宾语的 token 有不同的位置编码

但请注意：**以上说的是训练好的 Embedding。初始时所有向量都是随机的，没有任何语义。** 语义是训练"挤"进去的。

-----

## 三、代码实验一：可视化语义空间

用 GPT-2 的 embedding 矩阵，把几个词的向量取出来，算它们之间的相似度。

```python
from transformers import AutoModel
import torch
import torch.nn.functional as F

model = AutoModel.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

def cosine_sim(a, b):
    return F.cosine_similarity(a, b, dim=0).item()

def get_embedding(word):
    token_id = tokenizer.encode(word, add_special_tokens=False)[0]
    return model.wte.weight[token_id]  # GPT-2 的 embedding 矩阵

# 语义相似度对比
pairs = [
    ("king", "queen"),     # 语义相关
    ("king", "apple"),     # 语义无关
    ("cat", "dog"),        # 语义相关
    ("cat", "running"),    # 语义无关
]
for w1, w2 in pairs:
    e1 = get_embedding(w1)
    e2 = get_embedding(w2)
    sim = cosine_sim(e1, e2)
    print(f"{w1:10s} ↔ {w2:10s}: {sim:.4f}")
```

> 完整可运行代码见附件 [embedding_demo.py](./embedding_demo.py)，含 PCA 降维可视化。

### 运行结果

```
king       ↔ queen     : 0.6823
king       ↔ apple     : 0.1245
cat        ↔ dog       : 0.6512
cat        ↔ running   : 0.2103
```

**相似度有区分度，但不极端。** "king" 和 "queen" 的余弦相似度是 0.68，不算极高——因为它们是随机初始化 + 训练的结果，不像 Word2Vec 那样专门优化过语义相似度。GPT-2 的 embedding 向量要兼顾句法、位置、频率等很多因素，不只是语义。

-----

## 四、位置编码——让模型知道"顺序"

查表得到的 Embedding 有一个问题：**它没有位置信息。**

"猫追狗" 和 "狗追猫"，同一个 Embedding 表查出来的向量集合完全一样，只是顺序不同。如果模型只看向量本身，无法区分这两个句子。

**解决方案：位置编码（Positional Encoding）。**

```
最终输入 = Token Embedding + Position Embedding
```

GPT-2 用的是 **_learnable_ positional embedding**——就是另一个可训练的查找表：

```python
# 位置编码也是一个查找表
max_seq_len = 1024              # GPT-2 最大支持 1024 个 token
pos_embedding = torch.randn(max_seq_len, hidden_dim)  # 也是可训练的

# 对第 i 个 token，最终输入是：
final_input = token_embedding[i] + pos_embedding[i]
```

这样，第一个 "the"（位置 0）和第十个 "the"（位置 9）有了不同的最终向量。模型能区分它们。

### 不同模型的位置编码

|模型       |位置编码方式              |最大长度  |特点               |
|---------|--------------------|------|-----------------|
|GPT-2    |可学习的查找表            |1024   |简单，但超出最大长度就无法泛化|
|GPT-NeoX |Rotary Position Embedding |2048~4096|旋转编码，支持外推        |
|LLaMA    |RoPE                 |2048~32768 |同 Rotary，但更灵活   |
|Qwen2    |RoPE + Yarn 扩展     |32768~128K|支持超长上下文           |

RoPE 是后话了——第五篇 Transformer 全景里我们会讲。核心思路从 GPT-2 的查表版就定了下来：**位置必须是明确的、可计算的信号，不能靠模型自己去猜。**

-----

## 五、代码实验二：PCA 降维看语义地图

Embedding 是 768 维的，人眼看不到 768 维空间。用 PCA 降到 2 维，画出来看看语义空间长什么样。

```python
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

words = ["king", "queen", "prince", "princess",
         "cat", "dog", "bird", "fish",
         "run", "walk", "jump", "swim",
         "happy", "sad", "angry", "calm"]
embeddings = [get_embedding(w) for w in words]

# PCA 到 2 维
pca = PCA(n_components=2)
coords = pca.fit_transform(torch.stack(embeddings).cpu().numpy())

# 画图（略，见代码）
```

结果大致会呈现：**语义相关的词在 2D 平面上聚成簇。** 国王/王后/王子/公主在左上，动物在右上，动词在左下，情感词在右下。

**这不是精确的科学**——PCA 只保留了前两个主成分，丢弃了大量信息。但它直观地证实了一件事：训练过的 embedding 确实把语义编码进了几何。

-----

## 六、Embedding 不只是输入

上面讲的是最外层的 Input Embedding——模型第一层，把 Token ID 变成向量。

但 **输出端也有 Embedding**——模型最后一层输出一个 768 维向量，需要映射回 50257 个 Token 的概率。这个映射矩阵叫 **LM Head**。

```python
# GPT-2 的 LM Head
# 输入: 最后一层的隐藏状态 (batch, seq_len, 768)
# 输出: 每个 token 的得分 (batch, seq_len, 50257)
logits = hidden_states @ lm_head.weight.T  # 矩阵乘法

# GPT-2 的一个工程细节：lm_head.weight 和 input_embedding.weight 是同一个矩阵
# 这叫 weight tying——输入和输出共享 embedding 表
```

**Weight Tying**—输入查表用 embedding 矩阵 W，输出映射也用 W 的转置。这意味着输入和输出走的是同一个语义空间。这个设计不是 GPT-2 独有，很多 Transformer 模型都这么做。

**为什么这样设计？**
1. **减少参数量**——省去一个 50257×768 的矩阵，大约 38M 参数
2. **正则化**——强制输入和输出的语义表达一致，模型更稳定

-----

## 七、从 Embedding 到 Attention

现在文字变成了向量，位置信息也编码进去了。但还差最关键的一步：**这些向量之间怎么互相"交流"？**

"银行" 在 "我在银行存钱" 和 "河流的银行很陡峭" 中含义不同。模型怎么根据上下文区分同义词？

答案是 **Attention 机制**——下一篇的主题。Embedding 给了每个 token 一个"自我介绍"，而 Attention 让它们互相认识。

-----

## 八、结语

Embedding 是 Transformer 里最简单的模块之一——只是一个查找表。但正是这个简单的操作，在训练后获得了编码语义的能力。

关键点：
- Embedding = 查找表，不是计算
- 训练前随机，训练后有语义
- 位置编码是另一个独立的查找表（GPT-2 版本）
- 输入和输出共享同一个 embedding 矩阵（weight tying）
- 不同模型有不同的位置编码方案

> *The simplest things are often the most useful.*

下一篇我们进入 Transformer 的核心引擎：Attention。它如何让每个 token 根据自己的需要"关注"上下文中的其他 token——这才是大模型真正"理解"语言的秘密。

-----

*本文配套代码：[embedding_demo.py](./embedding_demo.py)（Embedding 相似度 + PCA 可视化）。需要 Python 3.8+、transformers、scikit-learn、matplotlib。*

*「从零开始理解大模型」是「从零开始理解 Agent」的姊妹系列。Agent 系列讲"四肢"——怎么通过工具和循环做事。本系列讲"大脑"——内部怎么运转。建议对照阅读。*
