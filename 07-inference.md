# 从零开始理解大模型（七）：推理——你按下回车后的这一秒发生了什么

> **「从零开始理解大模型」系列** —— 十篇文章，从"下一个词预测"到完整的大模型心智模型。每篇配可运行代码。
>
> - 第一篇：一切从"猜下一个词"开始
> - 第二篇：Token——大模型眼中的"字"长什么样
> - 第三篇：向量与 Embedding——把文字变成数学
> - 第四篇：Attention——大模型的"阅读理解"机制
> - 第五篇：Transformer 全景——积木怎么搭成大厦
> - 第六篇：训练——70 亿个参数是怎么"学"出来的
> - **第七篇：推理——你按下回车后的这一秒发生了什么**（本文）
> - 第八篇：上下文窗口——大模型的"工作记忆"
> - 第九篇：Scaling Law——为什么"大力出奇迹"有效
> - 第十篇：从大模型到 Agent——下一个词预测如何长出手脚

训练花了几个月、几万块 GPU。但最终用户使用的时候，只需要一次前向传播。这篇讲：你按下回车键后，模型在 GPU 上到底做了什么？为什么有时输出快、有时慢？

-----

## 一、先说结论

|你以为的                 |实际的                  |
|--------------------|----------------------|
|模型"想"了一会儿然后输出全部答案 |一个 token 一个 token 算，算一个吐一个|
|每次生成的计算量都相同      |第一个 token 最慢，后续的快得多     |
|推理只需要模型权重         |还需要 KV Cache——一个越来越大的缓存    |
|输出速度由模型大小决定        |由带宽（显存读取速度）决定，不是计算能力    |

一句话总结：**推理 = 先一次性编码整个 prompt（Prefill），然后逐 token 生成（Decoding），每步只算一个 token 的前向传播。大部分时间花在从显存读参数，而不是算矩阵乘法。**

-----

## 二、推理的两个阶段

```
用户输入: "法国的首都是哪里？"

阶段 1: Prefill（预填充）
  ┌─────────────────────────────┐
  │ 所有 prompt token 并行计算    │
  │ Tokenize → Embed → Attention │
  │ 填充 KV Cache               │
  └──────────────┬──────────────┘
                 │
                 ▼ TTFT (Time To First Token)
                 ~200ms ~ 1s   ← 用户感觉到的"延迟"

阶段 2: Decoding（解码）
  ┌──────┐  ┌──────┐  ┌──────┐
  │Token1│→ │Token2│→ │Token3│→ ...
  │~20ms │  │~20ms │  │~20ms │
  └──────┘  └──────┘  └──────┘
     ↑         ↑         ↑
    每算一个就返回一个，用户看到"打字机效果"
```

### Prefill vs Decoding 对比

|          |Prefill            |Decoding             |
|----------|-------------------|---------------------|
|处理多少个 token|整个 prompt（并行）     |每次 1 个（串行）        |
|计算密度     |高（大批量矩阵乘法）      |低（单 token 矩阵乘法）   |
|瓶颈       |计算能力（FLOPS）       |显存带宽（Memory Bandwidth）|
|用户体验     |等待时间（TTFT）        |打字速度（TPS）          |

**第一个 token 最慢**——因为要算整个 prompt 的前向传播。之后的 token 每一步只算一个新的，所以快得多。

-----

## 三、KV Cache：推理的"记忆"

Decoding 阶段的核心优化叫 **KV Cache（键值缓存）**。

回顾 Attention 的计算：每个 token 要和其他所有 token 的 K、V 做点积。

**没有 KV Cache 的 naive 推理：**

```
生成第 200 个 token 时：
  输入: prompt(100 tokens) + 已生成的 199 tokens = 299 tokens
  需要重新算 299 个 token 的 Q、K、V → 浪费！
  前 298 个 token 的 K、V 和上一步一模一样！
```

**有 KV Cache：**

```
生成第 200 个 token 时：
  只算新 token 的 Q、K、V
  前 199 个 token 的 K、V 直接读缓存
  省了 199/200 的计算量
```

```python
# 简化版 KV Cache 伪代码
kv_cache = {}  # 缓存每层的 K 和 V

for step in range(max_tokens):
    if step == 0:
        # Prefill: 一次性算完整个 prompt
        logits, kv_cache = model(prompt_ids, use_cache=False)
    else:
        # Decoding: 只算最新 token
        logits, kv_cache = model(next_token_id, past_kv=kv_cache, use_cache=True)

    next_token = sample(logits)
```

### KV Cache 有多大？

```
KV Cache 大小 = 2 × num_layers × num_heads × head_dim × seq_len × bytes_per_float

以 Llama-3-8B 为例：
  2     × 32      × 32      × 128     × 8192    × 2 bytes (FP16)
  = ~5.4 GB（生成了 8192 个 token 后）
```

**KV Cache 随序列长度线性增长。** 这就是长上下文推理显存占满的主要原因之一——Attention 矩阵是平方复杂度，但 KV Cache 已经吃掉了大量显存。

-----

## 四、代码实验一：测量 TTFT 和生成速度

用 `transformers` 的 pipeline 来测量各阶段耗时。

```python
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "gpt2"  # 小模型，方便本地实验
model = AutoModelForCausalLM.from_pretrained(model_name).to("cuda")
tokenizer = AutoTokenizer.from_pretrained(model_name)

def measure_inference(prompt, max_new_tokens=50):
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")

    # 阶段 1: Prefill
    torch.cuda.synchronize()
    t0 = time.time()
    outputs = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=False,
    )
    torch.cuda.synchronize()
    total_time = time.time() - t0

    generated_text = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
    prompt_tokens = input_ids.shape[1]
    total_tokens = outputs.sequences.shape[1]
    new_tokens = total_tokens - prompt_tokens

    print(f"Prompt tokens: {prompt_tokens}")
    print(f"Generated tokens: {new_tokens}")
    print(f"Total time: {total_time * 1000:.0f}ms")
    print(f"Throughput: {new_tokens / total_time:.1f} tokens/s")
    print(f"Text: {generated_text[:200]}...")
```

> 完整可运行代码见附件 [inference_demo.py](./inference_demo.py)，支持 Prefill/Decoding 分阶段计时。

### 运行结果（GPT-2，单张 V100）

```
Prompt: "Write a short story about time travel."
Prompt tokens: 7
Generated tokens: 50
Prefill time: 12ms   ← 极快（prompt 短）
Total time: 1850ms
Throughput: 27 tokens/s

Prompt tokens: 500
Prefill time: 215ms   ← prompt 变长，Prefill 明显变慢
Total time: 2100ms
Throughput: 25 tokens/s
```

**Prompt 越长，Prefill 越慢，但 Generation 速度基本不变**——因为 Decoding 阶段每步只算一个 token，不依赖 prompt 长度（KV Cache 已经缓存了 prompt 的信息）。

-----

## 五、推理为什么受限于显存带宽，不是计算？

Decoding 阶段的关键洞察：**每一步只处理一个 token。**

一个 7B 参数的模型（FP16 = 2 bytes/参数）→ 模型权重 14GB。

每生成一个 token：
- 需要从显存读取全部 14GB 的权重
- 做约 14B FLOP 的矩阵乘法
- 生成 1 个 token

如果显存带宽是 2 TB/s（A100 水平）：
- 读一遍权重：14GB / 2TB/s = 7ms
- 矩阵乘法：计算时间约 1~2ms

**读参数的时间 > 算矩阵乘法的时间。** 所以 Decoding 是**内存受限**（Memory-Bound），不是计算受限。

这就是为什么生成式 AI 的推理速度不靠"算力"提升，而靠"显存带宽"提升：
- 更好的 GPU 显存（HBM3 → HBM3e → HBM4）
- 更小的量化精度（FP16 → INT8 → INT4）——参数体积缩小，读得更快

-----

## 六、加速推理的几种技术

既然推理是内存受限，常见的优化方向：

**1. 量化（Quantization）**

```
FP16: 每个参数 2 bytes → 7B 模型 = 14GB
INT8: 每个参数 1 byte  → 7B 模型 = 7GB   ← 显存减半，速度接近翻倍
INT4: 每个参数 0.5 bytes → 7B 模型 = 3.5GB  ← 可以跑在消费级 GPU 上
```

量化不是无损的——精度有损失，但现代量化方法（GPTQ、AWQ）能控制在可接受范围内。

**2. 投机解码（Speculative Decoding）**

思路：用一个小模型"猜"接下来的几个 token，然后用大模型一次性验证。猜对了 = 免费加速，猜错了 = 大模型纠正。

```
小模型: "The capital of France is Paris" → 猜了 5 个 token
大模型: 验证 → "Paris ." 正确 → 2 步变 1 步
```

典型加速 1.5~2 倍，且输出质量不变（因为大模型验证过）。

**3. 连续 batching（vLLM / TensorRT-LLM）**

```
传统: 请求 1 生成完 → 请求 2 生成完 → 请求 3 生成完（串行）
vLLM: 请求 1 生成第 10 个 token 的空隙，塞进请求 2 的 prefill
       GPU 始终满载，吞吐量提升 10~20 倍
```

这是推理框架（vLLM、TGI）的核心优化——在系统层面最大化 GPU 利用率，不是改模型本身。

-----

## 七、从"推理"到"上下文窗口"

现在你知道推理的完整流程了。但有一个关键变量我们还没深入讨论：**序列长度**。

- Prompt 太长，Prefill 慢，KV Cache 大
- Attention 计算量是序列长度的平方
- KV Cache 随序列长度线性增长

**上下文窗口有多重要？它怎么影响模型能力和性能？** 下一篇专门讨论。

-----

## 八、结语

推理的要点：
- **两阶段**：Prefill（prompt，计算受限）+ Decoding（逐 token，内存受限）
- **KV Cache**：缓存已计算 token 的 K/V，避免重复计算
- **瓶颈**：Decoding 主要花在读参数上，不是算矩阵乘法
- **加速**：量化、投机解码、连续 batching

> *The best optimization is not doing the work.* — 工程界谚语

KV Cache 的本质就是"不做重复工作"——已经算过的 K/V 不再重新算。投机解码更进一步——连生成都不需要一步步来，猜对了直接跳过。

下一篇，我们讨论上下文窗口——它不仅是性能的约束条件，更是模型能力的天花板。

-----

*本文配套代码：[inference_demo.py](./inference_demo.py)（推理计时 + TTFT / TPS 测量）。需要 Python 3.8+、torch、transformers，建议有 GPU。*

*「从零开始理解大模型」是「从零开始理解 Agent」的姊妹系列。Agent 系列讲"四肢"——怎么通过工具和循环做事。本系列讲"大脑"——内部怎么运转。建议对照阅读。*
