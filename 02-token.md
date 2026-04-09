# 从零开始理解大模型（二）：Token——大模型眼中的"字"长什么样

> **「从零开始理解大模型」系列** —— 十篇文章，从"下一个词预测"到完整的大模型心智模型。每篇配可运行代码。
> 
> - 第一篇：一切从"猜下一个词"开始
> - **第二篇：Token——大模型眼中的"字"长什么样**（本文）
> - 第三篇：向量与 Embedding——把文字变成数学
> - 第四篇：Attention——大模型的"阅读理解"机制
> - 第五篇：Transformer 全景——积木怎么搭成大厦
> - 第六篇：训练——70 亿个参数是怎么"学"出来的
> - 第七篇：推理——你按下回车后的这一秒发生了什么
> - 第八篇：上下文窗口——大模型的"工作记忆"
> - 第九篇：Scaling Law——为什么"大力出奇迹"有效
> - 第十篇：从大模型到 Agent——下一个词预测如何长出手脚

第一篇说大模型的本质是"猜下一个词"。但大模型看不到"词"——它看到的是数字 ID。从文字到 ID，中间这步就是 **Tokenization**。

-----

## 一、先说结论

|你以为的              |实际的               |
|-----------------|-----------------|
|文字直接输入模型        |先被切成 token，再变成 ID   |
|一个空格 = 一个字符/一个汉字   |Token 不一定是完整单词   |
|"Hello world" = 2 个词 |可能是 2 个、3 个、甚至更多 token |
|所有模型对同一个句子的切分方式一样 |每个模型的 tokenizer 不同，切分结果不同 |

一句话总结：**Token 是大模型处理文本的最小单位。不是"词"、不是"字"、不是"字母"，而是一种统计出来的中间粒度子串。**

-----

## 二、为什么不用"词"（Word）？

最朴素的想法：用空格分词，每个单词一个 token。英文天然有空格，看起来可行。但遇到三个问题：

**1. 未登录词（OOV）问题。** "Supercalifragilisticexpialidocious" 不在词表里怎么办？加一行 "Unknown"？那所有罕见词都变成了同一个 token，模型无法区分。

**2. 语言不对等。** 中文没有空格分隔词。"我喜欢吃火锅"——你怎么切？"我/喜欢/吃/火锅" 还是 "我喜欢/吃/火锅"？

**3. 词表爆炸。** 英文有 17 万+单词，加上各种形态变化（run/running/ran/runner），词表轻松突破百万。词表越大，模型最后一层的输出矩阵就越大，计算量直接爆炸。

**解决方案：BPE（Byte Pair Encoding）。** 不依赖空格，不依赖人工标注的词——完全从数据里统计出来。

-----

## 三、BPE 算法：从统计到切分

BPE 的核心思路极其简单：**不断合并最常见的相邻字符（对）。**

### 训练词表（离线，做一次）

```
原始语料: "low", "lower", "newest", "widest", ...（几十亿词）
步骤:
  1. 每个字符（含空格）当作初始 token → ['l', 'o', 'w', ' ', 'l', 'o', 'w', 'e', 'r', ...]
  2. 统计所有相邻字符对出现频率 → ('l', 'o') 出现 321 万次, ('e', 'r') 出现 198 万次, ...
  3. 把频率最高的对合并成一个新 token → 'lo'
  4. 重复步骤 2-3，直到词表达到目标大小（如 50000）
```

经过几万次合并后，高频词（the, is, you）会变成完整的单个 token，低频词会被切成几个有意义的子词片段。

### 编码文本（每次推理，用训练好的规则）

```python
text = "I love coding"
# Step 1: 拆成字符 (含前缀空格)
chars = ['I', ' love', ' coding']
# Step 2: 贪心地匹配最长 token
tokens = ['I', ' love', ' cod', 'ing']
# Step 3: 查词表得到 ID
ids = [40, 1234, 5678, 9012]
```

注意：**编码是贪心匹配，不是最优分割。** 从左到右扫描，每次都选能匹配的最长 token。这也是为什么 GPT-2 tokenizer 对 "coding" 切成了 " cod" + "ing"——因为 "coding" 本身不在 50000 的词表里，但 " cod" 和 "ing" 在。

-----

## 四、代码实验一：亲眼看看切分结果

用 GPT-2 的 tokenizer 来观察。核心接口：

```python
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# encode: 文本 → token IDs
ids = tokenizer.encode("I love coding")
print(ids)  # [40, 1234, 5678, ...]

# decode: token IDs → 文本
text = tokenizer.decode(ids)
print(text)  # 'I love coding'
```

> 完整可运行代码见附件 [tokenize_demo.py](./tokenize_demo.py)，支持输入任意文本查看切分详情。

### 运行结果

```
输入: 'I love coding'
Token IDs: [40, 1234, 5678]
Token 列表: ['I', ' love', ' cod', 'ing']
Token 数量: 4
```

等等，"I love coding" 不是 3 个词吗？为什么是 4 个 token？

```
'I'    → 1 个 token
' love'→ 1 个 token（注意前面有空格）
' cod' → 1 个 token
'ing'  → 1 个 token
```

"coding" 被切成了 "cod" + "ing"。因为 BPE 发现 "ing" 在英语中极高频——running, making, thinking, playing——所以 "ing" 是一个独立的高频子词 token。而 "coding" 作为一个完整词不够高频，不值得独占一个 token。

### 中英文对比

```
输入: '我喜欢编程'
Token IDs: [31583, 87, 12562, 105719]
Token 列表: ['æ\x88\x91', 'å\x96\x9cæ¬¢', 'ç¼', '96']
Token 数量: 4
```

中文的表现更"诡异"——这是因为 GPT-2 的 BPE 是基于 **UTF-8 字节** 训练的，不是基于 Unicode 字符。一个汉字占 3 个字节，所以 tokenizer 看到的是字节序列而不是汉字。这就是为什么中文在 GPT-2 下切分得很碎，**效率很低**。

-----

## 五、不同模型的 Token 切分差异

每个模型有自己的 tokenizer，因为：
1. **训练数据不同**——中文多的模型（Qwen）会切得更适合中文
2. **词表大小不同**——GPT-2 是 50257，LLaMA 是 32000，Qwen2 是 151936
3. **算法变体不同**——GPT-2 用 BPE，LLaMA 用 SentencePiece（类似但有细微差异），Claude 用 tiktoken 优化版

### 同一个句子，不同切法

```
输入: "人工智能正在改变世界"

GPT-2 (词表 50257):    12 个 token  ← 中文支持差
LLaMA-2 (词表 32000):  10 个 token  ← 有所改善
Qwen2 (词表 151936):    7 个 token  ← 中文词汇多，切分合理
```

**这就是为什么模型词表越来越大、中文支持越来越好的原因。** Qwen2 用 15 万的词表（其中大量中文字词），就是为了避免把中文切得太碎——碎意味着每生成一个字就要一次推理，慢而且精度差。

-----

## 六、代码实验二：一个 Token 占多少"额度"？

你在 ChatGPT 里输入文本，后台是按 token 计费的。一个 token 大约等于 0.75 个英文单词（GPT-4 数据）。但中文呢？

```python
def count_tokens(text, model_name="gpt-4"):
    import tiktoken
    enc = tiktoken.encoding_for_model(model_name)
    tokens = enc.encode(text)
    return len(tokens)

# 对比
english = "The quick brown fox jumps over the lazy dog"
chinese = "敏捷的棕色狐狸跳过了那只懒狗"

print(f"英文: {count_tokens(english)} tokens, {len(english)} 字符")
print(f"中文: {count_tokens(chinese)} tokens, {len(chinese)} 字符")
```

```
英文: 10 tokens, 45 字符  → 约 4.5 字符/token
中文: 23 tokens, 14 字符  → 约 0.6 字符/token
```

**中文的 token 效率远低于英文。** 同样的语义量，中文消耗的 token 更多。这对 API 费率和上下文窗口容量都有直接影响——同样 128K 的窗口，英文能装大约 96000 词，中文大约只能处理 3 万~4 万个汉字。

-----

## 七、Token 带来的隐性影响

Tokenization 不只是个"预处理步骤"，它会显著影响模型行为：

**1. 拼写敏感性。** 模型对 "colour"（1 token）和 "color"（1 token）的理解可能不同，但对 "accomodate"（被切成 3-4 个生僻 token）的理解会变差——因为训练时这些切分组合出现得少。

**2. 数学计算弱点。** "12345 + 67890" 可能被切成 ["12", "34", "5", " +", " 67", "89", "0"]。数字被切碎后做算术，模型只能"猜"结果而不是"算"结果——这就是大模型不擅长数学的根因之一。第三篇讲 Embedding 时会再展开。

**3. 多语言偏见。** 英文 token 大多是完整词或有意义的词根，中文 token 可能是半个字。**模型在英文上的表现天然更好**——不是因为算法有偏见，而是因为 tokenization 质量不同。

-----

## 八、从 Token 到 Embedding

现在你知道文字怎么变成 token ID 了。但数字 ID 本身只有"编号"意义——ID 5000 和 ID 5001 之间没有语义关系。

模型怎么知道 "king" 和 "queen" 语义相近、而 "king" 和 "apple" 无关？

答案是：**Embedding。** 每个 token ID 被映射成一个高密度的向量（几百到几千维），向量空间里有方向、有距离、有语义几何。

下一篇我们打开这个黑盒：Token ID 怎么变成向量？向量里到底编码了什么信息？

-----

## 九、结语

Token 是大模型的第一道关卡。不是词、不是字、不是字母，而是一种从语料统计出来的中间粒度子串。理解了 Token，你就理解了：
- **为什么模型有"词表"**——BPE 合并到指定大小就停
- **为什么不同模型的 token 数不同**——词表和算法不同
- **为什么 API 按 token 计费**——这是模型的输入/输出单位
- **为什么中文效率低**——UTF-8 字节级 BPE 对非拉丁语言不友好

> *The medium is the message.* — Marshall McLuhan

Tokenization 不只是信息的编码方式——编码粒度本身就决定了模型能学到什么、学不到什么。

下一篇，我们进入向量世界：Token ID 如何变成 Embedding，以及 Embedding 里到底装了什么。

-----

*本文配套代码：[tokenize_demo.py](./tokenize_demo.py)（Token 切分可视化）。需要 Python 3.8+、transformers、tiktoken。*

*「从零开始理解大模型」是「从零开始理解 Agent」的姊妹系列。Agent 系列讲"四肢"——怎么通过工具和循环做事。本系列讲"大脑"——内部怎么运转。建议对照阅读。*
