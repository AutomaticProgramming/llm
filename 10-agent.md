# 从零开始理解大模型（十）：从大模型到 Agent——下一个词预测如何长出手脚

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
> - 第九篇：Scaling Law——为什么"大力出奇迹"有效
> - **第十篇：从大模型到 Agent——下一个词预测如何长出手脚**（本文）

前九篇建立了大模型的完整心智模型：从 Token 到 Embedding，从 Attention 到 Transformer，从训练到推理，从窗口到 Scaling Law。但还有一个问题没有回答：**一个只会"猜下一个词"的模型，怎么变成了能查天气、写代码、控制机器人的 Agent？**

这篇是系列终章。

-----

## 一、先说结论

|你以为的                 |实际的                  |
|--------------------|----------------------|
|Agent 是大模型的"升级版"  |Agent = 大模型 + 循环 + 工具      |
|Agent 有独立的"决策大脑"  |决策只是"猜下一个词"在工具格式下的表现  |
|Agent 能"想清楚再行动"   |每一步行动都是一次 token 预测，循环执行  |
|Agent 和大模型是两种东西   |同一个模型，多了外部接口的调用能力     |

一句话总结：**Agent 不是新的架构、不是新的模型。同一个 LLM，加上工具调用接口和 ReAct 循环，就从"说话者"变成了"行动者"。**

-----

## 二、从"说"到"做"：Tool Calling

LLM 只能"说"——输出文本。但如果我们能**拦截它的输出**，把它说出来的"指令"变成**动作**，它就从"说"变成了"做"：

```
普通 LLM:
  输入: "今天北京天气怎么样？"
  输出: "我不知道今天的实时天气，建议查看天气预报。"
  ← 只能基于训练数据回忆，没有实时信息

Agent:
  输入: "今天北京天气怎么样？"
  模型输出: "<tool>get_weather(city='Beijing')</tool>"  ← 特殊格式
  框架拦截: 识别 tool tag，调用真实 weather API
  API 返回: "北京，22°C，晴，微风"
  结果喂回模型 → 模型输出: "北京今天 22°C，晴朗，微风。"
```

**核心思路：模型学会说一种"工具语言"，外部框架听懂后执行，再把结果喂回模型。**

这就是 **Tool Calling（工具调用）**——GPT-4 的 function calling、Claude 的 tool use、开源 ReAct 框架的核心原理。

### 工具调用是怎么训练出来的

两种方式：

**1. 微调（Fine-tuning）**

```
训练数据:
  User: "帮我查邮件"
  Assistant: "<tool>list_emails()</tool>"
  Tool Output: "您有 3 封新邮件..."
  Assistant: "您有 3 封新邮件..."

模型学会了: 遇到"查邮件"指令 → 输出工具调用格式
```

**2. Prompt Engineering（Few-shot）**

```
System Prompt:
  你是一个助手。你可以使用以下工具：
  - search(query: str): 搜索网络
  - calculator(expr: str): 计算数学表达式

  示例:
  User: "123 * 456 = ?"
  Assistant: 使用 calculator("123 * 456")

  User: "帮我搜一下量子计算"
  Assistant: 使用 search("量子计算")
```

不需要重新训练——只要 prompt 里有工具描述和示例，足够大的模型就能学会调用。这是 Scaling Law 的又一体现：**参数够多、Loss 够低，模型自然能学会工具调用的模式。**

-----

## 三、代码实验一：手搓一个最小 Agent

最简 Agent 的核心循环（ReAct loop）：

```python
import json

def simple_agent(llm, tools, prompt, max_steps=5):
    """最小 ReAct Agent 实现"""
    messages = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        # 1. LLM 生成下一步
        response = llm(messages)  # 调用 LLM
        messages.append({"role": "assistant", "content": response})

        # 2. 检查是否是工具调用
        if "<tool>" in response:
            tool_call = response.split("<tool>")[1].split("</tool>")[0]
            func_name, args = parse_tool_call(tool_call)

            if func_name in tools:
                # 3. 执行工具
                result = tools[func_name](**args)
                messages.append({"role": "tool", "content": json.dumps(result)})

                # 4. 循环——把结果喂回，让 LLM 继续
                continue
            else:
                messages.append({"role": "tool", "content": f"Error: Unknown tool '{func_name}'"})
                continue
        else:
            # 不是工具调用 → 最终回答，结束循环
            break

    return messages[-1]["content"]

# === 使用示例 ===
tools = {
    "get_weather": lambda city: {"temp": 22, "condition": "Sunny"},
    "search": lambda query: {"result": f"About {query}: ..."},
}

# 假设有一个 LLM 函数（封装了 tokenizer + model.generate）
def llm(messages):
    # 简化版: 实际应调用 model.generate(format_prompt(messages))
    return call_model(format_prompt(messages))

response = simple_agent(
    llm=llm,
    tools=tools,
    prompt="今天北京天气怎么样？"
)
print(response)  # "北京今天 22°C，晴朗。"
```

> 完整可运行代码见附件 [agent_demo.py](./agent_demo.py)，含基于 `transformers` 的可运行最小 Agent。

**整个 Agent 就 20 行核心逻辑：生成 → 检查 → 执行 → 反馈 → 再生成。** 循环直到模型给出最终回答。

-----

## 四、Agent 的完整架构

一个实际可用的 Agent 不只是 LLM + 工具，还需要：

```
                    ┌───────────────┐
                    │   User Input  │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │  Prompt       │  ← 系统提示（角色 + 工具描述 + 示例）
                    │  Template     │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │     LLM       │  ← 核心：预测下一个 token
                    │  (the Brain)  │
                    └───────┬───────┘
                            │
                   ┌────────┴────────┐
                   │                 │
              最终回答？工具调用？
                   │                 │
                   ▼                 ▼
            ┌──────────┐    ┌──────────────┐
            │  Output  │    │  Tool        │
            │  to User │    │  Executor    │
            └──────────┘    └──────┬───────┘
                          │
                          ▼
                   ┌───────────────┐
                   │  Tool Result  │
                   │  (→ 拼回 prompt │
                   │   → 回到 LLM)  │
                   └───────────────┘
```

### Agent 的关键组件

|组件|职责  |依赖前几篇的哪个概念 |
|---|---|---|
|LLM Core | 预测下一个 token，决定说啥还是调啥工具 | 第 1-5 篇（架构+推理）|
|Prompt Template | 系统提示定义角色、工具、格式 | 第 1 篇（对话格式）|
|Tool Registry | 工具描述 + 调用接口 | 新组件 |
|Tool Executor | 执行工具，返回结果 | 新组件 |
|Loop Controller | ReAct 循环：生成 → 执行 → 反馈 | 第 7 篇（推理循环）|

**没有一个是新架构或新模型。** Prompt Template 是格式化字符串，Tool Registry 是函数注册表，Tool Executor 是函数调用，Loop Controller 是 `while` 循环。

Agent 的"智能"全部来自 LLM Core。其他组件都是"脚手架"。

-----

## 五、工具调用里，每一步都还是"猜下一个词"

回顾第一篇的结论：**大模型的一切能力都是下一个词预测的表现。**

Agent 也不例外：

**"选择调用哪个工具"** → 模型在 prompt 里见过工具描述后，预测的下一个 token 恰好构成了工具调用格式。

**"传入什么参数"** → 用户输入 "北京的天气" → 模型预测 `get_weather(city="Beijing")` → 从 "北京" 到 "Beijing" 的翻译也是下一个词预测。

**"什么时候停止工具调用，给出最终回答"** → 模型预测 `<final_answer>` 或普通文本，而不是 `<tool>` tag。

**Agent 没有多出一个"决策模块"。** 它只是在更大的 prompt 里、用同样的下一个词预测、多了 "工具调用" 这个可预测的文本格式。

> 这就是第一篇最后说的那句话的验证：*Agent 的每一个决策——用哪个工具、传什么参数、什么时候停止——都是一次"猜下一个词"。*

-----

## 六、代码实验二：多步 Agent 的循环追踪

让 Agent 执行一个需要多步工具的任务，观察每次循环的输入输出。

```python
def trace_agent(prompt, max_steps=10):
    """带日志的多步 Agent"""
    messages = []
    for step in range(max_steps):
        response = llm(messages + [{"role": "user", "content": prompt if step == 0 else None}])
        print(f"Step {step + 1}: {response[:80]}...")

        if is_tool_call(response):
            tool_result = execute_tool(response)
            messages.append({"role": "user", "content": f"Tool result: {tool_result}"})
        else:
            break
    return response
```

### 运行结果示例

```
User: "帮我查一下北京明天的天气，然后推荐一个适合户外活动的地方"

Step 1: get_weather(city="Beijing", date="tomorrow")
  → Tool Result: {"temp": 25, "condition": "Partly Cloudy", "wind": "Light"}

Step 2: search_outdoor_activities(city="Beijing", weather="Partly Cloudy", temp=25)
  → Tool Result: ["颐和园", "奥林匹克森林公园", "景山公园"]

Step 3: "北京明天 25°C，多云转晴，风力较小。推荐去颐和园散步——天气温和宜人。"
```

**3 步完成，每步都是一次独立的 LLM 调用。** Agent 不是"想好全部再做"——它走一步看一步，每步都是根据当前所有上下文（包括前几步的工具结果）预测下一步。

-----

## 七、Agent 的局限性

既然 Agent 如此简单，为什么还没看到"全能 AI 助手"？

**1. 工具调用可靠性不够。** 模型偶尔会编造不存在的工具（幻觉），或传入错误格式的参数。工具越多，出错概率越高。

**2. 长链条累积误差。** 每一步生成都有 ~95% 准确率。5 步之后：0.95⁵ ≈ 77%。10 步之后：0.95¹⁰ ≈ 60%。**Agent 的执行成功率随步骤指数衰减。**

**3. 缺乏真正的"规划"能力。** Agent 没有独立的"计划模块"——Plan 也是 LLM 预测出来的文本。如果预测的计划本身有漏洞，Agent 会一路执行下去而不知道。

**4. 没有长期记忆。** 第八篇讲过：上下文窗口是临时工作台。Agent 不能跨会话"记住"上次学到了什么。每个新对话从零开始。

这些局限的本质原因都一样：**Agent 的每一步还是 LLM 的预测，预测就有不确定性，不确定性的累积会导致复杂任务失败。**

-----

## 八、系列回顾：完整的心智模型

十篇文章走了一个完整的循环。回顾一下我们理解的路径：

|篇|主题 |核心收获 |
|--|----|----|
|1 |下一个词预测|大模型 = 猜下一个词的概率机器|
|2 |Token    |文字先被切成统计子串，不是词也不是字|
|3 |Embedding|查表操作，Token ID 映射成有语义的向量|
|4 |Attention |Q·K 算相关度，加权 V，让 token 互相"交流"|
|5 |Transformer|Embedding → Attention → MLP → 重复 N 次 → LM Head|
|6 |训练     |看数据 → 算误差 → 调参数 → 重复，没有"知识注入"|
|7 |推理     |Prefill 并行 + Decoding 串行 + KV Cache 缓存|
|8 |上下文窗口|Attention 平方复杂度，窗口≠记忆，越大越好但越难用好|
|9 |Scaling Law|幂律关系，越大越好，涌现是 Loss 跨门槛的必然|
|10|Agent    |LLM + 工具 + 循环 = Agent，每一步还是猜下一个词|

**一句话贯穿始终：大模型 = 用 Transformer 架构，通过训练把 Token Embedding 和 Attention 的参数调优，使得它能在给定前文的情况下，越来越准地预测下一个 Token。Agent 就是在这条预测链路上加了一环"把输出变成动作"的循环。**

-----

## 九、结语

> *All models are wrong, but some are useful.* — George E. P. Box

十篇走下来，大模型不再神秘。它就是猜下一个词——但这个"猜"被推到极致后，涌现出来的东西看起来像是在思考、在推理、在行动。

这不是贬低大模型——恰恰相反。它说明了一个简单操作（猜下一个词）在规模、数据和训练的合力下，能走到多远。

**理解大模型的运转方式，不是为了祛魅，而是为了更清晰地知道它能做什么、不能做什么，以及在边界上怎么用好它。**

如果你读完了这个系列和姊妹系列「从零开始理解 Agent」，你应该拥有：
- **内部视角**：模型怎么把文字变成向量再变成预测
- **外部视角**：怎么通过工具调用和循环让预测变成行动
- **边界视角**：在哪些地方模型表现好、哪些地方会出问题

这就是我希望你带走的完整心智模型。

-----

*本文配套代码：[agent_demo.py](./agent_demo.py)（最小 ReAct Agent + 多步追踪日志）。需要 Python 3.8+、torch、transformers。*

*「从零开始理解大模型」是「从零开始理解 Agent」的姊妹系列。Agent 系列讲"四肢"——怎么通过工具和循环做事。本系列讲"大脑"——内部怎么运转。建议对照阅读。*
