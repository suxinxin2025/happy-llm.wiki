### 3.3 Decoder-Only PLM
GPT，即 Generative Pre-Training Language Model。
1️⃣ GPT 是 Decoder-only 架构
关键词：没有 Encoder、只堆叠 Decoder 层。

考点解释：GPT 没有使用传统 Transformer 的 Encoder+Decoder 结构，而是只保留了 Decoder 模块。

面试提问示例：

“GPT 和 Transformer 的结构有什么不同？”

“什么是 Decoder-only 架构？为什么适合生成任务？”

2️⃣ 适合文本生成任务（NLG）
关键词：自回归、生成式任务。

考点解释：GPT 使用 Masked Self-Attention（掩码自注意力），只能看见前面的 token，非常适合一步步生成句子。

面试提问示例：

“为什么 BERT 不适合做文本生成？”

“GPT 怎么保证只看前面的词？”

3️⃣ 使用 Masked Self-Attention
关键词：掩码、不能看到未来。

考点解释：通过 attention mask，模型在训练时只能看到当前位置之前的 token，避免“作弊”。

面试提问示例：

“GPT 中的掩码 attention 是怎么工作的？”

“你能解释一下 causal mask 的作用吗？”

4️⃣ 位置编码：使用 Sinusoidal（固定）
关键词：三角函数编码、非可学习。

考点解释：GPT 沿用原始 Transformer 的正弦位置编码，而 BERT 使用的是可训练的位置嵌入。

面试提问示例：

“GPT 的位置编码方式是什么？和 BERT 有何不同？”

“为什么需要位置编码？”

5️⃣ 结构调整：LayerNorm 在前，去掉 Encoder-Decoder Attention
关键词：Pre-LN、结构精简。

考点解释：

LayerNorm 提到了注意力层之前（Pre-LN 架构）。

没有 Encoder，所以只保留了一个注意力层。

面试提问示例：

“GPT 中 LayerNorm 是在注意力层前还是后？”

“GPT 为什么不需要 Encoder-Decoder attention？”

6️⃣ MLP 层使用 Conv1D 实现
关键词：实现细节不同，本质是前馈神经网络。

考点解释：GPT 使用两个一维卷积核来实现 MLP 层（效率优化），和普通 Linear 效果近似。

面试提问示例：

“GPT 的 MLP 层和 Transformer 的有什么区别？”

“Conv1D 在这里的作用是什么？”

7️⃣ 输出层是一个线性映射到词表大小
关键词：Linear Projection、Vocabulary。

考点解释：最终的 hidden_states 映射到词表维度，用来预测下一个 token。

面试提问示例：

“GPT 最后的输出是怎么生成词的？”

“如何从 hidden state 得到 token 概率？”


***
（1）什么是 CLM（Causal Language Modeling）？
CLM（因果语言模型）就是让模型在预测第 t 个词时，只能看到前面 1~t-1 个词。

✔️ 通俗理解：
就像我们写作文一样，我们写出“今天天气”，下一步会写“很好”。模型也是这样：用前面的词预测下一个词。

✔️ 举例：
输入	目标输出
今天天气	很
今天天气很	好
今天天气很好	，

（2）它和 N-gram 模型的关系？
CLM 可以看作是 N-gram 的扩展：N-gram 只能看前 N 个词；而 CLM 可以看所有前面词。

✔️ 举例说明：
N-gram（N=3）：今天天气 → 很 （只看 3 个词）

CLM：我今天心情非常非常地 → 好 （可以看“我今天心情非常非常地”所有词）

也就是说，N-gram 是局部的，CLM 是全局的。

（3）它是怎么训练模型的？
对于一个长度为 256 的句子，模型要预测每个位置下一个词，做 256 次预测。

✔️ 举例：
假设输入句子是：“我 爱 吃 苹果 的 小 明 今 天 去 了 商 店”

训练目标是：

当前输入（t=1）	要预测的词（t=2）
我	爱
我 爱	吃
我 爱 吃	苹果
...	...

最后得到：

输入序列前 256 个词：input_ids

输出序列后 256 个词：labels

模型每次往前“滑动”一个词，预测下一个词。这个过程其实叫做“自回归建模”（auto-regressive modeling）。

（4）GPT 的生成过程也和 CLM 一致！
GPT 预测一个词后，会把预测结果当作下一个输入，再继续生成。

✔️ 举例：GPT 在生成句子
text
复制
编辑
Input: [今] → Predict: 天
Input: [今 天] → Predict: 气
Input: [今 天 气] → Predict: 很
Input: [今 天 气 很] → Predict: 好
所以 GPT 是边看边写，一步一步生成句子。

（5）为什么 CLM 比 MLM 更适合生成任务？
特点	MLM（BERT）	CLM（GPT）
任务类型	填空（遮蔽）	续写（自回归）
输入	有掩码 [MASK]	正常句子
输出	预测被 mask 掉的词	预测下一个词
是否适合生成	❌ 否	✅ 是
举例	我今天[MASK]不好	我今天心情不好

GPT 是生成模型，自然应该用能“写下去”的训练方式。

（6）为什么 CLM 能进行无监督预训练？
因为 CLM 不需要标签，直接拿自然语言就能训练。

就像训练 GPT 时，只要有“人写的句子”，模型就可以不断预测下一个词、学习语言规律。不用人工标注！


🔷 GPT-1：开山之作，未被关注
参数量：0.12B（1.2亿）

结构：12层 Decoder，hidden size 768

训练数据：5GB（BooksCorpus）

问题：

太小，能力有限

与 BERT-base 规模相当，但效果不如

✅ 面试点：它是最早使用 Decoder-only 架构的预训练模型。

🔷 GPT-2：大规模预训练 + zero-shot 提出
参数量：1.5B（15亿）

结构改进：

层数增至 48 层

隐藏维度提升（1600）

使用 Pre-LN（LayerNorm 提到注意力层之前，增强训练稳定性）

训练语料：WebText，40GB

提出创新点：

🌟 Zero-shot learning：不给训练样本，只靠 prompt 解决任务

问题：zero-shot 效果一般，模型能力尚不足

✅ 面试点：

GPT-2 提出了 zero-shot 概念

为什么用了 Pre-LN？

模型变深后梯度不稳定，Pre-LN 能缓解梯度消失/爆炸问题

🔷 GPT-3：LLM 时代开启者
参数量：175B（1750亿！）

结构：

层数 96 层

Hidden size = 12288

使用稀疏 attention（稀疏矩阵减小计算量）

训练数据：45T 原始文本 → 清洗后 570GB（含 Wikipedia、WebText、Common Crawl）

🌟 Few-shot learning（上下文学习）

比 zero-shot 更靠谱，输入中提供 3~5 个任务示例

✅ 面试点：

GPT-3 的 few-shot 如何工作的？

few-shot vs zero-shot？

few-shot 在 prompt 中提供几个示例作为“上下文”，帮助模型推理

🔷 ChatGPT：从模型到应用的飞跃
架构：基于 GPT-3.5/GPT-4

训练流程创新：

预训练（CLM）

指令微调（Instruction tuning）

人类反馈强化学习（RLHF）

🌟 引爆应用：泛化能力强、低门槛、高实用性

✅ 面试点：

ChatGPT 为什么比 GPT-3 好用？

加了 RLHF 和对齐机制，理解人类意图更强

![image](https://github.com/user-attachments/assets/f968d2cb-bc1b-4c01-978a-2e33e9e0d691)

#### GLM
**GLM 系列模型是由智谱开发的主流中文 LLM 之一，包括 ChatGLM1、2、3及 GLM-4 系列模型，覆盖了指令理解、代码生成等多种应用场景，曾在多种中文评估集上达到 SOTA 性能。**
![image](https://github.com/user-attachments/assets/9c627a81-47a0-45f0-b310-417949db4138)

GLM 是一种融合了 BERT 的 MLM（掩码填空）和 GPT 的 CLM（自回归生成）的通用预训练任务，遮蔽连续片段并要求顺序预测，从而训练出既能理解又能生成的模型。虽然这一设计在大模型时代被 CLM 所替代，但其在多任务学习方面的设计思路仍具参考价值。




