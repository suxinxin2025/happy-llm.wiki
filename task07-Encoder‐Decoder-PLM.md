### T5
    T5继承自transformer，是transformer的一个变种。主要有三点改变：
    
    1，transformer 使用的是绝对位置编码。T5使用的是相对位置编码。   
    2，掩码方式不同。
    3，归一化不再使用softmax，而是使用RMSNorm
![image](https://github.com/user-attachments/assets/bf511ae5-7389-46cd-bf90-be661c78281d)
![image](https://github.com/user-attachments/assets/db42a4c6-e2b3-4ed3-bec6-c0cabee48750)

#### T5的大一统思想 = 把所有NLP任务都“格式统一 + 模型统一 + 接口统一”，从而大幅简化模型架构、训练流程和应用部署。
1️⃣ 统一任务格式：All NLP tasks → Text-to-Text
以前的 NLP 任务种类繁多，每种任务都需要一个特定的输入/输出结构：

分类：输入文本 → 输出类别

生成：输入prompt → 输出段落

QA：输入问题+文章 → 输出答案

T5统一为：“输入是文本，输出也是文本”

把“标签”变成文本，比如“positive”、“entailment”、“yes”

把“结构化任务”变成“自然语言理解任务”

2️⃣ 统一模型结构：一个架构搞定所有任务
不用为每个任务设计不同的输出层（如分类器、span predictor）

所有任务都用 encoder-decoder 架构和 seq2seq 解码器解决

简化模型设计，提高代码重用性和工程效率

3️⃣ 统一接口：输入就是一句话
模型接口简单清晰，输入就是一句自然语言：“summarize: xxx”

可以直接当作API调用，一种输入范式支持所有任务

4️⃣ 任务意识增强（Task-awareness）
输入前缀 = 显式告知任务，让模型“知道你要干嘛”

这避免了同一个输入在不同任务下含义不一致的问题

提升了**多任务学习（Multi-task Learning）**的能力

5️⃣ 更强的泛化与迁移能力
模型在预训练时就见过各种任务格式（classification, translation, QA...）

微调时更容易“举一反三”，迁移到新任务也更简单

后来的 Prompt Learning、Instruct Tuning 等技术正是继承了这个思想






