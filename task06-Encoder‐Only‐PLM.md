### 3.1 预训练语言模型
    针对 Encoder、Decoder 的特点，引入 ELMo 的预训练思路，开始出现不同的、对 Transformer 进行优化的思路。

```
ELMo（Embeddings from Language Models） 是 2018 年由 AllenNLP 团队提出的一种 深度上下文表示 方法，本质是通过预训练的双向 LSTM 语言模型，获取每个词在具体上下文中的动态词向量。
相比传统的静态词向量（如 Word2Vec、GloVe），ELMo 解决了词义歧义问题，比如：
bank 在 "river bank" 和 "investment bank" 中的词向量会不一样。
```
ELMo 是基于双向 LSTM 的上下文动态词向量表示方法，启发了后来针对 Encoder、Decoder 结构的各种 Transformer 优化与预训练策略。

![image](https://github.com/user-attachments/assets/acf86e64-3e55-4873-b074-334e7ccb3c85)

![image](https://github.com/user-attachments/assets/67ebc69d-357a-448b-8d2d-df9ab6732b5a)
bert就是transformer里面的encoder的堆叠，然后激活函数换了一下、BERT 将相对位置编码融合在了注意力机制中，将相对位置编码同样视为可训练的权重参数。

BERT 跟普通的 Transformer 架构类似，但真正让 BERT 牛起来的地方是它提出了两个新的预训练任务：
✅ MLM：Masked Language Model（掩码语言模型）
✅ NSP：Next Sentence Prediction（下一句预测）
这两个任务，简单说，就是让 BERT 在“没看完整句话、甚至没看完整篇文章”的情况下，通过大量“填空题”和“句子顺序题”练出来，掌握语言规律。

#### BERT 想解决的核心问题：

👉 语言是有前后关系的，模型不应该只看一边。
👉 想办法用大规模无监督数据，让模型练习“看前后文、理解上下文”。

所以，BERT提出了两个新任务： 任务①：MLM（Masked Language Model）掩码语言模型 直白理解： 模拟“完形填空”！
                             任务②：NSP（Next Sentence Prediction）下一句预测 直白理解： 训练模型理解句子之间有没有逻辑关系。

#### bert首先提出：预训练+微调两阶段法训练大模型
第一阶段：先不管具体任务，拿海量无监督数据（比如 维基百科）做“预训练”，学语言通用规律。
第二阶段：针对具体任务，用少量人工标注数据“微调”模型。

优点：
✅ 预训练积累了语言理解能力
✅ 下游任务只要稍微微调，效果就好
✅ 省数据、省时间、迁移性强

![image](https://github.com/user-attachments/assets/f9e3eb0b-f70c-423b-aab7-75b255a046a5)

微调其实就是小程度的训练，不同任务有不同的微调方式：
![image](https://github.com/user-attachments/assets/088da219-764d-48af-9e2c-28eaeb7484ba)

SOTA： SOTA = 当前最强效果的简称，是衡量模型、算法先进性的常用说法。

#### bert之后又出了很多升级版：

RoBERTa —— 把BERT训练得更“狠”
ALBERT —— 用更少参数，效果反而更好
还有 DistilBERT、ERNIE、XLM 等

##### RoBERTa（Facebook出的）
主要思路
RoBERTa = BERT 架构不变，训练策略下猛料
核心：
✅ 去掉NSP任务（Next Sentence Prediction）
✅ 用更多的数据训练（160GB vs BERT的13GB）
✅ 动态遮蔽（每次mask位置不一样）
✅ 更大batch size、更长序列训练

![image](https://github.com/user-attachments/assets/4113972a-f777-405c-9c83-5b39cdbea166)

##### ALBERT（参数少，效果好）
** 参数优化方法**
① Embedding 分解
传统BERT：Embedding输出维度=隐藏层维度，很浪费
ALBERT：
Embedding输出用较小维度（比如128）
后面接个线性层再升到隐藏层大小
大幅减少参数量

② 跨层参数共享
24层Encoder结构不变，但所有层共享同一组参数
实际只存一套参数，效果相当于24层叠加
参数量大幅下降，计算量没变，训练稍慢

效果：
ALBERT（xlarge版本）
24层，隐藏层2048
参数量只有59M
效果还超过了340M参数的BERT


** SOP（句子顺序预测）替代NSP**
NSP太简单，模型容易猜
SOP：
正例：正常句子顺序
反例：两句顺序颠倒
更考验模型语义理解和顺序感知
实验证明，SOP优于NSP

![image](https://github.com/user-attachments/assets/cee48f53-22e5-4a9e-a0ae-a6ef80841e88)

**1**
** 1 **