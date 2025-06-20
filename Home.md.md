### ****神经网络的核心构架****
前馈神经网络（Feedforward Neural Network，FNN），即每一层的神经元都和上下两层的每一个神经元完全连接。
卷积神经网络（Convolutional Neural Network，CNN），即训练参数量远小于前馈神经网络的卷积层来进行特征提取和学习。
循环神经网络（Recurrent Neural Network，RNN），能够使用历史信息作为输入、包含环和自重复的网络。

 RNN 及 LSTM 的缺点：1，难以实现并行计算。2，难以捕获长距离依赖。

### **注意力机制（Attention）**———— 从很多信息中，挑出与当前任务最相关的部分，给予更高的关注（权重）。
![image](https://github.com/user-attachments/assets/97d95b8d-80dd-4316-91a1-940554bb59a0)
![image](https://github.com/user-attachments/assets/97d95b8d-80dd-4316-91a1-940554bb59a0)

注意力机制的特点是通过计算 **Query 与Key的相关性**为真值加权求和，从而拟合序列中每个词同其他词的相关关系。
欧氏距离的含义：
![image](https://github.com/user-attachments/assets/92994d65-36ff-4ad6-b1cd-5f06e99def08)
![image](https://github.com/user-attachments/assets/92994d65-36ff-4ad6-b1cd-5f06e99def08)

点积的含义：
![image](https://github.com/user-attachments/assets/3d0eda2f-3cd9-43a2-bc76-e07a908aabc8)
![image](https://github.com/user-attachments/assets/3d0eda2f-3cd9-43a2-bc76-e07a908aabc8)

注意力权重的计算方法：
![image](https://github.com/user-attachments/assets/179829e9-b991-4e67-b3f1-31c1cc6a2a3e)
![image](https://github.com/user-attachments/assets/179829e9-b991-4e67-b3f1-31c1cc6a2a3e)

![image](https://github.com/user-attachments/assets/0d40bbb3-1571-4f3b-ae21-36737951935a)
![image](https://github.com/user-attachments/assets/0d40bbb3-1571-4f3b-ae21-36737951935a)

尖锐问题：那个缩放因子它只是一个常数，为什么非要是根号下的缩放因子？

张量，向量以及标量的区别：（张量的维度指的是n维里面最后一维的大小）
![image](https://github.com/user-attachments/assets/085b8966-2d7f-4ab7-a6b5-175fe44f38db)

#### 注意，注意力机制的公式里面的常数dk其实就是q、k的维度。
#### 在经典的 注意力机制中，Q 往往来自于一个序列，K 与 V 来自于另一个序列，都通过参数矩阵计算得到，从而可以拟合这两个序列之间的关系。
自注意力机制的实现：
```python
# attention 为上文定义的注意力计算函数
attention(x, x, x)
```

##掩码自注意机制：使用注意力掩码的核心动机是让模型只能使用历史信息进行预测而不能看到未来信息。
————掩码自注意力的本质，就是在训练 Transformer 的时候，不让模型“偷看”未来的词，让它只能根据当前看到的词一步一步地预测后面的词。这样训练出来的模型，才能在真正生成文本时“像人一样”地一个词接一个词往后写。

注意，张量的所谓的维度，不是简单的行和列的维度。而是从外到内的索引的顺序。比如说，【【1,1,1】【】【】【】】，第0维是整个大块。第1维是里面的中块，第2维是最小的数字的索引。
![image](https://github.com/user-attachments/assets/60a3ed9c-90e6-4a0c-82e5-2a75040e0d18)
看一个更具体的例子。这是一个三维的张量。对他的三个维度分别作softmax。
![image](https://github.com/user-attachments/assets/54449ffd-c55c-48fd-8cb8-f10b38132eb6)
![image](https://github.com/user-attachments/assets/3dd7c18e-f130-4c7a-ad78-9b92baf67566)

![image](https://github.com/user-attachments/assets/8ddcbc64-2d9f-4948-9667-88e1e94470cb)

![image](https://github.com/user-attachments/assets/50f28e7f-f761-4a25-9483-6c916fab7c0e)


补充疑惑：
![image](https://github.com/user-attachments/assets/8d506826-c3be-4fb9-89f4-12561a1bf8f1)

sigmoid 和 softmax
![image](https://github.com/user-attachments/assets/c33ecf59-0e03-4403-a6b4-d1f8d962e326)
![image](https://github.com/user-attachments/assets/33a67241-3af6-49c0-a6af-256087a4ac73)

##多头注意力机制
笔记：
···
1.张量.size(-1) #用于求张量的维度。也就是最后一个维度的大小。
2.张量.shape #用于求张量的形状。
3.张量.size(0) #张量的第一个维度的大小
4.torch.matmul()#批量矩阵乘法操作
5.张量.transpose(-2, -1)# 张量维度转置：把 key 的倒数第二维和最后一维互换，实现从 [..., seq_len, d_k] 到 [..., d_k, seq_len]。
6.张量.softmax(dim=-1)
7.if dropout is not None: p_attn = dropout(p_attn) # 正则化注意力权重，防止过拟合。实际上就是随机屏蔽一部分神经元。
8.torch.full(size, fill_value) # 返回一个给定形状 size，用 fill_value 填充的张量。
9.torch.triu(input, diagonal=1) # 提取上三角部分，diagonal=1 表示主对角线 上方一格 开始保留，主对角线本身和下方全部设为 0。
#diagonal=0：从主对角线开始（常用） diagonal=1：只保留主对角线上方（不包括对角线） diagonal=-1：包括主对角线和它下面一行
diagonal = 0：保留 主对角线及以上

diagonal = k（正整数）：保留 第 k 条斜对角线及其以上

diagonal = -k（负整数）：向下扩展，保留主对角线及下方第 k 条对角线及以上

10.torch.nn.functional.softmax(zhangliang, dim = ) # 是 PyTorch 中用于计算 softmax 的函数。在第几个维度上对张量进行softmax。
# import torch.nn.functional as F
11.
'''
.type_as(xq)
知识点：Tensor.type_as(tensor) 是将当前张量的类型转换为另一个张量相同的类型。

作用：把 softmax 后的 scores 的数据类型变回 xq 的数据类型（比如 float16）。

用途：这是在模型中保持类型一致性、节省显存（float16）、兼容混合精度训练的常见技巧。
'''
12.
'''
view() 是 PyTorch 张量重新塑形（reshape）的函数。

它返回一个新的张量，不改变数据内容，只改变张量的形状，类似 NumPy 的 reshape。

但是 view() 要求张量在内存中是连续（contiguous）的，否则报错。
'''
13.
register_buffer(name, tensor) # 是 PyTorch 提供的一种方法，将一个张量注册为模型的一部分，但这个张量不是参数（不会被训练/优化）。
···

