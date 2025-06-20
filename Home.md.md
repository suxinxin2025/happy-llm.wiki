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

```python
print(hello word)
```
