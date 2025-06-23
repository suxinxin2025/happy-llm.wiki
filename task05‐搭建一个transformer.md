#### embedding层：
               一句话总结 Embedding 层做什么：把每个词（token）的数字ID，映射成一个可以训练的向量（embedding）。
               一句话总结 Embedding 层内部工作原理：**Embedding 层就是一个“查表系统”：把 token ID 当成索引，去一个矩阵里“查一行向量”作为这个词的表示。这个矩阵是可训练的。**
               这里的个人理解：
                             先把输入的一句自然语言，通过分词器转化为一行数字————是的，每个词都用一个数字代替。转化完毕后就是embedding层的输入。也就是一个二维                    
                             的，形状为（batch_size，seq_len）表示一共有几句话，每句话有多少个token。
                             然后再把这个东西输入embedding层。等输出的时候，就变成了可以输入encoder模型的张量了。变成三维的。就是把每个代表词的数字，也就是
                             token，变成了一个词向量。
![image](https://github.com/user-attachments/assets/9109842a-3ffe-47be-a8d3-e64fe95620cb)

#### **关于在transformer中，位置编码和掩码是什么时候使用？**
![image](https://github.com/user-attachments/assets/47483e99-7d90-4135-85a1-22a61b6be255)

关于位置编码，由于输入transformer的序列们是并行输入，并行处理。所以最终输出的时候也没有顺序。而且也没法参考位置顺序信息。
因为需要加入位置编码。
其实位置编码也可以直接是0,1,2,3,4，5.。。。。。。
但是由于输入模型并处理的向量，都是多维的，所以需要把位置编码也变成这种形式，方便加和。
![image](https://github.com/user-attachments/assets/a9c0a27d-4fb3-4f16-99e2-51fb112d95c3)
位置编码公式中i的含义:
![image](https://github.com/user-attachments/assets/6062892b-529c-44af-a7f3-43a8dd68e290)
pos：句子中词的“序号”，0~(词数-1)，跟词数有关
i：位置编码向量中每对维度的索引，跟维度数有关，范围是从0开始，最大到 (d_model/2)-1

