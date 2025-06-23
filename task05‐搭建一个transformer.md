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

```
13.
register_buffer(name, tensor) # 是 PyTorch 提供的一种方法，将一个张量注册为模型的一部分，但这个张量不是参数（不会被训练/优化）。

14.
torch.arange(0, args.block_size) # 功能是生成一个一维张量。
torch.arange(0, args.n_embd, 2) # 生成从 0 开始，到 args.n_embd - 1 结束，步长为 2 的序列。

15.
unsqueeze(1) # 功能：在指定维度上“增加”一个维度，类似于“变成矩阵”。
pe = pe.unsqueeze(0) # 功能：给 pe 张量最前面加一维；变成 [1, block_size, n_embd] 形状。
例子：
原始 position： position = torch.arange(0, 4)  # tensor([0, 1, 2, 3])  一维张量，形状是 [4]
执行 unsqueeze(1)：position = position.unsqueeze(1)
结果：
tensor([[0],
        [1],
        [2],
        [3]])
新形状是 [4, 1]，变成了二维列向量。

16.
math.log(x) ：默认是自然对数，底数是 e；

torch.log(x) ：也是自然对数，底数是 e；

如果你要以10为底，得用专门的函数，比如 math.log10(x)。

torch.exp(torch.tensor(1.0)) → e^1 ≈ 2.71828
torch.exp(torch.tensor(0.0)) → e^0 = 1
torch.exp(torch.tensor(2.0)) → e^2 ≈ 7.38906

17.
self.register_buffer("pe", pe) 是啥？
功能：
把 pe 注册为当前模块的buffer；

意思是：

它是模型的一部分；

但它不是可训练参数（不会被 optimizer 更新）；

它会跟随 model.to()、model.eval() 这些操作一起移动和切换模式；

它会被保存到 .pth 文件里。

18.
.requires_grad_(False)  # 禁止求梯度
```
