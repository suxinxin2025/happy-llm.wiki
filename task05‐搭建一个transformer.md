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

![image](https://github.com/user-attachments/assets/07e1a3de-bbc7-41a1-aac3-9010bf6c02b4)

transformer不管是encoder还是decoder，不管是训练的时候还是推理，都有输入。其中encoder的输入就是你的问题，或者说需要处理的数据。然后decoder的话，在推理阶段，输入的是自己每步预测出来的词（逐步append），训练阶段输入的是来自真实的目标序列（向右移动）。

实验发现，Pre-Norm 结构相比 Post-Norm，可以让训练过程中的 Loss 更稳定，尤其是在模型加深或者训练大模型时，这种稳定性尤为重要。
所以包括 GPT、BERT、LLAMA 等现代 Transformer 模型，几乎都采用了 Pre-Norm。

归一化一般放模块前面。

可运行的transformer完整代码：
```
import torch.nn as nn
import torch
import torch.nn.functional as F
import math

'''注意力计算函数'''
def attention(query, key, value, dropout=None):
    '''
    args:
    query: 查询值矩阵
    key: 键值矩阵
    value: 真值矩阵
    '''
    # 获取键向量的维度，键向量的维度和值向量的维度相同
    d_k = query.size(-1)
    # 计算Q与K的内积并除以根号dk
    # transpose——相当于转置
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    # Softmax
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
        # 采样
    # 根据计算结果对value进行加权求和
    return torch.matmul(p_attn, value), p_attn


# 配置类
class ModelArgs:
    def __init__(self):
        self.vocab_size = 10000  # 词汇表包含10,000个不同的词/token
        self.block_size = 512    # 能处理最长512个token的输入序列
        self.max_seq_len = 512   # 能处理最长512个token的输入序列
        self.n_embd = 512       # 每个token用512维向量表示
        self.dim = 512  # 和n_embd一样
        self.n_heads = 8  # 使用8个注意力头进行并行计算
        self.n_layer = 6  # 堆叠6层Transformer块
        self.dropout = 0.1  # 10%的神经元随机失活来防止过拟合


'''多头自注意力计算模块'''


class MultiHeadAttention(nn.Module):

    def __init__(self, args: ModelArgs, is_causal=False):
        # 构造函数
        # args: 配置对象
        super().__init__()
        # 隐藏层维度必须是头数的整数倍，因为后面我们会将输入拆成头数个矩阵
        assert args.dim % args.n_heads == 0
        # 模型并行处理大小，默认为1。
        model_parallel_size = 1
        # 本地计算头数，等于总头数除以模型并行处理大小。
        self.n_local_heads = args.n_heads // model_parallel_size
        # 每个头的维度，等于模型维度除以头的总数。
        self.head_dim = args.dim // args.n_heads
        self.is_causal = is_causal

        # Wq, Wk, Wv 参数矩阵，每个参数矩阵为 n_embd x n_embd
        # 这里通过三个组合矩阵来代替了n个参数矩阵的组合，其逻辑在于矩阵内积再拼接其实等同于拼接矩阵再内积，
        # 不理解的读者可以自行模拟一下，每一个线性层其实相当于n个参数矩阵的拼接
        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        # 输出权重矩阵，维度为 dim x n_embd（head_dim = n_embeds / n_heads）
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)
        # 注意力的 dropout
        self.attn_dropout = nn.Dropout(args.dropout)
        # 残差连接的 dropout
        self.resid_dropout = nn.Dropout(args.dropout)

        # 创建一个上三角矩阵，用于遮蔽未来信息
        # 注意，因为是多头注意力，Mask 矩阵比之前我们定义的多一个维度
        if is_causal:
            mask = torch.full((1, 1, args.max_seq_len, args.max_seq_len), float("-inf"))
            mask = torch.triu(mask, diagonal=1)
            # 注册为模型的缓冲区
            self.register_buffer("mask", mask)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):

        # 获取批次大小和序列长度，[batch_size, seq_len, dim]
        bsz, seqlen, _ = q.shape

        # 计算查询（Q）、键（K）、值（V）,输入通过参数矩阵层，维度为 (B, T, n_embed) x (n_embed, n_embed) -> (B, T, n_embed)
        xq, xk, xv = self.wq(q), self.wk(k), self.wv(v)

        # 将 Q、K、V 拆分成多头，维度为 (B, T, n_head, C // n_head)，然后交换维度，变成 (B, n_head, T, C // n_head)
        # 因为在注意力计算中我们是取了后两个维度参与计算
        # 为什么要先按B*T*n_head*C//n_head展开再互换1、2维度而不是直接按注意力输入展开，是因为view的展开方式是直接把输入全部排开，
        # 然后按要求构造，可以发现只有上述操作能够实现我们将每个头对应部分取出来的目标
        xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # 注意力计算
        # 计算 QK^T / sqrt(d_k)，维度为 (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        scores = torch.matmul(xq, xk.transpose(2, 3)) / math.sqrt(self.head_dim)
        # 掩码自注意力必须有注意力掩码
        if self.is_causal:
            assert hasattr(self, 'mask')
            # 这里截取到序列长度，因为有些序列可能比 max_seq_len 短
            scores = scores + self.mask[:, :, :seqlen, :seqlen]
        # 计算 softmax，维度为 (B, nh, T, T)
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        # 做 Dropout
        scores = self.attn_dropout(scores)
        # V * Score，维度为(B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        output = torch.matmul(scores, xv)

        # 恢复时间维度并合并头。
        # 将多头的结果拼接起来, 先交换维度为 (B, T, n_head, C // n_head)，再拼接成 (B, T, n_head * C // n_head)
        # contiguous 函数用于重新开辟一块新内存存储，因为Pytorch设置先transpose再view会报错，
        # 因为view直接基于底层存储得到，然而transpose并不会改变底层存储，因此需要额外存储
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)

        # 最终投影回残差流。
        output = self.wo(output)
        output = self.resid_dropout(output)
        return output


class MLP(nn.Module):
    '''前馈神经网络'''

    def __init__(self, args):
        super().__init__()
        # 定义第一层线性变换，从输入维度到隐藏维度
        hidden_dim = 4 * args.n_embd  # 通常是4倍的嵌入维度
        self.w1 = nn.Linear(args.n_embd, hidden_dim, bias=False)
        # 定义第二层线性变换，从隐藏维度到输入维度
        self.w2 = nn.Linear(hidden_dim, args.n_embd, bias=False)
        # 定义dropout层，用于防止过拟合
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, x):
        # 前向传播函数
        # 首先，输入x通过第一层线性变换和RELU激活函数
        # 然后，结果通过第二层线性变换和dropout层
        return self.dropout(self.w2(F.relu(self.w1(x))))


class LayerNorm(nn.Module):
    ''' Layer Norm 层'''

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        # 线性矩阵做映射
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        # 在统计每个样本所有维度的值，求均值和方差
        mean = x.mean(-1, keepdim=True)  # mean: [bsz, max_len, 1]
        std = x.std(-1, keepdim=True)  # std: [bsz, max_len, 1]
        # 注意这里也在最后一个维度发生了广播
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class EncoderLayer(nn.Module):
    '''Encoder层'''

    def __init__(self, args):
        super().__init__()
        # 一个 Layer 中有两个 LayerNorm，分别在 Attention 之前和 MLP 之前
        self.attention_norm = LayerNorm(args.n_embd)
        # Encoder 不需要掩码，传入 is_causal=False
        self.attention = MultiHeadAttention(args, is_causal=False)
        self.ffn_norm = LayerNorm(args.n_embd)
        self.feed_forward = MLP(args)

    def forward(self, x):
        # Layer Norm
        norm_x = self.attention_norm(x)
        # 自注意力
        h = x + self.attention.forward(norm_x, norm_x, norm_x)
        # 经过前馈神经网络
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out


class Encoder(nn.Module):
    '''Encoder 块'''

    def __init__(self, args):
        super(Encoder, self).__init__()
        # 一个 Encoder 由 N 个 Encoder Layer 组成
        self.layers = nn.ModuleList([EncoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.n_embd)

    def forward(self, x):
        "分别通过 N 层 Encoder Layer"
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class DecoderLayer(nn.Module):
    '''解码层'''

    def __init__(self, args):
        super().__init__()
        # 一个 Layer 中有三个 LayerNorm，分别在 Mask Attention 之前、Self Attention 之前和 MLP 之前
        self.attention_norm_1 = LayerNorm(args.n_embd)
        # Decoder 的第一个部分是 Mask Attention，传入 is_causal=True
        self.mask_attention = MultiHeadAttention(args, is_causal=True)
        self.attention_norm_2 = LayerNorm(args.n_embd)
        # Decoder 的第二个部分是 类似于 Encoder 的 Attention，传入 is_causal=False
        self.attention = MultiHeadAttention(args, is_causal=False)
        self.ffn_norm = LayerNorm(args.n_embd)
        # 第三个部分是 MLP
        self.feed_forward = MLP(args)

    def forward(self, x, enc_out):
        # Layer Norm
        norm_x = self.attention_norm_1(x)
        # 掩码自注意力
        x = x + self.mask_attention.forward(norm_x, norm_x, norm_x)
        # 多头注意力
        norm_x = self.attention_norm_2(x)
        h = x + self.attention.forward(norm_x, enc_out, enc_out)
        # 经过前馈神经网络
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out


class Decoder(nn.Module):
    '''解码器'''

    def __init__(self, args):
        super(Decoder, self).__init__()
        # 一个 Decoder 由 N 个 Decoder Layer 组成
        self.layers = nn.ModuleList([DecoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.n_embd)

    def forward(self, x, enc_out):
        "Pass the input (and mask) through each layer in turn."
        for layer in self.layers:
            x = layer(x, enc_out)
        return self.norm(x)


class PositionalEncoding(nn.Module):
    '''位置编码模块'''

    def __init__(self, args):
        super(PositionalEncoding, self).__init__()
        # Dropout 层
        self.dropout = nn.Dropout(p=args.dropout)

        # block size 是序列的最大长度
        pe = torch.zeros(args.block_size, args.n_embd)
        position = torch.arange(0, args.block_size).unsqueeze(1)
        # 计算 theta
        div_term = torch.exp(
            torch.arange(0, args.n_embd, 2) * -(math.log(10000.0) / args.n_embd)
        )
        # 分别计算 sin、cos 结果
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # 将位置编码加到 Embedding 结果上
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)


class Transformer(nn.Module):
    '''整体模型'''

    def __init__(self, args):
        super().__init__()
        # 必须输入词表大小和 block size
        assert args.vocab_size is not None
        assert args.block_size is not None
        self.args = args
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(args.vocab_size, args.n_embd),
            wpe=PositionalEncoding(args),
            drop=nn.Dropout(args.dropout),
            encoder=Encoder(args),
            decoder=Decoder(args),
        ))
        # 最后的线性层，输入是 n_embd，输出是词表大小
        self.lm_head = nn.Linear(args.n_embd, args.vocab_size, bias=False)

        # 初始化所有的权重
        self.apply(self._init_weights)

        # 查看所有参数的数量
        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=False):
        '''统计所有参数的数量'''
        # non_embedding: 是否统计 embedding 的参数
        n_params = sum(p.numel() for p in self.parameters())
        # 如果不统计 embedding 的参数，就减去
        if non_embedding:
            n_params -= self.transformer.wte.weight.numel()
        return n_params

    def _init_weights(self, module):
        '''初始化权重'''
        # 线性层和 Embedding 层初始化为正态分布
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        '''前向计算函数'''
        # 输入为 idx，维度为 (batch size, sequence length)；targets 为目标序列，用于计算 loss
        device = idx.device
        b, t = idx.size()
        assert t <= self.args.block_size, f"不能计算该序列，该序列长度为 {t}, 最大序列长度只有 {self.args.block_size}"

        # 通过 self.transformer
        # 首先将输入 idx 通过 Embedding 层，得到维度为 (batch size, sequence length, n_embd)
        print("idx", idx.size())
        # 通过 Embedding 层
        tok_emb = self.transformer.wte(idx)
        print("tok_emb", tok_emb.size())
        # 然后通过位置编码
        pos_emb = self.transformer.wpe(tok_emb)
        # 再进行 Dropout
        x = self.transformer.drop(pos_emb)
        # 然后通过 Encoder
        print("x after wpe:", x.size())
        enc_out = self.transformer.encoder(x)
        print("enc_out:", enc_out.size())
        # 再通过 Decoder
        x = self.transformer.decoder(x, enc_out)
        print("x after decoder:", x.size())

        if targets is not None:
            # 训练阶段，如果我们给了 targets，就计算 loss
            # 先通过最后的 Linear 层，得到维度为 (batch size, sequence length, vocab size)
            logits = self.lm_head(x)
            # 再跟 targets 计算交叉熵
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # 推理阶段，我们只需要 logits，loss 为 None
            # 取 -1 是只取序列中的最后一个作为输出
            logits = self.lm_head(x[:, [-1], :])  # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss


# 测试代码
if __name__ == "__main__":
    # 创建配置
    args = ModelArgs()

    # 创建模型
    model = Transformer(args)

    # 创建测试数据
    batch_size = 2
    seq_len = 10
    idx = torch.randint(0, args.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, args.vocab_size, (batch_size, seq_len))

    print(f"输入数据形状: {idx.shape}")
    print(f"目标数据形状: {targets.shape}")

    # 前向传播
    with torch.no_grad():
        logits, loss = model(idx, targets)
        print(f"输出logits形状: {logits.shape}")
        print(f"损失值: {loss.item():.4f}")

    # 推理模式测试
    with torch.no_grad():
        logits_infer, _ = model(idx)
        print(f"推理模式输出形状: {logits_infer.shape}")
```

###补充问题：如何根据参数的值计算参数量。
参数量主要由以下因素决定：
**n_embd: 影响最大，因为很多矩阵都是 n_embd × n_embd**
**n_layer: 线性影响，层数越多参数越多**
**vocab_size: 影响嵌入层和输出层**
n_heads: 对参数量影响较小，主要影响计算方式

![image](https://github.com/user-attachments/assets/62f9d5b6-1780-4237-a3c6-194b677a5fe7)



可以处理中文的transformer：
```
import torch.nn as nn
import torch
import torch.nn.functional as F
import math

'''注意力计算函数'''
def attention(query, key, value, dropout=None):
    '''
    args:
    query: 查询值矩阵
    key: 键值矩阵
    value: 真值矩阵
    '''
    # 获取键向量的维度，键向量的维度和值向量的维度相同
    d_k = query.size(-1)
    # 计算Q与K的内积并除以根号dk
    # transpose——相当于转置
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    # Softmax
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
        # 采样
    # 根据计算结果对value进行加权求和
    return torch.matmul(p_attn, value), p_attn


# 配置类
class ModelArgs:
    def __init__(self):
        self.vocab_size = 10000  # 词汇表包含10,000个不同的词/token
        self.block_size = 512    # 能处理最长512个token的输入序列
        self.max_seq_len = 512   # 能处理最长512个token的输入序列
        self.n_embd = 512       # 每个token用512维向量表示
        self.dim = 512  # 和n_embd一样
        self.n_heads = 8  # 使用8个注意力头进行并行计算
        self.n_layer = 6  # 堆叠6层Transformer块
        self.dropout = 0.1  # 10%的神经元随机失活来防止过拟合


'''多头自注意力计算模块'''


class MultiHeadAttention(nn.Module):
    def __init__(self, args: ModelArgs, is_causal=False):
        # 构造函数
        # args: 配置对象
        super().__init__()
        # 隐藏层维度必须是头数的整数倍，因为后面我们会将输入拆成头数个矩阵
        assert args.dim % args.n_heads == 0
        # 模型并行处理大小，默认为1。
        model_parallel_size = 1
        # 本地计算头数，等于总头数除以模型并行处理大小。
        self.n_local_heads = args.n_heads // model_parallel_size
        # 每个头的维度，等于模型维度除以头的总数。
        self.head_dim = args.dim // args.n_heads
        self.is_causal = is_causal

        # Wq, Wk, Wv 参数矩阵，每个参数矩阵为 n_embd x n_embd
        # 这里通过三个组合矩阵来代替了n个参数矩阵的组合，其逻辑在于矩阵内积再拼接其实等同于拼接矩阵再内积，
        # 不理解的读者可以自行模拟一下，每一个线性层其实相当于n个参数矩阵的拼接
        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        # 输出权重矩阵，维度为 dim x n_embd（head_dim = n_embeds / n_heads）
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)
        # 注意力的 dropout
        self.attn_dropout = nn.Dropout(args.dropout)
        # 残差连接的 dropout
        self.resid_dropout = nn.Dropout(args.dropout)

        # 创建一个上三角矩阵，用于遮蔽未来信息
        # 注意，因为是多头注意力，Mask 矩阵比之前我们定义的多一个维度
        if is_causal:
            mask = torch.full((1, 1, args.max_seq_len, args.max_seq_len), float("-inf"))
            mask = torch.triu(mask, diagonal=1)
            # 注册为模型的缓冲区
            self.register_buffer("mask", mask)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):

        # 获取批次大小和序列长度，[batch_size, seq_len, dim]
        bsz, seqlen, _ = q.shape

        # 计算查询（Q）、键（K）、值（V）,输入通过参数矩阵层，维度为 (B, T, n_embed) x (n_embed, n_embed) -> (B, T, n_embed)
        xq, xk, xv = self.wq(q), self.wk(k), self.wv(v)

        # 将 Q、K、V 拆分成多头，维度为 (B, T, n_head, C // n_head)，然后交换维度，变成 (B, n_head, T, C // n_head)
        # 因为在注意力计算中我们是取了后两个维度参与计算
        # 为什么要先按B*T*n_head*C//n_head展开再互换1、2维度而不是直接按注意力输入展开，是因为view的展开方式是直接把输入全部排开，
        # 然后按要求构造，可以发现只有上述操作能够实现我们将每个头对应部分取出来的目标
        xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # 注意力计算
        # 计算 QK^T / sqrt(d_k)，维度为 (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        scores = torch.matmul(xq, xk.transpose(2, 3)) / math.sqrt(self.head_dim)
        # 掩码自注意力必须有注意力掩码
        if self.is_causal:
            assert hasattr(self, 'mask')
            # 这里截取到序列长度，因为有些序列可能比 max_seq_len 短
            scores = scores + self.mask[:, :, :seqlen, :seqlen]
        # 计算 softmax，维度为 (B, nh, T, T)
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        # 做 Dropout
        scores = self.attn_dropout(scores)
        # V * Score，维度为(B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        output = torch.matmul(scores, xv)

        # 恢复时间维度并合并头。
        # 将多头的结果拼接起来, 先交换维度为 (B, T, n_head, C // n_head)，再拼接成 (B, T, n_head * C // n_head)
        # contiguous 函数用于重新开辟一块新内存存储，因为Pytorch设置先transpose再view会报错，
        # 因为view直接基于底层存储得到，然而transpose并不会改变底层存储，因此需要额外存储
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)

        # 最终投影回残差流。
        output = self.wo(output)
        output = self.resid_dropout(output)
        return output


class MLP(nn.Module):
    '''前馈神经网络'''

    def __init__(self, args):
        super().__init__()
        # 定义第一层线性变换，从输入维度到隐藏维度
        hidden_dim = 4 * args.n_embd  # 通常是4倍的嵌入维度
        self.w1 = nn.Linear(args.n_embd, hidden_dim, bias=False)
        # 定义第二层线性变换，从隐藏维度到输入维度
        self.w2 = nn.Linear(hidden_dim, args.n_embd, bias=False)
        # 定义dropout层，用于防止过拟合
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, x):
        # 前向传播函数
        # 首先，输入x通过第一层线性变换和RELU激活函数
        # 然后，结果通过第二层线性变换和dropout层
        return self.dropout(self.w2(F.relu(self.w1(x))))


class LayerNorm(nn.Module):
    ''' Layer Norm 层'''

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        # 线性矩阵做映射
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        # 在统计每个样本所有维度的值，求均值和方差
        mean = x.mean(-1, keepdim=True)  # mean: [bsz, max_len, 1]
        std = x.std(-1, keepdim=True)  # std: [bsz, max_len, 1]
        # 注意这里也在最后一个维度发生了广播
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class EncoderLayer(nn.Module):
    '''Encoder层'''

    def __init__(self, args):
        super().__init__()
        # 一个 Layer 中有两个 LayerNorm，分别在 Attention 之前和 MLP 之前
        self.attention_norm = LayerNorm(args.n_embd)
        # Encoder 不需要掩码，传入 is_causal=False
        self.attention = MultiHeadAttention(args, is_causal=False)
        self.ffn_norm = LayerNorm(args.n_embd)
        self.feed_forward = MLP(args)

    def forward(self, x):
        # Layer Norm
        norm_x = self.attention_norm(x)
        # 自注意力
        h = x + self.attention.forward(norm_x, norm_x, norm_x)
        # 经过前馈神经网络
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out


class Encoder(nn.Module):
    '''Encoder 块'''

    def __init__(self, args):
        super(Encoder, self).__init__()
        # 一个 Encoder 由 N 个 Encoder Layer 组成
        self.layers = nn.ModuleList([EncoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.n_embd)

    def forward(self, x):
        "分别通过 N 层 Encoder Layer"
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class DecoderLayer(nn.Module):
    '''解码层'''

    def __init__(self, args):
        super().__init__()
        # 一个 Layer 中有三个 LayerNorm，分别在 Mask Attention 之前、Self Attention 之前和 MLP 之前
        self.attention_norm_1 = LayerNorm(args.n_embd)
        # Decoder 的第一个部分是 Mask Attention，传入 is_causal=True
        self.mask_attention = MultiHeadAttention(args, is_causal=True)
        self.attention_norm_2 = LayerNorm(args.n_embd)
        # Decoder 的第二个部分是 类似于 Encoder 的 Attention，传入 is_causal=False
        self.attention = MultiHeadAttention(args, is_causal=False)
        self.ffn_norm = LayerNorm(args.n_embd)
        # 第三个部分是 MLP
        self.feed_forward = MLP(args)

    def forward(self, x, enc_out):
        # Layer Norm
        norm_x = self.attention_norm_1(x)
        # 掩码自注意力
        x = x + self.mask_attention.forward(norm_x, norm_x, norm_x)
        # 多头注意力
        norm_x = self.attention_norm_2(x)
        h = x + self.attention.forward(norm_x, enc_out, enc_out)
        # 经过前馈神经网络
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out


class Decoder(nn.Module):
    '''解码器'''

    def __init__(self, args):
        super(Decoder, self).__init__()
        # 一个 Decoder 由 N 个 Decoder Layer 组成
        self.layers = nn.ModuleList([DecoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.n_embd)

    def forward(self, x, enc_out):
        "Pass the input (and mask) through each layer in turn."
        for layer in self.layers:
            x = layer(x, enc_out)
        return self.norm(x)


class PositionalEncoding(nn.Module):
    '''位置编码模块'''

    def __init__(self, args):
        super(PositionalEncoding, self).__init__()
        # Dropout 层
        self.dropout = nn.Dropout(p=args.dropout)

        # block size 是序列的最大长度
        pe = torch.zeros(args.block_size, args.n_embd)
        position = torch.arange(0, args.block_size).unsqueeze(1)
        # 计算 theta
        div_term = torch.exp(
            torch.arange(0, args.n_embd, 2) * -(math.log(10000.0) / args.n_embd)
        )
        # 分别计算 sin、cos 结果
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # 将位置编码加到 Embedding 结果上
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)


class Transformer(nn.Module):
    '''整体模型'''

    def __init__(self, args):
        super().__init__()
        # 必须输入词表大小和 block size
        assert args.vocab_size is not None
        assert args.block_size is not None
        self.args = args
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(args.vocab_size, args.n_embd),
            wpe=PositionalEncoding(args),
            drop=nn.Dropout(args.dropout),
            encoder=Encoder(args),
            decoder=Decoder(args),
        ))
        # 最后的线性层，输入是 n_embd，输出是词表大小
        self.lm_head = nn.Linear(args.n_embd, args.vocab_size, bias=False)

        # 初始化所有的权重
        self.apply(self._init_weights)

        # 查看所有参数的数量
        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=False):
        '''统计所有参数的数量'''
        # non_embedding: 是否统计 embedding 的参数
        n_params = sum(p.numel() for p in self.parameters())
        # 如果不统计 embedding 的参数，就减去
        if non_embedding:
            n_params -= self.transformer.wte.weight.numel()
        return n_params

    def _init_weights(self, module):
        '''初始化权重'''
        # 线性层和 Embedding 层初始化为正态分布
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        '''前向计算函数'''
        # 输入为 idx，维度为 (batch size, sequence length)；targets 为目标序列，用于计算 loss
        device = idx.device
        b, t = idx.size()
        assert t <= self.args.block_size, f"不能计算该序列，该序列长度为 {t}, 最大序列长度只有 {self.args.block_size}"

        # 通过 self.transformer
        # 首先将输入 idx 通过 Embedding 层，得到维度为 (batch size, sequence length, n_embd)
        print("idx", idx.size())
        # 通过 Embedding 层
        tok_emb = self.transformer.wte(idx)
        print("tok_emb", tok_emb.size())
        # 然后通过位置编码
        pos_emb = self.transformer.wpe(tok_emb)
        # 再进行 Dropout
        x = self.transformer.drop(pos_emb)
        # 然后通过 Encoder
        print("x after wpe:", x.size())
        enc_out = self.transformer.encoder(x)
        print("enc_out:", enc_out.size())
        # 再通过 Decoder
        x = self.transformer.decoder(x, enc_out)
        print("x after decoder:", x.size())

        if targets is not None:
            # 训练阶段，如果我们给了 targets，就计算 loss
            # 先通过最后的 Linear 层，得到维度为 (batch size, sequence length, vocab size)
            logits = self.lm_head(x)
            # 再跟 targets 计算交叉熵
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # 推理阶段，我们只需要 logits，loss 为 None
            # 取 -1 是只取序列中的最后一个作为输出
            logits = self.lm_head(x[:, [-1], :])  # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss


import torch
import torch.nn.functional as F
import jieba
import pickle
import os
from collections import Counter
from transformer import Transformer, ModelArgs  # 导入你原有的代码


class ChineseTokenizer:
    """中文分词器"""

    def __init__(self):
        self.vocab = {}
        self.idx_to_token = {}
        self.vocab_size = 0

    def build_vocab(self, texts, min_freq=1):
        """从文本列表构建词汇表"""
        all_tokens = []
        for text in texts:
            # 使用jieba进行中文分词
            tokens = list(jieba.cut(text))
            all_tokens.extend(tokens)

        # 统计词频
        token_freq = Counter(all_tokens)

        # 添加特殊tokens
        special_tokens = ['<pad>', '<unk>', '<sos>', '<eos>']
        self.vocab = {token: idx for idx, token in enumerate(special_tokens)}

        # 添加高频词汇
        for token, freq in token_freq.items():
            if freq >= min_freq and token not in self.vocab:
                self.vocab[token] = len(self.vocab)

        self.idx_to_token = {idx: token for token, idx in self.vocab.items()}
        self.vocab_size = len(self.vocab)

        print(f"词汇表大小: {self.vocab_size}")
        return self.vocab_size

    def encode(self, text):
        """将文本编码为token ids"""
        tokens = list(jieba.cut(text))
        token_ids = []
        for token in tokens:
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            else:
                token_ids.append(self.vocab['<unk>'])  # 未知词
        return token_ids

    def decode(self, token_ids):
        """将token ids解码为文本"""
        tokens = []
        for idx in token_ids:
            if isinstance(idx, torch.Tensor):
                idx = idx.item()
            if idx in self.idx_to_token:
                token = self.idx_to_token[idx]
                # 过滤掉特殊符号
                if token not in ['<pad>', '<unk>', '<sos>', '<eos>']:
                    tokens.append(token)
        return ''.join(tokens)

    def save(self, path):
        """保存tokenizer"""
        with open(path, 'wb') as f:
            pickle.dump({
                'vocab': self.vocab,
                'idx_to_token': self.idx_to_token,
                'vocab_size': self.vocab_size
            }, f)

    def load(self, path):
        """加载tokenizer"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.vocab = data['vocab']
            self.idx_to_token = data['idx_to_token']
            self.vocab_size = data['vocab_size']


class ChineseTransformerWrapper:
    """中文Transformer包装器"""

    def __init__(self, model_args=None):
        # 示例中文训练数据
        self.sample_texts = [
            "今天天气很好，我们去公园散步吧。",
            "机器学习是人工智能的重要分支。",
            "中国有着悠久的历史和灿烂的文化。",
            "科技发展改变了我们的生活方式。",
            "学习新知识是一件有趣的事情。",
            "春天来了，花儿都开了。",
            "我喜欢读书和写作。",
            "友谊是人生中最珍贵的财富。",
            "人工智能正在改变世界。",
            "深度学习需要大量的数据。",
            "自然语言处理是一个复杂的领域。",
            "我们应该保护环境。",
            "教育是国家发展的基础。",
            "科学技术是第一生产力。"
        ]

        # 初始化tokenizer
        self.tokenizer = ChineseTokenizer()
        self.tokenizer_path = "chinese_tokenizer.pkl"

        # 构建词汇表
        self._build_or_load_tokenizer()

        # 创建模型配置
        if model_args is None:
            model_args = ModelArgs()

        # 更新词汇表大小
        model_args.vocab_size = self.tokenizer.vocab_size

        # 创建模型
        self.model = Transformer(model_args)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def _build_or_load_tokenizer(self):
        """构建或加载tokenizer"""
        if os.path.exists(self.tokenizer_path):
            print("加载已有的tokenizer...")
            self.tokenizer.load(self.tokenizer_path)
        else:
            print("构建新的tokenizer...")
            self.tokenizer.build_vocab(self.sample_texts, min_freq=1)
            self.tokenizer.save(self.tokenizer_path)

    def generate_text(self, prompt, max_new_tokens=20, temperature=0.8, top_k=50):
        """生成文本"""
        self.model.eval()

        print(f"\n输入文本: {prompt}")

        # 编码输入
        input_tokens = self.tokenizer.encode(prompt)
        print(f"编码后的token ids: {input_tokens}")

        if not input_tokens:
            print("警告: 输入文本编码后为空")
            return prompt

        # 转换为tensor
        input_tensor = torch.tensor(input_tokens, dtype=torch.long, device=self.device).unsqueeze(0)

        generated_tokens = input_tensor.clone()

        with torch.no_grad():
            for step in range(max_new_tokens):
                # 获取模型输出
                try:
                    logits, _ = self.model(generated_tokens)

                    # 只取最后一个位置的logits
                    logits = logits[:, -1, :] / temperature

                    # Top-k采样
                    if top_k is not None:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = -float('inf')

                    # 采样下一个token
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                    # 添加到生成序列
                    generated_tokens = torch.cat([generated_tokens, next_token], dim=1)

                    # 检查是否生成了结束符
                    if next_token.item() == self.tokenizer.vocab.get('<eos>', -1):
                        break

                    # 防止序列过长
                    if generated_tokens.size(1) >= self.model.args.block_size:
                        break

                except Exception as e:
                    print(f"生成过程中出错: {e}")
                    break

        # 解码完整生成的文本
        generated_text = self.tokenizer.decode(generated_tokens[0].tolist())
        print(f"生成的完整文本: {generated_text}")

        return generated_text

    def test_model_output(self, text):
        """测试模型的原始输出"""
        print(f"\n=== 测试模型原始输出 ===")
        print(f"输入文本: {text}")

        # 编码
        input_tokens = self.tokenizer.encode(text)
        print(f"编码后的tokens: {input_tokens}")

        if not input_tokens:
            print("输入为空，无法测试")
            return

        # 转换为tensor
        input_tensor = torch.tensor(input_tokens, dtype=torch.long, device=self.device).unsqueeze(0)

        self.model.eval()
        with torch.no_grad():
            # 获取模型输出
            logits, _ = self.model(input_tensor)
            print(f"输出logits形状: {logits.shape}")

            # 获取最可能的下一个词
            if logits.size(1) > 0:
                next_token_logits = logits[0, -1, :]
                next_token_id = torch.argmax(next_token_logits).item()
                next_token = self.tokenizer.idx_to_token.get(next_token_id, '<unk>')
                print(f"最可能的下一个词: '{next_token}' (id: {next_token_id})")
                print(f"该词的概率: {F.softmax(next_token_logits, dim=-1)[next_token_id].item():.4f}")

                # 显示top 5 最可能的词
                top_probs, top_indices = torch.topk(F.softmax(next_token_logits, dim=-1), 5)
                print("Top 5 最可能的词:")
                for i, (prob, idx) in enumerate(zip(top_probs, top_indices)):
                    token = self.tokenizer.idx_to_token.get(idx.item(), '<unk>')
                    print(f"  {i + 1}. '{token}' (概率: {prob.item():.4f})")


def main():
    """主函数"""
    print("初始化中文Transformer...")

    # 创建包装器
    wrapper = ChineseTransformerWrapper()

    print(f"模型设备: {wrapper.device}")
    print(f"词汇表大小: {wrapper.tokenizer.vocab_size}")

    # 测试用例
    test_cases = [
        "今天我会发大财"
    ]

    print("\n" + "=" * 60)
    print("开始测试中文文本处理")
    print("=" * 60)

    for prompt in test_cases:
        print(f"\n{'=' * 40}")

        # 测试模型原始输出
        wrapper.test_model_output(prompt)

        # 生成文本
        generated = wrapper.generate_text(
            prompt,
            max_new_tokens=15,
            temperature=0.8,
            top_k=30
        )

        print(f"最终结果: {prompt} -> {generated}")
        print(f"{'=' * 40}")


if __name__ == "__main__":
    # 首先安装依赖
    try:
        import jieba
    except ImportError:
        print("请先安装jieba: pip install jieba")
        exit(1)

    main()
```
