### 为什么前馈神经网络，只有第一层有relu？
![image](https://github.com/user-attachments/assets/d5b1a7fb-58d6-46bf-801a-a0ba05263524)
```
class MLP(nn.Module):
    '''前馈神经网络'''
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        # 定义第一层线性变换，从输入维度到隐藏维度
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        # 定义第二层线性变换，从隐藏维度到输入维度
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        # 定义dropout层，用于防止过拟合
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 前向传播函数
        # 首先，输入x通过第一层线性变换和RELU激活函数
        # 然后，结果乘以输入x通过第三层线性变换的结果
        # 最后，通过第二层线性变换和dropout层
        return self.dropout(self.w2(F.relu(self.w1(x))))
    
```

### 归一化：批归一化（Batch Norm）和层归一化（Layer Norm）
其中批归一化就是夸维度的进行归一化。比如说针对512维里面特定的一个维度。对每一个batch，里面的每一样本。所有的样本的同样的位置进行归一化。
![image](https://github.com/user-attachments/assets/fe60d753-667c-47cd-9b12-bf0dbaf0ccca)

层归一化就是针对一个512维的向量进行归一化。
![image](https://github.com/user-attachments/assets/ea972575-ac3e-4fb3-ac2b-3a87baf9238c)

### 代码中的细节
![image](https://github.com/user-attachments/assets/2e1b7f7b-058a-43c0-9b5b-cc469881f42b)
![Uploading image.png…]()
