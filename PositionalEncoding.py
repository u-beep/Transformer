import math
import torch
from torch import nn
from d2l import torch as d2l

# ===================== 第一步：测试d2l内置的MultiHeadAttention =====================
# 定义参数
num_hiddens, num_heads = 100, 5
# 创建多头注意力实例（使用d2l内置的MultiHeadAttention）
attention = d2l.MultiHeadAttention(num_hiddens, num_hiddens, num_hiddens,
                                   num_hiddens, num_heads, 0.5)
# 切换到评估模式
attention.eval()

# 构造测试数据
batch_size, num_queries, valid_lens = 2, 4, torch.tensor([3, 2])
X = torch.ones((batch_size, num_queries, num_hiddens))
# 执行前向传播并打印输出形状
output_shape = attention(X, X, X, valid_lens).shape
print("多头注意力输出形状:", output_shape)  # 预期：torch.Size([2, 4, 100])

# ===================== 第二步：定义位置编码类 =====================
# @save
class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)
        # 创建一个足够长的位置编码矩阵P
        self.P = torch.zeros((1, max_len, num_hiddens))
        # 计算位置编码的核心公式
        X = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1) / torch.pow(
            10000, torch.arange(0, num_hiddens, 2, dtype=torch.float32) / num_hiddens
        )
        # 偶数位置用正弦，奇数位置用余弦
        self.P[:, :, 0::2] = torch.sin(X)
        self.P[:, :, 1::2] = torch.cos(X)

    def forward(self, X):
        # 将位置编码加到输入特征上（匹配输入的序列长度）
        X = X + self.P[:, :X.shape[1], :].to(X.device)
        return self.dropout(X)

# ===================== 第三步：位置编码可视化演示 =====================
# 定义可视化参数
encoding_dim, num_steps = 32, 60
# 创建位置编码实例
pos_encoding = PositionalEncoding(encoding_dim, 0)
pos_encoding.eval()  # 评估模式，关闭dropout

# 构造输入并获取位置编码结果
X = pos_encoding(torch.zeros((1, num_steps, encoding_dim)))
P = pos_encoding.P[:, :X.shape[1], :]

# 可视化位置编码的几个列（维度）随位置的变化
d2l.plot(
    torch.arange(num_steps),
    P[0, :, 6:10].T,
    xlabel='Row (position)',
    figsize=(6, 2.5),
    legend=["Col %d" % d for d in torch.arange(6, 10)]
)

# 打印0-7的二进制（辅助理解位置编码的二进制规律）
for i in range(8):
    print(f'{i}的二进制是：{i:>03b}')

# 可视化位置编码的热力图
P_heatmap = P[0, :, :].unsqueeze(0).unsqueeze(0)  # 调整形状适配heatmap
d2l.show_heatmaps(
    P_heatmap,
    xlabel='Column (encoding dimension)',
    ylabel='Row (position)',
    figsize=(3.5, 4),
    cmap='Blues'
)

# 保持绘图窗口显示
d2l.plt.show()