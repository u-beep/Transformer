# 导入math模块（本代码暂未直接使用，为Transformer相关公式计算的通用依赖）
import math
# 导入PyTorch核心库，用于张量操作、神经网络构建和设备管理
import torch
# 从PyTorch中导入神经网络模块，用于定义层和模型（如nn.Dropout、nn.Module）
from torch import nn
# 从d2l库导入torch相关工具，包含绘图、可视化等功能（d2l.plot/d2l.show_heatmaps）
from d2l import torch as d2l

# 从自定义模块MultiHeadAttention导入MultiHeadAttention类（8参数版本的多头注意力）
from MultiHeadAttention import MultiHeadAttention

# ===================== 第一步：测试d2l内置的MultiHeadAttention =====================
# 【补充注释】测试多头注意力的输出形状，验证维度是否符合预期
# 定义测试超参数：隐藏层总维度100，注意力头数5（每个头处理20维）
num_hiddens, num_heads = 100, 5
# 创建多头注意力实例（使用自定义的MultiHeadAttention类）：
# 参数依次为key_size, query_size, value_size, num_hiddens, num_heads, dropout
attention = MultiHeadAttention(num_hiddens, num_hiddens, num_hiddens,
                                   num_hiddens, num_heads, 0.5)
# 切换到评估模式：关闭dropout层的随机失活，避免测试结果受随机因素影响
attention.eval()

# 构造测试数据：批次大小2，查询序列长度4，有效长度张量[3,2]（第一个样本前3个有效，第二个前2个有效）
batch_size, num_queries, valid_lens = 2, 4, torch.tensor([3, 2])
# 构造输入张量X：全1张量，形状=(2, 4, 100) → (batch_size, num_queries, num_hiddens)，仅用于测试形状
X = torch.ones((batch_size, num_queries, num_hiddens))
# 执行前向传播：输入查询X、键X、值X、有效长度valid_lens，获取输出并提取形状
output_shape = attention(X, X, X, valid_lens).shape
# 打印多头注意力输出形状：预期为torch.Size([2, 4, 100])，验证输入输出维度一致性
print("多头注意力输出形状:", output_shape)  # 预期：torch.Size([2, 4, 100])

# ===================== 第二步：定义位置编码类 =====================
# @save：d2l教程标记，表明该类需要保存到工具库供后续调用
class PositionalEncoding(nn.Module):
    """位置编码"""  # 原有类注释：标注类的核心功能
    """
    【补充注释】Transformer位置编码类（解决Transformer无顺序感知的问题）
    核心原理：通过正弦/余弦函数为每个位置生成唯一的编码，加到词嵌入上
    核心公式：
    - 偶数位置：PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    - 奇数位置：PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    其中pos为位置，i为维度索引，d_model为隐藏层维度
    """
    # 定义类的初始化方法：
    # - num_hiddens：隐藏层维度（位置编码的维度）
    # - dropout：Dropout概率（防止位置编码过拟合）
    # - max_len：最大序列长度（预先生成足够长的位置编码矩阵）
    def __init__(self, num_hiddens, dropout, max_len=1000):
        # 调用父类nn.Module的初始化方法，兼容基类接口
        super(PositionalEncoding, self).__init__()
        # 定义Dropout层：对位置编码+词嵌入的结果做随机失活，增强泛化性
        self.dropout = nn.Dropout(dropout)
        # 创建位置编码矩阵P：形状=(1, max_len, num_hiddens)，1表示批次维度共享
        self.P = torch.zeros((1, max_len, num_hiddens))
        # 计算位置编码的核心公式：
        # 1. X = pos / 10000^(2i/d_model) → pos为位置（0~max_len-1），i为维度索引（偶数）
        # 2. torch.arange(max_len).reshape(-1,1)：位置张量，形状=(max_len, 1)
        # 3. torch.pow(10000, ...)：缩放因子，随维度增大指数衰减
        X = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1) / torch.pow(
            10000, torch.arange(0, num_hiddens, 2, dtype=torch.float32) / num_hiddens
        )
        # 偶数位置（步长2，从0开始）赋值为正弦函数值：P[:, :, 0::2] → 所有批次、所有位置、偶数维度
        self.P[:, :, 0::2] = torch.sin(X)
        # 奇数位置（步长2，从1开始）赋值为余弦函数值：P[:, :, 1::2] → 所有批次、所有位置、奇数维度
        self.P[:, :, 1::2] = torch.cos(X)

    # 定义前向传播方法：接收输入张量X（词嵌入结果，形状=(batch_size, seq_len, num_hiddens)）
    def forward(self, X):
        """
        【补充注释】前向传播逻辑：
        1. 将位置编码矩阵P截取到输入序列长度（X.shape[1]），匹配输入维度
        2. 位置编码加到词嵌入上（X + P），保留语义+位置信息
        3. 经过Dropout后返回，增强泛化性
        """
        # 将位置编码加到输入特征上：
        # - self.P[:, :X.shape[1], :]：截取到输入的序列长度（避免超出）
        # - .to(X.device)：将P移到输入X的设备（GPU/CPU），保证设备一致
        X = X + self.P[:, :X.shape[1], :].to(X.device)
        # 返回Dropout后的结果（位置编码+词嵌入）
        return self.dropout(X)

# ===================== 第三步：位置编码可视化演示 =====================
# 定义可视化参数：编码维度32，序列长度60（展示0~59位置的编码）
encoding_dim, num_steps = 32, 60
# 创建位置编码实例：维度32，dropout=0（可视化时关闭失活，展示原始编码）
pos_encoding = PositionalEncoding(encoding_dim, 0)
pos_encoding.eval()  # 评估模式，关闭dropout（即使dropout=0，仍为通用规范）

# 构造输入并获取位置编码结果：
# - 输入：全0张量，形状=(1, num_steps, encoding_dim)（仅用于触发位置编码计算）
# - 输出：位置编码结果（全0+位置编码）
X = pos_encoding(torch.zeros((1, num_steps, encoding_dim)))
# 提取位置编码矩阵P：截取到序列长度num_steps，形状=(1, 60, 32)
P = pos_encoding.P[:, :X.shape[1], :]

# 可视化位置编码的几个列（维度）随位置的变化：
# - x轴：位置（0~59），y轴：编码值（正弦/余弦）
# - 展示第6~9列（维度）的变化曲线，验证不同维度的周期差异
d2l.plot(
    torch.arange(num_steps),  # x轴数据：位置0~59
    P[0, :, 6:10].T,         # y轴数据：第6~9列的编码值（转置后适配plot）
    xlabel='Row (position)', # x轴标签：位置
    figsize=(6, 2.5),        # 绘图尺寸：宽6，高2.5
    legend=["Col %d" % d for d in torch.arange(6, 10)]  # 图例：展示的列索引
)

# 打印0-7的二进制（辅助理解位置编码的二进制规律）：
# 位置编码的不同维度对应不同频率，类似二进制的不同位，可表达位置的唯一性
for i in range(8):
    # 格式化输出：i的二进制，宽度3位，补0（如0→000，1→001，7→111）
    print(f'{i}的二进制是：{i:>03b}')

# 可视化位置编码的热力图：
# - P[0, :, :]：去掉批次维度，形状=(60, 32)
# - unsqueeze(0).unsqueeze(0)：添加批次和头数维度，形状=(1,1,60,32)，适配d2l.show_heatmaps输入格式
P_heatmap = P[0, :, :].unsqueeze(0).unsqueeze(0)
# 绘制热力图：展示位置（行）×维度（列）的编码值分布
d2l.show_heatmaps(
    P_heatmap,                              # 热力图数据：(1,1,60,32)
    xlabel='Column (encoding dimension)',   # x轴标签：编码维度
    ylabel='Row (position)',                # y轴标签：位置
    figsize=(3.5, 4),                       # 绘图尺寸：宽3.5，高4
    cmap='Blues'                            # 配色方案：蓝色系（值越大颜色越深）
)

# 保持绘图窗口显示：防止程序结束后窗口自动关闭，便于查看可视化结果
d2l.plt.show()