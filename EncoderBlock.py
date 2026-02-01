import math
import pandas as pd
import torch
from torch import nn
from d2l import torch as d2l
from AddNorm import AddNorm
from MultiHeadAttention import MultiHeadAttention
from PositionWiseFFN import PositionWiseFFN


#@save：d2l教程标记，表明该类需要保存到工具库供后续调用（如堆叠成完整编码器）
class EncoderBlock(nn.Module):
    """Transformer编码器块"""  # 原有类注释：精准标注类的核心定位
    """
    【补充注释】Transformer编码器单个块（Encoder Block）
    核心结构：多头自注意力 + 基于位置的前馈网络 + 两层AddNorm（残差+层归一化）
    核心流程：输入 → 自注意力 → AddNorm → 前馈网络 → AddNorm → 输出
    核心作用：捕捉输入序列的自依赖关系，同时通过前馈网络增强特征表达
    """
    # 定义类的初始化方法：
    # - key_size/query_size/value_size：注意力机制中K/Q/V的维度
    # - num_hiddens：隐藏层总维度（需能被num_heads整除，每个注意力头维度=num_hiddens/num_heads）
    # - norm_shape：层归一化的维度（AddNorm的参数，需匹配输入最后几维）
    # - ffn_num_input：前馈网络的输入维度（等于num_hiddens）
    # - ffn_num_hiddens：前馈网络的隐藏层维度（通常大于num_hiddens）
    # - num_heads：多头注意力的头数（并行计算多个子空间的注意力）
    # - dropout：所有Dropout层的概率（防止过拟合）
    # - use_bias：线性层是否使用偏置（默认False，Transformer原始论文无偏置）
    # - **kwargs：传递给父类nn.Module的额外参数（兼容基类接口）
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 norm_shape, ffn_num_input, ffn_num_hiddens, num_heads,
                 dropout, use_bias=False, **kwargs):
        # 调用父类nn.Module的初始化方法，必须执行以保证Module正常初始化
        super(EncoderBlock, self).__init__(**kwargs)
        # 实例化多头自注意力层：
        # 输入K/Q/V维度均为num_hiddens，输出维度num_hiddens，带dropout和可选偏置
        self.attention = MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout, use_bias)
        # 实例化第一个AddNorm层：适配自注意力的输出（残差连接+层归一化）
        self.addnorm1 = AddNorm(norm_shape, dropout)
        # 实例化基于位置的前馈网络：
        # 输入维度ffn_num_input → 隐藏层ffn_num_hiddens → 输出维度num_hiddens
        self.ffn = PositionWiseFFN(
            ffn_num_input, ffn_num_hiddens, num_hiddens)
        # 实例化第二个AddNorm层：适配前馈网络的输出（残差连接+层归一化）
        self.addnorm2 = AddNorm(norm_shape, dropout)

    # 定义前向传播方法：
    # - X：编码器块输入，形状=(batch_size, seq_len, num_hiddens)（批次大小，序列长度，隐藏层维度）
    # - valid_lens：有效长度张量，形状=(batch_size,)或(batch_size, seq_len)，用于掩码padding部分
    def forward(self, X, valid_lens):
        """
        【补充注释】编码器块前向传播核心逻辑：
        1. 自注意力计算：X作为Q/K/V，valid_lens掩码无效位置，输出注意力特征
        2. 第一个AddNorm：X（残差） + 自注意力输出 → 层归一化
        3. 前馈网络：对每个位置独立做非线性变换，输出特征
        4. 第二个AddNorm：Y（残差） + 前馈网络输出 → 层归一化，返回最终结果
        """
        # 第一步：自注意力 + 第一个AddNorm
        # self.attention(X, X, X, valid_lens)：自注意力计算（Q=K=V=X），valid_lens掩码padding
        # self.addnorm1(X, ...)：残差连接（X + 自注意力输出）+ 层归一化，得到Y
        Y = self.addnorm1(X, self.attention(X, X, X, valid_lens))
        # 第二步：前馈网络 + 第二个AddNorm
        # self.ffn(Y)：前馈网络对Y做位置独立的非线性变换
        # self.addnorm2(Y, ...)：残差连接（Y + 前馈网络输出）+ 层归一化，返回最终输出
        return self.addnorm2(Y, self.ffn(Y))

# 构造编码器块测试输入X：全1张量，形状=(2, 100, 24)
# - 2：批次大小（batch_size）
# - 100：序列长度（seq_len）
# - 24：隐藏层维度（num_hiddens）
X = torch.ones((2, 100, 24))
# 构造有效长度张量valid_lens：形状=(2,)，表示第一个样本前3个位置有效，第二个样本前2个位置有效
# 作用：在自注意力计算中掩码掉超出有效长度的padding位置，避免无效信息干扰
valid_lens = torch.tensor([3, 2])
# 实例化编码器块：
# 参数说明：
# key_size=24, query_size=24, value_size=24 → K/Q/V维度均为24
# num_hiddens=24 → 隐藏层维度24
# norm_shape=[100, 24] → 层归一化维度（序列长度100 + 隐藏层24）
# ffn_num_input=24 → 前馈网络输入维度24
# ffn_num_hiddens=48 → 前馈网络隐藏层维度48
# num_heads=8 → 多头注意力头数8
# dropout=0.5 → Dropout概率50%
encoder_blk = EncoderBlock(24, 24, 24, 24, [100, 24], 24, 48, 8, 0.5)
# 切换到评估模式：关闭Dropout层的随机失活（测试/推理时使用，保证结果稳定）
encoder_blk.eval()
# 执行前向传播并打印输出形状：
# 输入X=(2,100,24)，有效长度valid_lens=[3,2]，预期输出形状与输入一致→torch.Size([2, 100, 24])
print(encoder_blk(X, valid_lens).shape)