import torch
from torch import nn
from d2l import torch as d2l

from AddNorm import AddNorm
from EncoderBlock import encoder_blk, valid_lens
from MultiHeadAttention import MultiHeadAttention
from PositionWiseFFN import PositionWiseFFN


class DecoderBlock(nn.Module):
    """解码器中第i个块"""  # 原有类注释：标注类的核心定位
    """
    【补充注释】Transformer解码器单个块（Decoder Block）
    核心结构：自注意力（带掩码） + 编码器-解码器注意力 + 前馈网络 + 三层AddNorm
    核心特点：
    1. 自注意力：关注输出序列内部的依赖（训练/预测阶段处理逻辑不同）
    2. 编码器-解码器注意力：关注编码器输出与解码器当前输出的依赖
    3. 残差连接+层归一化：稳定训练，缓解梯度消失
    """

    # 定义类的初始化方法：
    # - key_size/query_size/value_size：注意力机制K/Q/V的维度
    # - num_hiddens：隐藏层总维度（需能被num_heads整除）
    # - norm_shape：层归一化的维度（AddNorm的参数）
    # - ffn_num_input/ffn_num_hiddens：前馈网络输入/隐藏层维度
    # - num_heads：多头注意力的头数
    # - dropout：所有Dropout层的概率
    # - i：解码器块的索引（用于管理state状态）
    # - **kwargs：传递给父类nn.Module的额外参数
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 norm_shape, ffn_num_input, ffn_num_hiddens, num_heads,
                 dropout, i, **kwargs):
        # 调用父类nn.Module的初始化方法，兼容基类接口
        super(DecoderBlock, self).__init__(**kwargs)
        # 保存解码器块的索引i（用于定位state中的当前块状态）
        self.i = i
        # 实例化第一个多头注意力层（自注意力）：处理解码器输入序列内部的依赖
        self.attention1 = MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout)
        # 实例化第一个AddNorm层（残差连接+层归一化）：适配自注意力的输出
        self.addnorm1 = AddNorm(norm_shape, dropout)
        # 实例化第二个多头注意力层（编码器-解码器注意力）：关联编码器输出与解码器输入
        self.attention2 = MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout)
        # 实例化第二个AddNorm层：适配编码器-解码器注意力的输出
        self.addnorm2 = AddNorm(norm_shape, dropout)
        # 实例化基于位置的前馈网络：对每个位置做独立的非线性变换
        self.ffn = PositionWiseFFN(ffn_num_input, ffn_num_hiddens,
                                   num_hiddens)
        # 实例化第三个AddNorm层：适配前馈网络的输出
        self.addnorm3 = AddNorm(norm_shape, dropout)

    # 定义前向传播方法：
    # - X：解码器当前输入，形状=(batch_size, num_steps, num_hiddens)
    # - state：解码器状态，包含[编码器输出, 编码器有效长度, 解码器块状态列表]
    def forward(self, X, state):
        """
        【补充注释】解码器块前向传播核心逻辑：
        1. 状态解析：提取编码器输出、编码器有效长度、解码器块状态
        2. 自注意力处理：带掩码的自注意力 + AddNorm
        3. 编码器-解码器注意力：关联编码器输出 + AddNorm
        4. 前馈网络：位置独立变换 + AddNorm
        5. 返回输出和更新后的状态
        """
        # 解析state状态：
        # - enc_outputs：编码器最终输出，形状=(batch_size, enc_num_steps, num_hiddens)
        # - enc_valid_lens：编码器有效长度，用于掩码padding部分
        enc_outputs, enc_valid_lens = state[0], state[1]

        # 训练阶段，输出序列的所有词元都在同一时间处理，
        # 因此state[2][self.i]初始化为None。
        # 预测阶段，输出序列是通过词元一个接着一个解码的，
        # 因此state[2][self.i]包含着直到当前时间步第i个块解码的输出表示
        """
        【补充注释】解码器状态管理（处理自注意力的键值对）：
        - 训练阶段：一次性输入所有输出序列，key_values=当前输入X
        - 预测阶段：逐词解码，key_values=历史输出+当前输入（拼接）
        """
        # 判断当前块的状态是否为空（训练阶段初始为None）
        if state[2][self.i] is None:
            # 训练阶段：键值对=当前输入X（所有词元同时处理）
            key_values = X
        else:
            # 预测阶段：键值对=历史状态+当前输入（拼接，axis=1为序列长度维度）
            key_values = torch.cat((state[2][self.i], X), axis=1)
        # 更新当前块的状态：保存拼接后的键值对（供下一时间步使用）
        state[2][self.i] = key_values

        # 判断是否为训练模式（self.training由model.train()/eval()控制）
        if self.training:
            # 获取输入X的形状：batch_size=批次大小，num_steps=解码器序列长度
            batch_size, num_steps, _ = X.shape
            # dec_valid_lens的开头:(batch_size,num_steps),
            # 其中每一行是[1,2,...,num_steps]
            """
            【补充注释】解码器有效长度（自注意力掩码）：
            生成形状=(batch_size, num_steps)的矩阵，每行是[1,2,...,num_steps]
            作用：保证解码第t个词时，只能关注前t个词（防止信息泄露）
            """
            dec_valid_lens = torch.arange(
                1, num_steps + 1, device=X.device).repeat(batch_size, 1)
        else:
            # 预测阶段：逐词解码，无需提前生成有效长度（动态掩码）
            dec_valid_lens = None

        # 自注意力
        """
        【补充注释】自注意力计算：
        - Query：当前输入X
        - Key/Value：key_values（训练=X，预测=历史+当前）
        - dec_valid_lens：掩码，保证只能关注已解码的词元
        """
        X2 = self.attention1(X, key_values, key_values, dec_valid_lens)
        # 第一个AddNorm：残差连接（X + 自注意力输出X2）+ 层归一化
        Y = self.addnorm1(X, X2)

        # 编码器－解码器注意力。
        # enc_outputs的开头:(batch_size,num_steps,num_hiddens)
        """
        【补充注释】编码器-解码器注意力计算：
        - Query：自注意力输出Y（解码器侧）
        - Key/Value：编码器输出enc_outputs（编码器侧）
        - enc_valid_lens：掩码编码器的padding部分
        作用：让解码器关注编码器输出的有效部分
        """
        Y2 = self.attention2(Y, enc_outputs, enc_outputs, enc_valid_lens)
        # 第二个AddNorm：残差连接（Y + 编码器-解码器注意力输出Y2）+ 层归一化
        Z = self.addnorm2(Y, Y2)

        # 前馈网络+第三个AddNorm：残差连接（Z + 前馈网络输出）+ 层归一化
        # 返回最终输出和更新后的state（供下一个解码器块/时间步使用）
        return self.addnorm3(Z, self.ffn(Z)), state


# 实例化解码器块：
# 参数说明：
# key_size=24, query_size=24, value_size=24 → 注意力K/Q/V维度24
# num_hiddens=24 → 隐藏层总维度24
# norm_shape=[100,24] → 层归一化维度（序列长度100，隐藏层24）
# ffn_num_input=24 → 前馈网络输入维度24
# ffn_num_hiddens=48 → 前馈网络隐藏层维度48
# num_heads=8 → 多头注意力头数8
# dropout=0.5 → Dropout概率50%
# i=0 → 解码器块索引0
decoder_blk = DecoderBlock(24, 24, 24, 24, [100, 24], 24, 48, 8, 0.5, 0)
# 切换到评估模式：关闭Dropout，用于测试/预测（保证结果稳定）
decoder_blk.eval()
# 构造解码器输入X：全1张量，形状=(2, 100, 24) → 批次2，序列长度100，隐藏层24
X = torch.ones((2, 100, 24))
# 构造解码器状态state：
# - state[0]：编码器块输出（假设encoder_blk已定义，输入X和valid_lens）
# - state[1]：编码器有效长度valid_lens（需提前定义）
# - state[2]：解码器块状态列表，初始为[None]（对应索引0的块）
state = [encoder_blk(X, valid_lens), valid_lens, [None]]
# 执行前向传播，取输出的第0个元素（解码器块输出）并查看形状：
# 预期输出形状：torch.Size([2, 100, 24])（与输入X形状一致）
decoder_blk(X, state)[0].shape