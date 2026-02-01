import math
import torch
from torch import nn
from d2l import torch as d2l

from DecoderBlock import DecoderBlock  # 导入自定义的Transformer解码器块


class TransformerDecoder(d2l.AttentionDecoder):
    """
    Transformer解码器类（继承自d2l.AttentionDecoder）
    核心功能：实现Transformer架构的解码器，包含词嵌入、位置编码、多层解码器块、输出线性层
    继承说明：d2l.AttentionDecoder是带注意力机制的解码器基类，定义了init_state/forward/attention_weights接口
    """

    def __init__(self, vocab_size, key_size, query_size, value_size,
                 num_hiddens, norm_shape, ffn_num_input, ffn_num_hiddens,
                 num_heads, num_layers, dropout, **kwargs):
        """
        初始化Transformer解码器
        参数说明：
        - vocab_size: 目标语言词汇表大小（用于词嵌入层）
        - key_size: 注意力机制中Key的维度
        - query_size: 注意力机制中Query的维度
        - value_size: 注意力机制中Value的维度
        - num_hiddens: 隐藏层维度（词嵌入/位置编码/解码器块的核心维度）
        - norm_shape: 层归一化的形状（通常为[num_hiddens]）
        - ffn_num_input: 前馈网络的输入维度（等于num_hiddens）
        - ffn_num_hiddens: 前馈网络的隐藏层维度
        - num_heads: 多头注意力的头数
        - num_layers: 解码器块的堆叠层数（如2/6/12层）
        - dropout: Dropout概率（防止过拟合）
        - **kwargs: 父类初始化的额外参数
        """
        # 调用父类（d2l.AttentionDecoder）的初始化方法
        super(TransformerDecoder, self).__init__(**kwargs)

        # 核心属性保存
        self.num_hiddens = num_hiddens  # 隐藏层维度
        self.num_layers = num_layers  # 解码器块层数

        # 1. 词嵌入层：将目标语言的词索引转换为稠密向量（维度：vocab_size → num_hiddens）
        self.embedding = nn.Embedding(vocab_size, num_hiddens)

        # 2. 位置编码层：为序列添加位置信息（解决Transformer无顺序感知的问题）
        self.pos_encoding = d2l.PositionalEncoding(num_hiddens, dropout)

        # 3. 堆叠多个解码器块（Sequential容器管理）
        self.blks = nn.Sequential()
        for i in range(num_layers):
            # 为每个解码器块命名（block0/block1/...），便于后续调试
            self.blks.add_module(
                "block" + str(i),
                # 初始化单个解码器块
                DecoderBlock(
                    key_size, query_size, value_size, num_hiddens,
                    norm_shape, ffn_num_input, ffn_num_hiddens,
                    num_heads, dropout, i  # i为块的索引，用于区分不同层的注意力权重
                )
            )

        # 4. 输出线性层：将解码器的隐藏层输出映射到词汇表大小（用于预测下一个词）
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs, enc_valid_lens, *args):
        """
        初始化解码器状态（必须实现父类AttentionDecoder的接口）
        作用：为解码器提供初始状态，包含编码器输出、编码器有效长度、各层解码器的缓存状态
        参数说明：
        - enc_outputs: 编码器的输出（形状：[batch_size, seq_len, num_hiddens]）
        - enc_valid_lens: 编码器的有效长度（用于注意力掩码，忽略padding部分）
        - *args: 额外参数（兼容父类接口）
        返回值：
        - 状态列表：[编码器输出, 编码器有效长度, 各层解码器的缓存状态（初始为None）]
        """
        return [enc_outputs, enc_valid_lens, [None] * self.num_layers]

    def forward(self, X, state):
        """
        解码器前向传播（必须实现父类AttentionDecoder的接口）
        核心流程：词嵌入→位置编码→逐层通过解码器块→输出线性层
        参数说明：
        - X: 解码器输入序列（形状：[batch_size, target_seq_len]，为词索引）
        - state: 解码器初始状态（由init_state生成）
        返回值：
        - out: 解码器输出（形状：[batch_size, target_seq_len, vocab_size]）
        - state: 更新后的解码器状态（包含注意力权重等）
        """
        # 1. 词嵌入 + 位置编码（乘以sqrt(num_hiddens)是为了平衡嵌入和位置编码的幅值）
        X = self.pos_encoding(self.embedding(X) * math.sqrt(self.num_hiddens))

        # 初始化注意力权重存储容器：
        # - 维度1：2（分别存储「解码器自注意力权重」和「编码器-解码器交互注意力权重」）
        # - 维度2：num_layers（每层解码器块的注意力权重）
        self._attention_weights = [[None] * len(self.blks) for _ in range(2)]

        # 2. 逐层通过解码器块
        for i, blk in enumerate(self.blks):
            # 单个解码器块前向传播：输入X + 状态 → 输出X + 更新后的状态
            X, state = blk(X, state)

            # 保存当前层的注意力权重（用于后续可视化）
            # 2.1 保存解码器自注意力权重（attention1是解码器块内的自注意力层）
            self._attention_weights[0][i] = blk.attention1.attention.attention_weights
            # 2.2 保存编码器-解码器交互注意力权重（attention2是交互注意力层）
            self._attention_weights[1][i] = blk.attention2.attention.attention_weights

        # 3. 输出线性层：将隐藏层输出映射到词汇表空间，用于预测下一个词
        out = self.dense(X)

        return out, state

    @property
    def attention_weights(self):
        """
        注意力权重属性（必须实现父类AttentionDecoder的接口）
        作用：对外暴露注意力权重，方便后续可视化（如热力图绘制）
        返回值：
        - 二维列表：[[各层自注意力权重], [各层交互注意力权重]]
        """
        return self._attention_weights