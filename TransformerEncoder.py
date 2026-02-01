# 导入math模块，用于数学计算（如平方根运算）
import math
# 导入pandas模块（本代码暂未使用，为项目通用依赖保留）
import pandas as pd
# 导入PyTorch核心库，用于张量操作和神经网络构建
import torch
# 从PyTorch中导入神经网络模块，用于定义层和模型
from torch import nn
# 从d2l库导入torch相关工具，包含编码器基类、位置编码等实现
from d2l import torch as d2l
# 从自定义模块EncoderBlock导入EncoderBlock类（Transformer编码器块）
from EncoderBlock import EncoderBlock


#@save：d2l教程标记，表明该类需要保存到工具库供后续调用
class TransformerEncoder(d2l.Encoder):
    """Transformer编码器"""  # 原有类注释：标注类的核心功能
    """
    【补充注释】Transformer编码器实现（基于d2l.Encoder基类）
    核心结构：词嵌入 + 位置编码 + 多层EncoderBlock堆叠
    核心功能：将输入序列转换为包含语义和位置信息的隐藏表示
    """
    # 定义类的初始化方法，接收词汇表大小、注意力维度、隐藏层参数、层数、dropout等参数
    def __init__(self, vocab_size, key_size, query_size, value_size,
                 num_hiddens, norm_shape, ffn_num_input, ffn_num_hiddens,
                 num_heads, num_layers, dropout, use_bias=False, **kwargs):
        # 调用父类d2l.Encoder的初始化方法，传递额外参数（兼容基类接口）
        super(TransformerEncoder, self).__init__(**kwargs)
        # 保存隐藏层维度到实例属性，供后续嵌入缩放、位置编码使用
        self.num_hiddens = num_hiddens
        # 定义词嵌入层：将词汇表索引（int）映射为稠密向量，维度=(vocab_size, num_hiddens)
        self.embedding = nn.Embedding(vocab_size, num_hiddens)
        # 定义位置编码层：为序列添加位置信息，解决Transformer无顺序感知的问题，包含dropout
        self.pos_encoding = d2l.PositionalEncoding(num_hiddens, dropout)
        # 初始化Sequential容器，用于堆叠多个EncoderBlock（有序存储、按序执行）
        self.blks = nn.Sequential()
        # 循环构建num_layers层EncoderBlock（如2/6/12层，对应Transformer不同规模）
        for i in range(num_layers):
            # 为每个EncoderBlock命名（block0/block1/...），便于后续调试和权重查看
            self.blks.add_module("block"+str(i),
                # 实例化单个EncoderBlock，传递注意力/前馈网络/归一化等参数
                EncoderBlock(key_size, query_size, value_size, num_hiddens,
                             norm_shape, ffn_num_input, ffn_num_hiddens,
                             num_heads, dropout, use_bias))

    # 定义前向传播方法，接收输入序列X、有效长度valid_lens、额外参数*args（兼容基类接口）
    def forward(self, X, valid_lens, *args):
        # 因为位置编码值在-1和1之间，
        # 因此嵌入值乘以嵌入维度的平方根进行缩放，
        # 然后再与位置编码相加。
        """
        【补充注释】嵌入+位置编码逻辑：
        1. self.embedding(X)：词索引→稠密向量，形状=(batch_size, seq_len, num_hiddens)
        2. *math.sqrt(self.num_hiddens)：缩放嵌入值，平衡嵌入和位置编码的幅值
        3. self.pos_encoding(...)：添加位置编码，保留序列顺序信息
        """
        X = self.pos_encoding(self.embedding(X) * math.sqrt(self.num_hiddens))
        # 初始化注意力权重存储列表：长度=EncoderBlock层数，初始值为None（用于后续可视化）
        self.attention_weights = [None] * len(self.blks)
        # 遍历所有EncoderBlock，逐层计算输出
        for i, blk in enumerate(self.blks):
            # 单个EncoderBlock前向传播：输入X+有效长度→输出更新后的X（包含自注意力+前馈网络）
            X = blk(X, valid_lens)
            # 保存当前层的注意力权重（用于后续可视化）：提取EncoderBlock内注意力层的权重
            self.attention_weights[
                i] = blk.attention.attention.attention_weights
        # 返回最终编码器输出：形状=(batch_size, seq_len, num_hiddens)，包含语义+位置+注意力信息
        return X