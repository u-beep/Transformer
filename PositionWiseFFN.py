# 导入math模块（本代码暂未直接使用，为Transformer相关代码的通用依赖保留）
import math
# 导入pandas模块（本代码暂未使用，为项目通用依赖保留）
import pandas as pd
# 导入PyTorch核心库，用于张量操作和神经网络构建
import torch
# 从PyTorch中导入神经网络模块，用于定义层和模型
from torch import nn
# 从d2l库导入torch相关工具（本代码暂未使用，为兼容d2l教程框架保留）
from d2l import torch as d2l

#@save：d2l教程标记，表明该类需要保存到工具库供后续调用
class PositionWiseFFN(nn.Module):
    """基于位置的前馈网络"""  # 原有类注释：标注类的核心功能
    """
    【补充注释】基于位置的前馈网络（Transformer核心组件）
    核心结构：两层全连接+ReLU激活，对每个位置的特征独立做相同的非线性变换
    核心特点：输入输出维度可灵活配置，中间层维度更高，增强模型表达能力
    """
    # 定义类的初始化方法，接收输入维度、隐藏层维度、输出维度、额外参数**kwargs
    def __init__(self, ffn_num_input, ffn_num_hiddens, ffn_num_outputs,
                 **kwargs):
        # 调用父类nn.Module的初始化方法，传递额外参数（兼容基类接口）
        super(PositionWiseFFN, self).__init__(**kwargs)
        # 定义第一层全连接层：将输入维度ffn_num_input映射到隐藏层维度ffn_num_hiddens
        self.dense1 = nn.Linear(ffn_num_input, ffn_num_hiddens)
        # 定义ReLU激活函数：引入非线性变换（Transformer原始论文使用ReLU）
        self.relu = nn.ReLU()
        # 定义第二层全连接层：将隐藏层维度ffn_num_hiddens映射到输出维度ffn_num_outputs
        self.dense2 = nn.Linear(ffn_num_hiddens, ffn_num_outputs)

    # 定义前向传播方法，接收输入张量X
    def forward(self, X):
        """
        【补充注释】前向传播逻辑：
        X → dense1（线性变换）→ ReLU（非线性）→ dense2（线性变换）→ 输出
        输入形状：(batch_size, seq_len, ffn_num_input)
        输出形状：(batch_size, seq_len, ffn_num_outputs)
        每个位置的特征独立变换，seq_len维度不参与计算
        """
        # 前向传播：第一层全连接 → ReLU激活 → 第二层全连接，返回最终输出
        return self.dense2(self.relu(self.dense1(X)))

# 实例化基于位置的前馈网络：输入维度4，隐藏层维度4，输出维度8
ffn = PositionWiseFFN(4, 4, 8)
# 切换到评估模式：关闭dropout等训练相关层（本类无dropout，仅为通用规范）
ffn.eval()
# 执行前向传播并打印第一个样本的输出：
# 输入：全1张量，形状=(2, 3, 4) → 2个样本，每个样本3个位置，每个位置4维特征
# 输出：取索引0（第一个样本），形状=(3, 8) → 3个位置，每个位置8维特征
print(ffn(torch.ones((2, 3, 4)))[0])