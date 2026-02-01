# 导入math模块（本代码暂未直接使用，为Transformer相关代码的通用数学依赖保留）
import math
# 导入pandas模块（本代码暂未使用，为项目通用数据处理依赖保留）
import pandas as pd
# 导入PyTorch核心库，用于张量操作、神经网络构建（如nn.LayerNorm、nn.Dropout）
import torch
# 从PyTorch中导入神经网络模块，用于定义层和模型（继承nn.Module）
from torch import nn
# 从d2l库导入torch相关工具（本代码暂未使用，为兼容d2l教程框架保留）
from d2l import torch as d2l

#@save：d2l教程标记，表明该类需要保存到工具库供后续调用（如Transformer块中复用）
class AddNorm(nn.Module):
    """残差连接后进行层规范化"""  # 原有类注释：精准标注类的核心功能
    """
    【补充注释】Transformer核心组件：残差连接 + 层归一化（Add & Norm）
    核心流程：Y（子层输出）→ Dropout → 与X（子层输入）残差相加 → 层归一化
    核心作用：缓解梯度消失、稳定训练过程，是Transformer深度堆叠的关键
    """
    # 定义类的初始化方法：
    # - normalized_shape：层归一化的归一化维度（如[3,4]表示对最后两个维度归一化）
    # - dropout：Dropout概率（对残差分支的输出做随机失活，增强泛化性）
    # - **kwargs：传递给父类nn.Module的额外参数（兼容基类接口）
    def __init__(self, normalized_shape, dropout, **kwargs):
        # 调用父类nn.Module的初始化方法，传递额外参数（必须执行，保证Module正常初始化）
        super(AddNorm, self).__init__(**kwargs)
        # 定义Dropout层：对残差分支的输出（Y）做随机失活，防止过拟合
        self.dropout = nn.Dropout(dropout)
        # 定义层归一化层：按normalized_shape指定的维度做归一化，消除尺度差异
        self.ln = nn.LayerNorm(normalized_shape)

    # 定义前向传播方法：
    # - X：残差连接的输入（子层的原始输入，形状需与Y一致）
    # - Y：残差连接的输出（子层的计算结果，如多头注意力/前馈网络的输出）
    def forward(self, X, Y):
        """
        【补充注释】前向传播核心逻辑：
        1. self.dropout(Y)：对Y做Dropout（训练时随机失活部分神经元）
        2. dropout(Y) + X：残差相加（要求X和Y形状完全一致）
        3. self.ln(...)：对相加结果做层归一化，输出最终结果
        输入形状要求：X/Y.shape = (batch_size, ...)，需匹配normalized_shape
        """
        # 执行残差连接+层归一化：Dropout(Y) + X → 层归一化，返回最终结果
        return self.ln(self.dropout(Y) + X)

# 实例化AddNorm类：
# - normalized_shape=[3,4]：对最后两个维度（3,4）做层归一化
# - dropout=0.5：Dropout概率50%（训练时随机失活50%的神经元）
add_norm = AddNorm([3, 4], 0.5)
# 切换到评估模式：关闭Dropout层的随机失活（测试/可视化时使用，保证结果稳定）
add_norm.eval()
# 执行前向传播并打印输出形状：
# - 输入X：全1张量，形状=(2, 3, 4)（批次大小2，维度3×4）
# - 输入Y：全1张量，形状=(2, 3, 4)（与X形状一致，满足残差相加要求）
# - 输出形状：与输入一致，预期为torch.Size([2, 3, 4])
print(add_norm(torch.ones((2, 3, 4)), torch.ones((2, 3, 4))).shape)