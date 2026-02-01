# 导入math模块，用于数学计算（本代码暂未直接使用，为Transformer通用依赖）
import math
# 导入PyTorch核心库，用于张量操作和神经网络构建
import torch
# 从PyTorch中导入神经网络模块，用于定义层和模型
from torch import nn
# 从d2l库导入torch相关工具，包含点积注意力等实现
from d2l import torch as d2l


# @save：d2l教程标记，表明该类需要保存到工具库供后续调用
class MultiHeadAttention(nn.Module):
    """多头注意力"""  # 原有类注释：标注类的核心功能
    """
    【补充注释】8参数自定义版本多头注意力，兼容D2L 2022版教程
    核心逻辑：拆分查询/键/值为多个头并行计算注意力，最后拼接输出
    """

    # 定义类的初始化方法，接收键/查询/值维度、隐藏层维度、头数、dropout等参数
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 num_heads, dropout, bias=False, **kwargs):
        # 调用父类nn.Module的初始化方法，传递额外参数
        super(MultiHeadAttention, self).__init__(**kwargs)
        # 保存注意力头数到实例属性，供后续形状变换使用
        self.num_heads = num_heads
        # 实例化点积注意力层（包含缩放因子和dropout），作为基础注意力计算单元
        self.attention = d2l.DotProductAttention(dropout)
        # 定义查询（Query）的线性投影层：将query_size映射到num_hiddens，不使用偏置（默认）
        self.W_q = nn.Linear(query_size, num_hiddens, bias=bias)
        # 定义键（Key）的线性投影层：将key_size映射到num_hiddens，不使用偏置（默认）
        self.W_k = nn.Linear(key_size, num_hiddens, bias=bias)
        # 定义值（Value）的线性投影层：将value_size映射到num_hiddens，不使用偏置（默认）
        self.W_v = nn.Linear(value_size, num_hiddens, bias=bias)
        # 定义输出线性投影层：将拼接后的多头输出映射回num_hiddens维度
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    # 定义前向传播方法，接收查询、键、值、有效长度参数
    def forward(self, queries, keys, values, valid_lens):
        # queries，keys，values的形状:
        # (batch_size，查询或者“键－值”对的个数，num_hiddens)
        # valid_lens　的形状:
        # (batch_size，)或(batch_size，查询的个数)
        # 经过变换后，输出的queries，keys，values　的形状:
        # (batch_size*num_heads，查询或者“键－值”对的个数，num_hiddens/num_heads)

        # 1. 查询投影+形状变换：先通过W_q线性层映射，再调用transpose_qkv适配多头发并行
        queries = self.transpose_qkv(self.W_q(queries), self.num_heads)
        # 2. 键投影+形状变换：先通过W_k线性层映射，再调用transpose_qkv适配多头发并行
        keys = self.transpose_qkv(self.W_k(keys), self.num_heads)
        # 3. 值投影+形状变换：先通过W_v线性层映射，再调用transpose_qkv适配多头发并行
        values = self.transpose_qkv(self.W_v(values), self.num_heads)

        # 判断有效长度是否非空（非空则需要掩码padding部分）
        if valid_lens is not None:
            # 在轴0，将第一项（标量或者矢量）复制num_heads次，然后如此复制第二项，然后诸如此类。
            # 扩展有效长度：每个注意力头需要独立的valid_lens（因queries已拆分为num_heads份）
            valid_lens = torch.repeat_interleave(
                valid_lens, repeats=self.num_heads, dim=0)

        # output的形状:(batch_size*num_heads，查询的个数，num_hiddens/num_heads)
        # 调用点积注意力层计算：输入变换后的查询/键/值+扩展后的有效长度，输出多头注意力结果
        output = self.attention(queries, keys, values, valid_lens)

        # output_concat的形状:(batch_size，查询的个数，num_hiddens)
        # 调用transpose_output还原形状：将多头发输出拼接回原始批次维度
        output_concat = self.transpose_output(output, self.num_heads)
        # 输出投影：拼接后的结果通过W_o线性层，融合多头信息并返回
        return self.W_o(output_concat)

    # @save：d2l教程标记，表明该函数需要保存到工具库
    # 定义形状变换函数，为多注意力头并行计算调整张量形状
    def transpose_qkv(self, X, num_heads):
        """为了多注意力头的并行计算而变换形状"""  # 原有方法注释
        # 输入X的形状:(batch_size，查询或者“键－值”对的个数，num_hiddens)
        # 输出X的形状:(batch_size，查询或者“键－值”对的个数，num_heads，num_hiddens/num_heads)
        # 第一步reshape：拆分最后一维为(num_heads, num_hiddens/num_heads)，实现按头拆分
        X = X.reshape(X.shape[0], X.shape[1], num_heads, -1)

        # 输出X的形状:(batch_size，num_heads，查询或者“键－值”对的个数, num_hiddens/num_heads)
        # 第二步permute：交换维度1（序列长度）和维度2（头数），将头数提到前面便于并行
        X = X.permute(0, 2, 1, 3)

        # 最终输出的形状:(batch_size*num_heads,查询或者“键－值”对的个数, num_hiddens/num_heads)
        # 第三步reshape：合并前两维（batch_size+num_heads），形成新的批次维度，实现并行计算
        return X.reshape(-1, X.shape[2], X.shape[3])

    # @save：d2l教程标记，表明该函数需要保存到工具库
    # 定义形状还原函数，逆转transpose_qkv的操作
    def transpose_output(self, X, num_heads):
        """逆转transpose_qkv函数的操作"""  # 原有方法注释
        # 第一步reshape：拆分前两维（batch_size*num_heads）为(-1, num_heads)，还原批次和头数
        X = X.reshape(-1, num_heads, X.shape[1], X.shape[2])
        # 第二步permute：交换维度1（头数）和维度2（序列长度），还原原始序列维度顺序
        X = X.permute(0, 2, 1, 3)
        # 第三步reshape：合并最后两维（num_heads + num_hiddens/num_heads），拼接所有头的输出
        return X.reshape(X.shape[0], X.shape[1], -1)


# 测试代码（必须放在类外部）
# 主程序入口：仅当该文件被直接运行时，执行以下测试代码
if __name__ == "__main__":
    # 定义测试超参数：隐藏层总维度100，注意力头数5（每个头处理20维）
    num_hiddens, num_heads = 100, 5
    # 实例化多头注意力层：key/query/value_size均设为num_hiddens（Transformer对称设计）
    attention = MultiHeadAttention(num_hiddens, num_hiddens, num_hiddens,
                                   num_hiddens, num_heads, 0.5)
    # 切换到评估模式：关闭dropout层的随机失活，避免测试结果受随机因素影响
    attention.eval()  # 切换到评估模式

    # 定义测试批次大小2，查询序列长度4（即每个样本有4个查询）
    batch_size, num_queries = 2, 4
    # 定义键值对序列长度6，有效长度张量[3,2]（第一个样本前3个有效，第二个前2个有效）
    num_kvpairs, valid_lens = 6, torch.tensor([3, 2])
    # 构造查询张量：全1张量，形状=(2,4,100)，仅用于测试形状正确性
    X = torch.ones((batch_size, num_queries, num_hiddens))
    # 构建键/值张量：全1张量，形状=(2,6,100)，仅用于测试形状正确性
    Y = torch.ones((batch_size, num_kvpairs, num_hiddens))
    # 执行前向传播：输入查询X、键Y、值Y、有效长度valid_lens，获取输出并提取形状
    output_shape = attention(X, Y, Y, valid_lens).shape
    # 打印输出形状：预期为torch.Size([2, 4, 100])，验证输入输出维度一致性
    print("输出形状:", output_shape)  # 预期输出: torch.Size([2, 4, 100])