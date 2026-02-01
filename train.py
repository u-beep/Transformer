# 导入pandas库，用于数据处理（主要在解码器注意力可视化中填充NaN值）
import pandas as pd
# 导入PyTorch核心库，用于张量操作、神经网络构建和设备管理
import torch
# 从d2l库导入torch相关工具，包含数据加载、模型训练、可视化等功能
from d2l import torch as d2l
# 从torch.nn导入TransformerDecoder类（PyTorch内置的Transformer解码器）
from torch.nn import TransformerDecoder

# 从自定义模块TransformerEncoder导入TransformerEncoder类（自定义的Transformer编码器）
from TransformerEncoder import TransformerEncoder


# ===================== 1. 初始化超参数（完全保留原参数） =====================
def init_parameters():
    """初始化所有超参数，完全复用原代码参数"""  # 原有方法注释
    """
    【补充注释】超参数说明：
    - num_hiddens: 隐藏层维度（词嵌入/注意力/前馈网络的核心维度）
    - num_layers: Transformer编码器/解码器的堆叠层数（2层）
    - dropout: Dropout概率（防止过拟合，0.1为常用值）
    - batch_size: 训练批次大小（每次迭代处理64个样本）
    - num_steps: 序列长度（每个句子最多保留10个词）
    - lr: 学习率（0.005为Adam优化器常用值）
    - num_epochs: 训练轮数（200轮）
    - device: 训练设备（优先GPU，无则用CPU）
    - ffn_num_input: 前馈网络输入维度（等于num_hiddens）
    - ffn_num_hiddens: 前馈网络隐藏层维度（64，比num_hiddens大）
    - num_heads: 多头注意力的头数（4头）
    - key/query/value_size: 注意力机制中K/Q/V的维度（均为32）
    - norm_shape: 层归一化的形状（[32]，匹配num_hiddens）
    """
    # 初始化模型核心超参数：隐藏层维度、层数、dropout、批次大小、序列长度
    num_hiddens, num_layers, dropout, batch_size, num_steps = 32, 2, 0.1, 64, 10
    # 初始化训练超参数：学习率、训练轮数、训练设备（自动检测GPU）
    lr, num_epochs, device = 0.005, 200, d2l.try_gpu()
    # 初始化前馈网络和多头注意力超参数：输入维度、隐藏层维度、头数
    ffn_num_input, ffn_num_hiddens, num_heads = 32, 64, 4
    # 初始化注意力机制K/Q/V维度（均设为32，与num_hiddens一致）
    key_size, query_size, value_size = 32, 32, 32
    # 初始化层归一化的形状（匹配num_hiddens=32）
    norm_shape = [32]
    # 返回所有超参数（元组形式，保持原代码的参数传递逻辑）
    return (num_hiddens, num_layers, dropout, batch_size, num_steps,
            lr, num_epochs, device, ffn_num_input, ffn_num_hiddens, num_heads,
            key_size, query_size, value_size, norm_shape)


# ===================== 2. 加载数据集（完全保留原逻辑） =====================
def load_data(batch_size, num_steps):
    """加载翻译数据集，复用原代码逻辑"""  # 原有方法注释
    """
    【补充注释】数据集说明：
    - d2l.load_data_nmt：加载英-法翻译数据集（预处理后的分词序列）
    - 返回值：
      - train_iter: 数据迭代器（按batch_size和num_steps切分的批次数据）
      - src_vocab: 源语言（英语）词汇表（词→索引映射）
      - tgt_vocab: 目标语言（法语）词汇表（词→索引映射）
    """
    # 调用d2l工具加载英-法翻译数据集，按指定批次大小和序列长度切分
    train_iter, src_vocab, tgt_vocab = d2l.load_data_nmt(batch_size, num_steps)
    # 返回数据迭代器和词汇表（供模型构建、训练使用）
    return train_iter, src_vocab, tgt_vocab


# ===================== 3. 构建Transformer模型（完全保留原参数传递） =====================
def build_model(len_src_vocab, len_tgt_vocab, key_size, query_size, value_size, num_hiddens,
                norm_shape, ffn_num_input, ffn_num_hiddens, num_heads, num_layers, dropout):
    """构建编码器-解码器模型，完全复用原代码参数传递逻辑"""  # 原有方法注释
    """
    【补充注释】模型构建逻辑：
    1. 构建自定义TransformerEncoder（编码器）
    2. 构建PyTorch内置TransformerDecoder（解码器）
    3. 用d2l.EncoderDecoder封装编码器-解码器结构（适配d2l的训练逻辑）
    """
    # 实例化自定义Transformer编码器：传递源语言词汇表大小、注意力/前馈网络参数
    encoder = TransformerEncoder(
        len_src_vocab, key_size, query_size, value_size, num_hiddens,
        norm_shape, ffn_num_input, ffn_num_hiddens, num_heads,
        num_layers, dropout)
    # 实例化PyTorch内置Transformer解码器：传递目标语言词汇表大小、同编码器的核心参数
    decoder = TransformerDecoder(
        len_tgt_vocab, key_size, query_size, value_size, num_hiddens,
        norm_shape, ffn_num_input, ffn_num_hiddens, num_heads,
        num_layers, dropout)
    # 用d2l的EncoderDecoder封装编码器和解码器（形成完整的Seq2Seq模型）
    net = d2l.EncoderDecoder(encoder, decoder)
    # 返回完整的Transformer模型（编码器-解码器结构）
    return net


# ===================== 4. 训练模型（完全保留原训练逻辑） =====================
def train_model(net, train_iter, lr, num_epochs, tgt_vocab, device):
    """训练模型，复用原代码train_seq2seq调用逻辑"""  # 原有方法注释
    """
    【补充注释】训练逻辑：
    - d2l.train_seq2seq：d2l内置的Seq2Seq模型训练函数，包含：
      1. 优化器初始化（Adam）
      2. 损失计算（交叉熵，忽略padding）
      3. 迭代训练+验证
      4. 打印训练日志（损失、困惑度）
    """
    # 调用d2l内置训练函数训练Seq2Seq模型，传递模型、数据、超参数、词汇表、设备
    d2l.train_seq2seq(net, train_iter, lr, num_epochs, tgt_vocab, device)
    # 返回训练后的模型（供后续预测、可视化使用）
    return net


# ===================== 5. 翻译预测与BLEU评估（完全保留原逻辑） =====================
def predict_and_bleu(net, src_vocab, tgt_vocab, num_steps, device):
    """翻译预测并计算BLEU分数，完全复用原代码逻辑"""  # 原有方法注释
    """
    【补充注释】预测与评估逻辑：
    1. 定义测试英-法句子对
    2. 调用d2l.predict_seq2seq进行翻译预测
    3. 计算BLEU分数（评估翻译质量，k=2表示考虑1-gram和2-gram）
    4. 保存最后一个句子的解码器注意力权重（供后续可视化）
    """
    # 定义测试英语句子列表（源语言）
    engs = ['go .', "i lost .", 'he\'s calm .', 'i\'m home .']
    # 定义测试法语句子列表（目标语言，作为参考标准答案）
    fras = ['va !', 'j\'ai perdu .', 'il est calme .', 'je suis chez moi .']
    # 初始化解码器注意力权重变量（存储最后一个句子的注意力权重，原代码逻辑）
    dec_attention_weight_seq = None
    # 遍历每一对英-法测试句子
    for eng, fra in zip(engs, fras):
        # 调用d2l预测函数：输入模型、英语句子、词汇表、序列长度、设备，返回翻译结果+注意力权重
        translation, dec_attention_weight_seq = d2l.predict_seq2seq(
            net, eng, src_vocab, tgt_vocab, num_steps, device, True)
        # 打印翻译结果和BLEU分数（k=2，评估1/2元语法的匹配度）
        print(f'{eng} => {translation}, ',
              f'bleu {d2l.bleu(translation, fra, k=2):.3f}')
    # 返回最后一个句子的解码器注意力权重和翻译结果（供可视化使用）
    return dec_attention_weight_seq, translation


# ===================== 6. 编码器注意力可视化（完全保留原逻辑） =====================
def visualize_encoder_attention(net, num_layers, num_heads, num_steps):
    """可视化编码器注意力权重，复用原代码形状变换和绘图逻辑"""  # 原有方法注释
    """
    【补充注释】编码器注意力可视化逻辑：
    1. 拼接所有层的注意力权重 → 重塑为(层数, 头数, 批次*序列长度, 序列长度)
    2. 调用d2l.show_heatmaps绘制热力图（展示每个注意力头的关注模式）
    """
    # 拼接编码器所有层的注意力权重 → 重塑为指定形状（层数、头数、-1（自动计算）、序列长度）
    enc_attention_weights = torch.cat(net.encoder.attention_weights, 0).reshape((num_layers, num_heads,
                                                                                 -1, num_steps))
    # 原代码保留的形状查看语句（无实际功能，仅用于调试查看张量形状）
    enc_attention_weights.shape
    # 调用d2l热力图绘制函数：可视化编码器注意力权重（CPU张量，避免GPU绘图问题）
    d2l.show_heatmaps(
        enc_attention_weights.cpu(), xlabel='Key positions',  # X轴：Key位置（编码器输入序列）
        ylabel='Query positions',  # Y轴：Query位置（编码器输入序列）
        titles=['Head %d' % i for i in range(1, 5)],  # 每个子图标题（注意力头1-4）
        figsize=(7, 3.5))  # 绘图尺寸（宽7，高3.5）
    # 返回编码器注意力权重（供后续分析，可选）
    return enc_attention_weights


# ===================== 7. 解码器注意力可视化（完全保留原逻辑） =====================
def visualize_decoder_attention(dec_attention_weight_seq, num_layers, num_heads, num_steps, translation):
    """可视化解码器注意力权重，完全复用原代码的形状变换和绘图逻辑"""  # 原有方法注释
    """
    【补充注释】解码器注意力可视化逻辑：
    1. 提取注意力权重并转换为二维列表（处理多层/多头嵌套结构）
    2. 填充NaN值（注意力掩码导致的无效值）→ 转换为张量
    3. 重塑为(序列长度, 2, 层数, 头数, 序列长度)：2表示自注意力/交互注意力
    4. 维度置换 → 分离自注意力/交互注意力权重
    5. 绘制热力图（自注意力：解码器内部关注；交互注意力：解码器关注编码器）
    """
    # 提取解码器注意力权重：逐层/逐头拆解，转换为二维列表（处理嵌套结构）
    dec_attention_weights_2d = [head[0].tolist()
                                for step in dec_attention_weight_seq  # 遍历每个解码步骤
                                for attn in step  # 遍历注意力层
                                for blk in attn  # 遍历解码器块
                                for head in blk]  # 遍历每个注意力头
    # 将二维列表转换为DataFrame → 填充NaN值为0 → 转换为PyTorch张量（处理掩码导致的空值）
    dec_attention_weights_filled = torch.tensor(
        pd.DataFrame(dec_attention_weights_2d).fillna(0.0).values)
    # 重塑注意力权重张量：(-1(自动计算), 2(自注意力/交互注意力), 层数, 头数, 序列长度)
    dec_attention_weights = dec_attention_weights_filled.reshape((-1, 2, num_layers, num_heads, num_steps))
    # 维度置换：将2（自注意力/交互注意力）提到第一维，分离两种注意力权重
    dec_self_attention_weights, dec_inter_attention_weights = \
        dec_attention_weights.permute(1, 2, 3, 0, 4)
    # 原代码保留的形状查看语句（查看自注意力/交互注意力的张量形状）
    dec_self_attention_weights.shape, dec_inter_attention_weights.shape

    # Plusonetoincludethebeginning-of-sequencetoken（原注释保留：+1以包含序列开始符）
    # 绘制解码器自注意力热力图：仅展示翻译结果长度+1（包含序列开始符）的部分
    d2l.show_heatmaps(
        dec_self_attention_weights[:, :, :, :len(translation.split()) + 1],
        xlabel='Key positions', ylabel='Query positions',
        titles=['Head %d' % i for i in range(1, 5)], figsize=(7, 3.5))

    # 绘制解码器-编码器交互注意力热力图（解码器关注编码器的哪些位置）
    d2l.show_heatmaps(
        dec_inter_attention_weights, xlabel='Key positions',
        ylabel='Query positions', titles=['Head %d' % i for i in range(1, 5)],
        figsize=(7, 3.5))
    # 返回分离后的自注意力和交互注意力权重（供后续分析）
    return dec_self_attention_weights, dec_inter_attention_weights


# ===================== 主函数：按原顺序调度所有方法（无任何逻辑修改） =====================
def main():
    """
    【补充注释】主函数逻辑：
    按顺序执行：初始化参数→加载数据→构建模型→训练模型→预测评估→注意力可视化
    完全复用原代码的执行流程，无任何逻辑修改
    """
    # 1. 初始化参数：调用init_parameters，接收所有超参数（元组解包）
    (num_hiddens, num_layers, dropout, batch_size, num_steps,
     lr, num_epochs, device, ffn_num_input, ffn_num_hiddens, num_heads,
     key_size, query_size, value_size, norm_shape) = init_parameters()

    # 2. 加载数据：调用load_data，传递批次大小和序列长度，获取数据迭代器和词汇表
    train_iter, src_vocab, tgt_vocab = load_data(batch_size, num_steps)

    # 3. 构建模型：调用build_model，传递词汇表大小和所有超参数，构建完整Transformer模型
    net = build_model(len(src_vocab), len(tgt_vocab), key_size, query_size, value_size, num_hiddens,
                      norm_shape, ffn_num_input, ffn_num_hiddens, num_heads, num_layers, dropout)

    # 4. 训练模型：调用train_model，传递模型、数据迭代器、训练超参数，训练模型
    net = train_model(net, train_iter, lr, num_epochs, tgt_vocab, device)

    # 5. 预测与BLEU评估：调用predict_and_bleu，获取解码器注意力权重和翻译结果
    dec_attention_weight_seq, translation = predict_and_bleu(net, src_vocab, tgt_vocab, num_steps, device)

    # 6. 编码器注意力可视化：调用visualize_encoder_attention，绘制编码器注意力热力图
    visualize_encoder_attention(net, num_layers, num_heads, num_steps)

    # 7. 解码器注意力可视化：调用visualize_decoder_attention，绘制解码器注意力热力图
    visualize_decoder_attention(dec_attention_weight_seq, num_layers, num_heads, num_steps, translation)


# ===================== 执行主函数 =====================
# 主程序入口：仅当该文件被直接运行时，执行main函数（避免被导入时执行）
if __name__ == "__main__":
    # 调用主函数，按顺序执行所有流程
    main()