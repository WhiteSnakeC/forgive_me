import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class ModReLU(nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1)) if bias else 0.0

    def forward(self, x):
        # x 形状: [batch, 2*C, H, W]  实部在前半，虚部在后半
        assert len(x.shape) == 4, "维度有问题"
        C = x.shape[1] // 2
        # print(f'{C=}')
        # print(f'{x.shape=}')
        real = x[:, :C, :, :]
        imag = x[:, C:, :, :]
        mag = torch.sqrt(real**2 + imag**2 + 1e-12)  # 幅值
        phase_real = real / mag
        phase_imag = imag / mag
        # 对幅值应用 ReLU (+ bias)
        mag = F.relu(mag + self.bias)
        # 重构复数
        new_real = mag * phase_real
        new_imag = mag * phase_imag
        return torch.cat([new_real, new_imag], dim=1)

class ComplexConv2d(nn.Module):
    """
    复数卷积层，正确处理实部和虚部，保持相位信息
    输入: [batch, channel, height, width] (实部, 虚部)
    输出: [batch, channel, height, width]
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ComplexConv2d, self).__init__()
        # 为实部和虚部分别创建卷积层
        assert in_channels % 2 == 0, "输入通道数必须为2的倍数，分别对应实部和虚部"
        self.real_conv = nn.Conv2d(in_channels//2, out_channels//2, kernel_size, stride, padding)
        self.imag_conv = nn.Conv2d(in_channels//2, out_channels//2, kernel_size, stride, padding)
        
        # 初始化权重，确保实部和虚部权重初始化一致
        nn.init.kaiming_uniform_(self.real_conv.weight)
        nn.init.kaiming_uniform_(self.imag_conv.weight)
        nn.init.zeros_(self.real_conv.bias)
        nn.init.zeros_(self.imag_conv.bias)
    
    def forward(self, x):
        """
        x: [batch, 2*, height, width] (实部, 虚部)
        """
        _, C, _, _ = x.shape
        assert C % 2 == 0, "输入通道数必须为2的倍数，分别对应实部和虚部"

        # 分离实部和虚部
        real = x[:, :C//2, :, :] if C>1 else x[:, :1, :, :]
        imag = x[:, C//2:, :, :] if C>1 else x[:, 1:, :, :]
        # print(f'{real.shape=}, {imag.shape=}')
        
        # 实部卷积
        real_out = self.real_conv(real)
        # 虚部卷积
        imag_out = self.imag_conv(imag)
        # print(f'{real_out.shape=}, {imag_out.shape=}')
        
        # 实部和虚部的交叉项
        cross_real = self.imag_conv(real)  # 实部 * 虚部权重
        cross_imag = self.real_conv(imag)  # 虚部 * 实部权重
        
        # 组合成复数输出
        # 实部: real_out - cross_imag
        # 虚部: imag_out + cross_real
        output_real = real_out - cross_imag
        output_imag = imag_out + cross_real
        
        # 组合成复数 (cat 不新增维度，而是沿通道维度拼接)
        output = torch.cat([output_real, output_imag], dim=1)
        
        return output

class InverseComplexConv2d(nn.Module):
    """
    复数卷积的逆操作，输入为 ComplexConv2d 的输出，输出恢复为原始输入形状。
    若与正向卷积共享权重，则可实现数值上的近似逆变换。
    参数应与正向 ComplexConv2d 保持一致：
        in_channels : 正向的输入通道数（实部+虚部）
        out_channels: 正向的输出通道数（实部+虚部）
        kernel_size, stride, padding, output_padding 需保证输出尺寸与原始输入一致。
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, output_padding=0):
        super(InverseComplexConv2d, self).__init__()
        # 转置卷积：输入通道 = 正向输出的一半，输出通道 = 正向输入的一半
        self.real_tconv = nn.ConvTranspose2d(
            out_channels // 2, in_channels // 2,
            kernel_size, stride, padding, output_padding
        )
        self.imag_tconv = nn.ConvTranspose2d(
            out_channels // 2, in_channels // 2,
            kernel_size, stride, padding, output_padding
        )
        # 初始化（可后续从正向卷积加载权重）
        nn.init.kaiming_uniform_(self.real_tconv.weight)
        nn.init.kaiming_uniform_(self.imag_tconv.weight)
        nn.init.zeros_(self.real_tconv.bias)
        nn.init.zeros_(self.imag_tconv.bias)

    def forward(self, x):
        """
        x: 正向卷积的输出，形状 [batch, out_channels, H_out, W_out]
           前半通道为实部，后半通道为虚部
        返回: 恢复的输入，形状 [batch, in_channels, H_in, W_in]
        """
        _, C, H, W = x.shape
        assert C % 2 == 0, "输入通道数必须为2的倍数（实部+虚部）"

        # 分离实部和虚部
        real_out = x[:, :C//2, :, :] if C>1 else x[:, :1, :, :]
        imag_out = x[:, C//2:, :, :] if C>1 else x[:, 1:, :, :]

        # 转置卷积得到 u = real - imag 和 v = real + imag
        u = self.real_tconv(real_out)   # 对应 real_conv 的逆
        v = self.imag_tconv(imag_out)   # 对应 imag_conv 的逆

        # 解线性方程组恢复原始实部和虚部
        real = (v + u) / 2.0
        imag = (v - u) / 2.0

        # 沿通道拼接
        output = torch.cat([real, imag], dim=1)
        return output
  
class DownSample(nn.Module):
    """仅对频率维度下采样的层（保持时间维度不变）"""
    def __init__(self, channels):
        super().__init__()
        # 只在频率维度进行下采样，时间维度保持不变
        self.downsample = ComplexConv2d(channels, channels, 
                                  kernel_size=(2, 1), 
                                  stride=(2, 1), 
                                  padding=(0, 0))
    def forward(self, x):
        return self.downsample(x)

class UpSampleBlock(nn.Module):
    """上采样块，使用转置卷积进行上采样"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up_conv = InverseComplexConv2d(in_channels, out_channels,
                                            kernel_size=(2, 1), stride=(2, 1), padding=(0, 0))
    def forward(self, x):
        return self.up_conv(x)

class FeatureInjectionEncoder(nn.Module):
    """轻量级CNN编码器，用于提取受扰图的多尺度特征"""
    def __init__(self, in_channels=2, channels=[32, 64, 128, 256]):
        super().__init__()
        self.channels = channels
        
        # 多尺度特征提取层
        self.feature_pyramid = nn.ModuleList()

        self.feature_pyramid.append(nn.Sequential(
            ComplexConv2d(in_channels=in_channels, out_channels=channels[0], kernel_size=3, padding=1),
            nn.GroupNorm(get_valid_groups(channels[0]), channels[0]),
            ModReLU(),
        ))
        
        # 中间层：逐步增加通道数
        for i in range(len(channels) - 1):
            self.feature_pyramid.append(nn.Sequential(
                ComplexConv2d(in_channels=channels[i], out_channels=channels[i+1],
                              kernel_size=(2, 3), stride=(2, 1), padding=(0, 1)),
                # ComplexConv2d(in_channels=channels[i], out_channels=channels[i+1], kernel_size=3, padding=1),
                nn.GroupNorm(get_valid_groups(channels[i+1]), channels[i+1]),
                ModReLU(),
                # ComplexConv2d(in_channels=channels[i+1], out_channels=channels[i+1], 
                #               kernel_size=(2, 1), stride=(2, 1), padding=(0, 0))     # 降采样 ()
                # ComplexConv2d(in_channels=channels[i+1], out_channels=channels[i+1], 
                #               kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))     # 降采样 ()
            )) 
    
    def forward(self, x):
        """提取多尺度特征金字塔"""
        features = []
        h = x
        for layer in self.feature_pyramid:
            h = layer(h)
            features.append(h)
        
        return features         # [f1, f2, f3, f4] - 从细到粗的特征

class Cond_FiLMLayer(nn.Module):
    """FiLM (Feature-wise Linear Modulation) 层"""
    def __init__(self, feature_dim, condition_dim):
        super().__init__()
        self.feature_dim = feature_dim
        self.condition_dim = condition_dim
        
        # 生成FiLM参数的网络
        self.gamma_beta_net = nn.Sequential(
            ComplexConv2d(condition_dim, feature_dim * 2, kernel_size=1, padding=0),  # 使用复数卷积进行投影
            ModReLU(),
            ComplexConv2d(feature_dim * 2, feature_dim * 2, kernel_size=1, padding=0),  # 使用复数卷积生成FiLM参数
        )
        # 归一化层
        self.output_norm = nn.GroupNorm(get_valid_groups(feature_dim), feature_dim)

    
    def forward(self, features=None, conditions=None):
        """
        Args:
            features: [B, C, H, W] - 待调制的特征
            conditions: [B, 2, H, W] - 条件向量
        
        Returns:
            [B, C, H, W] - 调制后的特征
        """
        # 计算FiLM参数
        film_params = self.gamma_beta_net(conditions)  # [B, 2*C, H, W]
        gamma, beta = torch.chunk(film_params, 2, dim=1)  # [B, C, H, W], [B, C, H, W]
        
        gamma = 1.0 + torch.tanh(gamma) * 0.5          # 范围 (0.5, 1.5)
        beta  = torch.tanh(beta) * 0.5                 # 范围 (-0.5, 0.5)

        # 调整形状以匹配特征维度
        assert gamma.shape == features.shape == beta.shape, \
            f"FiLM参数形状 {gamma.shape=} || {beta.shape=} 与特征形状 {features.shape=} 不匹配"
        # gamma = gamma.view(gamma.size(0), gamma.size(1), 1, 1)  # [B, C, 1, 1]
        # beta = beta.view(beta.size(0), beta.size(1), 1, 1)    # [B, C, 1, 1]
        
        # 应用FiLM调制
        return self.output_norm((1 + gamma) * features + beta)
 
class Time_FiLMLayer(nn.Module):
    """FiLM (Feature-wise Linear Modulation) 层"""
    def __init__(self, feature_dim, condition_dim):
        super().__init__()
        self.feature_dim = feature_dim
        self.condition_dim = condition_dim
        
        # 生成FiLM参数的网络
        self.gamma_beta_net = nn.Sequential(
            nn.Linear(condition_dim, feature_dim * 2),
            nn.SiLU(),
            nn.Linear(feature_dim * 2, feature_dim * 2)
        )
    
    def forward(self, features=None, conditions=None):
        """
        Args:
            features: [B, C, H, W] - 待调制的特征
            conditions: [B, C_cond] - 条件向量
        
        Returns:
            [B, C, H, W] - 调制后的特征
        """
        # 计算FiLM参数
        film_params = self.gamma_beta_net(conditions)  # [B, 2*C]
        gamma, beta = torch.chunk(film_params, 2, dim=-1)  # [B, C], [B, C]
        
        # 调整形状以匹配特征维度
        gamma = gamma.view(gamma.size(0), gamma.size(1), 1, 1)  # [B, C, 1, 1]
        beta = beta.view(beta.size(0), beta.size(1), 1, 1)    # [B, C, 1, 1]
        
        # 应用FiLM调制
        return gamma * features + beta

class FeatureInjectionBlock(nn.Module):
    """特征注入块 - 支持加法、拼接、FiLM三种注入方式"""
    def __init__(self, feature_dim, condition_dim, injection_type='add'):
        super().__init__()
        self.injection_type = injection_type
        self.feature_dim = feature_dim
        
        if injection_type == 'add':
            # 加法注入：直接相加
            if feature_dim != condition_dim:
                # self.condition_proj = nn.Conv2d(condition_dim, feature_dim, 1)
                self.condition_proj = ComplexConv2d(condition_dim, feature_dim, kernel_size=1, padding=0)  # 使用复数卷积进行投影
            else:
                self.condition_proj = nn.Identity()
        
        elif injection_type == 'concat':
            # 拼接注入：通道维度拼接
            # self.fusion_conv = nn.Conv2d(feature_dim + condition_dim, feature_dim, 1)
            self.fusion_conv = ComplexConv2d(feature_dim + condition_dim, feature_dim, kernel_size=1, padding=0)
        
        elif injection_type == 'film':
            # FiLM注入
            self.film_layer = Cond_FiLMLayer(feature_dim, condition_dim)
        
        else:
            raise ValueError(f"不支持的注入类型: {injection_type}")
    
    def forward(self, features, conditions):
        """
        Args:
            features: [B, C_feat, H, W] - 主特征
            conditions: [B, C_cond, H, W] - 条件特征（通常是编码器输出）
        
        Returns:
            [B, C_feat, H, W] - 注入条件后的特征
        """
        if self.injection_type == 'add':
            # 确保条件特征维度匹配
            if conditions.size(1) != self.feature_dim:
                print(f'条件注入通道数和特征维度不符，需要调整')
                print(f"条件特征形状: {conditions.shape=}, 特征形状: {features.shape=}")
                conditions = self.condition_proj(conditions)
            
            # 调整空间维度
            if conditions.shape[2:] != features.shape[2:]:
                print(f"条件注入维度与特征维度不符，需要调整")
                print(f"条件特征形状: {conditions.shape=}, 特征形状: {features.shape=}")
                conditions = F.interpolate(
                    conditions, size=features.shape[2:], 
                    mode='bilinear', align_corners=False
                )
            return features + conditions
        
        elif self.injection_type == 'concat':
            # 调整空间维度
            if conditions.shape[2:] != features.shape[2:]:
                conditions = F.interpolate(
                    conditions, size=features.shape[2:], 
                    mode='bilinear', align_corners=False
                )
            
            # 拼接并在通道维度融合
            concat_features = torch.cat([features, conditions], dim=1)
            return self.fusion_conv(concat_features)
        
        elif self.injection_type == 'film':
            assert conditions.shape == features.shape, \
                f"FiLM注入要求条件特征与主特征形状一致，当前条件形状: {conditions.shape=}, 主特征形状: {features.shape=}"
            return self.film_layer(features, conditions)

def get_valid_groups(num_channels, max_groups=32):
    """获取有效的group数量"""
    # for g in range(max_groups, 0, -1):
    #     if num_channels % g == 0:
    #         return g
    # return 1
    assert num_channels % 2 == 0, "通道数必须为2的倍数"
    return num_channels // 2

# 修改后的AdjustableSTFTScoreNet，加入特征级条件注入
class AdjustableSTFTScoreNet(nn.Module):
    """ 基于模型 model 6 做出了如下修改：
            1、在Cond_FilM层中增加了输出层归一化层
    """
    def __init__(self, 
                 marginal_prob_std, 
                 channels=[32, 64, 128, 256], 
                 embed_dim=256,
                 freq_dim=512,
                 time_dim=128,
                 num_convs_per_block=2,
                 num_blocks_per_layer=2,
                 use_attention=True,
                 use_frequency_aware_conv=True,
                 condition_injection_type='film'):  
        super().__init__()
        self.channels = channels
        self.embed_dim = embed_dim
        self.freq_dim = freq_dim
        self.time_dim = time_dim
        self.num_convs_per_block = num_convs_per_block
        self.num_blocks_per_layer = num_blocks_per_layer
        self.use_attention = use_attention
        self.use_frequency_aware_conv = use_frequency_aware_conv
        self.marginal_prob_std = marginal_prob_std
        self.condition_injection_type = condition_injection_type
        self.device = None
        
        # 时间编码
        self.time_embed = TimeEncoding(embed_dim)
        
        # 特征注入块 - 为每个层级创建注入模块
        self.feature_injections = nn.ModuleList()
        for ch in channels:
            self.feature_injections.append(
                FeatureInjectionBlock(
                    feature_dim=ch, 
                    condition_dim=ch,  # 编码器输出通道数
                    injection_type=condition_injection_type
                )
            )
        
        # 初始卷积层 - 接受 2 个输入通道（仅x）
        self.init_conv = ComplexConv2d(2, channels[0], kernel_size=3, padding=1)  # 使用复数卷积
        
        # 编码器
        self.encoder_blocks = nn.ModuleList()
        in_ch = channels[0]
        channels_freq_dim = [self.freq_dim]
        channels_time_dim = [self.time_dim]

        for level, out_ch in enumerate(channels):
            # 选择合适的块类型
            if self.use_frequency_aware_conv:
                BlockType = FrequencyAwareMultiConvBlock
            else:
                BlockType = MultiConvBlock

            # 卷积块
            conv_blocks = nn.ModuleList([
                BlockType(in_ch if i == 0 else out_ch, out_ch, embed_dim, 
                         num_convs=num_convs_per_block)
                for i in range(self.num_blocks_per_layer)  # 每层包含2个这样的块
            ])
            # 在适当层级添加注意力（默认第一层不加）
            if use_attention and level >= 1:
                conv_blocks.append(FrequencyTimeAttention(out_ch, channels_freq_dim[-1], channels_time_dim[-1]))

            # 下采样 - 仅在频率维度进行下采样，时间维度保持不变（最后一层不进行下采样）
            # if level < len(channels) - 1:
            # 下采样 - 仅在频率维度进行下采样，时间维度保持不变（最后一层进行下采样）
            if level < len(channels):
                conv_blocks.append(DownSample(out_ch))
            
            self.encoder_blocks.append(conv_blocks)
            in_ch = out_ch
            channels_freq_dim.append( freq_dim//2 )
            channels_time_dim.append( time_dim//2 )

        
        # 中间处理块
        mid_ch = channels[-1]
        self.mid_block1 = BlockType(mid_ch, mid_ch, embed_dim, 
                                   num_convs=max(2, num_convs_per_block))
        if use_attention:
            self.mid_attention = FrequencyTimeAttention(mid_ch, 
                                                        channels_freq_dim[-1], channels_time_dim[-1])
        self.mid_block2 = BlockType(mid_ch, mid_ch, embed_dim, 
                                   num_convs=max(2, num_convs_per_block))
        
        # 解码器 
        self.decoder_blocks = nn.ModuleList()
        reversed_channels = list(reversed(channels))
        reversed_channels_freq_dims = list(reversed(channels_freq_dim))
        reversed_channels_time_dims = list(reversed(channels_time_dim))
        in_ch = reversed_channels[0]

        for level, out_ch in enumerate(reversed_channels[1:] + [reversed_channels[-1]]):
            # 上采样
            conv_blocks = nn.ModuleList([UpSampleBlock(in_channels=in_ch, out_channels=in_ch)])
            # 卷积块
            conv_blocks.extend([
                BlockType(in_ch if i == 0 else out_ch, out_ch, embed_dim, 
                          num_convs=num_convs_per_block)
                for i in range(self.num_blocks_per_layer)  # 每层包含2个这样的块
            ])
            # 添加注意力
            if use_attention and len(channels) - 1 - level >= 1:
                conv_blocks.append(FrequencyTimeAttention(out_ch, reversed_channels_freq_dims[level],
                                                          reversed_channels_time_dims[level]))
            
            self.decoder_blocks.append(conv_blocks)
            in_ch = out_ch
        
        # 最终输出层
        final_norm_groups = get_valid_groups(channels[0], 32)
        self.final_norm = nn.GroupNorm(final_norm_groups, channels[0])
        self.final_act = ModReLU()
        self.final_conv = nn.Conv2d(channels[0], 2, 3, padding=1)

    def to(self, device):
        self.device = device
        return super().to(device)

    def forward(self, x, t):
        # 确保所有输入都在同一设备上
        assert x.device == t.device, \
            f"设备不匹配: x={x.device}, t={t.device}"
        
        # 时间嵌入
        time_emb = self.time_embed(t)
        
        # 保存原始形状
        original_x_shape = x.shape[2:]
        
        # 初始卷积（仅处理x，不拼接cond）
        x_processed = self.init_conv(x)

        # 存储跳跃连接
        encoder_outputs = []
        h_beforeDS = []
        
        # 编码器 - 逐层注入特征
        for i, (block, feat_inj) in enumerate(zip(self.encoder_blocks, self.feature_injections)):
            # 处理当前层级的块
            h = x_processed
            for layer in block:
                if isinstance(layer, (MultiConvBlock, FrequencyAwareMultiConvBlock)):
                    h = layer(h, time_emb)
                elif isinstance(layer, FrequencyTimeAttention):
                    h = layer(h)
                else:
                    h_beforeDS = h 
                    # 下采样
                    h = layer(h_beforeDS)
            
            # 保存用于跳跃连接的输出
            encoder_outputs.append(h_beforeDS)
            x_processed = h  # 更新下一层的输入
        
        # 中间处理
        x_processed = self.mid_block1(x_processed, time_emb)
        if hasattr(self, 'mid_attention'):
            x_processed = self.mid_attention(x_processed)
        x_processed = self.mid_block2(x_processed, time_emb)
        
        # 解码器 - 逐层注入特征
        for i, (block, feat_inj) in enumerate(zip(self.decoder_blocks, reversed(self.feature_injections))):
            # 处理当前层级的块
            for layer in block:
                if isinstance(layer, (MultiConvBlock, FrequencyAwareMultiConvBlock)):
                    x_processed = layer(x_processed, time_emb)
                elif isinstance(layer, FrequencyTimeAttention):
                    x_processed = layer(x_processed)
                else:
                    # 上采样
                    x_processed = layer(x_processed)

                    # 添加跳跃连接
                    skip_idx = len(encoder_outputs) - 1 - i
                    if skip_idx >= 0:
                        skip = encoder_outputs[skip_idx]
                        # 确保跳跃连接形状匹配
                        if skip.shape[2:] != x_processed.shape[2:]:
                            print(f'跳跃连接维度不匹配，{skip.shape[2:]=} || {x_processed.shape[2:]=}')
                            skip = F.interpolate(skip, size=x_processed.shape[2:], mode='bilinear', align_corners=False)
                        
                        # 跳跃连接注入
                        x_processed = feat_inj(x_processed, skip)
        
        # 最终输出
        x_processed = self.final_norm(x_processed)
        x_processed = self.final_act(x_processed)
        x_processed = self.final_conv(x_processed)
        
        # 调整输出形状以匹配输入x的形状
        if x_processed.shape[2:] != original_x_shape:
            x_processed = F.interpolate(x_processed, size=original_x_shape, mode='bilinear', align_corners=False)
        
        # 归一化输出
        x_processed = x_processed / self.marginal_prob_std(t)[:, None, None, None]
        
        return x_processed

# 原有的辅助类保持不变
class TimeEncoding(nn.Module):
    """改进的时间编码层"""
    def __init__(self, embed_dim, scale=30.):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embed_dim//2) * scale, requires_grad=False)
        self.linear = nn.Linear(embed_dim, embed_dim)
        self.act = nn.SiLU()
    
    def forward(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * np.pi
        encoded = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        return self.act(self.linear(encoded))

class SeparableConv2d(nn.Module):
    """深度可分离卷积，适合处理频谱图的结构"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        # self.depthwise = nn.Conv2d(in_channels, in_channels, 
        #                           kernel_size, stride=stride, 
        #                           padding=padding, groups=in_channels)
        # self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
        self.depthwise = ComplexConv2d(in_channels, in_channels, kernel_size,
                                       stride=stride, padding=padding)  # 使用复数卷积进行深度卷积
        self.pointwise = ComplexConv2d(in_channels, out_channels,
                                       kernel_size=1, padding=0)  # 使用复数卷积进行逐点卷积
        
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class MultiConvBlock(nn.Module):
    """多卷积块，可调节卷积层数量"""
    def __init__(self, in_channels, out_channels, embed_dim, num_convs=2, groups=32):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_convs = num_convs
        
        # 时间嵌入投影
        self.time_emb_proj = nn.Linear(embed_dim, out_channels)
        
        # 创建多个卷积层
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for i in range(num_convs):
            in_ch = in_channels if i == 0 else out_channels
            self.convs.append(nn.Conv2d(in_ch, out_channels, 3, padding=1))
            
            # 为每个层计算有效的groups
            norm_groups = get_valid_groups(out_channels, groups)
            self.norms.append(nn.GroupNorm(norm_groups, out_channels))
        
        # 创建跳跃连接卷积层（而不是在forward中动态创建）
        if self.in_channels != self.out_channels:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip_conv = None
        
        self.act = ModReLU()
    
    def forward(self, x, time_emb):
        h = x
        
        # 逐个应用卷积层
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h = norm(h)
            h = self.act(h)
            h = conv(h)
            
            # 在第一个卷积后添加时间嵌入
            if i == 0:
                print(f'{time_emb.shape=}')
                time_emb_out = self.act(time_emb)
                time_emb_out = self.time_emb_proj(time_emb_out).unsqueeze(-1).unsqueeze(-1)
                h = h + time_emb_out
        
        # 跳跃连接 - 使用预先定义的卷积层
        if self.skip_conv is not None:
            skip = self.skip_conv(x)
        else:
            skip = x
        
        return h + skip

class FrequencyAwareMultiConvBlock(nn.Module):
    """频率感知的多卷积块，结合深度可分离卷积"""
    def __init__(self, in_channels, out_channels, embed_dim, num_convs=2, groups=32):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_convs = num_convs
        
        # # 时间嵌入投影
        # self.time_emb_proj = nn.Linear(embed_dim, out_channels)

        # 时间嵌入FiLM层
        self.time_emb_film = Time_FiLMLayer(feature_dim=out_channels, condition_dim=embed_dim)

        # 创建多个卷积层，交替使用普通卷积和深度可分离卷积
        self.blocks = nn.ModuleList()
        
        for i in range(num_convs):
            in_ch = in_channels if i == 0 else out_channels
            
            # 为每个层计算有效的groups
            norm_groups = get_valid_groups(in_ch, groups)
            
            block = nn.ModuleList([
                nn.GroupNorm(norm_groups, in_ch),
                ModReLU(),
                ComplexConv2d(in_ch, out_channels, kernel_size=3, padding=1)  if i % 2 == 0 
                else SeparableConv2d(in_ch, out_channels, 3, padding=1)
            ])
            self.blocks.append(block)
        
        # 创建跳跃连接卷积层
        if self.in_channels != self.out_channels:
            self.skip_conv = ComplexConv2d(in_channels, out_channels, kernel_size=1, padding=0)  # 使用复数卷积进行跳跃连接
        else:
            self.skip_conv = None
        
        self.act = ModReLU()
        # self.act_time = nn.SiLU()
    
    def forward(self, x, time_emb):
        h = x
        
        for i, block in enumerate(self.blocks):
            norm, act, conv = block
            h = norm(h)
            h = act(h)
            h = conv(h)
            
            # 在第一个block后添加时间嵌入
            if i == 0:
                # time_emb_out = self.act_time(time_emb)
                # time_emb_out = self.time_emb_proj(time_emb_out).unsqueeze(-1).unsqueeze(-1)
                h = self.time_emb_film(features=h, conditions=time_emb)  # FiLM调制
        
        # 跳跃连接 - 使用预先定义的卷积层
        if self.skip_conv is not None:
            skip = self.skip_conv(x)
        else:
            skip = x
        
        return h + skip

class FrequencyTimeAttention(nn.Module):
    """针对频谱图的频域-时域注意力机制"""
    def __init__(self, channels, freq_dim=512, time_dim=128):
        super().__init__()
        self.channels = channels
        self.freq_dim = freq_dim
        self.time_dim = time_dim
        
        self.freq_attn = ComplexConv2d(channels, channels, kernel_size=1, padding=0)  # 使用复数卷积进行频率注意力
        self.time_attn = ComplexConv2d(channels, channels, kernel_size=1, padding=0)  # 使用复数卷积进行时间注意力

        # 确保norm的groups能整除channels
        norm_groups = get_valid_groups(channels, 32)
        self.norm = nn.GroupNorm(norm_groups, channels//2)
        
    def forward(self, x):
        B, C, H, W = x.shape
        assert C%2 == 0, "输入通道数必须为2（实部和虚部）"
        # print(f'{x.shape=}')

        # 分割实部和虚部
        real = x[:, :C//2, :, :]
        imag = x[:, C//2:, :, :]
        # print(f'{real.shape=} || {imag.shape=}')

        # 频率维度注意力（分实部和虚部计算）
        freq_weight_real = torch.mean(real, dim=3, keepdim=True)
        freq_weight_imag = torch.mean(imag, dim=3, keepdim=True)
        freq_weight_real = torch.softmax(freq_weight_real, dim=2)
        freq_weight_imag = torch.softmax(freq_weight_imag, dim=2)
        freq_attn_real = real * freq_weight_real
        freq_attn_imag = imag * freq_weight_imag
        
        # 时间维度注意力（分实部和虚部计算）
        time_weight_real = torch.mean(real, dim=2, keepdim=True)
        time_weight_imag = torch.mean(imag, dim=2, keepdim=True)
        time_weight_real = torch.softmax(time_weight_real, dim=3)
        time_weight_imag = torch.softmax(time_weight_imag, dim=3)
        time_attn_real = real * time_weight_real
        time_attn_imag = imag * time_weight_imag

        # 合并时间和频率注意力
        combined_real = self.norm(freq_attn_real + time_attn_real)
        combined_imag = self.norm(freq_attn_imag + time_attn_imag)
        combined = torch.cat([combined_real, combined_imag], dim=1)
        # print(f'{combined.shape=}')

        return x + combined



# if __name__ == "__main__":
#     test()


if __name__ == '__main__':
    import functools    
    def  marginal_prob_std( t,  sigma ):
        """ calculate std of Conditional Guassian Distribution  perturbed by t """
        t = torch.tensor( t, device='cuda' )
        return torch.sqrt( 
            ( sigma**(2 * t) - 1. )/ 2./ np.log( sigma )
        )

    def diffusion_coeff( t, sigma ): 
        """ calculate diffusion coefficient in t """
        return torch.tensor( sigma**t, device='cuda' )

    sigma = 25.0
    # construct  function wihtout parameters
    marginal_prob_std_fn = functools.partial( marginal_prob_std,  sigma=sigma ) 
    diffusion_coeff_fn = functools.partial( diffusion_coeff, sigma=sigma )

    score_model = AdjustableSTFTScoreNet(marginal_prob_std_fn,
                                        channels=[32, 64, 128, 256],  
                                        num_convs_per_block=4,
                                        use_attention=True,
                                        use_frequency_aware_conv=True )