import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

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
        self.depthwise = nn.Conv2d(in_channels, in_channels, 
                                  kernel_size, stride=stride, 
                                  padding=padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

def get_valid_groups(num_channels, max_groups=32):
    """获取有效的group数量"""
    # 生成从max_groups到1（不包括0）的列表，找到第一个能整除num_channels的group数量
    for g in range(max_groups, 0, -1):
        if num_channels % g == 0:
            return g
    return 1  # 退化为instance norm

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
            self.convs.append( nn.Conv2d(in_ch, out_channels, 3, padding=1) ) 
            
            # 为每个层计算有效的groups
            norm_groups = get_valid_groups(out_channels, groups)
            self.norms.append( nn.GroupNorm(norm_groups, out_channels) ) 
        
        # 创建跳跃连接卷积层（而不是在forward中动态创建）
        if self.in_channels != self.out_channels:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip_conv = None
        
        self.act = nn.SiLU()
    
    def forward(self, x, time_emb):
        h = x
        
        # 逐个应用卷积层
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h = norm(h)
            h = self.act(h)
            h = conv(h)
            
            # 在第一个卷积后添加时间嵌入
            if i == 0:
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
        
        # 时间嵌入投影
        self.time_emb_proj = nn.Linear(embed_dim, out_channels)
        
        # 创建多个卷积层，交替使用普通卷积和深度可分离卷积
        self.blocks = nn.ModuleList()
        
        for i in range(num_convs):
            in_ch = in_channels if i == 0 else out_channels
            
            # 为每个层计算有效的groups
            norm_groups = get_valid_groups(in_ch, groups)
            
            block = nn.ModuleList([
                nn.GroupNorm(norm_groups, in_ch),
                nn.SiLU(),
                nn.Conv2d(in_ch, out_channels, 3, padding=1) if i % 2 == 0 
                else SeparableConv2d(in_ch, out_channels, 3, padding=1)
            ])
            self.blocks.append(block)
        
        # 创建跳跃连接卷积层
        if self.in_channels != self.out_channels:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip_conv = None
        
        self.act = nn.SiLU()
    
    def forward(self, x, time_emb):
        h = x
        
        for i, block in enumerate(self.blocks):
            norm, act, conv = block
            h = norm(h)
            h = act(h)
            h = conv(h)
            
            # 在第一个block后添加时间嵌入
            if i == 0:
                time_emb_out = self.act(time_emb)
                time_emb_out = self.time_emb_proj(time_emb_out).unsqueeze(-1).unsqueeze(-1)
                h = h + time_emb_out
        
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
        
        self.freq_attn = nn.Conv2d(channels, channels, 1)
        self.time_attn = nn.Conv2d(channels, channels, 1)
        
        # 确保norm的groups能整除channels
        norm_groups = get_valid_groups(channels, 32)
        self.norm = nn.GroupNorm(norm_groups, channels)
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # 频率维度注意力
        freq_weight = torch.mean(x, dim=3, keepdim=True)
        freq_weight = torch.softmax(freq_weight, dim=2)
        freq_attn_out = x * freq_weight.expand_as(x)
        
        # 时间维度注意力
        time_weight = torch.mean(x, dim=2, keepdim=True)
        time_weight = torch.softmax(time_weight, dim=3)
        time_attn_out = x * time_weight.expand_as(x)
        
        combined = self.norm(freq_attn_out + time_attn_out)
        return x + combined

class DownSample(nn.Module):
    """仅对频率维度下采样的层（保持时间维度不变）"""
    def __init__(self, channels):
        super().__init__()
        # 只在频率维度进行下采样，时间维度保持不变
        self.downsample = nn.Conv2d(channels, channels, 
                                  kernel_size=(3, 1), 
                                  stride=(2, 1), 
                                  padding=(1, 0))
    
    def forward(self, x):
        return self.downsample(x)

class UpSample(nn.Module):
    """仅对频率维度上采样的层（保持时间维度不变）"""
    def __init__(self, channels):
        super().__init__()
        # 只在频率维度进行上采样，时间维度保持不变
        self.upsample = nn.ConvTranspose2d(
            channels, channels, 
            kernel_size=(4, 1), 
            stride=(2, 1), 
            padding=(1, 0))
    
    def forward(self, x):
        return self.upsample(x)

class AdjustableSTFTScoreNet(nn.Module):
    """完全修正版STFT优化U-Net网络 - 输入输出形状完全一致"""
    def __init__(self, 
                 marginal_prob_std, 
                 channels=[32, 64, 128, 256], 
                 embed_dim=256,
                 freq_dim=512,
                 time_dim=128,
                 num_convs_per_block=2,
                 use_attention=True,
                 use_separable_conv=True):
        super().__init__()
        self.channels = channels
        self.embed_dim = embed_dim
        self.freq_dim = freq_dim
        self.time_dim = time_dim
        self.num_convs_per_block = num_convs_per_block
        self.use_attention = use_attention
        self.use_separable_conv = use_separable_conv
        self.marginal_prob_std = marginal_prob_std
        self.device = None 
        
        # 时间编码
        self.time_embed = TimeEncoding(embed_dim)
        
        # 初始卷积层 - 接受 4 个输入通道（x + cond）
        self.init_conv = nn.Conv2d(4, channels[0], 3, padding=1)
        
        # 编码器 - 不进行下采样，保持频率维度
        self.encoder_blocks = nn.ModuleList()
        
        in_ch = channels[0]
        for level, out_ch in enumerate(channels):
            # 选择合适的块类型
            if use_separable_conv:
                BlockType = FrequencyAwareMultiConvBlock
            else:
                BlockType = MultiConvBlock
            
            conv_blocks = nn.ModuleList([
                BlockType(in_ch if i == 0 else out_ch, out_ch, embed_dim, 
                         num_convs=num_convs_per_block)
                for i in range(2)  # 每层包含2个这样的块
            ])
            
            # 在适当层级添加注意力
            if use_attention and level >= 1:
                conv_blocks.append(FrequencyTimeAttention(out_ch, freq_dim, time_dim))
            
            self.encoder_blocks.append(conv_blocks)
            in_ch = out_ch
        
        # 中间处理块
        mid_ch = channels[-1]
        self.mid_block1 = BlockType(mid_ch, mid_ch, embed_dim, 
                                   num_convs=max(2, num_convs_per_block))
        if use_attention:
            self.mid_attention = FrequencyTimeAttention(mid_ch, freq_dim, time_dim)
        self.mid_block2 = BlockType(mid_ch, mid_ch, embed_dim, 
                                   num_convs=max(2, num_convs_per_block))
        
        # 解码器 - 不进行上采样，保持频率维度
        self.decoder_blocks = nn.ModuleList()
        reversed_channels = list(reversed(channels))
        
        for level, (in_ch, out_ch) in enumerate(zip(reversed_channels[:-1], reversed_channels[1:])):
            # 残差块
            conv_blocks = nn.ModuleList([
                BlockType(in_ch if i == 0 else out_ch, out_ch, embed_dim, 
                         num_convs=num_convs_per_block)
                for i in range(2)
            ])
            
            # 添加注意力
            if use_attention and len(channels) - 1 - level >= 1:
                conv_blocks.append(FrequencyTimeAttention(out_ch, freq_dim, time_dim))
            
            self.decoder_blocks.append(conv_blocks)
        
        # 最终输出层 - 输出通道数为与输入x相同
        final_norm_groups = get_valid_groups(channels[0], 32)
        # final_norm_groups = 2
        self.final_norm = nn.GroupNorm(final_norm_groups, channels[0])
        self.final_act = nn.SiLU()

        # 输出通道数为2，与输入x保持一致
        self.final_conv = nn.Conv2d(channels[0], 2, 3, padding=1)

    def to(self, device):
        self.device = device
        return super().to(device)

    def forward(self, x, t, cond):
        # 确保所有输入都在同一设备上
        # device = next(self.parameters()).device  # 获取模型参数的设备

        # assert x.device == t.device == cond.device == self.device, \
        #     f"设备不匹配: x={x.device}, t={t.device}, cond={cond.device}, model={self.device}"
        assert x.device == t.device == cond.device, \
            f"设备不匹配: x={x.device}, t={t.device}, cond={cond.device}'"

        # 时间嵌入
        time_emb = self.time_embed(t)
        
        # 拼接输入和条件
        original_x_shape = x.shape[2:]  # 保存原始形状 (H, W)
        
        # 检查输入形状是否一致
        assert x.shape[2:] == cond.shape[2:], f"输入和条件形状不一致: {x.shape[2:]} vs {cond.shape[2:]}"
        
        # 拼接输入，在通道 c 维度
        x_input = torch.cat([x, cond], dim=1)
        
        # 初始卷积
        x = self.init_conv(x_input)
        
        # 存储跳跃连接
        encoder_outputs = []
        
        # 编码器 - 保持频率维度不变
        for i, block in enumerate(self.encoder_blocks):
            # 处理当前层级的块
            for layer in block:
                if isinstance(layer, (MultiConvBlock, FrequencyAwareMultiConvBlock)):
                    x = layer(x, time_emb)
                elif isinstance(layer, FrequencyTimeAttention):
                    x = layer(x)
                else:
                    x = layer(x)
            
            # 保存用于跳跃连接的输出
            encoder_outputs.append(x)
        
        # 中间处理
        x = self.mid_block1(x, time_emb)
        if hasattr(self, 'mid_attention'):
            x = self.mid_attention(x)
        x = self.mid_block2(x, time_emb)
        
        # 解码器 - 保持频率维度不变
        for i, block in enumerate(self.decoder_blocks):
            # 添加跳跃连接
            skip_idx = len(encoder_outputs) - 1 - i
            if skip_idx >= 0:
                skip = encoder_outputs[skip_idx]
                # 确保跳跃连接形状匹配
                if skip.shape[2:] != x.shape[2:]:
                    skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear', align_corners=False)
                x = x + skip  # 直接相加，因为形状相同
            
            # 处理当前层级的块
            for layer in block:
                if isinstance(layer, (MultiConvBlock, FrequencyAwareMultiConvBlock)):
                    x = layer(x, time_emb)
                elif isinstance(layer, FrequencyTimeAttention):
                    x = layer(x)
                else:
                    x = layer(x)
        
        # 最终输出
        x = self.final_norm(x)
        x = self.final_act(x)
        x = self.final_conv(x)
        
        # 调整输出形状以匹配输入x的形状
        if x.shape[2:] != original_x_shape:
            x = F.interpolate(x, size=original_x_shape, mode='bilinear', align_corners=False)
        
        # 归一化输出
        x = x / self.marginal_prob_std(t)[:, None, None, None]
        
        return x


def test_shape_consistency():
    """测试输入输出形状一致性"""
    print("=" * 60)
    print("测试输入输出形状一致性")
    print("=" * 60)
    
    def marginal_prob_std(t):
        return torch.sqrt((0.5 ** (2 * t) - 1.) / (2. * torch.log(torch.tensor(0.5))))
    
    batch_size = 2
    x = torch.randn(batch_size, 1, 512, 128)  # 输入为1通道
    t = torch.rand(batch_size)
    cond = torch.randn(batch_size, 1, 512, 128)  # 条件为1通道
    
    print(f"输入x形状: {x.shape}")
    print(f"条件cond形状: {cond.shape}")
    print(f"时间t形状: {t.shape}")
    
    try:
        net = AdjustableSTFTScoreNet(
            marginal_prob_std,
            channels=[16, 32, 64, 128],  # 使用较小的通道数进行测试
            num_convs_per_block=2,
            use_attention=True,
            use_separable_conv=True
        )
        
        # 检查初始设备状态
        print(f"模型参数设备: {next(net.parameters()).device}")
        print(f"输入x设备: {x.device}")
        print(f"输入t设备: {t.device}")
        print(f"输入cond设备: {cond.device}")
        
        # 将模型移动到GPU（如果可用）
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        net = net.to(device)
        
        # 将输入也移动到相同设备
        x = x.to(device)
        t = t.to(device)
        cond = cond.to(device)
        
        print(f"移动后模型参数设备: {next(net.parameters()).device}")
        print(f"移动后输入x设备: {x.device}")
        print(f"移动后输入t设备: {t.device}")
        print(f"移动后输入cond设备: {cond.device}")
        
        # 执行前向传播
        output = net(x, t, cond)
        print(f"输出形状: {output.shape}")
        print(f"输入形状: {x.shape}")
        print(f"✓ 输入输出形状一致: {output.shape == x.shape}")
        
        # 计算参数量
        total_params = sum(p.numel() for p in net.parameters())
        print(f"总参数数量: {total_params:,}")
        print("✓ 设备匹配测试通过")
        
    except Exception as e:
        print(f"✗ 形状一致性测试失败: {str(e)}")
        import traceback
        traceback.print_exc()

def test_device_mismatch_error():
    """测试设备不匹配的情况"""
    print("\n" + "=" * 60)
    print("测试设备不匹配错误")
    print("=" * 60)
    
    def marginal_prob_std(t):
        return torch.sqrt((0.5 ** (2 * t) - 1.) / (2. * torch.log(torch.tensor(0.5))))
    
    if torch.cuda.is_available():
        batch_size = 1
        x = torch.randn(batch_size, 1, 96, 32)  # CPU张量
        t = torch.rand(batch_size)              # CPU张量
        cond = torch.randn(batch_size, 1, 96, 32)  # CPU张量
        
        net = AdjustableSTFTScoreNet(
            marginal_prob_std,
            channels=[8, 16, 32],  # 更小的配置用于测试
            num_convs_per_block=2,
            use_attention=False,
            use_separable_conv=False
        )
        
        # 将模型移动到GPU
        net = net.cuda()
        
        print("模型在GPU上，输入在CPU上 - 这会导致错误")
        try:
            output = net(x, t, cond)  # 这会引发设备不匹配错误
            print(f"✗ 未捕获到预期的设备不匹配错误，输出形状: {output.shape}")
        except AssertionError as e:
            if "设备不匹配" in str(e):
                print(f"✓ 成功捕获设备不匹配错误: {str(e)}")
            else:
                print(f"✗ 捕获到了错误但不是设备不匹配错误: {str(e)}")
        except Exception as e:
            print(f"✗ 捕获到了其他类型的错误: {str(e)}")
        
        print("\n现在将输入也移动到GPU:")
        try:
            x_gpu = x.cuda()
            t_gpu = t.cuda()
            cond_gpu = cond.cuda()
            output = net(x_gpu, t_gpu, cond_gpu)
            print(f"✓ 成功执行，输出形状: {output.shape}")
        except Exception as e:
            print(f"✗ 即使在GPU上仍有错误: {str(e)}")
    else:
        print("CUDA不可用，跳过设备不匹配测试")

def test_model_device_consistency():
    """测试模型内部设备一致性"""
    print("\n" + "=" * 60)
    print("测试模型内部设备一致性")
    print("=" * 60)
    
    def marginal_prob_std(t):
        return torch.sqrt((0.5 ** (2 * t) - 1.) / (2. * torch.log(torch.tensor(0.5))))
    
    # 创建一个小模型用于测试
    net = AdjustableSTFTScoreNet(
        marginal_prob_std,
        channels=[4, 8, 16],  # 小模型
        num_convs_per_block=2,
        use_attention=True,
        use_separable_conv=True
    )
    
    # 检查所有参数的设备
    all_devices = set()
    for name, param in net.named_parameters():
        all_devices.add(param.device)
        print(f"{name}: {param.device}")
    
    print(f"\n模型参数分布在设备: {all_devices}")
    
    # 移动到GPU
    if torch.cuda.is_available():
        net = net.cuda()
        
        all_devices = set()
        for name, param in net.named_parameters():
            all_devices.add(param.device)
        
        print(f"\n移动到GPU后参数分布在设备: {all_devices}")
        
        # 测试小输入
        x = torch.randn(1, 1, 64, 16).cuda()
        t = torch.rand(1).cuda()
        cond = torch.randn(1, 1, 64, 16).cuda()
        
        try:
            output = net(x, t, cond)
            print(f"✓ GPU前向传播成功，输出形状: {output.shape}")
        except Exception as e:
            print(f"✗ GPU前向传播失败: {str(e)}")
    else:
        print("CUDA不可用，跳过GPU测试")

def run_comprehensive_tests():
    """运行综合测试"""
    print("=" * 80)
    print("开始综合测试")
    print("=" * 80)
    
    test_shape_consistency()
    test_device_mismatch_error()
    test_model_device_consistency()
    
    print("\n" + "=" * 80)
    print("所有测试完成！")
    print("=" * 80)

# if __name__ == "__main__":
#     run_comprehensive_tests()
