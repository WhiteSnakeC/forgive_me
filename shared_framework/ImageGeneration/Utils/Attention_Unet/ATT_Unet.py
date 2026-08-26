from abc import abstractmethod
import sys
sys.path.append("..")
import math
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from .fp16_Util import convert_module_to_f16, convert_module_to_f32
from .nn import (
    SiLU,
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
    checkpoint,
)


class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb):
        # 遍历序列中的所有模块
        for layer in self:
            # 如果有模块是 TimestepBlock 或继承自 TimestepBlock 则执行时间嵌入操作
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            # 如果不是继承自 TimestepBlock，则当作普通模块处理
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2):
        super().__init__()
        self.channels = channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, channels, channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2):
        super().__init__()
        self.channels = channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(dims, channels, channels, 3, stride=stride, padding=1)
        else:
            self.op = avg_pool_nd(stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.

    :param channels:     the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout:      the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv:     if True and out_channels is specified, use a spatial
            convolution instead of a smaller 1x1 convolution to change the
            channels in the skip connection.
    :param dims:         determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    """

    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.

        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h


class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.

    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(self, channels, num_heads=1, use_checkpoint=False):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.use_checkpoint = use_checkpoint

        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        self.attention = QKVAttention()
        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        return checkpoint(self._forward, (x,), self.parameters(), self.use_checkpoint)

    def _forward(self, x):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x))
        qkv = qkv.reshape(b * self.num_heads, -1, qkv.shape[2])
        h = self.attention(qkv)

        h = h.reshape(b, -1, h.shape[-1])
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)  # 带残差的注意力机制


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention.
    """

    def forward(self, qkv):
        """
        Apply QKV attention.

        :param qkv: an [N x (C * 3) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x C x T] tensor after attention.
        """
        ch = qkv.shape[1] // 3
        q, k, v = th.split(qkv, ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts", q * scale, k * scale
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        return th.einsum("bts,bcs->bct", weight, v)

    @staticmethod
    def count_flops(model, _x, y):
        """
        A counter for the `thop` package to count the operations in an
        attention operation.

        Meant to be used like:

            macs, params = thop.profile(
                model,
                inputs=(inputs, timestamps),
                custom_ops={QKVAttention: QKVAttention.count_flops},
            )

        """
        b, c, *spatial = y[0].shape
        num_spatial = int(np.prod(spatial))
        # We perform two matmuls with the same number of ops.
        # The first computes the weight matrix, the second computes
        # the combination of the value vectors.
        matmul_ops = 2 * b * (num_spatial ** 2) * c
        model.total_ops += th.DoubleTensor([matmul_ops])


class UNetModel(nn.Module):
    """
    The full UNet model with attention and timestep embedding.

    :param in_channels:     channels in the input Tensor.       defaults value is 1
    :param model_channels:  base channel count for the model.   first layer output of the Unet model
    :param out_channels:    channels in the output Tensor.      模型输出模型
    :param num_res_blocks:  number of residual blocks per downsample. 每次下采样的残差块数量
    :param attention_resolutions: a collection of downsample rates at which
                                attention will take place. May be a set, list, or tuple.
                                For example, if this contains 4, then at 4x downsampling, attention
                                will be used. 就是在几倍下采样率的编码器中加入注意力模块
    :param dropout:         the dropout probability.
    :param channel_mult:    channel multiplier for each level of the UNet.
    :param conv_resample:   if True, use learned convolutions for upsampling and downsampling.
    :param dims:            determines if the signal is 1D, 2D, or 3D.
    :param num_classes:     if specified (as an int), then this model will be
                            class-conditional with `num_classes` classes.
    :param use_checkpoint:  use gradient checkpointing to reduce memory usage.
    :param num_heads:       the number of attention heads in each attention layer.
    """

    def __init__(
        self,
        in_channels=1,
        model_channels=64,
        out_channels=1,
        num_res_blocks=3,
        attention_resolutions = "16,8",
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        num_classes=None,
        use_checkpoint=False,
        num_heads=4,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.num_heads = num_heads
        self.num_heads_upsample = num_heads_upsample
        # 时间嵌入的维度为什么是模型维度的4倍呢 ？？？
        time_embed_dim = model_channels * 4
        # 时间嵌入部分模块的设置
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )
        # 离散条件嵌入模块的设置
        #  num_embeddings：离散类别的总数 
        #  embedding_dim : 每个类别需要映射到的目标维度
        if self.num_classes is not None:
            self.label_emb = nn.Embedding(num_embeddings=num_classes, 
                                          embedding_dim=time_embed_dim)
        # 输入（下采样）部分的模块设置
        self.input_blocks = nn.ModuleList(
            [
                # 将 conv_nd 层传入 TimestepEmbedSequential 容器
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        input_block_chans = [model_channels]    
        ch = model_channels
        ds = 1  # 下采样比例
        
        # 通过遍历不同下采样倍率的方式实现多层下采样/输入编码块的设置
        # level: U-net层数索引，表示第几层编码或解码块
        # mult   每层编码的通道数的倍乘倍数
        for level, mult in enumerate(channel_mult):
            # 遍历对每一个残差块进行设置
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                # print(f'==={level=} || {mult=} || resblock {len(input_block_chans)=}')
                ch = mult * model_channels

                if ds in attention_resolutions:     
                    layers.append(
                        AttentionBlock(
                            ch, use_checkpoint=use_checkpoint, num_heads=num_heads
                        )
                    )
                    # print(f'==={level=} || {mult=} || attention ds= {ds}')
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                # 保存当前输出模块输出的数据维度
                input_block_chans.append(ch)
            # 如果不是输入编码快的最后一个部分，则需要添加下采样操作 
            if level != len(channel_mult) - 1:
                self.input_blocks.append(
                    TimestepEmbedSequential(Downsample(ch, conv_resample, dims=dims))
                )
                input_block_chans.append(ch)
                # print(f'dowmSampling begin {ds=}')
                ds *= 2
        # 中层/瓶颈编码块部分的网络模块
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(ch, use_checkpoint=use_checkpoint, num_heads=num_heads),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        # 上采样/输出编码块部分的网络模块
        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                layers = [
                    ResBlock(
                        ch + input_block_chans.pop(),
                        time_embed_dim,
                        dropout,
                        out_channels=model_channels * mult,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = model_channels * mult
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                        )
                    )
                if level and i == num_res_blocks:
                    layers.append(Upsample(ch, conv_resample, dims=dims))
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))

        self.out = nn.Sequential(
            normalization(ch),
            SiLU(),
            zero_module(conv_nd(dims, model_channels, out_channels, 3, padding=1)),
        )
    
    def convert_to_fp16(self):
        """
        Convert the torso of the model to float16.
        """
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """
        Convert the torso of the model to float32.
        """
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)
        self.output_blocks.apply(convert_module_to_f32)

    @property
    def inner_dtype(self):
        """
        Get the dtype used by the torso of the model.
        """
        return next(self.input_blocks.parameters()).dtype

    def AdaptiveAvgPool(self,   target_dim,  input_batch):
        """
        改善输入数据形状
        """
        adaptive_pool = nn.AdaptiveAvgPool2d( target_dim )
        return adaptive_pool( input_batch )

    def forward(self, x, timesteps, y=None):
        """
        Apply the model to an input batch.

        :param x:   an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param y:   an [N] Tensor of labels, if class-conditional.
        :return:    an [N x C x ...] Tensor of outputs.
        """
        # make sure condition shape equals to x shape
        # print(f'{y.shape=} || {x.shape=}')
        assert y.shape  == x.shape 
        # 保存输入的原始尺寸
        orignal_size = tuple(x[0][0].shape)
        x = th.cat( [x, y], dim=1 )
        # 用于保存下采样过程的特征用于上采样过程特征连接
        hs = []
        # 时间嵌入
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        # 条件传入
        if self.num_classes is not None:
            # print(f'y shape: {y.shape}')
            # print(f'x.shape[0] shape: {x.shape[0]}')
            # assert y.shape == (x.shape[0],)
            assert y.shape == x.shape     # x和label y 的batch size要一致
            emb = emb + self.label_emb(y)

        # h = x.type(self.inner_dtype)
        h = x.detach().clone().requires_grad_(True).float()
        # print(f'{h.shape=}')
        # print(f'hahaha-------------0--o?')
        # print(f'{self.input_blocks=}')

        # 将数据的 H和W 改变为 256，64
        h = self.AdaptiveAvgPool(target_dim=(256, 64) , input_batch=h)  
   
        for module in self.input_blocks:
            h = module(h, emb)
            hs.append(h)
        h = self.middle_block(h, emb)
        for module in self.output_blocks:
            cat_in = th.cat([h, hs.pop()], dim=1)
            h = module(cat_in, emb)
        h = h.type(x.dtype)

        # 将数据恢复为原始尺寸
        h = self.AdaptiveAvgPool(target_dim=orignal_size , input_batch=h)  
        return self.out(h)

    def get_feature_vectors(self, x, timesteps, y=None):
        """
        Apply the model and return all of the intermediate tensors.

        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param y: an [N] Tensor of labels, if class-conditional.
        :return: a dict with the following keys:
                 - 'down': a list of hidden state tensors from downsampling.
                 - 'middle': the tensor of the output of the lowest-resolution
                             block in the model.
                 - 'up': a list of hidden state tensors from upsampling.
        """
        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        if self.num_classes is not None:
            assert y.shape == (x.shape[0],)
            emb = emb + self.label_emb(y)
        result = dict(down=[], up=[])
        h = x.type(self.inner_dtype)
        for module in self.input_blocks:
            h = module(h, emb)
            hs.append(h)
            result["down"].append(h.type(x.dtype))
        h = self.middle_block(h, emb)
        result["middle"] = h.type(x.dtype)
        for module in self.output_blocks:
            cat_in = th.cat([h, hs.pop()], dim=1)
            h = module(cat_in, emb)
            result["up"].append(h.type(x.dtype))
        return result

if __name__ == "__main__":
        # 创建一个UNet模型实例
    print("正在创建UNet模型实例...")
    unet_model = UNetModel(
        in_channels=6,          # 输入通道数，如RGB图像
        model_channels=64,      # 模型基础通道数
        out_channels=3,         # 输出通道数
        num_res_blocks=2,       # 每层的残差块数量
        attention_resolutions=[1,2,4],  # 注意力分辨率
        dropout=0.1,            # Dropout概率
        channel_mult=(1, 2, 4), # 通道倍乘因子
        num_classes=None,         # 分类数量（如果需要条件生成）
        num_heads=4,            # 注意力头数
        dims=2                  # 2D图像
    )

    print(f"UNet模型创建成功！")
    print(f"模型参数数量: {sum(p.numel() for p in unet_model.parameters()):,}")

    # 创建示例输入张量
    batch_size = 4
    input_tensor = th.randn(batch_size, 3, 32, 32)  # 批量大小为4，3通道，32x32图像
    timesteps = th.randint(0, 1000, (batch_size,))   # 随机时间步
    condition = th.randn(batch_size, 3, 32, 32)      # 条件张量

    print(f"输入张量形状: {input_tensor.shape}")
    print(f"时间步张量形状: {timesteps.shape}")
    print(f"条件张量形状: {condition.shape}")

    # 运行前向传播
    print("正在运行前向传播...")
    with th.no_grad():
        output = unet_model(input_tensor, timesteps, condition)

    print(f"输出张量形状: {output.shape}")
    print("UNet模型实例化和前向传播完成！")



