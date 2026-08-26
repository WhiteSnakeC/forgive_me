# coding=utf-8
# Copyright 2020 The Google Research Authors.
# 版权信息：Google Research，Apache 2.0 许可证

"""All functions related to loss computation and optimization.
模块说明：包含损失计算和优化相关的所有函数。
"""

import torch
import torch.optim as optim
import numpy as np
from models import utils as mutils
from sde_lib import RectifiedFlow


def get_optimizer(config, params):
    """根据配置返回一个优化器对象（基于PyTorch）。

    Args:
        config: 配置对象，包含优化器参数（如优化器类型、学习率等）。
        params: 模型参数（可迭代对象），用于优化器。

    Returns:
        optimizer: 配置好的PyTorch优化器。
    """
    if config.optim.optimizer == 'Adam':
        # 使用Adam优化器，支持学习率、betas、eps、权重衰减等参数
        optimizer = optim.Adam(params,
                               lr=config.optim.lr,
                               betas=(config.optim.beta1, 0.999),
                               eps=config.optim.eps,
                               weight_decay=config.optim.weight_decay)
    else:
        # 目前仅支持Adam，若配置其他优化器则报错
        raise NotImplementedError(
            f'Optimizer {config.optim.optimizer} not supported yet!')

    return optimizer


def optimization_manager(config):
    """返回一个优化函数，该函数支持学习率预热和梯度裁剪。

    Args:
        config: 配置对象，包含优化参数（学习率、预热步数、梯度裁剪阈值）。

    Returns:
        optimize_fn: 优化函数，调用时会执行梯度更新、预热和裁剪。
    """

    def optimize_fn(optimizer, params, step, lr=config.optim.lr,
                    warmup=config.optim.warmup,
                    grad_clip=config.optim.grad_clip):
        """执行一步优化：预热学习率、梯度裁剪、参数更新。

        Args:
            optimizer: PyTorch优化器。
            params: 模型参数（用于梯度裁剪）。
            step: 当前训练步数（从0开始）。
            lr: 基础学习率。
            warmup: 预热步数，若>0则在warmup步内线性增加学习率。
            grad_clip: 梯度裁剪的最大范数，若>=0则执行裁剪。
        """
        if warmup > 0:
            # 预热阶段：学习率 = lr * min(step / warmup, 1.0)
            for g in optimizer.param_groups:
                g['lr'] = lr * np.minimum(step / warmup, 1.0)
        if grad_clip >= 0:
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
        optimizer.step()  # 更新参数

    return optimize_fn


def get_rectified_flow_loss_fn(sde, train, reduce_mean=True, eps=1e-3):
    """
    构建Rectified Flow的训练/评估损失函数。

    Rectified Flow通过插值路径学习从噪声分布到数据分布的速度场。

    Args:
        sde: RectifiedFlow对象，包含噪声分布、时间调度等。
        train: 是否为训练模式（影响模型的前向模式，如dropout等）。
        reduce_mean: 若True，损失在数据维度上平均；否则求和（通常使用平均）。
        eps: 最小时间步，避免t=0处的数值不稳定。

    Returns:
        loss_fn: 损失函数，接受模型和数据批次，返回标量损失。
    """
    # 定义规约操作：平均或求和（带0.5系数，但通常用平均）
    reduce_op = torch.mean if reduce_mean else lambda *args, **kwargs: 0.5 * torch.sum(*args, **kwargs)

    def loss_fn(model, batch):
        """计算Rectified Flow的损失。

        Args:
            model: 速度场预测模型（神经网络）。
            batch: 数据批次。若sde.reflow_flag为True，batch应为一个元组(z0, data)；
                   否则batch为真实数据，z0由sde.get_z0生成。

        Returns:
            loss: 标量损失值。
        """
        # ---- 处理初始噪声 z0 ----
        if sde.reflow_flag:
            # Reflow模式：batch[0]是初始噪声，batch[1]是真实数据
            # z0 = batch[0]   # 受扰数据噪声
            # data = batch[1] # 未受扰数据
            z0 = batch[1]   # 受扰数据
            data = batch[0] # 未受扰数据
            batch = data.detach().clone()  # 后续batch只用作数据
        else:
            # 标准训练：从sde中生成随机噪声（如高斯分布）
            z0 = sde.get_z0(batch).to(batch.device)

        # ---- 采样时间 t ----
        if sde.reflow_flag:
            # Reflow模式下有多种时间采样策略
            if sde.reflow_t_schedule == 't0':
                # 蒸馏策略：固定 t = eps（接近0）
                t = torch.zeros(batch.shape[0], device=batch.device) * (sde.T - eps) + eps
            elif sde.reflow_t_schedule == 't1':
                # 反向蒸馏：固定 t = T - eps（接近1）
                t = torch.ones(batch.shape[0], device=batch.device) * (sde.T - eps) + eps
            elif sde.reflow_t_schedule == 'uniform':
                # 均匀采样时间
                t = torch.rand(batch.shape[0], device=batch.device) * (sde.T - eps) + eps
            elif type(sde.reflow_t_schedule) == int:
                # 离散时间步蒸馏：均匀采样 k 个离散时间点之一
                k = sde.reflow_t_schedule
                t = torch.randint(0, k, (batch.shape[0],), device=batch.device) * (sde.T - eps) / k + eps
            else:
                assert False, 'Not implemented'
        else:
            # 标准训练：均匀采样时间
            t = torch.rand(batch.shape[0], device=batch.device) * (sde.T - eps) + eps

        # ---- 构造插值路径和速度目标 ----
        # print(f'{batch.shape=}')
        # 扩展t到与图像相同的维度 (batch, channels, height, width)
        t_expand = t.view(-1, 1, 1, 1).repeat(1, batch.shape[1], batch.shape[2], batch.shape[3])
        # 线性插值：x_t = t * x_data + (1 - t) * z0
        perturbed_data = t_expand * batch + (1. - t_expand) * z0
        # 目标速度场：dx/dt = data - z0
        target = batch - z0

        # ---- 模型预测速度场 ----
        model_fn = mutils.get_model_fn(model, train=train)  # 获取可调用模型
        # 模型输入：插值后的样本，时间t乘以999（可能是为了数值缩放匹配）
        score = model_fn(perturbed_data, t * 999)

        # ---- 计算损失 ----
        if sde.reflow_flag:
            # Reflow模式下支持多种损失函数
            if sde.reflow_loss == 'l2':
                # L2损失（均方误差）
                losses = torch.square(score - target)
            elif sde.reflow_loss == 'lpips':
                # 感知损失（LPIPS），仅当固定t≈0时使用
                assert sde.reflow_t_schedule == 't0'
                # 使用LPIPS比较预测图像（z0 + score）与真实数据
                losses = sde.lpips_model(z0 + score, batch)
            elif sde.reflow_loss == 'lpips+l2':
                # 联合LPIPS和L2损失
                assert sde.reflow_t_schedule == 't0'
                lpips_losses = sde.lpips_model(z0 + score, batch).view(batch.shape[0], 1)
                l2_losses = torch.square(score - target).view(batch.shape[0], -1).mean(dim=1, keepdim=True)
                losses = lpips_losses + l2_losses
            else:
                assert False, 'Not implemented'
        else:
            # 标准Rectified Flow：L2损失
            losses = torch.square(score - target)

        # 对每个样本的所有维度进行规约（求和或平均）
        losses = reduce_op(losses.reshape(losses.shape[0], -1), dim=-1)
        # 批次内平均，得到最终损失
        loss = torch.mean(losses)
        return loss

    return loss_fn


def get_step_fn(sde, train, optimize_fn=None, reduce_mean=False,
                continuous=True, likelihood_weighting=False):
    """创建一步训练/评估函数。

    该函数封装了单步的前向计算、损失计算、反向传播（训练时）和优化。

    Args:
        sde: SDE对象（此处应为RectifiedFlow）。
        train: 若True，返回训练步函数（含梯度更新）；否则返回评估步函数（无梯度）。
        optimize_fn: 优化函数（由optimization_manager返回），仅在train=True时使用。
        reduce_mean: 是否在损失计算中对数据维度平均（传递给底层损失函数）。
        continuous: 是否使用连续时间SDE。若True，使用get_sde_loss_fn（未在此文件中定义）；
                    若False且sde是RectifiedFlow，则使用get_rectified_flow_loss_fn。
        likelihood_weighting: 是否使用似然加权（仅当continuous=True时有效）。

    Returns:
        step_fn: 一步函数，接受(state, batch)并返回损失值。
    """
    if continuous:
        # 连续时间SDE损失（此处假设get_sde_loss_fn已定义，但本文件未提供，实际项目中存在）
        loss_fn = get_sde_loss_fn(sde, train, reduce_mean=reduce_mean,
                                  continuous=True, likelihood_weighting=likelihood_weighting)
    else:
        # 离散时间或特定SDE：目前仅支持RectifiedFlow
        assert not likelihood_weighting, "Likelihood weighting is not supported for original SMLD/DDPM training."
        if isinstance(sde, RectifiedFlow):
            loss_fn = get_rectified_flow_loss_fn(sde, train, reduce_mean=reduce_mean)
        else:
            raise ValueError(f"Discrete training for {sde.__class__.__name__} is not recommended.")

    def step_fn(state, batch):
        """执行一步训练或评估。

        Args:
            state: 字典，包含模型、优化器（训练时）、EMA状态、当前步数等。
            batch: 数据批次（或包含(z0, data)的元组，取决于损失函数）。

        Returns:
            loss: 当前批次的平均损失值。
        """
        model = state['model']
        if train:
            # 训练模式：需要计算梯度并更新参数
            optimizer = state['optimizer']
            optimizer.zero_grad()          # 清零梯度
            loss = loss_fn(model, batch)   # 前向计算损失
            loss.backward()                # 反向传播
            optimize_fn(optimizer, model.parameters(), step=state['step'])  # 优化器更新
            state['step'] += 1             # 步数加1
            state['ema'].update(model.parameters())  # 更新指数移动平均（EMA）
        else:
            # 评估模式：不计算梯度，使用EMA参数以获得更稳定的性能
            with torch.no_grad():
                ema = state['ema']
                ema.store(model.parameters())       # 保存当前模型参数
                ema.copy_to(model.parameters())     # 将EMA参数复制到模型
                loss = loss_fn(model, batch)        # 计算损失
                ema.restore(model.parameters())     # 恢复原始模型参数

        return loss

    return step_fn