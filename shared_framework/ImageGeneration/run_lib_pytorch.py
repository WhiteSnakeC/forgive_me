# coding=utf-8
# Copyright 2020 The Google Research Authors.
# 版权信息：Google Research，Apache 2.0 许可证

# pylint: skip-file
"""Training and evaluation for score-based generative models. """
# 模块说明：用于训练和评估基于分数的生成模型（纯 PyTorch 版本，已移除 TensorFlow 依赖）

import gc
import io
import os
import time
import glob
import logging

import numpy as np
import torch
from torch.utils import tensorboard
from torchvision.utils import make_grid, save_image

# 项目内部模块
from models import ncsnpp
import losses
import sampling
from models import utils as mutils
from models.ema import ExponentialMovingAverage
import datasets
import evaluation   # 注意：该模块内部可能仍有 TensorFlow 依赖，下方调用处已注释
import likelihood
import sde_lib
from absl import flags
from utils import save_checkpoint, restore_checkpoint
from tqdm import tqdm

FLAGS = flags.FLAGS


def train(config, workdir):
    """Runs the training pipeline (pure PyTorch)."""
    # 创建样本保存目录
    sample_dir = os.path.join(workdir, "samples")
    os.makedirs(sample_dir, exist_ok=True)

    # 创建 TensorBoard 日志目录
    tb_dir = os.path.join(workdir, "tensorboard")
    os.makedirs(tb_dir, exist_ok=True)
    writer = tensorboard.SummaryWriter(tb_dir)

    # 初始化模型
    score_model = mutils.create_model(config)
    ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
    optimizer = losses.get_optimizer(config, score_model.parameters())
    state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0)
    logging.info("Model and optimizer created.")

    # 检查点目录
    checkpoint_dir = os.path.join(workdir, "checkpoints")
    checkpoint_meta_dir = os.path.join(workdir, "checkpoints-meta", "checkpoint.pth")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.dirname(checkpoint_meta_dir), exist_ok=True)

    initial_step = int(state['step'])
    logging.info("Checkpoints directory created: %s", checkpoint_dir)

    # 数据加载
    train_ds, _ = datasets.get_pytorch_dataset(config)
    train_len = int(config.training.data_split_ratio * len(train_ds))
    val_len = len(train_ds) - train_len
    train_ds, val_ds = torch.utils.data.random_split(dataset=train_ds,
                                                    lengths=[train_len, val_len],
                                                    generator=torch.Generator().manual_seed(config.seed))

    train_ds_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=config.training.batch_size, shuffle=True,
        drop_last=True, num_workers=4)
    eval_ds_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=config.training.batch_size, shuffle=False,
        drop_last=True, num_workers=4)

    logging.info("Data loaded.")

    # SDE 设置
    if config.training.sde.lower() == 'rectified_flow':
        sde = sde_lib.RectifiedFlow(
            init_type=config.sampling.init_type,
            noise_scale=config.sampling.init_noise_scale,
            use_ode_sampler=config.sampling.use_ode_sampler,
            reflow_flag=config.sampling.reflow_flag,
        )
        sampling_eps = 1e-6
    else:
        raise NotImplementedError(f"SDE {config.training.sde} unknown.")
    logging.info("SDE and related functions created.")

    # 优化器管理
    optimize_fn = losses.optimization_manager(config)
    continuous = config.training.continuous
    reduce_mean = config.training.reduce_mean
    likelihood_weighting = config.training.likelihood_weighting

    train_step_fn = losses.get_step_fn(
        sde, train=True, optimize_fn=optimize_fn,
        reduce_mean=reduce_mean, continuous=continuous,
        likelihood_weighting=likelihood_weighting)
    eval_step_fn = losses.get_step_fn(
        sde, train=False, optimize_fn=optimize_fn,
        reduce_mean=reduce_mean, continuous=continuous,
        likelihood_weighting=likelihood_weighting)

    # 采样函数（用于生成样本快照）
    if config.training.snapshot_sampling:
        # sampling_shape = (config.training.batch_size, config.data.num_channels,
        #                   config.data.image_size, config.data.image_size)
        sampling_shape = (config.training.batch_size, config.data.num_channels,
                          config.data.image_size, 129)
        sampling_fn = sampling.get_sampling_fn(config, sde, sampling_shape, sampling_eps)

    num_train_steps = config.training.n_iters
    logging.info("Starting training loop at step %d." % initial_step)

    step = initial_step
    for step in tqdm(range(initial_step+1, num_train_steps+3), desc='Epochs'):
    # while step <= num_train_steps + 1:
        # for _, (data, _) in enumerate(train_ds_loader):
        # step += 1
        # for _, (data, _) in enumerate(tqdm(train_ds_loader)):
        for _, (raw_data, interf_data) in enumerate(train_ds_loader):
            batch_1 = raw_data.to(config.device).float()
            batch_2 = interf_data.to(config.device).float()
            batch = [batch_1, batch_2]
            loss = train_step_fn(state, batch)

            if step % config.training.log_freq == 0:
                logging.info("step: %d, training_loss: %.5e" % (step, loss.item()))
                writer.add_scalar("training_loss", loss, step)

            # 保存临时检查点（用于恢复）
            if step != 0 and step % config.training.snapshot_freq_for_preemption == 0:
                save_checkpoint(checkpoint_meta_dir, state)

            # 验证集评估
            if step % config.training.eval_freq == 0:
                for _, (eval_data1, eval_data2) in enumerate(eval_ds_loader):
                    break
                eval_data1 = eval_data1.to(config.device).float()
                eval_data2 = eval_data2.to(config.device).float()
                eval_batch = [eval_data1, eval_data2]
                
                eval_loss = eval_step_fn(state, eval_batch)
                logging.info("step: %d, eval_loss: %.5e" % (step, eval_loss.item()))
                writer.add_scalar("eval_loss", eval_loss.item(), step)

            # 保存正式检查点并生成样本快照
            if (step != 0 and step % config.training.snapshot_freq == 0) or step == num_train_steps:
                # save_step = step // config.training.snapshot_freq
                # save_checkpoint(os.path.join(checkpoint_dir, f'checkpoint_{save_step}.pth'), state)
                save_checkpoint(os.path.join(checkpoint_dir, f'checkpoint_{step}.pth'), state)

                if config.training.snapshot_sampling:
                    ema.store(score_model.parameters())
                    ema.copy_to(score_model.parameters())
                    sample, n = sampling_fn(score_model)
                    ema.restore(score_model.parameters())
                    this_sample_dir = os.path.join(sample_dir, "iter_{}".format(step))
                    os.makedirs(this_sample_dir, exist_ok=True)
                    nrow = int(np.sqrt(sample.shape[0]))
                    
                    image_grid = make_grid(sample, nrow, padding=2)
                    # 保存 numpy 数组
                    # sample_np = np.clip(sample.permute(0, 2, 3, 1).cpu().numpy() * 255, 0, 255).astype(np.uint8)
                    sample_c = sample[:, 0, :, :] + 1j* sample[:, 0, :, :]
                    sample_np = sample_c.cpu().numpy()

                    with open(os.path.join(this_sample_dir, "sample.np"), "wb") as fout:
                        np.save(fout, sample_np)
                    # 保存图片
                    with open(os.path.join(this_sample_dir, "sample.png"), "wb") as fout:
                        save_image(image_grid, fout)
        
        # print(f"Finished epoch with step {step}.")


def evaluate(config, workdir, eval_folder="eval"):
    """Evaluate trained models (TensorFlow-dependent parts are removed/disabled)."""
    eval_dir = os.path.join(workdir, eval_folder)
    os.makedirs(eval_dir, exist_ok=True)

    # 加载数据集（仅用于数据格式，实际评估中的 TF 部分已禁用）
    _, eval_ds = datasets.get_pytorch_dataset(config)

    scaler = datasets.get_data_scaler(config)
    inverse_scaler = datasets.get_data_inverse_scaler(config)

    # 初始化模型
    score_model = mutils.create_model(config)
    optimizer = losses.get_optimizer(config, score_model.parameters())
    ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
    state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0)

    checkpoint_dir = os.path.join(workdir, "checkpoints")

    # SDE 设置
    if config.training.sde.lower() == 'rectified_flow':
        sde = sde_lib.RectifiedFlow(
            init_type=config.sampling.init_type,
            noise_scale=config.sampling.init_noise_scale,
            use_ode_sampler=config.sampling.use_ode_sampler,
            sigma_var=config.sampling.sigma_variance,
            ode_tol=config.sampling.ode_tol,
            sample_N=config.sampling.sample_N)
        sampling_eps = 1e-3
    else:
        raise NotImplementedError(f"SDE {config.training.sde} unknown.")

    # 评估损失函数（如果需要）
    if config.eval.enable_loss:
        optimize_fn = losses.optimization_manager(config)
        continuous = config.training.continuous
        likelihood_weighting = config.training.likelihood_weighting
        reduce_mean = config.training.reduce_mean
        eval_step = losses.get_step_fn(
            sde, train=False, optimize_fn=optimize_fn,
            reduce_mean=reduce_mean, continuous=continuous,
            likelihood_weighting=likelihood_weighting)

    # 似然评估所需数据集
    train_ds_bpd, eval_ds_bpd = datasets.get_pytorch_dataset(config)
    if config.eval.bpd_dataset.lower() == 'train':
        ds_bpd = train_ds_bpd
        bpd_num_repeats = 1
    elif config.eval.bpd_dataset.lower() == 'test':
        ds_bpd = eval_ds_bpd
        bpd_num_repeats = 5
    else:
        raise ValueError(f"No bpd dataset {config.eval.bpd_dataset} recognized.")

    if config.eval.enable_bpd:
        likelihood_fn = likelihood.get_likelihood_fn(sde, inverse_scaler)

    # 采样函数（仅生成图片，不计算 TF 指标）
    if (config.eval.enable_sampling) or (config.eval.enable_figures_only):
        sampling_shape = (config.eval.batch_size, config.data.num_channels,
                          config.data.image_size, 129)  # 注意：根据实际数据集调整形状
        # sampling_shape = (config.eval.batch_size, config.data.num_channels,
        #                   config.data.image_size, config.data.image_size)
        sampling_fn = sampling.get_sampling_fn(config, sde, sampling_shape, sampling_eps)

    # 注意：以下 Inception / FID / KID 计算需要 TensorFlow，已全部禁用
    # 若需要这些指标，请安装 tensorflow 和 tensorflow-gan 并取消注释相关代码
    logging.warning("Inception, FID, KID calculations are disabled because they require TensorFlow.")

    begin_ckpt = config.eval.begin_ckpt
    logging.info("begin checkpoint: %d" % begin_ckpt)

    for ckpt in range(begin_ckpt, config.eval.end_ckpt + 1):
        print(f"Evaluating checkpoint {ckpt}...")
        ckpt_filename = os.path.join(checkpoint_dir, "checkpoint_{}.pth".format(ckpt))
        # 等待检查点文件出现
        waiting_message_printed = False
        while not os.path.exists(ckpt_filename):
            if not waiting_message_printed:
                logging.warning("Waiting for the arrival of checkpoint_%d" % ckpt)
                waiting_message_printed = True
            time.sleep(60)

        ckpt_path = os.path.join(checkpoint_dir, f'checkpoint_{ckpt}.pth')
        try:
            state = restore_checkpoint(ckpt_path, state, device=config.device)
        except Exception:
            time.sleep(60)
            try:
                state = restore_checkpoint(ckpt_path, state, device=config.device)
            except Exception:
                time.sleep(120)
                state = restore_checkpoint(ckpt_path, state, device=config.device)
        ema.copy_to(score_model.parameters())

        # 计算损失（仅当 enable_loss 为 True）
        if config.eval.enable_loss:
            all_losses = []
            # 注意：原代码使用 eval_ds 迭代，这里简化为只取第一个 batch 示例
            # 完整数据集遍历需要根据实际数据集大小调整，此处仅作演示
            for i, (eval_data, _) in enumerate(eval_ds):
                if i >= 10:  # 限制评估 batch 数量避免过慢
                    break
                eval_batch = eval_data.to(config.device).float()
                # 如果数据集未归一化，可在此调用 scaler，但 scaler 可能需要根据数据范围调整
                eval_loss = eval_step(state, eval_batch)
                all_losses.append(eval_loss.item())
                if (i + 1) % 1000 == 0:
                    logging.info("Finished %dth step loss evaluation" % (i + 1))
            if all_losses:
                all_losses = np.asarray(all_losses)
                with open(os.path.join(eval_dir, f"ckpt_{ckpt}_loss.npz"), "wb") as fout:
                    io_buffer = io.BytesIO()
                    np.savez_compressed(io_buffer, all_losses=all_losses, mean_loss=all_losses.mean())
                    fout.write(io_buffer.getvalue())

        # 计算 bits/dim（似然）
        if config.eval.enable_bpd:
            bpds = []
            for repeat in range(bpd_num_repeats):
                for batch_id, (data, _) in enumerate(ds_bpd):
                    eval_batch = data.to(config.device).float()
                    # 注意：原代码有 permute 和 scaler，这里假设数据已经是 NCHW 且范围正确
                    bpd = likelihood_fn(score_model, eval_batch)[0]
                    bpd = bpd.detach().cpu().numpy().reshape(-1)
                    bpds.extend(bpd)
                    logging.info("ckpt: %d, repeat: %d, batch: %d, mean bpd: %6f" %
                                 (ckpt, repeat, batch_id, np.mean(np.asarray(bpds))))
                    bpd_round_id = batch_id + len(ds_bpd) * repeat
                    with open(os.path.join(eval_dir,
                                           f"{config.eval.bpd_dataset}_ckpt_{ckpt}_bpd_{bpd_round_id}.npz"),
                              "wb") as fout:
                        io_buffer = io.BytesIO()
                        np.savez_compressed(io_buffer, bpd)
                        fout.write(io_buffer.getvalue())

        # 生成样本（仅保存图片，不计算 IS/FID/KID）
        if config.eval.enable_sampling:
            num_sampling_rounds = config.eval.num_samples // config.eval.batch_size + 1
            for r in range(num_sampling_rounds):
                logging.info("sampling -- ckpt: %d, round: %d" % (ckpt, r))
                this_sample_dir = os.path.join(eval_dir, f"ckpt_{ckpt}")
                os.makedirs(this_sample_dir, exist_ok=True)
                samples, n = sampling_fn(score_model)
                # 保存样本为 numpy 文件
                # 原始版本
                # samples_np = np.clip(samples.permute(0, 2, 3, 1).cpu().numpy() * 255., 0, 255).astype(np.uint8)
                # samples_np = samples_np.reshape(-1, config.data.image_size,
                #                                129, config.data.num_channels)
                # with open(os.path.join(this_sample_dir, f"samples_{r}.npz"), "wb") as fout:
                #     io_buffer = io.BytesIO()
                #     np.savez_compressed(io_buffer, samples=samples_np)
                #     fout.write(io_buffer.getvalue())
                # 直接保存numpy文件
                samples_np = samples.cpu().numpy()
                np.save(os.path.join(this_sample_dir, f"samples_{r}.npy"), samples_np)

                # # 可选：保存图片网格
                # if r == 0:
                #     nrow = int(np.sqrt(samples.shape[0]))
                #     image_grid = make_grid(samples, nrow, padding=2)
                #     with open(os.path.join(this_sample_dir, "sample_grid.png"), "wb") as fout:
                #         save_image(image_grid, fout)

        # 仅生成图片（不保存 numpy）
        if config.eval.enable_figures_only:
            import torchvision
            num_sampling_rounds = config.eval.num_samples // config.eval.batch_size + 1
            for r in range(num_sampling_rounds):
                logging.info("sampling only figures -- ckpt: %d, round: %d" % (ckpt, r))
                this_sample_dir = os.path.join(eval_dir, f"ckpt_{ckpt}")
                os.makedirs(this_sample_dir, exist_ok=True)
                samples, n = sampling_fn(score_model)
                torchvision.utils.save_image(samples,
                                             os.path.join(this_sample_dir, f'{r}.png'),
                                             nrow=10, normalize=False)
                # torchvision.utils.save_image(samples.clamp_(0.0, 1.0),
                #                              os.path.join(this_sample_dir, f'{r}.png'),
                #                              nrow=10, normalize=False)