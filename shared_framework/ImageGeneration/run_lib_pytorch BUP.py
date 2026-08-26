# coding=utf-8
# Copyright 2020 The Google Research Authors.
# 版权信息：Google Research，Apache 2.0 许可证

# pylint: skip-file
"""Training and evaluation for score-based generative models. """
# 模块说明：用于训练和评估基于分数的生成模型

import gc
import io
import os
import time

import numpy as np
import tensorflow as tf
import tensorflow_gan as tfgan
import logging
# Keep the import below for registering all model definitions
# 导入模型定义（通过导入模块来自动注册所有模型类）
from models import ddpm, ncsnv2, ncsnpp
import losses
import sampling
from models import utils as mutils
from models.ema import ExponentialMovingAverage
import datasets
import evaluation
import likelihood
import sde_lib
from absl import flags
import torch
from torch.utils import tensorboard
from torchvision.utils import make_grid, save_image
from utils import save_checkpoint, restore_checkpoint

FLAGS = flags.FLAGS


def train(config, workdir):
  """Runs the training pipeline.

  Args:
    config: Configuration to use.
    workdir: Working directory for checkpoints and TF summaries. If this
      contains checkpoint training will be resumed from the latest checkpoint.
  """
  # 训练函数：执行完整的训练流程
  # config: 配置对象，包含所有超参数和设置
  # workdir: 工作目录，用于保存检查点、日志和样本

  # Create directories for experimental logs
  # 创建样本保存目录
  sample_dir = os.path.join(workdir, "samples")
  tf.io.gfile.makedirs(sample_dir)

  # 创建 TensorBoard 日志目录
  tb_dir = os.path.join(workdir, "tensorboard")
  tf.io.gfile.makedirs(tb_dir)
  writer = tensorboard.SummaryWriter(tb_dir)  # TensorBoard 写入器

  # Initialize model.
  # 初始化分数模型（score model）
  score_model = mutils.create_model(config)
  # 指数移动平均（EMA）用于稳定训练和提升生成质量
  ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
  # 获取优化器（Adam 等）
  optimizer = losses.get_optimizer(config, score_model.parameters())
  # 状态字典：包含优化器、模型、EMA 和当前步数
  state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0)
  logging.info("Model and optimizer created.")

  # Create checkpoints directory
  # 创建检查点保存目录
  checkpoint_dir = os.path.join(workdir, "checkpoints")
  # Intermediate checkpoints to resume training after pre-emption in cloud environments
  # 用于在云环境中抢占后恢复训练的中间检查点文件路径
  checkpoint_meta_dir = os.path.join(workdir, "checkpoints-meta", "checkpoint.pth")
  tf.io.gfile.makedirs(checkpoint_dir)
  tf.io.gfile.makedirs(os.path.dirname(checkpoint_meta_dir))
  # Resume training when intermediate checkpoints are detected

  # 如果存在中间检查点，则恢复训练状态（先不采用）
  # state = restore_checkpoint(checkpoint_meta_dir, state, config.device)
  initial_step = int(state['step'])  # 恢复后的起始步数
  logging.info("checkpoints directory created: %s", checkpoint_dir)

  # Build data iterators
  # 获取 PyTorch 格式的数据集（训练集和验证集）
  train_ds, eval_ds = datasets.get_pytorch_dataset(config)

  # 创建 DataLoader：训练集，训练集打乱（评价集不打乱），丢弃最后不完整的批次，多进程加载---（需要更改）
  train_ds_loader = torch.utils.data.DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True, drop_last=True, num_workers=4)
  eval_ds_loader = torch.utils.data.DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=False, drop_last=True, num_workers=4)
  # eval_ds_loader = torch.utils.data.DataLoader(eval_ds, batch_size=config.training.batch_size, shuffle=False, drop_last=True, num_workers=4)

  # Create data normalizer and its inverse
  # 获取数据归一化器（将像素值缩放到合适范围）及其逆变换---（需要更改）
  # scaler = datasets.get_data_scaler(config)
  # inverse_scaler = datasets.get_data_inverse_scaler(config)
  # inverse_scaler = train_ds.inverse_normalization_0_to_1
  logging.info("Data loaded.")

  # Setup SDEs
  # 根据配置设置随机微分方程（SDE）
  if config.training.sde.lower() == 'rectified_flow':
    # Rectified Flow 是一种特殊的 ODE/SDE 生成模型
    sde = sde_lib.RectifiedFlow(init_type=config.sampling.init_type, noise_scale=config.sampling.init_noise_scale, use_ode_sampler=config.sampling.use_ode_sampler)
    sampling_eps = 1e-3  # 采样时的数值稳定小量
  else:
    raise NotImplementedError(f"SDE {config.training.sde} unknown.")
  logging.info("SDE and related functions created.")

  # Build one-step training and evaluation functions
  # 构建单步训练和评估函数
  optimize_fn = losses.optimization_manager(config)  # 优化管理器（如梯度裁剪等）
  continuous = config.training.continuous  # 是否使用连续时间 SDE
  reduce_mean = config.training.reduce_mean  # 损失是否求平均
  likelihood_weighting = config.training.likelihood_weighting  # 是否使用似然加权
  # 训练步函数
  train_step_fn = losses.get_step_fn(sde, train=True, optimize_fn=optimize_fn,
                                     reduce_mean=reduce_mean, continuous=continuous,
                                     likelihood_weighting=likelihood_weighting)
  # 评估步函数（不更新模型）
  eval_step_fn = losses.get_step_fn(sde, train=False, optimize_fn=optimize_fn,
                                    reduce_mean=reduce_mean, continuous=continuous,
                                    likelihood_weighting=likelihood_weighting)

  # Building sampling functions
  # 构建采样函数（用于生成样本）
  if config.training.snapshot_sampling:
    # 采样时 batch 的形状：(batch_size, channels, height, width)
    sampling_shape = (config.training.batch_size, config.data.num_channels,
                      config.data.image_size, config.data.image_size)
    # 获取采样函数，它会调用 SDE 求解器生成样本
    sampling_fn = sampling.get_sampling_fn(config, sde, sampling_shape, inverse_scaler, sampling_eps)

  num_train_steps = config.training.n_iters  # 总训练步数

  # In case there are multiple hosts (e.g., TPU pods), only log to host 0
  logging.info("Starting training loop at step %d." % (initial_step,))

  # step = initial_step - 1  # 当前步数（初始时指向恢复步数的前一步）
  step = initial_step        # 当前步数（初始时指向恢复步数的前一步）
  while step <= (num_train_steps + 1):
    for _, data in enumerate(train_ds_loader):
        step += 1
        batch = data.to(config.device).float()  # 将数据移动到指定设备（GPU/CPU）
        # batch = scaler(batch)                   # 归一化数据
    
        # Execute one training step
        loss = train_step_fn(state, batch)      # 计算损失并更新模型参数
        
        if step % config.training.log_freq == 0:
          # 定期记录训练损失到日志和 TensorBoard
          logging.info("step: %d, training_loss: %.5e" % (step, loss.item()))
          writer.add_scalar("training_loss", loss, step)

        # Save a temporary checkpoint to resume training after pre-emption periodically
        # 定期保存临时检查点，以便在作业被抢占时恢复训练
        if step != 0 and step % config.training.snapshot_freq_for_preemption == 0:
          save_checkpoint(checkpoint_meta_dir, state)

        # Report the loss on an evaluation dataset periodically
        # 定期在验证集上评估损失
        if step % config.training.eval_freq == 0:
          for _, eval_data in enumerate(eval_ds_loader):  
            break   # 只取一个 batch 进行评估（加速）
          eval_batch = eval_data.to(config.device).float()
          eval_batch = scaler(eval_batch)
          eval_loss = eval_step_fn(state, eval_batch)  # 前向计算损失，不更新参数
          logging.info("step: %d, eval_loss: %.5e" % (step, eval_loss.item()))
          writer.add_scalar("eval_loss", eval_loss.item(), step)

        # Save a checkpoint periodically and generate samples if needed
        # 定期保存完整检查点，并根据需要生成样本
        if step != 0 and step % config.training.snapshot_freq == 0 or step == num_train_steps:
          # Save the checkpoint.
          save_step = step // config.training.snapshot_freq  # 检查点编号
          save_checkpoint(os.path.join(checkpoint_dir, f'checkpoint_{save_step}.pth'), state)

          # Generate and save samples
          # 如果需要生成样本快照
          if config.training.snapshot_sampling:
            ema.store(score_model.parameters())          # 保存当前模型参数
            ema.copy_to(score_model.parameters())        # 将 EMA 参数复制到模型用于采样
            sample, n = sampling_fn(score_model)         # 生成样本，n 为函数调用次数
            ema.restore(score_model.parameters())        # 恢复原始模型参数
            this_sample_dir = os.path.join(sample_dir, "iter_{}".format(step))
            tf.io.gfile.makedirs(this_sample_dir)
            nrow = int(np.sqrt(sample.shape[0]))         # 网格每行显示的图片数量
            image_grid = make_grid(sample, nrow, padding=2)  # 创建图片网格（用于可视化）
            sample = np.clip(sample.permute(0, 2, 3, 1).cpu().numpy() * 255, 0, 255).astype(np.uint8)  # 转换为 0-255 的 uint8 格式
            with tf.io.gfile.GFile(
                os.path.join(this_sample_dir, "sample.np"), "wb") as fout:
              np.save(fout, sample)                     # 保存样本数组
            with tf.io.gfile.GFile(
                os.path.join(this_sample_dir, "sample.png"), "wb") as fout:
              save_image(image_grid, fout)              # 保存样本图片


def evaluate(config,
             workdir,
             eval_folder="eval"):
  """Evaluate trained models.

  Args:
    config: Configuration to use.
    workdir: Working directory for checkpoints.
    eval_folder: The subfolder for storing evaluation results. Default to
      "eval".
  """
  # 评估函数：加载已训练的模型并计算各种指标（损失、似然、IS/FID/KID 等）
  
  # Create directory to eval_folder
  eval_dir = os.path.join(workdir, eval_folder)   # 评估结果保存目录
  tf.io.gfile.makedirs(eval_dir)

  # Build data pipeline
  # 获取数据集（训练集和验证集，用于评估损失和似然）
  train_ds, eval_ds = datasets.get_pytorch_dataset(config)

  # Create data normalizer and its inverse
  scaler = datasets.get_data_scaler(config)
  inverse_scaler = datasets.get_data_inverse_scaler(config)

  # Initialize model
  # 初始化模型（与训练时结构相同）
  score_model = mutils.create_model(config)
  optimizer = losses.get_optimizer(config, score_model.parameters())
  ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
  state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0)

  checkpoint_dir = os.path.join(workdir, "checkpoints")  # 检查点存放目录

  # Setup SDEs
  # 设置 SDE（与训练时一致）
  if config.training.sde.lower() == 'rectified_flow':
    sde = sde_lib.RectifiedFlow(init_type=config.sampling.init_type, noise_scale=config.sampling.init_noise_scale, use_ode_sampler=config.sampling.use_ode_sampler, sigma_var=config.sampling.sigma_variance, ode_tol=config.sampling.ode_tol, sample_N=config.sampling.sample_N)
    sampling_eps = 1e-3
  else:
    raise NotImplementedError(f"SDE {config.training.sde} unknown.")

  # Create the one-step evaluation function when loss computation is enabled
  # 如果配置中要求计算损失，则构建评估步函数
  if config.eval.enable_loss:
    optimize_fn = losses.optimization_manager(config)
    continuous = config.training.continuous
    likelihood_weighting = config.training.likelihood_weighting
    reduce_mean = config.training.reduce_mean
    eval_step = losses.get_step_fn(sde, train=False, optimize_fn=optimize_fn,
                                   reduce_mean=reduce_mean,
                                   continuous=continuous,
                                   likelihood_weighting=likelihood_weighting)

  # Create data loaders for likelihood evaluation. Only evaluate on uniformly dequantized data
  # 创建用于似然评估的数据集（注意：原代码注释提示需要修复，这里暂时和上面相同）
  train_ds_bpd, eval_ds_bpd = datasets.get_pytorch_dataset(config)   ###NOTE: XC: fix later

  # 选择用于计算 bits/dim 的数据集（训练集或测试集）
  if config.eval.bpd_dataset.lower() == 'train':
    ds_bpd = train_ds_bpd
    bpd_num_repeats = 1   # 训练集只计算一次
  elif config.eval.bpd_dataset.lower() == 'test':
    ds_bpd = eval_ds_bpd
    bpd_num_repeats = 5   # 测试集重复计算 5 次以降低方差
  else:
    raise ValueError(f"No bpd dataset {config.eval.bpd_dataset} recognized.")

  # Build the likelihood computation function when likelihood is enabled
  # 如果启用似然计算，则构建似然函数
  if config.eval.enable_bpd:
    likelihood_fn = likelihood.get_likelihood_fn(sde, inverse_scaler)

  # Build the sampling function when sampling is enabled
  # 如果启用采样或仅生成图片，则构建采样函数
  if (config.eval.enable_sampling) or (config.eval.enable_figures_only):
    sampling_shape = (config.eval.batch_size,
                      config.data.num_channels,
                      config.data.image_size, config.data.image_size)
    sampling_fn = sampling.get_sampling_fn(config, sde, sampling_shape, inverse_scaler, sampling_eps)

  # Use inceptionV3 for images with resolution higher than 256.
  # 对于分辨率大于 256 的图像使用 InceptionV3，否则使用 InceptionV1
  inceptionv3 = config.data.image_size >= 256
  inception_model = evaluation.get_inception_model(inceptionv3=inceptionv3)

  begin_ckpt = config.eval.begin_ckpt   # 起始检查点编号
  logging.info("begin checkpoint: %d" % (begin_ckpt,))
  # 遍历指定范围内的所有检查点进行评估
  for ckpt in range(begin_ckpt, config.eval.end_ckpt + 1):
    # Wait if the target checkpoint doesn't exist yet
    waiting_message_printed = False
    ckpt_filename = os.path.join(checkpoint_dir, "checkpoint_{}.pth".format(ckpt))
    # 等待检查点文件出现（最多等待几分钟）
    while not tf.io.gfile.exists(ckpt_filename):
      if not waiting_message_printed:
        logging.warning("Waiting for the arrival of checkpoint_%d" % (ckpt,))
        waiting_message_printed = True
      time.sleep(60)

    # Wait for 2 additional mins in case the file exists but is not ready for reading
    # 额外等待 2 分钟，防止文件刚创建但未完全写入
    ckpt_path = os.path.join(checkpoint_dir, f'checkpoint_{ckpt}.pth')
    try:
      state = restore_checkpoint(ckpt_path, state, device=config.device)
    except:
      time.sleep(60)
      try:
        state = restore_checkpoint(ckpt_path, state, device=config.device)
      except:
        time.sleep(120)
        state = restore_checkpoint(ckpt_path, state, device=config.device)
    # 将 EMA 参数复制到模型，用于评估（EMA 通常效果更好）
    ema.copy_to(score_model.parameters())
    
    # Compute the loss function on the full evaluation dataset if loss computation is enabled
    # 如果启用损失计算，则在整个验证集上计算损失
    if config.eval.enable_loss:
      all_losses = []
      eval_iter = iter(eval_ds)  # 注意：原代码中 eval_ds 是 TensorFlow 数据集，这里可能有问题，但保留原样
      for i, batch in enumerate(eval_iter):
        eval_batch = torch.from_numpy(batch['image']._numpy()).to(config.device).float()
        eval_batch = eval_batch.permute(0, 3, 1, 2)   # NHWC -> NCHW
        eval_batch = scaler(eval_batch)
        eval_loss = eval_step(state, eval_batch)
        all_losses.append(eval_loss.item())
        if (i + 1) % 1000 == 0:
          logging.info("Finished %dth step loss evaluation" % (i + 1))

      # Save loss values to disk or Google Cloud Storage
      all_losses = np.asarray(all_losses)
      with tf.io.gfile.GFile(os.path.join(eval_dir, f"ckpt_{ckpt}_loss.npz"), "wb") as fout:
        io_buffer = io.BytesIO()
        np.savez_compressed(io_buffer, all_losses=all_losses, mean_loss=all_losses.mean())
        fout.write(io_buffer.getvalue())

    # Compute log-likelihoods (bits/dim) if enabled
    # 如果启用似然计算，则计算每个样本的 bits/dim
    if config.eval.enable_bpd:
      bpds = []
      for repeat in range(bpd_num_repeats):
        bpd_iter = iter(ds_bpd)
        for batch_id in range(len(ds_bpd)):
          batch = next(bpd_iter)
          eval_batch = torch.from_numpy(batch['image']._numpy()).to(config.device).float()
          eval_batch = eval_batch.permute(0, 3, 1, 2)
          eval_batch = scaler(eval_batch)
          bpd = likelihood_fn(score_model, eval_batch)[0]   # 返回 (bpd, 其他)
          bpd = bpd.detach().cpu().numpy().reshape(-1)
          bpds.extend(bpd)
          logging.info(
            "ckpt: %d, repeat: %d, batch: %d, mean bpd: %6f" % (ckpt, repeat, batch_id, np.mean(np.asarray(bpds))))
          bpd_round_id = batch_id + len(ds_bpd) * repeat
          # Save bits/dim to disk or Google Cloud Storage
          with tf.io.gfile.GFile(os.path.join(eval_dir,
                                              f"{config.eval.bpd_dataset}_ckpt_{ckpt}_bpd_{bpd_round_id}.npz"),
                                 "wb") as fout:
            io_buffer = io.BytesIO()
            np.savez_compressed(io_buffer, bpd)
            fout.write(io_buffer.getvalue())
    
    # Generate samples and compute IS/FID/KID when enabled
    # 如果启用采样，则生成样本并计算 IS、FID、KID
    if config.eval.enable_sampling:
      num_sampling_rounds = config.eval.num_samples // config.eval.batch_size + 1
      for r in range(num_sampling_rounds):
        logging.info("sampling -- ckpt: %d, round: %d" % (ckpt, r))

        # Directory to save samples. Different for each host to avoid writing conflicts
        this_sample_dir = os.path.join(eval_dir, f"ckpt_{ckpt}")
        tf.io.gfile.makedirs(this_sample_dir)
        samples, n = sampling_fn(score_model)   # 生成一批样本
        samples = np.clip(samples.permute(0, 2, 3, 1).cpu().numpy() * 255., 0, 255).astype(np.uint8)
        samples = samples.reshape(
          (-1, config.data.image_size, config.data.image_size, config.data.num_channels))
        # Write samples to disk or Google Cloud Storage
        with tf.io.gfile.GFile(
            os.path.join(this_sample_dir, f"samples_{r}.npz"), "wb") as fout:
          io_buffer = io.BytesIO()
          np.savez_compressed(io_buffer, samples=samples)
          fout.write(io_buffer.getvalue())

        # Force garbage collection before calling TensorFlow code for Inception network
        # 在调用 Inception 网络前强制垃圾回收，避免内存碎片
        gc.collect()
        # 使用 Inception 网络提取特征（pool_3 和 logits）
        latents = evaluation.run_inception_distributed(samples, inception_model,
                                                       inceptionv3=inceptionv3)
        # Force garbage collection again before returning to JAX code
        gc.collect()
        # Save latent represents of the Inception network to disk or Google Cloud Storage
        with tf.io.gfile.GFile(
            os.path.join(this_sample_dir, f"statistics_{r}.npz"), "wb") as fout:
          io_buffer = io.BytesIO()
          np.savez_compressed(
            io_buffer, pool_3=latents["pool_3"], logits=latents["logits"])
          fout.write(io_buffer.getvalue())

      # Compute inception scores, FIDs and KIDs.
      # Load all statistics that have been previously computed and saved for each host
      all_logits = []
      all_pools = []
      this_sample_dir = os.path.join(eval_dir, f"ckpt_{ckpt}")
      stats = tf.io.gfile.glob(os.path.join(this_sample_dir, "statistics_*.npz"))
      for stat_file in stats:
        with tf.io.gfile.GFile(stat_file, "rb") as fin:
          stat = np.load(fin)
          if not inceptionv3:
            all_logits.append(stat["logits"])
          all_pools.append(stat["pool_3"])

      if not inceptionv3:
        all_logits = np.concatenate(all_logits, axis=0)[:config.eval.num_samples]
      all_pools = np.concatenate(all_pools, axis=0)[:config.eval.num_samples]

      # Load pre-computed dataset statistics.
      # 加载预计算的数据集统计量（用于 FID/KID 计算）
      data_stats = evaluation.load_dataset_stats(config)
      data_pools = data_stats["pool_3"]

      # Compute FID/KID/IS on all samples together.
      if not inceptionv3:
        inception_score = tfgan.eval.classifier_score_from_logits(all_logits)  # Inception Score
      else:
        inception_score = -1   # 对于 InceptionV3 不计算 IS

      fid = tfgan.eval.frechet_classifier_distance_from_activations(
        data_pools, all_pools)   # FID 距离
      # Hack to get tfgan KID work for eager execution.
      tf_data_pools = tf.convert_to_tensor(data_pools)
      tf_all_pools = tf.convert_to_tensor(all_pools)
      kid = tfgan.eval.kernel_classifier_distance_from_activations(
        tf_data_pools, tf_all_pools).numpy()  # KID 分数
      del tf_data_pools, tf_all_pools

      logging.info(
        "ckpt-%d --- inception_score: %.6e, FID: %.6e, KID: %.6e" % (
          ckpt, inception_score, fid, kid))

      with tf.io.gfile.GFile(os.path.join(eval_dir, f"report_{ckpt}.npz"),
                             "wb") as f:
        io_buffer = io.BytesIO()
        np.savez_compressed(io_buffer, IS=inception_score, fid=fid, kid=kid)
        f.write(io_buffer.getvalue())
   

    if config.eval.enable_figures_only:
      # 如果仅生成图片（不计算指标），则只保存图像文件
      import torchvision
      num_sampling_rounds = config.eval.num_samples // config.eval.batch_size + 1
      for r in range(num_sampling_rounds):
        logging.info("sampling only figures -- ckpt: %d, round: %d" % (ckpt, r))
        this_sample_dir = os.path.join(eval_dir, f"ckpt_{ckpt}")
        
        # Directory to save samples. Different for each host to avoid writing conflicts
        samples, n = sampling_fn(score_model)
        torchvision.utils.save_image(samples.clamp_(0.0, 1.0), os.path.join(this_sample_dir, '%d.png'%r), nrow=10, normalize=False)