# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: skip-file
"""Return training and evaluation/test datasets from config files."""
# 模块说明：根据配置文件返回训练和评估/测试数据集。

import jax
import tensorflow_datasets as tfds
import os
from Utils.DataLoader import RadarDataset

def get_data_scaler(config):
    """数据归一化器。假设数据原始范围在 [0, 1] 内。

    Args:
        config: 配置对象，包含 data.centered 标志。

    Returns:
        lambda 函数：若 centered=True，将 [0,1] 映射到 [-1,1]；否则恒等映射。
    """
    if config.data.centered:
        # 缩放到 [-1, 1]
        return lambda x: x * 2. - 1.
    else:
        return lambda x: x


def get_data_inverse_scaler(config):
    """逆数据归一化器（恢复原始范围）。

    Args:
        config: 配置对象。

    Returns:
        lambda 函数：若 centered=True，将 [-1,1] 映射回 [0,1]；否则恒等映射。
    """
    if config.data.centered:
        # 从 [-1, 1] 恢复到 [0, 1]
        return lambda x: (x + 1.) / 2.
    else:
        return lambda x: x


def get_pytorch_dataset(config):
    """根据配置加载 PyTorch 格式的数据集（目前支持 CelebA-HQ 和 AFHQ-CAT）。

    Args:
        config: 配置对象，需要包含 training.data_dir 等字段。

    Returns:
        (train_dataset, eval_dataset): 两个 torch.utils.data.Dataset 对象（此处返回相同的数据集，实际应区分训练/测试）。
    """
    # import pytorch_datasets as tds
    import torchvision.transforms as tr

    if config.data.dataset == 'CelebA-HQ-Pytorch':
        transform = tr.Resize(256)
        # 注意：这里训练和评估返回的是同一个数据集（未分割），实际使用时可能需要修改
        # return (tds.celeba_hq_dataset(config.training.data_dir, config.training.batch_size, transform),
        #         tds.celeba_hq_dataset(config.training.data_dir, config.training.batch_size, transform))
        return 0, 0
    elif config.data.dataset == 'AFHQ-CAT-Pytorch':
        transform = tr.Resize(256)
        # return (tds.afhq_dataset(config.training.data_dir, config.training.batch_size, 'cat', transform),
        #         tds.afhq_dataset(config.training.data_dir, config.training.batch_size, 'cat', transform))
        return 1, 1
    
    elif config.data.dataset == 'mmWave-Simu-Pytorch':
        train_dataset = RadarDataset(config.training.data_dir,
                                    file_name=None,
                                    stft_type=config.data.stft_type)
        eval_dataset = RadarDataset(config.eval.data_dir,
                                    file_name=config.data.filename,
                                    stft_type=config.data.stft_type)
        return (train_dataset, eval_dataset)
    else:
        assert False, 'Not implemented'