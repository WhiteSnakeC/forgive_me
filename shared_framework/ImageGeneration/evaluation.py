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

"""Utility functions for computing FID/Inception scores."""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import numpy as np


class InceptionV3FeatureExtractor(nn.Module):
  def __init__(self, inception_model):
    super().__init__()
    self.model = inception_model

  def forward(self, x):
    x = self.model.Conv2d_1a_3x3(x)
    x = self.model.Conv2d_2a_3x3(x)
    x = self.model.Conv2d_2b_3x3(x)
    x = F.max_pool2d(x, kernel_size=3, stride=2)
    x = self.model.Conv2d_3b_1x1(x)
    x = self.model.Conv2d_4a_3x3(x)
    x = F.max_pool2d(x, kernel_size=3, stride=2)
    x = self.model.Mixed_5b(x)
    x = self.model.Mixed_5c(x)
    x = self.model.Mixed_5d(x)
    x = self.model.Mixed_6a(x)
    x = self.model.Mixed_6b(x)
    x = self.model.Mixed_6c(x)
    x = self.model.Mixed_6d(x)
    x = self.model.Mixed_6e(x)
    x = self.model.Mixed_7a(x)
    x = self.model.Mixed_7b(x)
    x = self.model.Mixed_7c(x)
    x = self.model.avgpool(x)
    pool_3 = torch.flatten(x, 1)
    logits = self.model.fc(pool_3)
    return pool_3, logits


def get_inception_model(inceptionv3=False):
  """Return a PyTorch Inception feature extractor."""
  inception = models.inception_v3(pretrained=True, aux_logits=False, transform_input=False)
  inception.eval()
  return InceptionV3FeatureExtractor(inception)


def load_dataset_stats(config):
  """Load the pre-computed dataset statistics."""
  if config.data.dataset == 'CIFAR10':
    filename = 'assets/stats/cifar10_stats.npz'
  elif config.data.dataset == 'CELEBA':
    filename = 'assets/stats/celeba_stats.npz'
  elif config.data.dataset == 'LSUN':
    filename = f'assets/stats/lsun_{config.data.category}_{config.data.image_size}_stats.npz'
  else:
    raise ValueError(f'Dataset {config.data.dataset} stats not found.')

  with open(filename, 'rb') as fin:
    stats = np.load(fin)
    return stats


def run_inception_distributed(input_tensor, inception_model, num_batches=1, inceptionv3=False):
  """Run inception model on input tensor using PyTorch."""
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  inception_model.to(device)
  inception_model.eval()

  input_tensor = input_tensor.astype(np.float32)
  inputs = torch.from_numpy(input_tensor).permute(0, 3, 1, 2).to(device)
  inputs = inputs / 255.0
  mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
  std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
  inputs = (inputs - mean) / std

  with torch.no_grad():
    pool_3, logits = inception_model(inputs)

  return {
    'pool_3': pool_3.cpu().numpy(),
    'logits': logits.cpu().numpy()
  }
