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

# Lint as: python3
"""Training Rectified Flow on AFHQ-CAT."""

from configs.default_lsun_configs import get_default_configs

def get_config():
  config = get_default_configs()
  # training 
  training = config.training
  training.sde = 'rectified_flow'
  training.continuous = False
  training.reduce_mean = True
  training.data_dir = 'Data/Train'
  training.data_split_ratio = 0.9

  # eval
  eval = config.eval
  # eval.data_dir = 'Data/Test'
  eval.data_dir = 'Data/Test'
  # eval.begin_ckpt = 50
  eval.begin_ckpt = 400
  eval.end_ckpt = 401

  # sampling
  sampling = config.sampling
  sampling.method = 'rectified_flow'
  sampling.init_type = 'gaussian' 
  sampling.init_noise_scale = 1.0
  sampling.use_ode_sampler = 'rk45'

  # data
  data = config.data
  data.filename =  ['interf_real_sourceNum_recorded.csv',
            'interf_imag_sourceNum_recorded.csv',
            'rawdata_real_sourceNum_recorded.csv', 
            'rawdata_imag_sourceNum_recorded.csv']
  data.stft_type = 'stack'
  data.dataset = 'mmWave-Simu-Pytorch'
  data.centered = False
  data.image_size = 512

  # model
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = False
  model.ema_rate = 0.999
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 128
  model.ch_mult = (1, 1, 2, 2, 2, 2, 2)
  model.num_res_blocks = 2
  model.attn_resolutions = (1024,)
  model.resamp_with_conv = True
  model.conditional = True
  model.fir = True
  model.fir_kernel = [1, 3, 3, 1]
  model.skip_rescale = True
  model.resblock_type = 'biggan'
  model.progressive = 'output_skip'
  model.progressive_input = 'input_skip'
  model.progressive_combine = 'sum'
  model.attention_type = 'ddpm'
  model.init_scale = 0.
  model.fourier_scale = 16
  model.conv_size = 3

  return config
