import torch
import torch.nn as nn

criterion = nn.MSELoss()    # 定义均方误差损失函数，用于后续计算损失

""" 定义均方根误差损失函数 """
def RMSE(predictions, targets, norm, norm_para):

    # 计算预测值和目标值的均方误差损失
    loss = criterion(predictions, targets)
    # 计算均方根误差损失
    rmse_loss = torch.sqrt(loss)
    # 计算预测值在最后一个维度上的绝对值的均值
    mean_predictions = torch.mean(torch.abs(predictions), dim=-1)
    # 计算目标值在最后一个维度上的绝对值的均值
    mean_targets = torch.mean(torch.abs(targets), dim=-1)
    # 计算预测值均值和目标值均值的均方根误差损失
    scale_loss = torch.sqrt(criterion(mean_predictions, mean_targets))
    # 返回加权后的损失，RMSE 损失权重为 0.9，尺度损失权重为 0.1
    return 0.9 * rmse_loss + 0.1 * scale_loss

""" TFLoss 损失函数，结合时域和频域损失-STFT """
def TFLoss(predictions, targets):
    # 计算预测值和目标值的均方误差损失
    tloss = criterion(predictions, targets)
    # 计算均方根误差损失
    tloss = torch.sqrt(tloss)

    # 对 预测值 进行维度转置
    com_pre = predictions.transpose(0, 1)
    # 将转置后的 预测值 转换为复数形式
    com_pre = torch.complex(com_pre[0], com_pre[1])
    # 对 预测值 进行短时傅里叶变换
    stft_predictions = torch.stft(com_pre, win_length=48, hop_length=24, n_fft=512, return_complex=True)

    # 对 目标值 进行维度转置
    com_tar = targets.transpose(0, 1)
    # 将转置后的 目标值 转换为复数形式
    com_tar = torch.complex(com_tar[0], com_tar[1])
    # 对 目标值 进行短时傅里叶变换
    stft_targets = torch.stft(com_tar, win_length=48, hop_length=24, n_fft=512, return_complex=True)

    # 计算 预测值&目标值 的短时傅里叶变换结果的对数幅度谱
    stft_predictions = 20 * torch.log10(torch.abs(stft_predictions))
    stft_targets = 20 * torch.log10(torch.abs(stft_targets))

    # 计算预测值和目标值的对数幅度谱的均方误差损失
    floss = criterion(stft_predictions, stft_targets)
    floss = torch.sqrt(floss)

    # UPDATE: 2025年2月12日-10点12分 更改权重
    # return 1*tloss + 0.1*floss
    return 0.9*tloss + 0.1*floss

""" 定义 FFTLoss 损失函数，结合时域和频域损失-FFT """
from matplotlib import pyplot as plt
def FFTLoss(predictions, targets, para_lambda=0.1):
    # 计算预测值和目标值的均方误差损失——时域
    loss1 = criterion(predictions, targets)
    rmse_loss = torch.sqrt(loss1)

    # 对预测值进行 快速傅里叶变换
    fft_pre = FFT(predictions, False)
    fft_tar = FFT(targets, False)

    # 计算预测值和目标值的 FFT 结果的均方误差损失——时域
    loss2 = criterion(fft_pre, fft_tar)
    # 计算均方根误差损失
    fft_loss = torch.sqrt(loss2)
    # 返回加权后的损失，RMSE 损失权重为 (1 - para_lambda)，FFT 损失权重为 para_lambda
    return (1-para_lambda)*rmse_loss + para_lambda * fft_loss

""" 定义绘制张量的函数 """
def draw_tensor(tensor_input, name):
    # 清除当前绘图
    plt.clf()
    # 将张量移动到 CPU 上
    tensor_output = tensor_input.cpu()
    # 取张量的第一个元素
    tensor_output = tensor_output[0]
    # 沿着最后一个维度将张量拆分为单个元素
    tensor_output = torch.split(tensor_output, 1, dim=-1)
    # 取拆分后的第一个元素，并转换为 numpy 数组
    tensor_output = tensor_output[0].detach().numpy()
    # 绘制张量数据
    plt.plot(tensor_output)
    # 保存绘制的图像
    plt.savefig(name)

""" 定义计算信干噪比（SINR）的函数 """
def SINR(predictions):
    # 计算预测值在特定索引处的信干噪比
    sinr1 = calculate_snr(FFT(predictions), 19)
    sinr2 = calculate_snr(FFT(predictions), 70)
    sinr3 = calculate_snr(FFT(predictions), 87)
    return sinr1, sinr2, sinr3

""" 定义快速傅里叶变换函数 """
def FFT(input_tensor, ishalf=True):
    # 对输入张量进行维度重排 permute ???
    input_tensor = input_tensor.permute(0, 2, 1).contiguous()
    # 将输入张量转换为复数形式
    complex_signal = torch.view_as_complex(input_tensor)
    # 对复数信号进行快速傅里叶变换
    fftres = torch.fft.fft(complex_signal, dim=-1)
    # 取 FFT 结果的前半部分
    pos_fftres = fftres[:, :fftres.shape[-1]//2]
    # 如果 is-half 为 True，则返回 FFT 结果的绝对值
    if ishalf:
        return torch.abs(pos_fftres)
    # 将 FFT 结果的实部和虚部堆叠在一起
    spectrum = torch.stack([pos_fftres.real, pos_fftres.imag], dim=-1)
    # 返回从第 10 个元素开始的 FFT 结果
    return spectrum[:, 10:, :]

""" 定义计算信噪比的函数 """
import numpy as np
def calculate_snr(indata, max_idx):
    # 计算指定索引处的信号功率
    max_val = indata[:, max_idx]**2
    # 计算噪声起始索引，确保不小于 10
    start_idx = max(10, max_idx-15)
    # 计算噪声结束索引，确保不超过数据长度
    end_idx = min(indata.shape[-1], max_idx+15)
    # 生成噪声索引集合，排除信号附近的索引
    noise_indices = set(range(start_idx, end_idx)) - set(range(max_idx-5, max_idx+5))
    # 计算噪声功率
    noise = np.square(indata[:, list(noise_indices)])
    # 计算平均噪声功率
    avg_noise = noise.mean(dim=-1)
    # 计算噪声功率
    snr = max_val / avg_noise
    # 将信噪比转换为 dB 形式
    snr_out = 10*np.log10(snr)
    # 计算平均信噪比
    avg_snr_out = snr_out.mean()
    return avg_snr_out