
# 导入 pandas 库，用于处理 CSV 文件
import pandas as pd
# 从 torch 库的 utils.data.dataset 模块中导入 Dataset 类，用于自定义数据集
from torch.utils.data.dataset import Dataset
import torch
# 导入 os 模块，用于处理文件路径
import os
import numpy as np
# normalize function 
from scipy.signal import stft
import matplotlib.pyplot as plt


""" # 定义自定义数据集类 ComplexDataset，继承自 Dataset 类 """
class ComplexDataset(Dataset):
    # 类的初始化方法，接收多个参数用于配置数据集
    def __init__(self, file_path, norm: bool, iscomplex=False, fs=819.2e6, nperseg=128, noverlap=64):
        # 读取包含 实部数据&标签 的 CSV 文件，并将其转换为 numpy 数组
        self.interfdata_real = pd.read_csv(os.path.join(file_path, 'interf_real.csv'),header=None, encoding='utf-8').values
        self.rawdata_real = pd.read_csv(os.path.join(file_path, 'rawdata_real.csv'),header=None, encoding='utf-8').values
        # 处理虚部数据
        self.interfdata_imag = pd.read_csv(os.path.join(file_path, 'interf_imag.csv'),header=None, encoding='utf-8').values
        self.rawdata_imag = pd.read_csv(os.path.join(file_path, 'rawdata_imag.csv'),header=None, encoding='utf-8', low_memory=False).values

        # 初始化类参数
        self.transform = None       # 初始化数据转换操作，初始值为 None
        self.withimag = iscomplex    # 标记是否需要处理虚部数据
        
        # get stft result
        self.stft_data_raw,  self.stft_data_interf, self.f,  self.t = get_stft_data(self.interfdata_real, self.interfdata_imag, 
                                                                                    self.rawdata_real, self.rawdata_imag, 
                                                                                    iscomplex, fs, nperseg, noverlap)
        print(f'{self.stft_data_raw.shape=} || {{self.stft_data_interf.shape}} ')
        
        self.stft_data_interf, self.stft_data_interf_min, self.stft_data_interf_max = normalize_to_01(self.stft_data_interf)
        self.stft_data_raw, self.stft_data_raw_min, self.stft_data_raw_max = normalize_to_01(self.stft_data_raw)
        
        print(f'{self.stft_data_interf.shape=} || {self.f.shape=}')


    # 定义获取数据集中单个样本的方法
    def __getitem__(self, index):
        # 将指定索引的 实部数据&标签 转换为 torch.Tensor 类型
        signal_real = torch.from_numpy(self.stft_data_interf[index])
        label_real = torch.from_numpy(self.stft_data_raw[index])
        # # 将 实部数据&标签 展平为一维张量，并转换为 float32 类型
        # signal_real = signal_real.flatten().to(torch.float32)
        # label_real = label_real.flatten().to(torch.float32)

        if self.withimag:
            signal_imag = torch.from_numpy(self.data_imag[index])
            label_imag = torch.from_numpy(self.labels_imag[index])
            signal_imag = signal_imag.flatten().to(torch.float32)
            label_imag = label_imag.flatten().to(torch.float32)
            # 将 实部和虚部数据&标签 在第 0 维上堆叠，形成一个二维张量
            signal = torch.stack([signal_real, signal_imag], dim=0)
            label = torch.stack([label_real, label_imag], dim=0)
            return (signal_real, label_real)

        # # 将 实部信号数据&标签 调整形状为 (数据长度, 1)
        # signal_real = signal_real.reshape((len(signal_real), 1))
        # label_real = label_real.reshape((len(label_real), 1))
        return (signal_real, label_real)
    
    # 定义获取数据集长度的方法
    def __len__(self):
        # 返回实部数据的长度，即数据集的样本数量
        return len(self.data_real)
    # denormalize
    def __denormalize__(self, islabel):
        if islabel:
            return  self.stft_data_raw_min, self.stft_data_raw_max
        else:
            return  self.stft_data_interf_min, self.stft_data_interf_max
    # get f and t value for visualizing
    def __get_ft__(self):
        return self.f,  self.t 
    
    def __random_visualize__(self):
        # sample_idx = 50  # 选择第一个样本
        print(f'{self.stft_data_interf.shape[0]=}')
        sample_idx = np.random.randint(0,  self.stft_data_interf.shape[0]-1)
        raw_f, raw_t = self.__get_ft__()
        stft_data_raw = self.stft_data_raw[sample_idx]
        stft_data_interf = self.stft_data_interf[sample_idx]
        plt.figure(figsize=(10, 6))
        # interfered_data
        plt.subplot( 1, 2, 1 )
        plt.pcolormesh(raw_t[sample_idx], raw_f[sample_idx], stft_data_interf, shading='gouraud')
        # plt.pcolormesh(raw_t[sample_idx], raw_f[sample_idx], stft_data_raw, shading='gouraud')
        plt.title(f'interfered STFT Magnitude of Sample {sample_idx+1}')
        plt.ylabel('Frequency [Hz]')
        plt.xlabel('Time [sec]')
        plt.colorbar(label='Magnitude')
       # raw_data
        plt.subplot( 1, 2, 2 )
        plt.pcolormesh(raw_t[sample_idx], raw_f[sample_idx], stft_data_raw, shading='gouraud')
        # plt.pcolormesh(raw_t[sample_idx], raw_f[sample_idx], stft_data_interf, shading='gouraud')
        plt.title(f'raw STFT Magnitude of Sample {sample_idx+1}')
        plt.ylabel('Frequency [Hz]')
        plt.xlabel('Time [sec]')
        plt.colorbar(label='Magnitude')

        plt.tight_layout()
        plt.savefig('sample_stft.png')
        plt.show()

""" calculate stft all data """
def get_stft_data(data_real, data_imag, labels_real, labels_imag, iscomplex, fs, nperseg, noverlap):
    stft_data_raw = []
    stft_data_interf = []
    f = []
    t = []
    num_samples = data_real.shape[0]
    if iscomplex:
        raw_data = labels_real + 1j*labels_imag
        intef_data = data_real + 1j*data_imag
    else:
        raw_data = labels_real
        intef_data = data_real

    for i in range(num_samples):
        raw_result_f, raw_result_t, stft_result_raw = compute_stft(raw_data[i, :], fs=fs, nperseg=nperseg, noverlap=noverlap)     #  训练所需数据（无干扰）
        _, _, stft_result_interf = compute_stft(intef_data[i, :], fs=fs, nperseg=nperseg, noverlap=noverlap)  # 最终的验证数据（带干扰）

        stft_data_raw.append(stft_result_raw)
        stft_data_interf.append(stft_result_interf)     # 记录每个样本记录的数据
        f.append(raw_result_f)  # 记录绘图数据
        t.append(raw_result_t)

    stft_data_raw = np.array(stft_data_raw)  
    stft_data_interf = np.array(stft_data_interf)  
    f = np.array(f)  
    t = np.array(t)  
    return stft_data_raw, stft_data_interf, f, t



""" 过滤数据中的NaN值，并用mask_Value代替 """
def filte_raw_data(func, labels_real, mask_value):
    nan_mask = np.vectorize(lambda x: not isinstance(x, (int, float, np.number)))(labels_real)
    # nan_count = np.isnan(labels_real).sum()
    # print(f"Func:{func} || NaN值数量: {nan_count}/{labels_real.size} ({nan_count/labels_real.size:.2%})")
    # nan_mask = np.isnan(labels_real)
    # if not np.all(np.isnan(nan_mask)):

    nan_Pos = np.where(nan_mask)
    labels_real[nan_mask] = mask_value
  
    return labels_real


"""计算信号的STFT并返回幅度谱"""
def compute_stft(signal, fs=1e6, nperseg=128, noverlap=96):
    f, t, Zxx = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap, nfft=512)
    D_mag = np.abs(Zxx) 
    ref = np.max(D_mag)
    D_db_tensor = 20 * np.log10(D_mag / ref)  # dB公式
    return  f, t, D_db_tensor # 返回幅度谱 dB unit and original output for inverse stft
    
def normalize_to_01_withImage(data_real, data_imag):
    """
    将 complex 数据归一化到[0,1]范围
    
    参数:
    data_real: real part of the complex data
    data_imag: image part of the complex data
    
    返回:
    normalized_data_imag: 归一化后的  image part data
    normalized_data_real:   归一化后的   real part data
    down_border_data: 原始 complex 数据的最小值
    up_border_data: 原始 complex 数据的最大值
    """
    data_min_real = np.min(data_real)
    data_max_real = np.max(data_real)
    data_min_imag = np.min(data_imag)
    data_max_imag = np.max(data_imag)

    up_border_data = max(data_max_real, data_max_imag)
    down_border_data = max(data_min_real, data_min_imag)

    # 处理常数数据的情况（最大值等于最小值）
    if np.isclose(up_border_data, up_border_data):
        normalized_data_real = np.zeros_like(data_real)
        normalized_data_imag = np.zeros_like(data_imag)
    else:
        normalized_data_real = (data_real - down_border_data) / (up_border_data - down_border_data)
        normalized_data_imag = (data_imag - down_border_data) / (up_border_data - down_border_data)
    
    return normalized_data_real, normalized_data_imag, down_border_data, up_border_data


def normalize_to_01(data):
    """
    将数据归一化到[0,1]范围
    
    参数:
    data: 输入数据 (numpy数组)
    
    返回:
    normalized_data: 归一化后的数据
    data_min: 原始数据的最小值
    data_max: 原始数据的最大值
    """
    data_min = np.min(data)
    data_max = np.max(data)
    
    # 处理常数数据的情况（最大值等于最小值）
    if np.isclose(data_max, data_min):
        normalized_data = np.zeros_like(data)
    else:
        normalized_data = (data - data_min) / (data_max - data_min)
    
    return normalized_data, data_min, data_max

# def convert_stft_time_data(f,  data_imag, labels_real, labels_imag, iscomplex, fs, nperseg, noverlap):
#     stft_data_raw = []
#     stft_data_interf = []
#     f = []
#     t = []
#     num_samples = data_real.shape[0]
#     if iscomplex:
#         raw_data = labels_real + 1j*labels_imag
#         intef_data = data_real + 1j*data_imag
#     else:
#         raw_data = labels_real
#         intef_data = data_real
#     for i in range(num_samples):
#         raw_result_f, raw_result_t, stft_result_raw = compute_stft(raw_data[i, :], fs=fs, nperseg=nperseg, noverlap=noverlap)     #  训练所需数据（无干扰）
#         interf_result_f, interf_result_t, stft_result_interf = compute_stft(intef_data[i, :], fs=fs, nperseg=nperseg, noverlap=noverlap)  # 最终的验证数据（带干扰）

#         stft_data_raw.append(stft_result_raw)
#         stft_data_interf.append(stft_result_interf)     # 记录每个样本记录的数据
#         f.append(raw_result_f)  # 记录绘图数据
#         t.append(raw_result_t)

#     stft_data_raw = np.array(stft_data_raw)  
#     stft_data_interf = np.array(stft_data_interf)  
#     f = np.array(f)  
#     t = np.array(t)  
#     return stft_data_raw, stft_data_interf, f, t

# """ 定义获取归一化参数的函数 """
# def get_norm_para(file_path):
#     # 读取包含 实部数据&标签 的 CSV 文件，并将其转换为 numpy 数组
#     data_real = pd.read_csv(os.path.join(file_path, 'interf_real.csv'), header=None).values
#     labels_real = pd.read_csv(os.path.join(file_path, 'rawdata_real.csv'), header=None).values

#     # 数据过滤
#     nan_count = np.isnan(data_real).sum()
#     print(f"NaN值数量: {nan_count}/{data_real.size} ({nan_count/data_real.size:.2%})")
#     nan_mask = np.isnan(data_real)
#     nan_Pos = np.where(nan_mask)
#     data_real[nan_mask] = 0

#     nan_count = np.isnan(labels_real).sum()
#     print(f"NaN值数量: {nan_count}/{labels_real.size} ({nan_count/labels_real.size:.2%})")
#     nan_mask = np.isnan(labels_real)
#     nan_Pos = np.where(nan_mask)
#     labels_real[nan_mask] = 0


#     max_data = np.max(data_real)
#     min_data = np.min(data_real)
#     max_label = np.max(labels_real)
#     min_label = np.min(labels_real)

#     return max_data, min_data, max_data, min_data