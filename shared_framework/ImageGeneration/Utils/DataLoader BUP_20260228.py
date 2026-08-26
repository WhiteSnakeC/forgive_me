from matplotlib import pyplot as plt
from scipy import signal
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import os

# import sys
# # 添加项目根目录到Python路径
# sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
""" radar dataset with [complex-t data ---> abs stft data] output  """
class RadarDataset(torch.utils.data.Dataset):
    def __init__(self, data_path='', file_name=None, \
                 fs=819.2e6, nperseg=256, noverlap=248, nfft = 512, return_onesided=False):

        self.t_interf_real = pd.read_csv(os.path.join(data_path, \
                    'interf_real.csv' if file_name is None else file_name[0]),header=None).values
        self.t_interf_imag = pd.read_csv(os.path.join(data_path, \
                    'interf_imag.csv' if file_name is None else file_name[1]),header=None).values
        self.t_raw_real = pd.read_csv(os.path.join(data_path, \
                    'rawdata_real.csv'  if file_name is None else file_name[2]),header=None).values
        self.t_raw_imag = pd.read_csv(os.path.join(data_path, \
                    'rawdata_imag.csv'  if file_name is None else file_name[3]),header=None).values

        # construct complex data
        self.t_interf_c = self.t_interf_real + 1j*self.t_interf_imag
        self.t_raw_c = self.t_raw_real + 1j*self.t_raw_imag

        # get stft data in abs format with shape (512, 129) or (2, 512,129)
        self.f, self.t, self.stft_mag, self.stft_dB = compute_stft(self.t_interf_c, self.t_raw_c, 
                        fs=fs, nperseg=nperseg, noverlap=noverlap, nfft = nfft, return_onesided=return_onesided)
        self.stft_interf_mag, self.stft_raw_mag = self.stft_mag
        self.stft_interf_dB, self.stft_raw_dB = self.stft_dB
         
        # get real and imag part of the complex spectrum
        self.stft_interf_real = self.stft_interf_dB[0]
        self.stft_interf_imag = self.stft_interf_dB[1]
        self.stft_raw_imag = self.stft_raw_dB[0]
        self.stft_raw_real = self.stft_raw_dB[1]
        # self.stft_interf_real = np.real(self.stft_interf_dB)
        # self.stft_interf_imag = np.imag(self.stft_interf_dB)
        # self.stft_raw_imag = np.imag(self.stft_raw_dB)
        # self.stft_raw_real = np.real(self.stft_raw_dB)
        # print(f'{self.stft_interf_real.shape=}')

        # normalization
        self.stft_raw_dB_norm, self.stft_raw_dB_denormMin, self.stft_raw_dB_denormMax = \
                self.normalization_0_to_1(self.stft_raw_dB)
        self.stft_interf_dB_norm, self.stft_interf_dB_denormMin, self.stft_interf_dB_denormMax = \
                self.normalization_0_to_1(self.stft_interf_dB)
        self.stft_raw_mag_norm, self.stft_raw_mag_denormMin, self.stft_raw_mag_denormMax = \
                self.normalization_0_to_1(self.stft_raw_mag)
        self.stft_interf_mag_norm, self.stft_interf_mag_denormMin, self.stft_interf_mag_denormMax = \
                self.normalization_0_to_1(self.stft_interf_mag)
        


    def __getitem__(self, index):

        spect_com_interf = self.stft_interf_dB_norm[index]
        spect_com_raw = self.stft_raw_dB_norm[index]
        # spect_com_interf = np.expand_dims(self.stft_interf_dB_norm[index], 0)
        # spect_com_raw = np.expand_dims(self.stft_raw_dB_norm[index], 0)
        
        # 复数测试 return:
        #   name:  (raw_data, interf_data)
        #   shape: raw_data ---> (c, h, w) ---> (2, 512, 129)
    
        return (torch.tensor(spect_com_raw, dtype=torch.float32),
                torch.tensor(spect_com_interf, dtype=torch.float32))
     
    def __len__(self):
        return len(self.t_interf_real)
    
    def get_t_f(self):
        return self.t, self.f

    def __visualize_data__(self, index=None, ifSaveFig=False):
        if index is not None:
            sample_idx = index
        else:
            # get a random index
            sample_idx = np.random.randint(0,  self.t_interf_real.shape[0]-1)
        # get the f, t, data_interf, data_raw based on the index
        t = self.t
        f = self.f
        # use complex data (c, h, w)
        data_raw = self.stft_raw_dB_norm[sample_idx]
        data_interf = self.stft_interf_dB_norm[sample_idx]
        
        data_raw = abs(data_raw[0] + 1j* data_raw[1])
        data_interf = abs(data_interf[0] + 1j* data_interf[1])

        # call the function for visualization
        visulaize_sample_results(path=None if not ifSaveFig else 'Results/', 
                                index=sample_idx, 
                                data_sample=data_raw, 
                                sample_contrast=data_interf,
                                f=f,
                                t=t,
                                add_info='ComplexData-Test',
                                flim=None  )
                                # flim=[-25, 25])
                    
    def normalization_0_to_1(self, tensor, eps=1e-8):
        """
        STFT data normalization to [0, 1]

        :param tensor: tensor for normalization with (num_sample, c,  h, w)
        :param eps:    min value to avoid division by zero
        :return
            normalized tensor (num_sample, h, w)
            min, max (num_sample, 1, 1)
        """
    
        # preprocess stft data by its' type
        tensor = torch.from_numpy(tensor)
        magnitudes = tensor.clone()
        # print(f'{magnitudes.shape=}')
        # print(f'{magnitudes.dtype=}')

        # calculate min and max valu of each sample
        mag_min = magnitudes.flatten(start_dim=1).min(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
        mag_max = magnitudes.flatten(start_dim=1).max(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
        # calculate data range
        ranges = mag_max - mag_min
        ranges = torch.where( ranges<eps, torch.ones_like(ranges), ranges )
        # normalization
        # print(f'{magnitudes.shape=} || {mag_max.shape=}')
        normalized = ( magnitudes - mag_min )/ ranges

        return normalized.numpy(), mag_min.numpy(), mag_max.numpy()
    

class RadarDataset_1(torch.utils.data.Dataset):
    def __init__(self, data_path='', file_name=None, ifSaved=False, \
                 fs=819.2e6, nperseg=256, noverlap=248, nfft = 512, return_onesided=False):

        self.t_interf_real = pd.read_csv(os.path.join(data_path, \
                    'interf_real.csv' if file_name is None else file_name[0]),header=None).values
        self.t_interf_imag = pd.read_csv(os.path.join(data_path, \
                    'interf_imag.csv' if file_name is None else file_name[1]),header=None).values
        self.t_raw_real = pd.read_csv(os.path.join(data_path, \
                    'rawdata_real.csv'  if file_name is None else file_name[2]),header=None).values
        self.t_raw_imag = pd.read_csv(os.path.join(data_path, \
                    'rawdata_imag.csv'  if file_name is None else file_name[3]),header=None).values

        # construct complex data
        self.t_interf_c = self.t_interf_real + 1j*self.t_interf_imag
        self.t_raw_c = self.t_raw_real + 1j*self.t_raw_imag

        # get stft data in abs format with shape (512, 129) or (2, 512,129)
        self.f, self.t, self.stft_mag, self.stft_dB = compute_stft(self.t_interf_c, self.t_raw_c, 
                        fs=fs, nperseg=nperseg, noverlap=noverlap, nfft = nfft, return_onesided=return_onesided)
        self.stft_interf_mag, self.stft_raw_mag = self.stft_mag
        self.stft_interf_dB, self.stft_raw_dB = self.stft_dB
         
        # get real and imag part of the complex spectrum
        self.stft_interf_real = self.stft_interf_dB[0]
        self.stft_interf_imag = self.stft_interf_dB[1]
        self.stft_raw_imag = self.stft_raw_dB[0]
        self.stft_raw_real = self.stft_raw_dB[1]

        # normalization
        self.stft_raw_dB_norm, self.params_raw_dB = \
                self.normlization_0_to_1_distribution(self.stft_raw_dB)
        self.stft_interf_dB_norm, self.params_interf_dB = \
                self.normlization_0_to_1_distribution(self.stft_interf_dB)
        self.stft_raw_mag_norm, self.params_raw_mag = \
                self.normlization_0_to_1_distribution(self.stft_raw_mag)
        self.stft_interf_mag_norm, self.params_interf_mag = \
                self.normlization_0_to_1_distribution(self.stft_interf_mag)



    def __getitem__(self, index):

        spect_com_interf = self.stft_interf_dB_norm[index]
        spect_com_raw = self.stft_raw_dB_norm[index]
        # spect_com_interf = np.expand_dims(self.stft_interf_dB_norm[index], 0)
        # spect_com_raw = np.expand_dims(self.stft_raw_dB_norm[index], 0)
        
        # 复数测试 return:
        #   name:  (raw_data, interf_data)
        #   shape: raw_data ---> (c, h, w) ---> (2, 512, 129)
    
        return (torch.tensor(spect_com_raw, dtype=torch.float32),
                torch.tensor(spect_com_interf, dtype=torch.float32))
     
    def __len__(self):
        return len(self.t_interf_real)
    
    def get_t_f(self):
        return self.t, self.f

    def __visualize_data__(self, index=None):
        if index is not None:
            sample_idx = index
        else:
            # get a random index
            sample_idx = np.random.randint(0,  self.t_interf_real.shape[0]-1)
        # get the f, t, data_interf, data_raw based on the index
        t = self.t
        f = self.f
        # use complex data (c, h, w)
        data_raw = self.stft_raw_mag_norm[sample_idx]
        data_interf = self.stft_interf_mag_norm[sample_idx]
        
        data_raw = abs(data_raw[0] + 1j* data_raw[1])
        data_interf = abs(data_interf[0] + 1j* data_interf[1])
        # z = np.fft.ifftshift(z, axes=0 if z.ndim==2 else 1)
        # z = 10**(z / 20) - 1

        # call the function for visualization
        visulaize_sample_results(path=None, 
                                index=sample_idx, 
                                data_sample=data_raw, 
                                sample_contrast=data_interf,
                                f=f,
                                t=t,
                                add_info='ComplexData-Test',
                                flim=None  )
                                # flim=[-25, 25])
                    
    def normalization_0_to_1(self, tensor, eps=1e-8):
        """
        STFT data normalization to [0, 1]

        :param tensor: tensor for normalization with (num_sample, c,  h, w)
        :param eps:    min value to avoid division by zero
        :return
            normalized tensor (num_sample, h, w)
            min, max (num_sample, 1, 1)
        """
    
        # preprocess stft data by its' type
        tensor = torch.from_numpy(tensor)
        magnitudes = tensor.clone()
        # print(f'{magnitudes.shape=}')
        # print(f'{magnitudes.dtype=}')

        # calculate min and max valu of each sample
        mag_min = magnitudes.flatten(start_dim=1).min(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
        mag_max = magnitudes.flatten(start_dim=1).max(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
        # calculate data range
        ranges = mag_max - mag_min
        ranges = torch.where( ranges<eps, torch.ones_like(ranges), ranges )
        # normalization
        # print(f'{magnitudes.shape=} || {mag_max.shape=}')
        normalized = ( magnitudes - mag_min )/ ranges

        return normalized.numpy(), mag_min.numpy(), mag_max.numpy()
    
    def normlization_0_to_1_distribution(self, stft_data, eps=1e-8, ddof=0):
        """
        对STFT数据进行按样本标准化 (z-score), 每个样本独立计算自己的均值和标准差，并以此进行标准化

        参数:
            stft_data: numpy数组, 形状为 (n_samples, n_channels, height, width)
                    - n_samples: 样本数
                    - n_channels: 通道数, 如2, 实部+虚部，或更多预处理通道）
                    - height: 频率维度长度
                    - width: 时间维度长度
            eps: 小常数，防止除以零
            ddof: 标准差计算时的自由度, 0表示总体标准差, 1表示样本标准差

        返回:
            normalized_data: 标准化后的数据，形状与输入相同 (n_samples, n_channels, height, width)
            params: 字典，包含标准化参数：
                    'means' : 每个样本的均值列表，形状为 (n_samples,)
                    'stds'  : 每个样本的标准差列表，形状为 (n_samples,)
                    'eps'   : 使用的eps值 (标量)
                    'ddof'  : 使用的ddof值 (标量)
        """
        if stft_data.ndim != 4:
            raise ValueError(f"输入数据应为4维, 但得到{stft_data.ndim}维")

        n_samples, _, _, _ = stft_data.shape
        normalized = np.zeros_like(stft_data, dtype=np.float32)

        means = []
        stds = []

        for i in range(n_samples):
            sample = stft_data[i]  # 形状 (n_channels, height, width)
            mean = np.mean(sample)
            std = np.std(sample, ddof=ddof)

            if std < eps:
                std = 1.0

            means.append(mean)
            stds.append(std)

            normalized[i] = (sample - mean) / (std + eps)
        
        params = {
            'means': np.array(means),      # 列表，长度 n_samples
            'stds': np.array(stds),        # 列表，长度 n_samples
            'eps': eps,          # 标量
            'ddof': ddof,        # 标量
        }

        return normalized, params
    

"""计算信号的STFT并返回 abs or stack type"""
def compute_stft(data_interf=None, data_raw=None, stft_type='abs',
                 fs=819.2e6, nperseg=256, noverlap=248, nfft=512, return_onesided=False):
    # signal.ShortTimeFFT.stft(data_interf)
    f, t, Zxx_interf = signal.stft(data_interf, 
                                    fs=fs, 
                                    nperseg=nperseg, 
                                    noverlap=noverlap, 
                                    nfft=nfft, 
                                    return_onesided=return_onesided)
    _, _, Zxx_raw = signal.stft(data_raw, 
                                fs=fs, 
                                nperseg=nperseg, 
                                noverlap=noverlap, 
                                nfft=nfft, 
                                return_onesided=return_onesided)
    # absolute process of the output
    if stft_type == 'abs':
        stft_mag_raw = np.abs(Zxx_raw)  
        stft_mag_interf = np.abs(Zxx_interf) # get the absolute value

    else:
        stft_mag_raw = np.stack([np.real(Zxx_raw), np.imag(Zxx_raw)], axis=1)
        stft_mag_interf = np.stack([np.real(Zxx_interf), np.imag(Zxx_interf)], axis=1)
    # transform data in dB type
    stft_db_raw = 20 * np.log10(stft_mag_raw + 1)  # dB公式
    stft_db_interf = 20 * np.log10(stft_mag_interf + 1)  # dB公式
    # fftshift for visualization
    stft_db_raw = np.fft.fftshift(stft_db_raw, axes=stft_db_raw.ndim-2)
    stft_db_interf = np.fft.fftshift(stft_db_interf, axes=stft_db_interf.ndim-2)
    f = np.fft.fftshift(f, axes=0)

    return  f, t, (stft_mag_interf, stft_mag_raw) , (stft_db_interf, stft_db_raw)  # 返回幅度谱 dB unit and original output for inverse stft

""" istft calculation """
def compute_istft(z, z_o, fs=819.2e6, nperseg=256, noverlap=248, nfft=512, return_onesided=False):
    # get the angle of origin data
    p_original = np.angle(z_o)  
    # rescale the magnitude of z
    z = np.fft.ifftshift(z, axes=0 if z.ndim==2 else 1)
    z = 10**(z / 20) - 1
    # construct complex data
    z_new = z * np.exp(1j * p_original)
    # istft
    t, z_reconstructed = signal.istft(z_new, 
                        fs=fs, 
                        nperseg=nperseg, 
                        noverlap=noverlap, 
                        nfft=nfft, 
                        input_onesided=return_onesided)
    return t, z_reconstructed

""" visualization of the sample results """
def visulaize_sample_results(path, index, data_sample, sample_contrast, f, t,
                             if_showFig=True, if_saveFig=True, add_info='', flim=None):
    """
    可视化采样结果并保存
    """
    if isinstance(data_sample, torch.Tensor) and \
        isinstance(sample_contrast, torch.Tensor):

        # real_d, img_d = torch.split(data_sample, 1, dim=1)
        # real_c, img_c = torch.split(sample_contrast, 1, dim=1)
        # com_c = real_c +1j*img_c
        # com_d = real_d +1j*img_d

        com_c = sample_contrast[0][0].cpu().numpy()
        com_d = data_sample[0][0].cpu().numpy()
    else:
        com_c = sample_contrast
        com_d = data_sample

    if if_showFig:
        plt.figure(figsize=(10, 5))
        # interfered_data
        plt.subplot( 1, 2, 1 )
        # plt.pcolormesh( com_c, shading='gouraud')
        plt.pcolormesh( t/1e6, f/1e6, com_c, shading='gouraud')
        plt.title(f'interfered STFT Magnitude of Sample {index+1}')
        plt.ylabel('Frequency [MHz]')
        plt.xlabel('Time [sec]')
        plt.colorbar(label='Magnitude')
        if flim is not None:
            plt.ylim( flim )
        # raw_data / contructed data
        plt.subplot( 1, 2, 2 )
        # plt.pcolormesh( com_d, shading='gouraud')
        plt.pcolormesh( t/1e6, f/1e6, com_d, shading='gouraud')
        plt.title(f'reconstructed STFT Magnitude of Sample {index+1}')
        plt.ylabel('Frequency [MHz]')
        plt.xlabel('Time [sec]')
        plt.colorbar(label='Magnitude')
        if flim is not None:
            plt.ylim( flim )

        plt.tight_layout()
    if path is not None:
        plt.savefig(path + f'sample_{index+1}_{add_info}.png')
    plt.show()
    

""" get current datetime string for file name """
def get_current_datetime_str():
    """
    获取当前本地时间的字符串，格式为：YYYYMMDDHHMM
    例如：2026年2月27日20点22分 → "202602272022"
    """
    now = datetime.now()
    return now.strftime("%Y%m%d%H%M")

if __name__ == '__main__':

    dataset = RadarDataset('Data/Train', nperseg=256, noverlap=248, nfft=512, 
                           return_onesided=False)
    dataset.__visualize_data__(index=0, ifSaveFig=True)
    # interf_data = dataset.stft_interf_dB_norm
    # print(f'{interf_data.shape=}')

