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

class RadarDataset(torch.utils.data.Dataset):
    def __init__(self, data_path='', file_name=None, stft_type='stack', \
                 fs=819.2e6/16, nperseg=256, noverlap=248, nfft = 512, return_onesided=False):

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
        self.f, self.t, self.stft_raw_mag, self.stft_interf_mag = compute_stft(self.t_interf_c, self.t_raw_c, 
                        fs=fs, nperseg=nperseg, noverlap=noverlap, nfft = nfft, return_onesided=return_onesided,
                        stft_type=stft_type)

        # construct complex stft data with shape (n, h, w))
        self.stft_raw_mag_c = self.stft_raw_mag if stft_type=='abs' else \
                    self.stft_raw_mag[:, 0, :, :] + 1j * self.stft_raw_mag[:, 1, :, :]
        self.stft_interf_mag_c = self.stft_interf_mag if stft_type=='abs' else \
                    self.stft_interf_mag[:, 0, :, :] + 1j * self.stft_interf_mag[:, 1, :, :]
        
        # mag normalization
        self.stft_raw_mag_norm, self.raw_borders = \
                self.normalization_0_to_1(self.stft_raw_mag_c)
        self.stft_interf_mag_norm, self.interf_borders = \
                self.normalization_0_to_1(self.stft_interf_mag_c)
        
        # stack normalized complex data (n, 2, h, w)
        self.stft_raw_mag_norm_s = np.stack([np.real(self.stft_raw_mag_norm), 
                                             np.imag(self.stft_raw_mag_norm)], axis=1)
        self.stft_interf_mag_norm_s = np.stack([np.real(self.stft_interf_mag_norm), 
                                                np.imag(self.stft_interf_mag_norm)], axis=1)

        # # dB normalization (n, h, w)
        # self.stft_raw_dB_norm, self.raw_dB_borders = \
        #         self.normalization_0_to_1( log_transform_cplx(self.stft_raw_mag)[:,0,:,:] + 1j*log_transform_cplx(self.stft_raw_mag)[:,1,:,:]) 
        # self.stft_interf_dB_norm, self.interf_dB_borders = \
        #         self.normalization_0_to_1( log_transform_cplx(self.stft_interf_mag)[:,0,:,:] + 1j*log_transform_cplx(self.stft_interf_mag)[:,1,:,:]) 

        # # stack normalized complex data (n, 2, h, w)
        # self.stft_raw_dB_norm_s = np.stack([np.real(self.stft_raw_dB_norm), 
        #                                     np.imag(self.stft_raw_dB_norm)], axis=1)
        # self.stft_interf_dB_norm_s = np.stack([np.real(self.stft_interf_dB_norm), 
        #                                        np.imag(self.stft_interf_dB_norm)], axis=1)

    def __getitem__(self, index):

        spect_com_interf = self.stft_interf_mag_norm_s[index]
        spect_com_raw = self.stft_raw_mag_norm_s[index]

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
        # use complex data 
        if self.stft_raw_mag_norm_s.ndim == 3:
            # (num, h, w)
            data_raw = self.stft_raw_mag_norm[sample_idx]
            data_interf = self.stft_interf_mag_norm[sample_idx]
        else:
            # (num, c, h, w)
            data_raw = abs(self.stft_raw_mag_norm[sample_idx])
            data_interf = abs(self.stft_interf_mag_norm[sample_idx])

        # call the function for visualization
        visulaize_sample_results(path=None if not ifSaveFig else 'Results/', 
                                index=sample_idx, 
                                data_sample=data_raw, 
                                sample_contrast=data_interf,
                                f=f,
                                t=t,
                                add_info=get_current_datetime_str(),
                                flim=None  )
                                # flim=[-25, 25])
                    
    def normalization_0_to_1(self, data, eps=1e-8):
        """
        normalize the magnitude of the complex STFT data based on formulation:
            z_norm = z / max(|z|)

        inputs:
            stft data: complex stft tensor of shape (N, H, W) 
        
        outputs:
            normalized_data: complex stft tensor of shape of shape (N, H, W)
            border: max value of abs stft value of shape (N,)
        """
        isNumpy = False
        # transform numpy to tensor
        if isinstance(data, np.ndarray):
            tensor = torch.tensor(data)
            isNumpy = True
        # flatten the complex data from shape (N, H, W) to (N, H*W) 
        tensor_flatten = tensor.flatten(start_dim=1)  
        # get the max value of abs stft value for each sample, shape (N,)
        borders = torch.max(torch.abs(tensor_flatten), dim=1).values
        # avoid division by zero
        borders = torch.where(borders == 0, torch.tensor(eps), borders)
        # normalize the data
        normalized_data = tensor / borders.reshape(-1, 1, 1)
        
        return (normalized_data.numpy(), borders.numpy()) if isNumpy else (normalized_data, borders)
    
    def inverse_normalization_0_to_1(self, data, borders):
        """
        inverse normalization of the stft data based on formulation:
            z = z_norm * max(|z|)
        
        参数:
        normalized_data: complex stft tensor of shape (N, H, W)
        borders: tensor of shape (N,)
        
        返回:
        original_data: complex stft tensor of shape (N, H, W)
        """
        isNumpy = False
        # transform numpy to tensor
        if isinstance(data, np.ndarray):
            tensor = torch.tensor(data)
            isNumpy = True
        # inverse normalization
        original_data = tensor * borders.reshape(-1, 1, 1)
        
        return original_data.numpy() if isNumpy else original_data
    

"""计算信号的STFT并返回 abs or stack type"""
def compute_stft(data_interf=None, data_raw=None, stft_type='stack',
                 fs=819.2e6/16, nperseg=256, noverlap=248, nfft=512, return_onesided=False):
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

    # fftshift for visualization
    stft_mag_raw = np.fft.fftshift(stft_mag_raw, axes=stft_mag_raw.ndim-2)
    stft_mag_interf = np.fft.fftshift(stft_mag_interf, axes=stft_mag_interf.ndim-2)
    f = np.fft.fftshift(f, axes=0)

    return  f, t, stft_mag_raw, stft_mag_interf   # 返回幅度谱 dB unit and original output for inverse stft


""" istft calculation """
def compute_istft(z, z_o, fs=819.2e6/16, nperseg=256, noverlap=248, nfft=512, return_onesided=False):
    """
    Docstring for compute_istft
    
    :param z: input stacked stft data with shape ((real, interf), h, w )
    :param z_o: reference stacked stft data with shape ((real, interf), h, w )
    """
    # construct complex data for istft
    z = z[0] + 1j*z[1]
    # rescale the magnitude of z
    z = np.fft.ifftshift(z, axes=0 if z.ndim==2 else 1)
    # construct complex data
    z_new = z
    # istft
    t, z_reconstructed = signal.istft(z_new, 
                        fs=fs, 
                        nperseg=nperseg, 
                        noverlap=noverlap, 
                        nfft=nfft, 
                        input_onesided=return_onesided)
    return t, z_reconstructed

import numpy as np

def log_transform_cplx(data):
    """
    复数整体对数变换：Y = log(1 + X)
    输入: data, shape (N,2,F,T)  data[:,0] = 实部, data[:,1] = 虚部
    输出: out,  shape (N,2,F,T)  out[:,0] = real(Y), out[:,1] = imag(Y)
    """
    real = data[:, 0, :, :]
    imag = data[:, 1, :, :]
    X = real + 1j * imag
    Y = np.log(1 + X)                # 复数对数，主分支
    out = np.stack([Y.real, Y.imag], axis=1)
    return out

def inverse_log_transform_cplx(transformed):
    """
    逆变换：X = exp(Y) - 1
    输入: transformed, shape (N,2,F,T)  transformed[:,0]=real(Y), transformed[:,1]=imag(Y)
    输出: recovered, shape (N,2,F,T)  恢复的实部/虚部
    """
    real_y = transformed[:, 0, :, :]
    imag_y = transformed[:, 1, :, :]
    Y = real_y + 1j * imag_y
    X = np.exp(Y) - 1
    recovered = np.stack([X.real, X.imag], axis=1)
    return recovered


""" visualization of the sample results """
def visulaize_sample_results(path, index, data_sample, sample_contrast, f, t,
                             if_showFig=True, add_info='', flim=None):
    """
    可视化采样结果并保存
    """
    if isinstance(data_sample, torch.Tensor) and \
        isinstance(sample_contrast, torch.Tensor):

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
    

""" get current datetime string for saving figure """
def get_current_datetime_str():
    """
    获取当前本地时间的字符串，格式为: YYYYMMDDHHMM
    例如: 2026年2月27日20点22分 → "202602272022"
    """
    now = datetime.now()
    return now.strftime("%Y%m%d%H%M")

""" construct the complex stft data based on the real and imag part input"""
def get_complex_stft_data(stft_data, ifAbs=False):
    """
    输入实部和虚部的堆叠数据，返回复数形式的STFT数据
    参数: 
        stft_data: tensor of shape (2, H, W) or (1000, 2, H, W) - 堆叠的实部和虚部数据
    返回: 
        complex_stft: tensor of shape (H, W) or (1000, H, W)  - 复数形式的STFT数据
    """
    if stft_data.ndim == 3:
        # 输入形状为 (2, H, W)
        real_part = stft_data[0]  # shape (H, W)
        imag_part = stft_data[1]  # shape (H, W)
    elif stft_data.ndim == 4:
        # 输入形状为 (1000, 2, H, W)
        real_part = stft_data[:, 0]  # shape (1000, H, W)
        imag_part = stft_data[:, 1]  # shape (1000, H, W)
    else:
        raise ValueError("Input stft_data must have either 3 or 4 dimensions.")
    complex_stft = real_part + 1j * imag_part 
    
    return abs(complex_stft) if ifAbs else complex_stft

if __name__ == '__main__':

    # dataset = RadarDataset('Data/Train', nperseg=256, noverlap=248, nfft=512, 
    #                        return_onesided=False, stft_type='stack')
    # dataset.__visualize_data__(index=0, ifSaveFig=True)
    # raw = dataset.t_raw_c[0]
    # interf = dataset.t_interf_c[0]

    # import scipy.io as sio
    # time_file_name = f'Results/AAAA.mat'
    # sio.savemat(time_file_name, {'truth': raw,
    #                             'interf': interf})

    data_path = 'Data/Train'
    file_name = ['interf_real_sourceNum_recorded.csv',
                'interf_imag_sourceNum_recorded.csv',
                'rawdata_real_sourceNum_recorded.csv', 
                'rawdata_imag_sourceNum_recorded.csv']

    dataset = RadarDataset('Data/Train', file_name=file_name, nperseg=256, noverlap=248, nfft=512, stft_type='stack')
    dataset.__visualize_data__(index=0, ifSaveFig=True)
    print(f'{dataset.stft_interf_mag_norm.shape=}')

    # raw = dataset.t_raw_c[0]
    # interf = dataset.t_interf_c[0]
    # stft_raw_mag = dataset.stft_raw_mag_c[0]
    # stft_interf_mag = dataset.stft_interf_mag_c[0]

    # import scipy.io as sio
    # time_file_name = f'Results/AAAA.mat'
    # sio.savemat(time_file_name, {'truth': raw,
    #                             'interf': interf})

    # visulaize_sample_results(path='Results/', index=0, 
    #                         data_sample=abs(stft_raw_mag),
    #                         sample_contrast=abs(stft_interf_mag),
    #                         f=dataset.f, 
    #                         t=dataset.t,
    #                         add_info='stft_dB',)




    # raw_norm, interf_norm = dataset.__getitem__(0)  # (2, 512, 129)
    
    # data_inverse = dataset.inverse_normalization_0_to_1(dataset.stft_raw_mag_norm[0], dataset.raw_borders[0])
    # print(f"原始数据形状: {np.max(data_inverse - dataset.stft_raw_mag_c[0])=}")
    # print(f"原始数据类型: {data_inverse.shape=}")
    # print(f'{abs(a[0]) - abs(raw_norm_complex.numpy())=}')
    # print(f'{interf_data.shape=}')

    # stft_raw_sample = dataset.stft_raw_mag_c[0]  # (512, 129)
    # stft_interf_sample = dataset.stft_interf_mag_c[0]  # (512, 129)
    # print(f"STFT raw sample shape: {stft_raw_sample.shape=} || STFT interf sample shape: {stft_interf_sample.shape=}")
    # raw_phase = np.angle(stft_raw_sample)
    # interf_phase = np.angle(stft_interf_sample)

    # raw_abs = np.abs(stft_raw_sample)
    # interf_abs = np.abs(stft_interf_sample)
    # visulaize_sample_results(path='Results/', index=0, data_sample=raw_abs, sample_contrast=interf_abs,
    #                          f=dataset.f, t=dataset.t, add_info='abs', if_showFig=True, flim=None)
