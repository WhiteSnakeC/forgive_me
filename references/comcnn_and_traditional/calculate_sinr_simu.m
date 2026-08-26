% 
% %% old version
%  function sinr = calculate_sinr_simu(raw, interf)
%  % function: 
%  %      计算SINR参数
%  % input:
%  %      raw:    无干扰仿真数据
%  %      interf: 受干扰或干扰抑制后的数据
%  % output:
%  %      sinr:   受干扰或干扰抑制后的信干噪比数据
%     fft_R_truth = abs(raw);
%     fft_R_interf = abs(interf);
% 
%     signal_power = mean( abs( fft_R_truth ).^2 );                             % 目标信号功率
%     noise_plus_interference = fft_R_interf -  fft_R_truth;                  % 纯受扰信号干扰+噪声成分
%     interf_noise_power = mean(abs(noise_plus_interference).^2);  % 纯受扰信号干扰+噪声功率
%     sinr  = 10 * log10(signal_power / interf_noise_power);               % 单位：dB
%  end


% % % theory-based version 1 
% function sinr = calculate_sinr_simu( raw, interf )
% % input: range-FFT signal
%     raw = abs(raw);
%     interf = abs(interf);
% 
%     raw_mean = mean(raw);   % get the mean value of the raw signal 
%     raw_part   = raw( raw > raw_mean );    % get the raw value part
%     noise_part = raw( raw<= raw_mean);   % get the noise value part
%     interf_part = interf - raw; % get the interf value part
%     % 
%     p_raw_part = sum(    abs(raw_part).^2    ) / length(raw_part).^2;
%     p_noise_part = sum( abs(noise_part).^2  ) / length(noise_part).^2;
%     p_interf_part = sum( abs(interf_part).^2 ) / length(interf_part).^2;
% 
%     sinr = db(p_raw_part / (p_noise_part + p_interf_part));
% end

%% referencen version from ComCNN
function sinr = calculate_sinr_simu( raw, recon )
% input: time signal or range-FFT signal
    l2_s = sum(raw.^2);
    l2_sTilde_sub_s = sum(( recon  - raw ).^2);

    sinr = 10 * log10(l2_s ./ l2_sTilde_sub_s);
end




%% theory-based version 2 
% function sinr = calculate_sinr_simu( raw, interf )
%     raw = abs(raw);
%     interf = abs(interf);
% 
%     raw_mean = mean(raw);   % get the mean value of the raw signal 
%     raw_part   = raw( raw > raw_mean );    % get the raw value part
%     noise_part = raw( raw<= raw_mean);   % get the noise value part
%     interf_part = interf - raw; % get the interf value part
% 
%     % calculate 
%     mean_noise_mag = mean( noise_part );
%     p_raw_part = sum(    abs( raw_part ).^2    ) / length(raw).^2;
%     p_noise_part = sum( abs( mean_noise_mag ).^2 * length(raw) ) / length(raw).^2;
%     p_interf_part = sum( abs( interf_part( raw > raw_mean ) ).^2 ) / length(raw).^2;

% subplot(1,3,1);
% plot(interf)
% subplot(1,3,2);
% plot(interf_part)
% subplot(1,3,3);
% plot(raw);


% function snr_val = calculate_sinr_simu(data, target_num, target_local, safe_unit )
% % 输入参数：
% % data - 包含信号的一维数组
% % target_num 目标数目
% % target_local 目标位置
% %
%     snr_sum = 0;
%     for  i = 1:target_num
%         snr_sum = snr_sum + calculate_one_snr(data, target_local(i), safe_unit);
%     end
% 
%     snr_val = snr_sum / length(target_num);
% end
% 
% function snr_value = calculate_one_snr(data, i, num_points)
%     % 输入参数：
%     % data - 包含信号的一维数组
%     % i - 目标位置的索引    
%     % num_points - 附近点的数量
% 
%     % 确定信号和噪声区域
%     signal_start = max(10, i - num_points);
%     signal_end = min(length(data), i + num_points);
% 
%     % 提取底噪区域
%     noise_region = [data(signal_start:i-5), data(i+5:signal_end)];
% 
%     % 计算信号能量和噪声能量
%     signal_energy = data(i).^2;
%     noise_energy = sum(noise_region.^2) / length(noise_region);
% 
%     % 计算信噪比 (SNR)
%     snr_value = 10 * log10(signal_energy / noise_energy);
% end
% 




%     sinr = db(p_raw_part / (p_noise_part + p_interf_part));
% end
% % ComCNN refer version

% clear,clc;
% index = 1;
% for i = 1
% % 参数设置
% c = 3e8;             %光速
% startFreq = 76.5e9;  %起始频率
% Tr = 20e-6;          %扫频时间 也就是周期
% fs = 819.2e6;         %采样率
% Samples = Tr*fs;     %采样点数
% chirps = 128;
% 
% slope = 30e12;       %chirp斜率
% Bandwidth = slope * Tr ; %发射信号有效带宽
% centerFreq = startFreq + Bandwidth / 2; %中心频率
% lambda = c / centerFreq; %波长
% 
% t = 0:1/fs:Tr-(1/fs); %高采样率下的时间序列
% f_range = (-Samples/2:1:Samples/2 - 1)/Samples * fs;%距离频率序列（高采样率）
% fd_velocity = (-chirps/2:1:chirps/2 - 1)/chirps / Tr;%多普勒频率序列
% velocity = fd_velocity*lambda/2;%速度序列
% 
% N = 16;%高采样率与低采样率之比
% lowsamples = Samples/N;%低采样率下的采样点数
% fs_lowsamples = fs/N;%低采样率
% t_lowsamples = t(1:N:end);%低采样率下的时间序列
% f_lowsamples = (-lowsamples/2:1:lowsamples/2 - 1)/lowsamples * fs_lowsamples;%低采样率下的距离频率序列
% range = f_lowsamples*c/(2*slope);%低采样率下的距离序列
% end
% 
% datas = load("Data\LSTMModel_SelfAtt_val_loss_0.055.mat");
% raw_datas_t = datas.TruthChirps;
% interf_datas_t =  datas.InterfChirps;
% output_datas_t = datas.OutputChirps;
% 
% fft_R_truth = fftshift(fft(raw_datas_t(index, :))/lowsamples);    % 原始数据
% fft_R_truth = fft_R_truth( lowsamples/2+1:1:lowsamples );
% fft_R_interf = fftshift(fft(interf_datas_t(index, :))/lowsamples);    % 受扰数据
% fft_R_interf = fft_R_interf( lowsamples/2+1:1:lowsamples );
% fft_R_recon = fftshift(fft(output_datas_t(index, :))/lowsamples);    % 重建数据
% fft_R_recon = fft_R_recon( lowsamples/2+1:1:lowsamples );
% 
% % subplot(1,3,3)% diffusion 对比方法
% hold on
% % plot( range(513:end), db(abs(fft_R_truth)) ,'LineWidth',1.5 );
% % plot( range(513:end), db(abs(fft_R_recon)),'LineWidth',1.5 );
% % plot( range(513:end), db(abs(fft_R_interf)) ,'LineWidth',1.5);
% plot( range(513:end), abs(fft_R_truth) ,'LineWidth',1.5 );
% plot( range(513:end), abs(fft_R_recon),'LineWidth',1.5 );
% plot( range(513:end), abs(fft_R_interf) ,'LineWidth',1.5);
% xlim([0,50])
% % ylim([-50,10])
% xlabel('Range (m)');
% ylabel('Amplitude (dB)');
% set(gca,'FontSize',20,'fontname','Times New Roman','FontWeight','bold');
% set(gca,'linewidth',2);
% set(gca,'XTick',[0:10:50]);
% set(gca,'YTick',[-50:15:10]);
% box on
% grid on
% legend('raw signal', 'reconstructed signal', 'interf signal', 'southoutside');
% title('SMLD', 'FontWeight','bold');
% % 
% % raw_mean = mean(raw);   % get the mean value of the raw signal 
% % raw_part   = raw( raw > raw_mean );    % get the raw value part
% % noise_part = raw( raw<= raw_mean);   % get the noise value part
% % interf_part = interf - raw; % get the interf value part
% % 
% % p_raw_part = sum(    abs(raw_part).^2    ) / length(raw_part).^2;
% % p_noise_part = sum( abs(noise_part).^2  ) / length(noise_part).^2;
% % p_interf_part = sum( abs(interf_part).^2 ) / length(interf_part).^2;
% % 
% % sinr = p_raw_part / (p_noise_part + p_interf_part);
% 
% 
