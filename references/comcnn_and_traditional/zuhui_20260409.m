%% 测试数据格式
clear, clc;
% 基础参数定义
for i = 1
% 参数设置
c = 3e8;             %光速
startFreq = 76.5e9;  %起始频率
Tr = 20e-6;          %扫频时间 也就是周期
fs = 819.2e6;         %采样率
Samples = Tr*fs;     %采样点数
chirps = 128;

slope = 30e12;       %chirp斜率
Bandwidth = slope * Tr ; %发射信号有效带宽
centerFreq = startFreq + Bandwidth / 2; %中心频率
lambda = c / centerFreq; %波长

t = 0:1/fs:Tr-(1/fs); %高采样率下的时间序列
f_range = (-Samples/2:1:Samples/2 - 1)/Samples * fs;%距离频率序列（高采样率）
fd_velocity = (-chirps/2:1:chirps/2 - 1)/chirps / Tr;%多普勒频率序列
velocity = fd_velocity*lambda/2;%速度序列

N = 16;%高采样率与低采样率之比
lowsamples = Samples/N;%低采样率下的采样点数
fs_lowsamples = fs/N;%低采样率
t_lowsamples = t(1:N:end);%低采样率下的时间序列
f_lowsamples = (-lowsamples/2:1:lowsamples/2 - 1)/lowsamples * fs_lowsamples;%低采样率下的距离频率序列
range = f_lowsamples*c/(2*slope);%低采样率下的距离序列
end

%% 对比方法验证（受扰-未受扰-各方法抑制后的 RangeFFT 图）
% 导入数据
CCNN   = "Model_Results\ComCNN_20260423.mat";
% TGRS = "Model_Results\TGRS_former.mat";
TGRS = "Model_Results\TGRS_former_20260506.mat";
% TGRS_2 = "Model_Results\LSTMModel_SelfAtt_val_loss_0.055_imag.mat";
% SMLD = "Model_Results\ckpt_model_reference_ComSeparLayer_20260401.mat";
SMLD  = "Model_Results\xxxxx.mat";  % 模型输出
datas_CCNN = load(CCNN);
datas_TGRS  = load(TGRS);
datas_SMLD = load(SMLD);

raw_datas_t = datas_SMLD.truth;
interf_datas_t =  datas_SMLD.interf;
output_datas_t_smld = datas_SMLD.recon;
output_datas_t_com1 = datas_CCNN.comgru;
output_datas_t_com2 = datas_TGRS.recon;


% 基本绘图参数
index = 1;
circle_num = length(raw_datas_t(:, 1));
ifDrawF = true;
ifShowS = true;
% 数据记录变量
for i = 1
    avg_sinr_interf = 0;
    avg_sinr_D = 0;
    avg_sinr_anc = 0;
    avg_sinr_w = 0;
    total_sinr_interf = [];
    total_sinr_D = [];
    total_sinr_anc = [];
    total_sinr_w = [];
    sum_sinr_interf = 0;
    sum_sinr_D = 0;
    sum_sinr_anc = 0;
    sum_sinr_w = 0;
    target_nums = 0;
end

for i = 1
    % 获取时序数据样本和相应的距离FFT结果
    for i = 1
        % 获取单份时序样本
        the_input = interf_datas_t(index,:);
        the_groundTruth = raw_datas_t(index,:);
        % 获取单份样本的距离FFT张量信息
        fft_R_truth = fftshift(fft(raw_datas_t(index, :))/lowsamples);         % 原始数据
        fft_R_truth = fft_R_truth( lowsamples/2+1:1:lowsamples );
        fft_R_interf = fftshift(fft(interf_datas_t(index, :))/lowsamples);     % 受扰数据
        fft_R_interf = fft_R_interf( lowsamples/2+1:1:lowsamples );
        fft_R_recon = fftshift(fft(output_datas_t_smld(index, :))/lowsamples);    % 重建数据
        fft_R_recon = fft_R_recon( lowsamples/2+1:1:lowsamples );
        fft_R_c1 = fftshift(fft(output_datas_t_com1(index, :))/lowsamples);    % cnn   对比方法数据
        fft_R_c1 = fft_R_c1( lowsamples/2+1:1:lowsamples );
        fft_R_c2 = fftshift(fft(output_datas_t_com2(index, :))/lowsamples);    % TGRS 对比方法数据
        fft_R_c2 = fft_R_c2( lowsamples/2+1:1:lowsamples );
        
    end
    % 计算 SINR
    SINR_afIM  = calculate_sinr_simu( abs(fft_R_truth), ...
        abs( fft_R_recon));            % 单位：dB
    SINR_interf = calculate_sinr_simu( abs(fft_R_truth),  ...
        abs( fft_R_interf ));           % 单位：dB
    SINR_afCnn = calculate_sinr_simu(  abs(fft_R_truth), ...
        abs( fft_R_c1 ));                % 单位：dB
    SINR_afTGRS = calculate_sinr_simu(  abs(fft_R_truth), ...
        abs( fft_R_c2 ));                % 单位：dB

    if ifShowS
        disp('=========================');
        disp(['样本------- ', num2str(index)]);
        disp(['受扰信号 = ', num2str(SINR_interf)]);
        disp(['扩散抑制 = ', num2str(SINR_afIM)]);
        disp(['CNN抑制= ', num2str(SINR_afCnn)]);
        disp(['TGRS抑制= ', num2str(SINR_afTGRS)]);
    end

    % 1D rangeFFT 图对比
    if ifDrawF 
        figure('Name', [num2str(index), '||', '1D range FFT']);
        subplot(3,1,1)% ComCNN对比方法 com1
        hold on
        plot( range(513:end), db(abs(fft_R_truth))  ,'LineWidth',1.5 );
        plot( range(513:end), db(abs(fft_R_c1)) ,'LineWidth',1.5);
        plot( range(513:end), db(abs(fft_R_interf)),'LineWidth',1.5, 'LineStyle','-.' );
        xlim([0,50]);
        ylim([-50,10]);
        xlabel('Range (m)');
        ylabel('Amplitude (dB)');
        set(gca,'FontSize',20,'fontname','Times New Roman','FontWeight','bold');
        set(gca,'linewidth',2);
        set(gca,'XTick',[0:10:50]);
        set(gca,'YTick',[-50:15:10]);
        box on
        grid on
        legend('raw signal', 'reconstructed signal', 'interf signal', 'southoutside');
        title('ComCNN', 'FontWeight','bold');

        subplot(3,1,2) % diffusion 对比方法
        hold on
        plot( range(513:end), db(abs(fft_R_truth)) ,'LineWidth',1.5  );
        plot( range(513:end), db(abs(fft_R_recon)),'LineWidth',1.5 );
        plot( range(513:end), db(abs(fft_R_interf)) ,'LineWidth',1.5, 'LineStyle','-.');
        xlim([0,50])
        ylim([-50,10])
        xlabel('Range (m)');
        ylabel('Amplitude (dB)');
        set(gca,'FontSize',20,'fontname','Times New Roman','FontWeight','bold');
        set(gca,'linewidth',2);
        set(gca,'XTick',[0:10:50]);
        set(gca,'YTick',[-50:15:10]);
        box on
        grid on
        legend('raw signal', 'reconstructed signal', 'interf signal', 'southoutside');
        title('SMLD', 'FontWeight','bold');

        subplot(3,1,3) % TGRS 对比方法 com2
        hold on
        plot( range(513:end), db(abs(fft_R_truth)) ,'LineWidth',1.5  );
        plot( range(513:end), db(abs(fft_R_c2)),'LineWidth',1.5 );
        plot( range(513:end), db(abs(fft_R_interf)) ,'LineWidth',1.5, 'LineStyle','-.');
        xlim([0,50])
        ylim([-50,10])
        xlabel('Range (m)');
        ylabel('Amplitude (dB)');
        set(gca,'FontSize',20,'fontname','Times New Roman','FontWeight','bold');
        set(gca,'linewidth',2);
        set(gca,'XTick',[0:10:50]);
        set(gca,'YTick',[-50:15:10]);
        box on
        grid on
        legend('raw signal', 'reconstructed signal', 'interf signal', 'southoutside');
        title('TGRS', 'FontWeight','bold');
    end
    
    % 2D STFT 图对比
    if ifDrawF
        windowN = 128;
        FFT_len = 1024;%length(firstChirp)\windowN
        Length_Overlap = 120; %120/64
        %  对比方法1
        figure('Name', [num2str(index), '||', 'STFT_Com1']);
        [sig_TF,f_TF,t_TF] = stft(output_datas_t_com1(index, :),fs_lowsamples, ...
                'Window',hamming(windowN,'periodic'), ...
                'OverlapLength',Length_Overlap, ...
                'FFTLength',FFT_len);
        surf(t_TF*1e6, f_TF/1e6, db(abs(sig_TF)))
        shading interp %使图像变光滑
        view(2)
        colorbar;
        colormap('jet')
        caxis([10,50])%设置colorbar色阶范围
        set(get(colorbar,'title'), 'string', 'dB');
        % xlim([1.25,38.75])
        % ylim([-25,25]);
        % set(gca,'XTick',[5:5:35]); 
        % set(gca,'YDir','normal');
        xlabel('Time [μs]')
        ylabel('Frequency [MHz]')
        set(gca,'FontSize',19,'fontname','Times New Roman','FontWeight','bold');
        set(gca,'linewidth',1);
        % 第一版大小
        % set(gcf, 'Position', [680 495 480,420]);
        % set(gca,'Position', [0.155,0.17,0.7,0.74]);

        % smld方法
        figure('Name', [num2str(index), '||', 'STFT_SMLD']);
        [sig_TF,f_TF,t_TF] = stft(output_datas_t_smld(1, :), fs_lowsamples, ...
                'Window',hamming(windowN,'periodic'), ...
                'OverlapLength',Length_Overlap, ...
                'FFTLength',FFT_len);
        surf(t_TF*1e6,f_TF/1e6,db(abs(sig_TF)))
        shading interp %使图像变光滑
        view(2)
        colorbar;
        colormap('jet')
        caxis([10,50])%设置colorbar色阶范围
        set(get(colorbar,'title'),'string','dB');
        xlabel('Time [μs]')
        ylabel('Frequency [MHz]')
        set(gca,'FontSize',19,'fontname','Times New Roman','FontWeight','bold');
        set(gca,'linewidth',1);
        
        % 干扰方法
        figure('Name', [num2str(index), '||', 'STFT_Interf']);
        [sig_TF,f_TF,t_TF] = stft(interf_datas_t(1, :), fs_lowsamples, ...
            'Window',hamming(windowN,'periodic'), ...
            'OverlapLength',Length_Overlap, ...
            'FFTLength',FFT_len);
        surf(t_TF*1e6,f_TF/1e6,db(abs(sig_TF)))
        shading interp %使图像变光滑
        view(2)
        colorbar;
        colormap('jet')
        caxis([10,50])%设置colorbar色阶范围
        set(get(colorbar,'title'),'string','dB');
        xlabel('Time [μs]')
        ylabel('Frequency [MHz]')
        set(gca,'FontSize',19,'fontname','Times New Roman','FontWeight','bold');
        set(gca,'linewidth',1);

         % 纯净信号方法
        figure('Name', [num2str(index), '||', 'STFT_Raw']);
        [sig_TF,f_TF,t_TF] = stft(raw_datas_t(1, :), fs_lowsamples, ...
            'Window',hamming(windowN,'periodic'), ...
            'OverlapLength',Length_Overlap, ...
            'FFTLength',FFT_len);
        surf(t_TF*1e6,f_TF/1e6,db(abs(sig_TF)))
        shading interp %使图像变光滑
        view(2)
        colorbar;
        colormap('jet')
        caxis([10,50])%设置colorbar色阶范围
        set(get(colorbar,'title'),'string','dB');
        xlabel('Time [μs]')
        ylabel('Frequency [MHz]')
        set(gca,'FontSize',19,'fontname','Times New Roman','FontWeight','bold');
        set(gca,'linewidth',1);

        %  对比方法2
        figure('Name', [num2str(index), '||', 'STFT_Com1']);
        [sig_TF,f_TF,t_TF] = stft(output_datas_t_com2(index, :),fs_lowsamples, ...
                'Window',hamming(windowN,'periodic'), ...
                'OverlapLength',Length_Overlap, ...
                'FFTLength',FFT_len);
        surf(t_TF*1e6, f_TF/1e6, db(abs(sig_TF)))
        shading interp %使图像变光滑
        view(2)
        colorbar;
        colormap('jet')
        caxis([10,50])%设置colorbar色阶范围
        set(get(colorbar,'title'), 'string', 'dB');
        xlabel('Time [μs]')
        ylabel('Frequency [MHz]')
        set(gca,'FontSize',19,'fontname','Times New Roman','FontWeight','bold');
        set(gca,'linewidth',1);


    end
end




