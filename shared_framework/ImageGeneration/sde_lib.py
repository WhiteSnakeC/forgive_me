"""Abstract SDE classes, Reverse SDE, and VE/VP SDEs."""
# 本文件原本包含抽象的随机微分方程(SDE)类，但此处仅实现了 RectifiedFlow 类。
import abc
import torch
import numpy as np
from models import utils as mutils


class RectifiedFlow():
    """
    Rectified Flow 类，实现了一种基于常微分方程(ODE)的生成模型。
    该模型通过学习从噪声分布到数据分布的直线路径，允许使用 ODE 求解器快速采样。
    """
    def __init__(self, init_type='gaussian', noise_scale=1.0, reflow_flag=False,
                 reflow_t_schedule='uniform', reflow_loss='l2', use_ode_sampler='rk45',
                 sigma_var=0.0, ode_tol=1e-5, sample_N=None):
        """
        初始化 Rectified Flow 对象。

        参数:
            init_type: 初始分布类型，目前仅支持 'gaussian'。
            noise_scale: 初始高斯噪声的标准差缩放因子。
            reflow_flag: 是否启用 Reflow 过程（一种改进直线路径的方法）。
            reflow_t_schedule: Reflow 中时间采样的策略（如 uniform 均匀采样）。
            reflow_loss: Reflow 使用的损失函数类型，'l2' 或包含 'lpips' 感知损失。
            use_ode_sampler: ODE 求解器类型，如 'rk45' 或 'euler'。
            sigma_var: 用于退化 SDE 的方差参数，控制采样时的噪声水平。
            ode_tol: ODE 求解器的相对/绝对容差。
            sample_N: 固定采样步数（若使用欧拉法）。
        """
        if sample_N is not None:
            self.sample_N = sample_N   # 固定采样步数（用于欧拉法）
            print('Number of sampling steps:', self.sample_N)
        self.init_type = init_type      # 初始分布类型

        self.noise_scale = noise_scale  # 初始噪声的缩放因子
        self.use_ode_sampler = use_ode_sampler  # 采样器类型：'rk45' 或 'euler'
        self.ode_tol = ode_tol          # ODE 求解器容差
        # sigma_t 函数：在时间 t 时添加的方差，随时间线性减小到 0
        self.sigma_t = lambda t: (1. - t) * sigma_var
        print('Init. Distribution Variance:', self.noise_scale)
        print('SDE Sampler Variance:', sigma_var)
        print('ODE Tolerence:', self.ode_tol)

        self.reflow_flag = reflow_flag  # 是否进行 Reflow 训练
        if self.reflow_flag:
            self.reflow_t_schedule = reflow_t_schedule  # 时间采样调度
            self.reflow_loss = reflow_loss              # 损失类型
            if 'lpips' in reflow_loss:
                # 如果使用感知损失，导入 LPIPS 模型（VGG 基础）
                import lpips
                self.lpips_model = lpips.LPIPS(net='vgg')
                self.lpips_model = self.lpips_model.cuda()
                # 冻结 LPIPS 参数，不进行训练
                for p in self.lpips_model.parameters():
                    p.requires_grad = False

    @property
    def T(self):
        """返回总时间跨度，Rectified Flow 中时间 t 从 0 到 1。"""
        return 1.

    @torch.no_grad()
    def ode(self, init_input, model, reverse=False):
        """
        使用 SciPy 的 RK45 求解器求解概率流 ODE。

        参数:
            init_input: 初始样本张量，可以是噪声（若 reverse=False）或数据（若 reverse=True）。
            model: 神经网络模型，用于预测速度场（drift）。
            reverse: 若为 False，从 t=eps 到 T=1 正向求解（噪声→数据）；
                     若为 True，从 t=T 到 eps 反向求解（数据→噪声）。

        返回:
            x: ODE 求解得到的最终样本。
        """
        from models.utils import from_flattened_numpy, to_flattened_numpy, get_score_fn
        from scipy import integrate
        rtol = 1e-5   # 相对容差
        atol = 1e-5   # 绝对容差
        method = 'RK45'
        eps = 1e-3    # 避免 t=0 的数值问题

        # 初始样本的深拷贝
        x = init_input.detach().clone()

        # 获取模型的前向函数（不包含梯度计算）
        model_fn = mutils.get_model_fn(model, train=False)
        shape = init_input.shape
        device = init_input.device

        def ode_func(t, x):
            """
            ODE 的右侧函数：dx/dt = v(x, t)
            其中 v 是模型预测的速度场。
            """
            x = from_flattened_numpy(x, shape).to(device).type(torch.float32)
            # 构造时间张量，所有样本使用相同的 t，并缩放到模型所需的尺度（乘以 999）
            vec_t = torch.ones(shape[0], device=x.device) * t
            drift = model_fn(x, vec_t * 999)   # 模型输出速度场
            return to_flattened_numpy(drift)

        # 根据方向调用 ODE 求解器
        if reverse:
            # 反向：从 T 到 eps
            solution = integrate.solve_ivp(ode_func, (self.T, eps),
                                           to_flattened_numpy(x),
                                           rtol=rtol, atol=atol, method=method)
        else:
            # 正向：从 eps 到 T
            solution = integrate.solve_ivp(ode_func, (eps, self.T),
                                           to_flattened_numpy(x),
                                           rtol=rtol, atol=atol, method=method)

        # 提取最后一步的解，并恢复形状
        x = torch.tensor(solution.y[:, -1]).reshape(shape).to(device).type(torch.float32)
        nfe = solution.nfev   # 函数求值次数（Number of Function Evaluations）
        # print('NFE:', nfe)
        return x

    @torch.no_grad()
    def euler_ode(self, init_input, model, reverse=False, N=100):
        """
        使用简单欧拉法求解 ODE（固定步长）。

        参数:
            init_input: 初始样本。
            model: 速度场预测模型。
            reverse: 方向标志，False 为正（噪声→数据），True 为反（数据→噪声）。
            N: 离散化步数。
        """
        eps = 1e-3
        dt = 1. / N   # 固定步长

        x = init_input.detach().clone()
        model_fn = mutils.get_model_fn(model, train=False)
        shape = init_input.shape
        device = init_input.device

        for i in range(N):
            # 当前时间点，从 eps 到 T
            num_t = i / N * (self.T - eps) + eps
            t = torch.ones(shape[0], device=device) * num_t
            pred = model_fn(x, t * 999)   # 模型预测的速度
            # 欧拉更新：x = x + v * dt
            x = x.detach().clone() + pred * dt

        return x

    def get_z0(self, batch, train=True):
        """
        生成初始噪声样本（通常为标准高斯噪声）。

        参数:
            batch: 真实数据批次，用于获取形状和设备信息。
            train: 是否处于训练模式（不影响本实现，保留为接口统一）。

        返回:
            形状与 batch 相同的噪声张量。
        """
        n, c, h, w = batch.shape

        if self.init_type == 'gaussian':
            # 标准高斯噪声，乘以 noise_scale 控制方差
            cur_shape = (n, c, h, w)
            return torch.randn(cur_shape) * self.noise_scale
        else:
            raise NotImplementedError("INITIALIZATION TYPE NOT IMPLEMENTED")