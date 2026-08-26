import os
import run_lib_pytorch
from ml_collections import config_flags
from absl import flags

# 1. 定义路径和模式
CONFIG_PATH = 'configs/rectified_flow/mmwaveradar_config.py'  
WORKDIR = 'logs/my_experiment_3'                           # 文件保存点
MODE = 'train'                                           # 可选 'train' 或 'eval'
# MODE = 'eval'                                           # 可选 'train' 或 'eval'

# 2. 模拟命令行参数解析（以便absl能正常工作）
FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", None, "Training configuration.")
flags.DEFINE_string("workdir", None, "Work directory.")
flags.DEFINE_enum("mode", None, ["train", "eval"], "Running mode.")
flags.FLAGS(['my_run.py', f'--config={CONFIG_PATH}', f'--workdir={WORKDIR}', f'--mode={MODE}'])

# 3. 调用对应的核心函数
if MODE == 'train':
    run_lib_pytorch.train(FLAGS.config, FLAGS.workdir)
elif MODE == 'eval':
    # 评估模式还需要 eval_folder 参数
    run_lib_pytorch.evaluate(FLAGS.config, FLAGS.workdir, eval_folder='eval')
else:
    raise ValueError(f"Mode {MODE} not recognized.")
