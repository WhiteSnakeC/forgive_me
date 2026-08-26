# coding=utf-8
# Copyright 2020 The Google Research Authors.
# 以上是文件编码声明和版权信息，表明代码属于Google Research项目，采用Apache 2.0许可证。

"""Training and evaluation"""
# 模块的文档字符串，说明本文件用于训练和评估。

import run_lib          # 导入基于TensorFlow的训练/评估核心逻辑
import run_lib_reflow   # 导入Reflow（一种生成模型改进方法）的微调逻辑
import run_lib_pytorch  # 导入基于PyTorch的训练/评估核心逻辑
from absl import app    # Google的absl库，用于解析命令行参数并运行主函数
from absl import flags  # 用于定义命令行标志
from ml_collections.config_flags import config_flags  # 允许通过命令行传递配置文件
import logging          # Python标准日志库
import os               # 操作系统接口，用于路径操作
import tensorflow as tf # TensorFlow库（用于部分后端及GPU配置）

FLAGS = flags.FLAGS     # 获取全局标志对象

# 定义一个配置文件标志：--config，必须传入一个配置文件（如config.py）
config_flags.DEFINE_config_file(
  "config", None, "Training configuration.", lock_config=True)

# 定义工作目录标志：--workdir，用于存放输出、日志和模型检查点
flags.DEFINE_string("workdir", None, "Work directory.")

# 定义运行模式标志：--mode，只能是train、eval或reflow之一
flags.DEFINE_enum("mode", None, ["train", "eval", "reflow"], "Running mode")

# 定义评估结果存放的子文件夹名，默认为"eval"
flags.DEFINE_string("eval_folder", "eval",
                    "The folder name for storing evaluation results")

# 标记以上三个标志为必需项，若未提供则会报错
flags.mark_flags_as_required(["workdir", "config", "mode"])


def main(argv):
    # 主函数，argv是未解析的命令行参数列表（本代码未使用）
    
    if FLAGS.mode == "train":
        # 训练模式
        # 创建工作目录（如果不存在则创建，支持本地路径和Google Cloud Storage）
        tf.io.gfile.makedirs(FLAGS.workdir)
        
        # 设置日志：同时输出到控制台和工作目录下的stdout.txt文件
        gfile_stream = open(os.path.join(FLAGS.workdir, 'stdout.txt'), 'w')
        handler = logging.StreamHandler(gfile_stream)
        formatter = logging.Formatter('%(levelname)s - %(filename)s - %(asctime)s - %(message)s')
        handler.setFormatter(formatter)
        logger = logging.getLogger()
        logger.addHandler(handler)
        logger.setLevel('INFO')   # 只记录INFO及以上级别的日志
        
        # 根据配置中数据集名称是否包含"pytorch"来选择后端
        if 'pytorch' in FLAGS.config.data.dataset.lower():
            # 使用PyTorch后端进行训练
            run_lib_pytorch.train(FLAGS.config, FLAGS.workdir)
        else:
            # 使用TensorFlow后端进行训练
            run_lib.train(FLAGS.config, FLAGS.workdir)
            
    elif FLAGS.mode == "eval":
        # 评估模式
        if 'pytorch' in FLAGS.config.data.dataset.lower():
            run_lib_pytorch.evaluate(FLAGS.config, FLAGS.workdir, FLAGS.eval_folder)
        else:
            run_lib.evaluate(FLAGS.config, FLAGS.workdir, FLAGS.eval_folder)
            
    elif FLAGS.mode == "reflow":
        # Reflow模式：对已经训练好的模型进行Reflow微调
        run_lib_reflow.finetune_reflow(FLAGS.config, FLAGS.workdir)
        
    else:
        # 未知模式，抛出错误
        raise ValueError(f"Mode {FLAGS.mode} not recognized.")


if __name__ == "__main__":
    # 当该脚本被直接执行时（而非作为模块导入），运行以下代码
    
    # 获取系统中所有可用的GPU物理设备
    gpus = tf.config.experimental.list_physical_devices('GPU')
    for gpu in gpus:
        # 设置GPU内存按需增长，避免一次性占用全部显存
        tf.config.experimental.set_memory_growth(gpu, True)
    
    # 启动absl应用，解析命令行参数后调用main函数
    app.run(main)