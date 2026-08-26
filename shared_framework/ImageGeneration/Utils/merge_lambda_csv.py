import os
import pandas as pd

import matplotlib.pyplot as plt
import numpy as np
plt.rc('font', family='Times New Roman')

# 定义函数读取指定文件夹下以"lambda"开头的csv文件，并处理数据
def process_csv_files(folder_path, output_file):
    # 初始化一个空字典来存储所有文件的处理结果
    all_data = []
    
    # 遍历文件夹中的文件
    for filename in os.listdir(folder_path):
        if filename.startswith("lambda") and filename.endswith(".csv"):
            file_path = os.path.join(folder_path, filename)
            # 使用pandas读取csv文件
            df = pd.read_csv(file_path, header=0)  # 假设第一行是列名
            # 提取每行的key1, key2, value
            all_data.append([(row[5]+row[6]+row[7])/3 for row in df.values])

    # df_matrix = pd.DataFrame(all_data, index=ind, columns=col)
    # df_matrix.to_csv(output_file, index=True, header=True)
    df_matrix = pd.DataFrame(all_data)
    df_matrix.to_csv(output_file, header=False, index=False)

    return all_data

def draw_heatmap(matrix=None, x_labels=None, y_labels=None):
    # 假设 matrix 是给定的二维矩阵，x_labels 是横坐标值，y_labels 是纵坐标值
    # matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])  # 示例矩阵
    # x_labels = ['A', 'B', 'C']  # 示例横坐标值
    # y_labels = ['X', 'Y', 'Z']  # 示例纵坐标值

    # 使用 matplotlib 绘制热力图
    plt.rcParams['font.size'] = 16
    fig = plt.figure(figsize=(10,8))  # 设置图形大小
    plt.imshow(matrix, cmap='gist_heat', interpolation='nearest')  # 绘制热力图
    cbar = plt.colorbar()  # 显示颜色条
    cbar.set_label('SINR (dB)', x=1.1, y=0.5, weight='bold')
    # cbar.ax.set_size([0.5, 0.2])

    # 设置横纵坐标
    plt.xticks(range(len(x_labels)), x_labels, rotation=45)  # 横坐标及其标签，标签旋转45度以便阅读
    plt.yticks(range(len(y_labels)), y_labels)  # 纵坐标及其标签

    # 遍历矩阵的每个元素，在图上标出具体值
    for i in range(len(matrix)):
        for j in range(len(matrix[0])):
            color = 'black' if matrix[i][j] > 10 else 'w'
            plt.text(j, i, '{:.2f}'.format(matrix[i][j]), ha='center', va='center', color=color, fontsize=12)
    
    plt.xlabel('Lambda', weight='bold')
    plt.ylabel('Epoch', weight='bold')

    plt.savefig('./logs/heatmap.png')  # 显示图形
    


folder_path = './logs'  # 替换为你的文件夹路径
output_file = './logs/all_lambda.csv'  # 指定输出文件路径
# all_data = process_csv_files(folder_path, output_file)

pd_data = pd.read_csv(output_file)
all_data = pd_data.values.tolist()

ind = [i/10 for i in range(0,11)]
col = [i for i in range(500,0,-50)]
draw_matrix = list(map(list, zip(*all_data)))
draw_matrix.reverse()
draw_heatmap(draw_matrix, ind, col)