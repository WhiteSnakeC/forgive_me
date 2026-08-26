import torch

# 1. 加载 .pt 文件 (map_location='cpu' 可以防止因为没有 GPU 导致报错)
data = torch.load("shared_framework/ImageGeneration/runs/flow_qr_interf_b32_seed20260502_nfe2_e12/best.pt", map_location="cpu")

# 2. 查看它的数据类型
print(f"数据类型是: {type(data)}")

# 3. 如果是字典（最常见），查看它包含哪些键
if isinstance(data, dict):
    print("包含的键:", list(data.keys()))

print(f'{data["args"]}')