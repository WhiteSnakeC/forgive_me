
import torch
from pathlib import Path
paths = [
  Path('shared_framework/ImageGeneration/runs/flow_qr_b32_seed20260502_nfe2_e12/best.pt'),
  Path('shared_framework/ImageGeneration/runs/flow_qr_interf_b32_seed20260502_nfe2_e12/best.pt'),
]
for p in paths:
    print('\\n===', p, '===') 
    if not p.exists():
        print('MISSING:', p); continue
    ck = torch.load(str(p), map_location='cpu')
    print(ck.get('args', {}))
