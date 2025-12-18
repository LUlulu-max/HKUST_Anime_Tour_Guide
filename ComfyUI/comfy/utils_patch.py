# 临时修复 PyTorch weights_only=True 加载问题
# 在 comfy/utils.py 的 load_torch_file 中，将 weights_only=True 改为 False
import torch
_original_load = torch.load

def _patched_load(*args, **kwargs):
    if 'weights_only' in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

torch.load = _patched_load
print("✓ PyTorch load 已修补 (weights_only=False)")
