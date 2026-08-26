import importlib
import os
import shutil
import sys
from pathlib import Path


def check_import(name: str) -> None:
    module = importlib.import_module(name)
    version = getattr(module, "__version__", "unknown")
    print(f"{name}: OK {version}")


def main() -> int:
    env_bin = Path(sys.prefix) / "bin"
    python_bin = Path(sys.executable).parent
    os.environ["PATH"] = f"{env_bin}:{python_bin}:{os.environ.get('PATH', '')}"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")

    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("TORCH_CUDA_ARCH_LIST =", os.environ.get("TORCH_CUDA_ARCH_LIST"))
    print("ninja_executable:", shutil.which("ninja"))
    if shutil.which("ninja") is None:
        print("FAIL: ninja executable is not on PATH")
        return 1

    import torch

    print("torch:", torch.__version__)
    print("cuda_available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        print("FAIL: CUDA is not available")
        return 1

    count = torch.cuda.device_count()
    print("visible_cuda_devices:", count)
    if count != 1:
        print("FAIL: expected exactly one visible CUDA device via CUDA_VISIBLE_DEVICES=1")
        return 1

    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print("device0_name:", name)
    print("device0_capability:", capability)
    if "5090" not in name:
        print("FAIL: visible device is not RTX 5090")
        return 1
    if capability != (12, 0):
        print("FAIL: expected RTX 5090 sm_120 capability")
        return 1

    x = torch.randn((1024, 1024), device="cuda")
    y = x @ x.T
    torch.cuda.synchronize()
    print("cuda_matmul_mean:", float(y.mean().detach().cpu()))

    for name in [
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "tqdm",
        "ninja",
        "ml_collections",
        "tensorboard",
        "lpips",
        "jax",
    ]:
        check_import(name)

    imagegeneration_dir = Path(__file__).resolve().parents[1] / "ImageGeneration"
    sys.path.insert(0, str(imagegeneration_dir))
    for name in ["losses", "sampling", "sde_lib", "models.ncsnpp"]:
        check_import(name)

    print("VERIFY: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
