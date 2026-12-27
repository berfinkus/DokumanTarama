"""Check that project dependencies and Apple Silicon MPS are ready."""
import platform
import torch
import torchvision
import datasets
from PIL import Image

print(f"Architecture: {platform.machine()}")
print(f"PyTorch: {torch.__version__}")
print(f"torchvision: {torchvision.__version__}")
print(f"Hugging Face Datasets: {datasets.__version__}")
print(f"Pillow: {Image.__version__}")
print(f"MPS built: {torch.backends.mps.is_built()}")
print(f"MPS available: {torch.backends.mps.is_available()}")

if not torch.backends.mps.is_available():
    raise SystemExit("MPS is not available; PyTorch would need to use CPU.")

sample = torch.ones((2, 2), device="mps")
print(f"MPS test: device={sample.device}, sum={sample.sum().item()}")
