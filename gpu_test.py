import torch

# Select the GPU
device = torch.device("cuda")

# Create two matrices directly on the GPU
a = torch.randn(1000, 1000, device=device)
b = torch.randn(1000, 1000, device=device)

# Matrix multiplication
result = torch.matmul(a, b)

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("Calculation device:", result.device)
print("Result shape:", result.shape)
print("GPU test successful!")