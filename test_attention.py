
import torch
from model.attention import MultiHeadAttention

# Model settings
batch_size = 4
block_size = 32
n_embd = 64
num_heads = 4
head_size = n_embd // num_heads

device = "cuda" if torch.cuda.is_available() else "cpu"

# Create random input
x = torch.randn(
    batch_size,
    block_size,
    n_embd
).to(device)

# Create attention module
attention = MultiHeadAttention(
    num_heads,
    head_size,
    n_embd,
    block_size,
    dropout=0.1
).to(device)

# Forward pass
output = attention(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Device:", device)

assert output.shape == x.shape

print("\nSelf-attention test successful!")
