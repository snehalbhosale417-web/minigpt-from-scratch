
import torch
from model.transformer import TransformerBlock

# Configuration
batch_size = 4
block_size = 32
n_embd = 64
num_heads = 4

device = "cuda" if torch.cuda.is_available() else "cpu"

# Random input
x = torch.randn(
    batch_size,
    block_size,
    n_embd
).to(device)

# Create transformer block
block = TransformerBlock(
    n_embd=n_embd,
    num_heads=num_heads,
    block_size=block_size,
    dropout=0.1
).to(device)

# Run forward pass
output = block(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Device:", device)

assert output.shape == x.shape

print("\nTransformer block test successful!")
