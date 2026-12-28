
import torch
from model.gpt import GPTLanguageModel

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Model configuration
vocab_size = 65
batch_size = 4
block_size = 64

# Create model
model = GPTLanguageModel(
    vocab_size=vocab_size,
    n_embd=128,
    num_heads=4,
    num_layers=4,
    block_size=block_size
).to(device)

# Random input and targets
x = torch.randint(
    0, vocab_size, (batch_size, block_size),
    device=device
)

y = torch.randint(
    0, vocab_size, (batch_size, block_size),
    device=device
)

# Forward pass
logits, loss = model(x, y)

print("Device:", device)
print("Input shape:", x.shape)
print("Logits shape:", logits.shape)
print("Loss:", loss.item())

# Test text generation
generated = model.generate(x[:1, :5], 20)

print("Generated token shape:", generated.shape)

assert logits.shape == (batch_size, block_size, vocab_size)
assert loss.item() > 0
assert generated.shape == (1, 25)

print("\nGPT model test successful!")
