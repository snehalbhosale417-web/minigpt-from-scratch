
import torch
import torch.nn as nn
from model.gpt import GPTLanguageModel

# -----------------------------
# Configuration
# -----------------------------
batch_size = 32
block_size = 128
max_iters = 2000
eval_interval = 250
eval_iters = 50
learning_rate = 1e-4

n_embd = 128
num_heads = 4
num_layers = 4
dropout = 0.1

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# -----------------------------
# Load and prepare dataset
# -----------------------------
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

split_index = int(0.9 * len(data))
train_data = data[:split_index]
val_data = data[split_index:]

def get_batch(split):
    source = train_data if split == "train" else val_data
    indices = torch.randint(
        len(source) - block_size - 1, (batch_size,)
    )
    x = torch.stack([source[i:i + block_size] for i in indices])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in indices])
    return x.to(device), y.to(device)

# -----------------------------
# Load existing best model
# -----------------------------
model = GPTLanguageModel(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    num_heads=num_heads,
    num_layers=num_layers,
    dropout=dropout
).to(device)

checkpoint = torch.load(
    "model/best_model.pt",
    map_location=device,
    weights_only=True
)

state_dict = (
    checkpoint["model_state_dict"]
    if "model_state_dict" in checkpoint
    else checkpoint
)

model.load_state_dict(state_dict)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# -----------------------------
# Estimate loss
# -----------------------------
@torch.no_grad()
def estimate_loss():
    model.eval()
    results = {}

    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()
    return results

# -----------------------------
# Continue training
# -----------------------------
best_val_loss = float("inf")

print("\nStarting continued training...\n")

for step in range(max_iters):

    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()

        print(
            f"Step {step:4d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['val']:.4f}"
        )

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]

            torch.save(
                model.state_dict(),
                "model/improved_model.pt"
            )

            print("  Saved new improved model!")

    x, y = get_batch("train")

    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print("\nContinued training completed!")
print(f"Best validation loss: {best_val_loss:.4f}")
print("Saved model: model/improved_model.pt")
