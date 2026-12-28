
import torch
import torch.nn as nn
from model.gpt import GPTLanguageModel


# =====================================
# 1. Configuration
# =====================================

torch.manual_seed(1337)

device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size = 32
block_size = 128

max_iters = 5000
eval_interval = 500
eval_iters = 20

learning_rate = 3e-4

n_embd = 128
num_heads = 4
num_layers = 4
dropout = 0.1

print("Training device:", device)


# =====================================
# 2. Load processed dataset
# =====================================

data = torch.load(
    "data/processed_data.pt",
    map_location="cpu",
    weights_only=True
)

train_data = data["train_data"]
val_data = data["val_data"]
vocab_size = data["vocab_size"]

print("Vocabulary size:", vocab_size)
print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))


# =====================================
# 3. Create batches
# =====================================

def get_batch(split):

    source = train_data if split == "train" else val_data

    ix = torch.randint(
        len(source) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + block_size + 1] for i in ix
    ])

    x = x.to(device)
    y = y.to(device)

    return x, y


# =====================================
# 4. Create GPT model
# =====================================

model = GPTLanguageModel(
    vocab_size=vocab_size,
    n_embd=n_embd,
    num_heads=num_heads,
    num_layers=num_layers,
    block_size=block_size,
    dropout=dropout
).to(device)

print(
    "Model parameters:",
    sum(p.numel() for p in model.parameters())
)


# =====================================
# 5. Optimizer
# =====================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# =====================================
# 6. Estimate training and validation loss
# =====================================

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            x, y = get_batch(split)

            logits, loss = model(x, y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# =====================================
# 7. Training loop
# =====================================

best_val_loss = float("inf")

print("\nStarting GPT training...\n")

for iteration in range(max_iters):

    # Evaluate model periodically
    if iteration % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Step {iteration}: "
            f"train loss {losses['train']:.4f}, "
            f"validation loss {losses['val']:.4f}"
        )

        # Save best model
        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab_size": vocab_size,
                "n_embd": n_embd,
                "num_heads": num_heads,
                "num_layers": num_layers,
                "block_size": block_size,
                "dropout": dropout
            }, "model/best_model.pt")

            print("Best model saved!")

    # Get training batch
    x, y = get_batch("train")

    # Forward pass
    logits, loss = model(x, y)

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    # Prevent excessively large gradients
    nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update model weights
    optimizer.step()


# =====================================
# 8. Save final model
# =====================================

torch.save({
    "model_state_dict": model.state_dict(),
    "vocab_size": vocab_size,
    "n_embd": n_embd,
    "num_heads": num_heads,
    "num_layers": num_layers,
    "block_size": block_size,
    "dropout": dropout
}, "model/final_model.pt")

print("\nTraining completed!")
print("Best validation loss:", best_val_loss)
print("Final model saved successfully!")
