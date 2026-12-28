
import torch
import math

from model.gpt import GPTLanguageModel
from tokenizer.char_tokenizer import CharTokenizer


# --------------------------------
# 1. Device
# --------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("MiniGPT Model Evaluation")
print("Using device:", device)


# --------------------------------
# 2. Load dataset
# --------------------------------

with open("data/input.txt", "r", encoding="utf-8") as file:
    text = file.read()

tokenizer = CharTokenizer(text)

data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

# Same 90% training / 10% validation split
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]


# --------------------------------
# 3. Model configuration
# --------------------------------

config = {
    "vocab_size": tokenizer.vocab_size,
    "block_size": 128,
    "n_embd": 128,
    "num_heads": 4,
    "num_layers": 4,
    "dropout": 0.1
}


# --------------------------------
# 4. Load trained model
# --------------------------------

checkpoint = torch.load(
    "model/best_model.pt",
    map_location=device,
    weights_only=True
)

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

model = GPTLanguageModel(
    vocab_size=config["vocab_size"],
    block_size=config["block_size"],
    n_embd=config["n_embd"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"],
    dropout=config["dropout"]
).to(device)

model.load_state_dict(state_dict)

model.eval()

print("\nTrained model loaded successfully!")


# --------------------------------
# 5. Generate evaluation batches
# --------------------------------

batch_size = 32
block_size = 128
eval_iters = 100


def get_batch(data):

    max_start = len(data) - block_size - 1

    ix = torch.randint(
        0,
        max_start,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)


# --------------------------------
# 6. Calculate loss
# --------------------------------

@torch.no_grad()
def estimate_loss(data):

    losses = []

    for _ in range(eval_iters):

        x, y = get_batch(data)

        logits, loss = model(x, y)

        losses.append(loss.item())

    return sum(losses) / len(losses)


print("\nEvaluating model...")

train_loss = estimate_loss(train_data)
val_loss = estimate_loss(val_data)


# --------------------------------
# 7. Calculate perplexity
# --------------------------------

train_perplexity = math.exp(train_loss)
val_perplexity = math.exp(val_loss)


# --------------------------------
# 8. Display results
# --------------------------------

print("\n" + "=" * 45)

print("          MINIGPT EVALUATION")

print("=" * 45)

print(f"Training Loss:       {train_loss:.4f}")
print(f"Validation Loss:     {val_loss:.4f}")

print("-" * 45)

print(f"Training Perplexity:   {train_perplexity:.4f}")
print(f"Validation Perplexity: {val_perplexity:.4f}")

print("=" * 45)

print("\nEvaluation completed successfully!")
