
import torch
from tokenizer.char_tokenizer import CharTokenizer

# Load dataset
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Create tokenizer
tokenizer = CharTokenizer(text)

# Convert complete text into numbers
data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

# Split into training and validation data
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

# Display information
print("Total tokens:", len(data))
print("Vocabulary size:", tokenizer.vocab_size)

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))

# Save encoded data
torch.save({
    "train_data": train_data,
    "val_data": val_data,
    "vocab_size": tokenizer.vocab_size
}, "data/processed_data.pt")

print("\nDataset preparation successful!")
