
import torch

from model.gpt import GPTLanguageModel
from tokenizer.char_tokenizer import CharTokenizer


# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

print("MiniGPT - Shakespeare Text Generator")
print("Using device:", device)


# Load dataset
with open("data/input.txt", "r", encoding="utf-8") as file:
    text = file.read()


# Tokenizer
tokenizer = CharTokenizer(text)
vocab_size = tokenizer.vocab_size


# Model configuration used during training
config = {
    "vocab_size": vocab_size,
    "block_size": 128,
    "n_embd": 128,
    "num_heads": 4,
    "num_layers": 4,
    "dropout": 0.1
}


# Load checkpoint
checkpoint = torch.load(
    "model/best_model.pt",
    map_location=device,
    weights_only=True
)


# Support both checkpoint formats
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint


# Create model
model = GPTLanguageModel(
    vocab_size=config["vocab_size"],
    block_size=config["block_size"],
    n_embd=config["n_embd"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"],
    dropout=config["dropout"]
).to(device)


# Load trained weights
model.load_state_dict(state_dict)

model.eval()

print("Trained MiniGPT loaded successfully!")
print("\nType a prompt to generate text.")
print("Type 'exit' to close MiniGPT.\n")


# Text generation loop
while True:

    prompt = input("Enter your prompt: ")

    if prompt.lower() == "exit":
        print("MiniGPT closed.")
        break

    if not prompt:
        print("Please enter some text.")
        continue

    try:
        tokens = tokenizer.encode(prompt)

    except KeyError:
        print("Your prompt contains unknown characters.")
        continue

    input_tokens = torch.tensor(
        [tokens],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        input_tokens,
        max_new_tokens=300,
        temperature=0.8
    )

    generated_text = tokenizer.decode(
        generated[0].tolist()
    )

    print("\nMiniGPT generated:\n")
    print(generated_text)
    print("\n" + "-" * 60 + "\n")
