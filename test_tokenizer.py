
from tokenizer.char_tokenizer import CharTokenizer

# Load training dataset
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Create tokenizer
tokenizer = CharTokenizer(text)

# Test encoding
sample = "Hello, world!"

encoded = tokenizer.encode(sample)
decoded = tokenizer.decode(encoded)

print("Vocabulary size:", tokenizer.vocab_size)
print("Original text:", sample)
print("Encoded text:", encoded)
print("Decoded text:", decoded)

# Verify correctness
assert decoded == sample

print("\nTokenizer test successful!")
