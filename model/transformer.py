
import torch
import torch.nn as nn

from model.attention import MultiHeadAttention


class FeedForward(nn.Module):

    def __init__(self, n_embd, dropout):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):

    def __init__(self, n_embd, num_heads, block_size, dropout):
        super().__init__()

        self.attention = MultiHeadAttention(
            n_embd=n_embd,
            num_heads=num_heads,
            block_size=block_size,
            dropout=dropout
        )

        self.feed_forward = FeedForward(n_embd, dropout)

        # These names match your trained checkpoint
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))

        x = x + self.feed_forward(self.ln2(x))

        return x
