
import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):

    def __init__(self, head_size, n_embd, block_size, dropout):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones((block_size, block_size)))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        batch_size, sequence_length, channels = x.shape

        key = self.key(x)
        query = self.query(x)

        weights = query @ key.transpose(-2, -1)

        weights = weights * (key.shape[-1] ** -0.5)

        weights = weights.masked_fill(
            self.tril[:sequence_length, :sequence_length] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        value = self.value(x)

        output = weights @ value

        return output


class MultiHeadAttention(nn.Module):

    def __init__(self, n_embd, num_heads, block_size=128, dropout=0.1):
        super().__init__()

        head_size = n_embd // num_heads

        self.heads = nn.ModuleList([
            Head(head_size, n_embd, block_size, dropout)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        output = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        output = self.projection(output)
        output = self.dropout(output)

        return output
