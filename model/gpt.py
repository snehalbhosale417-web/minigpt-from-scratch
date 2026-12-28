
import torch
import torch.nn as nn
from torch.nn import functional as F

from model.transformer import TransformerBlock


class GPTLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        block_size,
        n_embd,
        num_heads,
        num_layers,
        dropout
    ):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, n_embd)

        self.position_embedding = nn.Embedding(block_size, n_embd)

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    n_embd,
                    num_heads,
                    block_size,
                    dropout
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(n_embd)

        self.language_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):

        batch_size, sequence_length = idx.shape

        token_embeddings = self.token_embedding(idx)

        positions = torch.arange(
            sequence_length,
            device=idx.device
        )

        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.language_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=0.8,
        top_k=40
    ):

        if temperature <= 0:
            raise ValueError("Temperature must be greater than zero")

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -self.block_size:]

            logits, loss = self(idx_cond)

            logits = logits[:, -1, :]

            logits = logits / temperature

            if top_k is not None:

                top_k_values, top_k_indices = torch.topk(
                    logits,
                    min(top_k, logits.size(-1))
                )

                filtered_logits = torch.full_like(
                    logits,
                    float("-inf")
                )

                filtered_logits.scatter_(
                    1,
                    top_k_indices,
                    top_k_values
                )

                logits = filtered_logits

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx
