import torch 
import torch.nn as nn

class TransformerBlock(nn.Module):

    def __init__(self,embed_size,heads):

        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_size,
            heads,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(embed_size)

        self.ff = nn.Sequential(
            nn.Linear(embed_size,embed_size * 4),
            nn.ReLU(),
            nn.Linear(embed_size * 4,embed_size)
        )

        self.norm2 = nn.LayerNorm(embed_size)

    def forward(self,x):
        attn_output, _ = self.attention(x,x,x)

        x = self.norm1(x + attn_output)

        ff_output = self.ff(x)

        x = self.norm2(x + ff_output)

        return x
    