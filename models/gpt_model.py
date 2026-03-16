import torch
import torch.nn as nn

from models.transformer_block import TransformerBlock

class GPTModel(nn.Module):

    def __init__(self,vocab_size,embed_size,heads,num_layers):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size,embed_size)

        self.position_embedding = nn.Embedding(1000,embed_size)

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_size,heads) for _ in range(num_layers)]

        )
        self.fc_out = nn.Linear(embed_size,vocab_size)

    def forward(self,x):
        batch_size , seq_length = x.shape

        positions = torch.arange(0,seq_length).unsqueeze(0)

        x = self.embedding(x) + self.position_embedding(positions)

        for block in self.blocks:
            x = block(x)

        logits = self.fc_out(x)

        return logits
    