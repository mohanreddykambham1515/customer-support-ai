import torch


class TextDataset:

    def __init__(self, tokens, sequence_length):

        self.tokens = tokens
        self.seq_len = sequence_length

    def __len__(self):

        return len(self.tokens) - self.seq_len

    def __getitem__(self, index):

        x = self.tokens[index:index + self.seq_len]

        y = self.tokens[index + 1:index + self.seq_len + 1]

        return torch.tensor(x), torch.tensor(y)