import torch 
import torch.nn as nn
import torch.optim as optim

from tokenizer import SimpleTokenizer
from dataset import TextDataset
from models.gpt_model import GPTModel


text = '''reset password account help
reset password support
account login help
password reset support'''


tokenizer = SimpleTokenizer(text)

tokens = tokenizer.encode(text)

vocab_size = len(tokenizer.word_to_index)

dataset = TextDataset(tokens,sequence_length=2)

embed_size=32
heads = 2
num_layers = 2

model = GPTModel(vocab_size,embed_size,heads,num_layers)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(),lr = 0.001)

epochs = 200

for epoch in range(epochs):
    total_loss = 0
    for i in range(len(dataset)):
        x,y = dataset[i]

        x = x.unsqueeze(0)
        y = y.unsqueeze(0)

        optimizer.zero_grad()

        output = model(x)

        loss = criterion(
            output.view(-1,vocab_size),
            y.view(-1)

        )

        loss.backward()
        optimizer.step()

        total_loss +=loss.item()

    if epoch % 20 == 0:
        print('epochs',epoch,'loss',total_loss)

    torch.save(model.state_dict(), "model.pth")
