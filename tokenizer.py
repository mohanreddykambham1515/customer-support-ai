class SimpleTokenizer:
    def __init__(self,text):
        word = sorted(list(set(text.split())))

        self.word_to_index = {w: i for i,w in enumerate(word)}
        self.index_to_word = {i: w for i,w in enumerate(word)}

    def encode(self,text):

        return [self.word_to_index[word] for word in text.split()]
    def decode(self,tokens):
        return " ".join([self.index_to_word[token] for token in tokens])
    