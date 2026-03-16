from sentence_transformers import SentenceTransformer
import numpy as np

class VectorSearch:

    def __init__(self, documents):

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.documents = documents

        self.embeddings = self.model.encode(documents)

    def search(self, query, top_k=1):

        query_embedding = self.model.encode([query])[0]

        similarities = np.dot(self.embeddings, query_embedding)

        best_idx = np.argsort(similarities)[-top_k:]

        return [self.documents[i] for i in best_idx]