from fastapi import FastAPI
from pydantic import BaseModel

from vector_search import VectorSearch
from llm_generator import generate_answer


app = FastAPI()


# Request format
class ChatRequest(BaseModel):
    message: str


# Load knowledge base
with open("knowledge_base/support_docs.txt", "r") as f:
    docs = f.read().split("\n\n")


# Initialize vector search
vector_db = VectorSearch(docs)


@app.post("/chat")
def chat(request: ChatRequest):

    query = request.message

    # Search relevant document
    results = vector_db.search(query)

    context = results[0]

    # Generate answer using LLM
    answer = generate_answer(context, query)

    return {
        "response": answer
    }