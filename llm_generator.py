from transformers import pipeline

# load small GPT model
generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

def generate_answer(context, question):

    prompt = f"""
You are a helpful customer support assistant.

Context:
{context}

Question:
{question}

Answer:
"""

    result = generator(
        prompt,
        max_length=80,
        num_return_sequences=1,
        temperature=0.2,
        pad_token_id=50256
    )

    text = result[0]["generated_text"]

    # remove the prompt
    answer = text.replace(prompt, "").strip()

    return answer