from vector_search import VectorSearch


with open("knowledge_base/support_docs.txt", "r") as f:

    docs = f.read().split("\n\n")


vector_db = VectorSearch(docs)


while True:

    query = input("\nCustomer: ")

    if query.lower() == "exit":
        break


    results = vector_db.search(query)

    context = results[0]


    print("\nAI Support Agent:")

    print(context)