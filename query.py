import sys
from qdrant_client import QdrantClient
from langchain_community.embeddings import SentenceTransformerEmbeddings

# 1. Initialize Clients
client = QdrantClient("http://localhost:6333")  # Or QdrantClient("http://localhost:6333") if using Docker
encoder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
collection_name = "flask"

def query_codebase(query_text):
    """
    Queries the Qdrant database with a natural language question.
    """
    # 2. Embed the Query
    query_vector = encoder.embed_query(query_text)

    # 3. Perform a Semantic Search (using query_points - newer API)
    search_result = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=3,  # Retrieve the top 3 most relevant code chunks
        with_payload=True,
    ).points

    # 4. Simple RAG Implementation
    context = ""
    for result in search_result:
        source = result.payload["source"]
        text = result.payload["text"]
        context += f"Source: {source}\nCode:\n{text}\n\n"

    # A basic "answer" by simply returning the retrieved context
    print("--- Retrieved Context ---")
    print(context)
    print("--------------------------")
    print("This context can be used to generate a more detailed answer with a Large Language Model (LLM).")
    print("For example, a prompt could be: 'Based on the following code snippets, answer the question: [original query]'.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python query.py 'Your question here'")
        sys.exit(1)
    query = " ".join(sys.argv[1:])
    print(f"Searching for: '{query}'")
    query_codebase(query)