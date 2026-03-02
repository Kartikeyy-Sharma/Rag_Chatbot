from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from qdrant_client import QdrantClient

print("Starting RAG pipeline...")


# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Connect to Qdrant
client = QdrantClient(
    host="localhost",
    port=6333
)


# Load vector store
vectorstore = QdrantVectorStore(
    client=client,
    collection_name="rag_docs",
    embedding=embeddings,
)


retriever = vectorstore.as_retriever()


def ask_question(query):

    docs = retriever.invoke(query)

    print("\nTop Results:\n")

    for doc in docs:
        print(doc.page_content)
        print("\n-----------------\n")


ask_question("Who is Kartikey Sharma?")