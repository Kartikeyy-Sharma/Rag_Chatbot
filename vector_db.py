from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams


def create_vector_store(docs, embeddings):

    client = QdrantClient("http://localhost:6333")

    client.recreate_collection(
        collection_name="Chatdb",
        vectors_config=VectorParams(
            size=1536,
            distance=Distance.COSINE
        )
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name="Chatdb",
        embedding=embeddings
    )

    vector_store.add_documents(docs)

    return vector_store