from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

print("Starting ingestion...")


# Load PDF
loader = PyPDFLoader("data/document.pdf")
documents = loader.load()

print("Documents Loaded:", len(documents))


# Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = text_splitter.split_documents(documents)

print("Chunks Created:", len(docs))


# Embeddings model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Connect to Qdrant server
client = QdrantClient(host="localhost", port=6333)


# Create collection manually (IMPORTANT FIX)
client.recreate_collection(
    collection_name="rag_docs",
    vectors_config=VectorParams(
        size=384,        # embedding dimension
        distance=Distance.COSINE
    ),
)


print("Collection created.")


# Store documents
vectorstore = Qdrant(
    client=client,
    collection_name="rag_docs",
    embeddings=embeddings,
)

vectorstore.add_documents(docs)

print("✅ Data inserted into Qdrant successfully!")