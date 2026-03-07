print("Starting RAG with OpenAI...")

# Imports
from dotenv import load_dotenv
load_dotenv()
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate 
from qdrant_client.http.models import Distance, VectorParams
import os


# =========================
# SET OPENAI API KEY
# =========================

api_key = os.getenv("OPENAI_API_KEY")


# =========================
# LOAD PDF
# =========================

loader = PyPDFLoader("data/document.pdf")
documents = loader.load()


# =========================
# SPLIT TEXT
# =========================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)


# =========================
# EMBEDDINGS
# =========================

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small")
  

# =========================
# VECTOR DATABASE (Qdrant)
# =========================
url="http://localhost:6333"  # Qdrant server URL

client = QdrantClient(url)
client.create_collection(
    collection_name="Chatdb",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
)
vector_store = QdrantVectorStore(
    client=client,
    collection_name="Chatdb",
    embedding=embeddings,
)
vector_store.add_documents(docs)
retriever = vector_store.as_retriever(
    search_kwargs={"k": 10}
)

# =========================
# LLM (OpenAI)
# =========================

llm = ChatOpenAI(
    model="gpt-5-nano-2025-08-07",
    temperature=0,
    api_key=api_key
)


# =========================
# PROMPT
# =========================

prompt = ChatPromptTemplate.from_template(
"""
Answer the question using the context below.

Context:
{context}

Question:
{question}
"""
)


# =========================
# RAG FUNCTION
# =========================

def ask(question):

    docs = retriever.invoke(question)

    context = "\n\n".join([d.page_content for d in docs])

    chain = prompt | llm

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    print("\nAnswer:\n")
    print(answer.content)


# =========================
# TEST QUESTION
# =========================

ask("which game was played when Draupadi was lost and who harassed her after which what did krishna do?")