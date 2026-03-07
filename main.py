from dotenv import load_dotenv
load_dotenv()

from ingest import load_documents
from chunking import split_documents
from embeddings import get_embeddings
from vector_db import create_vector_store
from rag_pipeline import get_retriever

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import os


print("Starting Modular RAG System...")

# api key
api_key = os.getenv("OPENAI_API_KEY")

# Load docs
documents = load_documents()

# Split
docs = split_documents(documents)

# Embeddings
embeddings = get_embeddings()

# Vector DB
vector_store = create_vector_store(docs, embeddings)

# Retriever
retriever = get_retriever(vector_store)


# LLM
llm = ChatOpenAI(
    model="gpt-5-nano-2025-08-07",
    temperature=0,
    api_key=api_key
)


prompt = ChatPromptTemplate.from_template(
"""
Answer using the context below.

Context:
{context}

Question:
{question}
"""
)


def ask(question):

    docs = retriever.invoke(question)

    # ===== DEBUG: SHOW RETRIEVED CHUNKS =====
    print("\nRetrieved Chunks:\n")
    for i, doc in enumerate(docs):
        print(f"\nChunk {i+1}:")
        print(doc.page_content)
        print("-" * 60)

    context = "\n\n".join([d.page_content for d in docs])

    chain = prompt | llm

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    print("\nAnswer:\n")
    print(answer.content)


ask("which game was played when Draupadi was lost and who harassed her after which what did krishna do for Draupadi?")