from langchain_openai import OpenAIEmbeddings

def get_embeddings():

    embeddings = OpenAIEmbeddings(
        model="text-embedding-ada-002"
    )

    return embeddings