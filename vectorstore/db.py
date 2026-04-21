import os
from langchain_chroma import Chroma

DB_PATH = "./chroma_db"

def create_vector_db(docs, embeddings):
    Chroma.from_documents(docs, embeddings, persist_directory=DB_PATH)

def load_vector_db(embeddings):
    return Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

def db_exists():
    return os.path.exists(DB_PATH)