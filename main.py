from dotenv import load_dotenv

from embeddings.hf_embeddings import get_embeddings
from vectorstore.db import load_vector_db, create_vector_db, db_exists
from ingestion.pipeline import run_ingestion
from llm.gemini import get_llm
from rag.prompt import get_prompt
from rag.chain import build_rag_chain
from ingestion.loader import load_files
from ingestion.splitter import split_docs

import os

RESOURCE_PATH = "./resource"

def initialize_db(embeddings):
    if not db_exists():
        print("Creating initial DB...")
        files = [os.path.join(RESOURCE_PATH, f) for f in os.listdir(RESOURCE_PATH)]
        docs = load_files(files)
        split = split_docs(docs)
        create_vector_db(split, embeddings)

def main():

    # Setting gemini key in env
    load_dotenv()

    # Creating HuggingFace embedding for semantics search
    embeddings = get_embeddings()

    initialize_db(embeddings)

    vectorstore = load_vector_db(embeddings)

    # incremental update
    run_ingestion(vectorstore, RESOURCE_PATH)

    retriever = vectorstore.as_retriever()

    llm = get_llm()
    prompt = get_prompt()

    rag_chain = build_rag_chain(retriever, prompt, llm)

    query = input("Ask: ")
    response = rag_chain.invoke(query)

    print("\nAnswer:\n", response.content)


if __name__ == "__main__":
    main()