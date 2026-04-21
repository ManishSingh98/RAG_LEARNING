from dotenv import load_dotenv
import os
import json

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

TRACK_FILE = "file_tracker.json"

def load_tracker():
    if os.path.exists(TRACK_FILE):
        with open(TRACK_FILE, "r") as f:
            return json.load(f)
    return {}


def save_tracker(tracker):
    with open(TRACK_FILE, "w") as f:
        json.dump(tracker, f, indent=2)

def get_new_or_updated_files(folder_path):
    tracker = load_tracker()
    updated_files = []

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)

        if not os.path.isfile(file_path):
            continue

        last_modified = os.path.getmtime(file_path)

        if file not in tracker or tracker[file] < last_modified:
            updated_files.append(file_path)
            tracker[file] = last_modified

    save_tracker(tracker)
    return updated_files


def update_vector_db(vectorstore, embeddings, folder_path):
    new_files = get_new_or_updated_files(folder_path)

    if not new_files:
        print("No new or updated files")
        return

    print(f"Processing {len(new_files)} files...")

    all_docs = []

    for file_path in new_files:
        loader = TextLoader(file_path)
        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = file_path

        all_docs.extend(docs)

    # split
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    split_docs = splitter.split_documents(all_docs)

    # add to existing DB
    vectorstore.add_documents(split_docs)

    print("Vector DB updated!")

def create_vector_db(embeddings):
    # 1. Load documents
    loader = TextLoader("/Users/manishsingh/Desktop/RAG_LEARNING/resource/my_notes.txt")
    documents = loader.load()

    # 2. Split documents
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.split_documents(documents)

    # 3. Create embeddings + vector DB
    Chroma.from_documents(docs, embeddings, persist_directory="./chroma_db")


if __name__ == '__main__':
    load_dotenv()


    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}  # safe default
    )

    vector_db_path = "./chroma_db"

    if not os.path.exists(vector_db_path):
        print("Creating chroma db")
        create_vector_db(embeddings)

    print("Reading Vector db")
    vectorstore = Chroma(
        persist_directory=vector_db_path,
        embedding_function=embeddings
    )

    update_vector_db(vectorstore, embeddings, "./resource")

    # 4. LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

    # 5. Retriever
    retriever = vectorstore.as_retriever()

    # 6. Prompt
    prompt = ChatPromptTemplate.from_template("""
                You are a helpful assistant.
                Answer the question ONLY using the context below.
                If the answer is not present, say "I don't know".
                
                Context:
                {context}
                
                Question:
                {question}
                """)

    # 7. Helper to format docs
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    # 8. RAG pipeline (LCEL)
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    # 9. Query
    query = "What is the main point of the document?"
    response = rag_chain.invoke(query)

    print(response.content)