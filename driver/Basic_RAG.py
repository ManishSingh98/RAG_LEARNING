from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
# from google.genai import models
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.embeddings import FakeEmbeddings


if __name__ == '__main__':
    load_dotenv()

    # 1. Load documents
    loader = TextLoader("/Users/manishsingh/Desktop/RAG_LEARNING/resource/my_notes.txt")
    documents = loader.load()

    # 2. Split documents
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.split_documents(documents)

    # 3. Create embeddings + vector DB
    embeddings = FakeEmbeddings(size=384)

    vectorstore = Chroma.from_documents(docs, embeddings)

    # 4. LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

    # 5. Retriever
    retriever = vectorstore.as_retriever()

    # 6. Prompt
    prompt = ChatPromptTemplate.from_template("""
                Answer the question based only on the context below:
                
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