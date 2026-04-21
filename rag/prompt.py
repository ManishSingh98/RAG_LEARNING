from langchain_core.prompts import ChatPromptTemplate

def get_prompt():
    return ChatPromptTemplate.from_template("""
    You are a helpful assistant.
    Answer ONLY from the context below.
    If not found, say "I don't know".

    Context:
    {context}

    Question:
    {question}
    """)