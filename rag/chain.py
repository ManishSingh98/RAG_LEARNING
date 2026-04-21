from langchain_core.runnables import RunnablePassthrough

def build_rag_chain(retriever, prompt, llm):

    def format_docs(docs):
        return "\n\n".join([d.page_content for d in docs])

    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )