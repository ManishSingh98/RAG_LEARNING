from langchain_community.document_loaders import TextLoader

def load_files(file_paths):
    docs = []
    for file_path in file_paths:
        loader = TextLoader(file_path)
        file_docs = loader.load()

        for doc in file_docs:
            doc.metadata["source"] = file_path

        docs.extend(file_docs)
    return docs