from ingestion.tracker import get_new_or_updated_files
from ingestion.loader import load_files
from ingestion.splitter import split_docs

def run_ingestion(vectorstore, folder_path):
    new_files = get_new_or_updated_files(folder_path)

    if not new_files:
        print("No new or updated files")
        return []

    print(f"Processing {len(new_files)} files...")

    docs = load_files(new_files)
    split = split_docs(docs)

    vectorstore.add_documents(split)

    print("Vector DB updated!")
    return split