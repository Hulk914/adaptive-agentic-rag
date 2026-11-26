from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

vectorstore = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
)
retriever = vectorstore.as_retriever()


def ingest() -> None:
    """Load the source articles and persist their embeddings for later retrieval."""
    if vectorstore.get(limit=1)["ids"]:
        print("The rag-chroma collection already has documents; skipping ingestion.")
        return

    docs = [
        UnstructuredLoader(
            web_url=url, chunking_strategy="basic", max_characters=1000000
        ).load()
        for url in urls
    ]
    docs_list = [item for sublist in docs for item in sublist]
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250, chunk_overlap=0
    )
    doc_splits = text_splitter.split_documents(docs_list)
    if not doc_splits:
        raise RuntimeError("No document chunks were loaded; check the source URLs.")
    vectorstore.add_documents(doc_splits)
    print(f"Indexed {len(doc_splits)} chunks in .chroma/ (collection: rag-chroma).")


if __name__ == "__main__":
    ingest()
