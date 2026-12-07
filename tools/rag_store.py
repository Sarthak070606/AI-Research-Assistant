
import os
from typing import List, Optional

import chromadb


CHROMA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "chroma"
)

COLLECTION_NAME = "research_docs"


def get_collection():
    """
    Create or return the persistent Chroma collection.
    """
    os.makedirs(CHROMA_PATH, exist_ok=True)

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def split_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150
) -> List[str]:
    """
    Split text into overlapping chunks.
    """
    if not text or not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def add_documents(
    texts: List[str],
    metadatas: Optional[List[dict]] = None
):
    """
    Add text documents to Chroma.
    """
    if not texts:
        return 0

    collection = get_collection()

    if metadatas is None:
        metadatas = [{} for _ in texts]

    start_id = collection.count()

    ids = [
        f"doc_{start_id + i}"
        for i in range(len(texts))
    ]

    collection.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids
    )

    return len(texts)


def retrieve(query: str, k: int = 5):
    """
    Retrieve relevant documents from Chroma.
    """
    collection = get_collection()

    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count())
    )

    return results


def retrieve_for_queries(queries: List[str], k: int = 5):
    """
    Retrieve documents for multiple queries.
    """
    all_results = []

    for query in queries:
        results = retrieve(query, k)
        all_results.append(results)

    return all_results


def clear_collection():
    """
    Delete and recreate the research collection.
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
