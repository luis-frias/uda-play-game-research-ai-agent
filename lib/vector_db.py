from typing import List, Optional, Dict, Any, Union
import chromadb
from chromadb.utils import embedding_functions
from chromadb.api.models.Collection import Collection as ChromaCollection
from chromadb.api.types import EmbeddingFunction, QueryResult, GetResult

from lib.documents import Document, Corpus


class VectorStore:
    def __init__(self, chroma_collection: ChromaCollection):
        self._collection = chroma_collection

    def add(self, item: Union[Document, Corpus, List[Document]]):
        if isinstance(item, Document):
            item = Corpus([item])
        elif isinstance(item, list):
            if not all(isinstance(doc, Document) for doc in item):
                raise TypeError("List must contain Document objects only.")
            item = Corpus(item)
        elif not isinstance(item, Corpus):
            raise TypeError("item must be Document, Corpus, or List[Document].")

        item_dict = item.to_dict()
        self._collection.add(
            documents=item_dict["contents"],
            ids=item_dict["ids"],
            metadatas=item_dict["metadatas"]
        )

    def query(self, query_texts: Union[str, List[str]], n_results: int = 5,
              where: Optional[Dict[str, Any]] = None,
              where_document: Optional[Dict[str, Any]] = None) -> QueryResult:
        if isinstance(query_texts, str):
            query_texts = [query_texts]
        return self._collection.query(
            query_texts=query_texts,
            n_results=n_results,
            where=where,
            where_document=where_document,
            include=["documents", "distances", "metadatas"]
        )

    def get(self, ids: Optional[List[str]] = None,
            where: Optional[Dict[str, Any]] = None,
            limit: Optional[int] = None) -> GetResult:
        return self._collection.get(
            ids=ids,
            where=where,
            limit=limit,
            include=["documents", "distances", "metadatas"]
        )


class VectorStoreManager:
    """ChromaDB manager with optional persistent storage and OpenAI embeddings."""

    def __init__(self, openai_api_key: str, persist_directory: Optional[str] = "./chroma_db"):
        if persist_directory:
            self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        else:
            self.chroma_client = chromadb.Client()
        self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(api_key=openai_api_key)

    def get_store(self, name: str) -> Optional[VectorStore]:
        try:
            coll = self.chroma_client.get_collection(name)
            return VectorStore(coll)
        except Exception:
            return None

    def create_store(self, store_name: str, force: bool = False) -> VectorStore:
        if force:
            self.delete_store(store_name)
        coll = self.chroma_client.create_collection(
            name=store_name,
            embedding_function=self.embedding_function
        )
        return VectorStore(coll)

    def get_or_create_store(self, store_name: str) -> VectorStore:
        coll = self.chroma_client.get_or_create_collection(
            name=store_name,
            embedding_function=self.embedding_function
        )
        return VectorStore(coll)

    def delete_store(self, store_name: str) -> None:
        try:
            self.chroma_client.delete_collection(name=store_name)
        except Exception:
            pass
