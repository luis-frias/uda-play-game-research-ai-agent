from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import uuid
from collections.abc import MutableSequence


@dataclass
class Document:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = field(default_factory=str)
    metadata: Optional[Dict[str, Any]] = None


class Corpus(MutableSequence):
    def __init__(self, documents: Optional[List[Document]] = None):
        self._documents = documents or []

    def __getitem__(self, index):
        return self._documents[index]

    def __setitem__(self, index, value: Document):
        if not isinstance(value, Document):
            raise TypeError("Collection only supports Document items")
        self._documents[index] = value

    def __delitem__(self, index):
        del self._documents[index]

    def __len__(self):
        return len(self._documents)

    def insert(self, index, value: Document):
        if not isinstance(value, Document):
            raise TypeError("Collection only supports Document items")
        self._documents.insert(index, value)

    def to_dict(self) -> Dict[str, List[Any]]:
        contents, metadatas, ids = zip(*(
            (doc.content, doc.metadata if doc.metadata is not None else {}, doc.id)
            for doc in self._documents
        )) if self._documents else ([], [], [])

        return {
            "contents": list(contents),
            "metadatas": list(metadatas),
            "ids": list(ids)
        }
