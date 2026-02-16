import json
from typing import Any, Type
from abc import ABC, abstractmethod
from pydantic import BaseModel

from lib.messages import AIMessage


class OutputParser(BaseModel, ABC):
    @abstractmethod
    def parse(self, ai_message: AIMessage) -> Any:
        pass


class StrOutputParser(OutputParser):
    def parse(self, ai_message: AIMessage) -> str:
        return ai_message.content or ""


class PydanticOutputParser(OutputParser):
    model_class: Type[BaseModel]

    def parse(self, ai_message: AIMessage) -> BaseModel:
        content = ai_message.content or "{}"
        return self.model_class.model_validate_json(content)
