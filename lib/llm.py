from typing import List, Optional, Dict, Any
from pydantic import BaseModel
from openai import OpenAI

from lib.messages import TokenUsage, AIMessage, BaseMessage, UserMessage
from lib.tooling import Tool


class LLM:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        tools: Optional[List[Tool]] = None,
        api_key: Optional[str] = None
    ):
        self.model = model
        self.temperature = temperature
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()
        self.tools: Dict[str, Tool] = {t.name: t for t in (tools or [])}

    def _build_payload(self, messages: List[BaseMessage], response_format: Optional[BaseModel] = None) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [m.model_dump() if hasattr(m, "model_dump") else m.dict() for m in messages],
        }
        if self.tools:
            payload["tools"] = [t.dict() for t in self.tools.values()]
            payload["tool_choice"] = "auto"
        if response_format is not None:
            payload["response_format"] = response_format
        return payload

    def _convert_input(self, input) -> List[BaseMessage]:
        if isinstance(input, str):
            return [UserMessage(content=input)]
        if isinstance(input, BaseMessage):
            return [input]
        if isinstance(input, list):
            return input
        raise ValueError(f"Invalid input type {type(input)}")

    def invoke(
        self,
        input,
        response_format: Optional[BaseModel] = None,
    ) -> AIMessage:
        messages = self._convert_input(input)
        payload = self._build_payload(messages, response_format)
        if response_format is not None:
            response = self.client.beta.chat.completions.parse(**payload)
        else:
            response = self.client.chat.completions.create(**payload)
        choice = response.choices[0]
        msg = choice.message
        usage = None
        if response.usage:
            usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )
        return AIMessage(
            content=msg.content,
            tool_calls=getattr(msg, "tool_calls", None),
            token_usage=usage,
        )
