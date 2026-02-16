from typing import TypedDict, List, Optional, Union
import json

from lib.state_machine import StateMachine, Step, EntryPoint, Termination, Run
from lib.llm import LLM
from lib.messages import AIMessage, UserMessage, SystemMessage, ToolMessage
from lib.tooling import Tool, ToolCall
from lib.memory import ShortTermMemory


class AgentState(TypedDict, total=False):
    user_query: str
    instructions: str
    messages: List
    current_tool_calls: Optional[List]
    total_tokens: int
    session_id: str


class Agent:
    def __init__(
        self,
        model_name: str,
        instructions: str,
        tools: Optional[List[Tool]] = None,
        temperature: float = 0.7,
    ):
        self.instructions = instructions
        self.tools = list(tools) if tools else []
        self.model_name = model_name
        self.temperature = temperature
        self.memory = ShortTermMemory()
        self.workflow = self._create_state_machine()

    def _prepare_messages_step(self, state: AgentState) -> AgentState:
        messages = state.get("messages", [])
        if not messages:
            messages = [SystemMessage(content=state["instructions"])]
        messages.append(UserMessage(content=state["user_query"]))
        return {"messages": messages}

    def _llm_step(self, state: AgentState) -> AgentState:
        llm = LLM(model=self.model_name, temperature=self.temperature, tools=self.tools)
        response = llm.invoke(state["messages"])
        tool_calls = getattr(response, "tool_calls", None)
        current_total = state.get("total_tokens", 0)
        if getattr(response, "token_usage", None):
            current_total += response.token_usage.total_tokens
        ai_message = AIMessage(content=response.content, tool_calls=tool_calls)
        return {
            "messages": state["messages"] + [ai_message],
            "current_tool_calls": tool_calls,
            "total_tokens": current_total,
        }

    def _tool_step(self, state: AgentState) -> AgentState:
        tool_calls = state.get("current_tool_calls") or []
        tool_messages = []
        for call in tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)
            tid = call.id
            tool = next((t for t in self.tools if t.name == name), None)
            if tool:
                result = str(tool(**args))
                tool_messages.append(
                    ToolMessage(content=json.dumps(result), tool_call_id=tid, name=name)
                )
        return {
            "messages": state["messages"] + tool_messages,
            "current_tool_calls": None,
        }

    def _create_state_machine(self) -> StateMachine:
        machine = StateMachine(AgentState)
        entry = EntryPoint()
        message_prep = Step("message_prep", self._prepare_messages_step)
        llm_step = Step("llm_processor", self._llm_step)
        tool_step = Step("tool_executor", self._tool_step)
        term = Termination()
        machine.add_steps([entry, message_prep, llm_step, tool_step, term])
        machine.connect(entry, message_prep)
        machine.connect(message_prep, llm_step)

        def check_tool_calls(s: AgentState):
            if s.get("current_tool_calls"):
                return tool_step
            return term

        machine.connect(llm_step, [tool_step, term], condition=check_tool_calls)
        machine.connect(tool_step, llm_step)
        return machine

    def invoke(self, query: str, session_id: Optional[str] = None) -> Run:
        session_id = session_id or "default"
        self.memory.create_session(session_id)
        previous = []
        last = self.memory.get_last_object(session_id)
        if last and getattr(last, "get_final_state", None):
            fs = last.get_final_state()
            if fs:
                previous = fs.get("messages", [])
        initial: AgentState = {
            "user_query": query,
            "instructions": self.instructions,
            "messages": previous,
            "current_tool_calls": None,
            "total_tokens": 0,
        }
        run = self.workflow.run(initial)
        self.memory.add(run, session_id)
        return run

    def reset_session(self, session_id: Optional[str] = None):
        self.memory.reset(session_id)
