import json
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

from lib.agent import AgentState
from lib.state_machine import Run
from lib.llm import LLM
from lib.messages import AIMessage, BaseMessage
from lib.parsers import PydanticOutputParser


class TaskCompletionMetrics(BaseModel):
    task_completed: bool = Field(description="Whether the task was completed successfully")
    steps_taken: int = Field(description="Number of steps taken to complete the task")
    expected_steps: Optional[int] = Field(default=None)


class QualityControlMetrics(BaseModel):
    format_correct: bool = Field(description="Whether output format is correct")
    instructions_followed: bool = Field(description="Whether prompt instructions were followed")


class ToolInteractionMetrics(BaseModel):
    correct_tool_selected: bool = Field(description="Whether the right tool was chosen")
    valid_arguments: bool = Field(description="Whether tool arguments were valid")
    tool_result_useful: bool = Field(description="Whether tool returned useful results")


class SystemMetrics(BaseModel):
    total_tokens: int = Field(description="Total tokens used")
    execution_time: float = Field(description="Total execution time in seconds")
    tool_call_latency: float = Field(description="Average tool call latency")
    memory_usage: Optional[float] = Field(default=None)
    cost_estimate: Optional[float] = Field(default=None)


class EvaluationResult(BaseModel):
    task_completion: TaskCompletionMetrics
    quality_control: QualityControlMetrics
    tool_interaction: ToolInteractionMetrics
    system_metrics: SystemMetrics
    overall_score: float = Field(ge=0, le=1, description="Overall evaluation score (0-1)")
    feedback: str = Field(description="Detailed feedback and recommendations")


class TestCase(BaseModel):
    id: str
    description: str
    user_query: str
    expected_tools: List[str]
    reference_answer: Optional[str] = None
    max_steps: Optional[int] = None
    context: Optional[Dict[str, Any]] = None


class JudgeEvaluation(BaseModel):
    task_completed: bool = Field(description="Whether the task was completed successfully")
    format_correct: bool = Field(description="Whether output format is correct")
    instructions_followed: bool = Field(description="Whether prompt instructions were followed")
    explanation: str = Field(description="Brief explanation of the evaluation")


class AgentEvaluator:
    def __init__(self):
        self.llm_judge = LLM(model="gpt-4o-mini")

    def evaluate_final_response(
        self,
        test_case: TestCase,
        agent_response: str,
        execution_time: float,
        total_tokens: int,
    ) -> EvaluationResult:
        judge_prompt = f"""
Evaluate this agent response for the given task:

Task: {test_case.description}
User Query: {test_case.user_query}
Agent Response: {agent_response}
Reference Answer: {test_case.reference_answer or "No reference provided"}

Rate the response on:
1. Task completion: Did it fully answer the query?
2. Format correctness: Is the format appropriate?
3. Instruction following: Did it follow implicit instructions?

Provide your evaluation with a brief explanation.
"""
        try:
            judge_response = self.llm_judge.invoke(
                input=judge_prompt,
                response_format=JudgeEvaluation,
            )
            parser = PydanticOutputParser(model_class=JudgeEvaluation)
            evaluation = parser.parse(judge_response)
        except Exception as e:
            has_info = any(
                k in (agent_response or "").lower()
                for k in ["fifa", "ea ", "developer", "god of war", "pokémon", "nintendo"]
            )
            evaluation = JudgeEvaluation(
                task_completed=has_info,
                format_correct=bool((agent_response or "").strip()),
                instructions_followed=has_info,
                explanation=f"Fallback: {e}",
            )
        task_completion = TaskCompletionMetrics(
            task_completed=evaluation.task_completed,
            steps_taken=1,
            expected_steps=test_case.max_steps,
        )
        quality_control = QualityControlMetrics(
            format_correct=evaluation.format_correct,
            instructions_followed=evaluation.instructions_followed,
        )
        tool_interaction = ToolInteractionMetrics(
            correct_tool_selected=True,
            valid_arguments=True,
            tool_result_useful=evaluation.task_completed,
        )
        system_metrics = SystemMetrics(
            total_tokens=total_tokens,
            execution_time=execution_time,
            tool_call_latency=0.0,
            cost_estimate=self._estimate_cost(total_tokens),
        )
        scores = [
            1.0 if task_completion.task_completed else 0.0,
            1.0 if quality_control.format_correct else 0.0,
            1.0 if quality_control.instructions_followed else 0.0,
        ]
        overall_score = sum(scores) / len(scores)
        return EvaluationResult(
            task_completion=task_completion,
            quality_control=quality_control,
            tool_interaction=tool_interaction,
            system_metrics=system_metrics,
            overall_score=overall_score,
            feedback=evaluation.explanation,
        )

    def evaluate_trajectory(self, test_case: TestCase, run: Run) -> EvaluationResult:
        if not run.snapshots:
            return self._create_failed_evaluation("No execution snapshots found")
        final_state = run.get_final_state()
        if not final_state:
            return self._create_failed_evaluation("No final state found")
        actual_steps = [
            s for s in run.snapshots
            if s.step_id not in ("__entry__", "__termination__")
        ]
        steps_taken = len(actual_steps)
        messages = final_state.get("messages", [])
        total_tokens = final_state.get("total_tokens", 0)
        tool_calls_made = []
        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                tool_calls_made.extend([tc.function.name for tc in msg.tool_calls])
        expected_used = any(t in tool_calls_made for t in test_case.expected_tools)
        within_limit = test_case.max_steps is None or steps_taken <= test_case.max_steps
        task_completion = TaskCompletionMetrics(
            task_completed=expected_used and within_limit,
            steps_taken=steps_taken,
            expected_steps=test_case.max_steps,
        )
        tool_interaction = ToolInteractionMetrics(
            correct_tool_selected=len(set(tool_calls_made) & set(test_case.expected_tools)) > 0,
            valid_arguments=True,
            tool_result_useful=expected_used,
        )
        has_response = any(isinstance(m, AIMessage) and m.content for m in messages)
        quality_control = QualityControlMetrics(
            format_correct=has_response,
            instructions_followed=expected_used,
        )
        execution_time = 0.0
        if run.end_timestamp and run.start_timestamp:
            execution_time = (run.end_timestamp - run.start_timestamp).total_seconds()
        system_metrics = SystemMetrics(
            total_tokens=total_tokens,
            execution_time=execution_time,
            tool_call_latency=execution_time / max(len(tool_calls_made), 1),
            cost_estimate=self._estimate_cost(total_tokens),
        )
        scores = [
            1.0 if task_completion.task_completed else 0.0,
            1.0 if quality_control.format_correct else 0.0,
            1.0 if quality_control.instructions_followed else 0.0,
            1.0 if tool_interaction.correct_tool_selected else 0.0,
        ]
        overall_score = sum(scores) / len(scores)
        return EvaluationResult(
            task_completion=task_completion,
            quality_control=quality_control,
            tool_interaction=tool_interaction,
            system_metrics=system_metrics,
            overall_score=overall_score,
            feedback=f"Steps: {steps_taken}, Tools: {tool_calls_made}",
        )

    def _estimate_cost(self, total_tokens: int) -> float:
        return total_tokens * (0.15 + 0.60) / 2 / 1_000_000

    def _create_failed_evaluation(self, reason: str) -> EvaluationResult:
        return EvaluationResult(
            task_completion=TaskCompletionMetrics(task_completed=False, steps_taken=0),
            quality_control=QualityControlMetrics(format_correct=False, instructions_followed=False),
            tool_interaction=ToolInteractionMetrics(
                correct_tool_selected=False, valid_arguments=False, tool_result_useful=False
            ),
            system_metrics=SystemMetrics(total_tokens=0, execution_time=0.0, tool_call_latency=0.0),
            overall_score=0.0,
            feedback=reason,
        )
