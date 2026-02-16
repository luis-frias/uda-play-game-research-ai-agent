from typing import Any, Callable, Dict, List, Optional, Union, TypeVar, Generic, cast, Type, get_type_hints
from dataclasses import dataclass
from datetime import datetime
import uuid
import copy
import inspect

StateSchema = TypeVar("StateSchema")


@dataclass
class Resource:
    vars: Dict[str, Any]


class Step(Generic[StateSchema]):
    def __init__(self, step_id: str, logic: Callable):
        self.step_id = step_id
        self.logic = logic
        self.logic_params_count = self._calculate_params_count()

    def _calculate_params_count(self):
        if inspect.ismethod(self.logic):
            return self.logic.__func__.__code__.co_argcount - 1
        return self.logic.__code__.co_argcount

    def run(self, state: StateSchema, state_schema: Type[StateSchema], resource: Resource = None) -> StateSchema:
        if self.logic_params_count == 1:
            result = self.logic(state)
        elif self.logic_params_count == 2:
            result = self.logic(state, resource)
        else:
            raise ValueError(
                f"Step '{self.step_id}' logic must accept 1 (state) or 2 (state, resource) arguments."
            )
        expected_fields = get_type_hints(state_schema)
        updated = {**state}
        for k, v in result.items():
            if k in expected_fields:
                updated[k] = v
        return cast(StateSchema, updated)

    def __str__(self):
        return f"Step('{self.step_id}')"


class EntryPoint(Step[StateSchema]):
    def __init__(self):
        super().__init__("__entry__", lambda x: {})


class Termination(Step[StateSchema]):
    def __init__(self):
        super().__init__("__termination__", lambda x: {})


@dataclass
class Transition(Generic[StateSchema]):
    source: str
    targets: List[str]
    condition: Optional[Callable[[StateSchema], Union[str, List[str], Step, List[Step]]]] = None

    def resolve(self, state: StateSchema) -> List[str]:
        if self.condition:
            result = self.condition(state)
            if isinstance(result, Step):
                return [result.step_id]
            if isinstance(result, list) and result and isinstance(result[0], Step):
                return [s.step_id for s in result]
            if isinstance(result, str):
                return [result]
            return list(result)
        return self.targets


@dataclass
class Snapshot(Generic[StateSchema]):
    snapshot_id: str
    timestamp: datetime
    state_data: StateSchema
    state_schema: Type[StateSchema]
    step_id: str

    @classmethod
    def create(cls, state_data: StateSchema, state_schema: Type[StateSchema], step_id: str):
        return cls(
            snapshot_id=str(uuid.uuid4()),
            timestamp=datetime.now(),
            state_data=state_data,
            state_schema=state_schema,
            step_id=step_id,
        )


@dataclass
class Run(Generic[StateSchema]):
    run_id: str
    start_timestamp: datetime
    snapshots: List[Snapshot] = None
    end_timestamp: Optional[datetime] = None

    def __post_init__(self):
        if self.snapshots is None:
            self.snapshots = []

    @classmethod
    def create(cls):
        return cls(run_id=str(uuid.uuid4()), start_timestamp=datetime.now())

    def add_snapshot(self, snapshot: Snapshot):
        self.snapshots.append(snapshot)

    def complete(self):
        self.end_timestamp = datetime.now()

    def get_final_state(self) -> Optional[StateSchema]:
        if not self.snapshots:
            return None
        return self.snapshots[-1].state_data


class StateMachine(Generic[StateSchema]):
    def __init__(self, state_schema: Type[StateSchema]):
        self.state_schema = state_schema
        self.steps: Dict[str, Step] = {}
        self.transitions: Dict[str, List[Transition]] = {}

    def add_steps(self, steps: List[Step]):
        for step in steps:
            self.steps[step.step_id] = step

    def connect(
        self,
        source: Union[Step, str],
        targets: Union[Step, str, List[Union[Step, str]]],
        condition: Optional[Callable[[StateSchema], Union[str, List[str]]]] = None
    ):
        src_id = source.step_id if isinstance(source, Step) else source
        target_list = targets if isinstance(targets, list) else [targets]
        target_ids = [t.step_id if isinstance(t, Step) else t for t in target_list]
        t = Transition(source=src_id, targets=target_ids, condition=condition)
        if src_id not in self.transitions:
            self.transitions[src_id] = []
        self.transitions[src_id].append(t)

    def run(self, state: StateSchema, resource: Resource = None) -> Run:
        expected = get_type_hints(self.state_schema)
        if not set(state.keys()) & set(expected.keys()):
            raise ValueError(f"Initial state must have at least one of {list(expected.keys())}")
        entry_points = [s for s in self.steps.values() if isinstance(s, EntryPoint)]
        if not entry_points:
            raise Exception("No EntryPoint found")
        if len(entry_points) > 1:
            raise Exception("Multiple EntryPoints found")
        current_run = Run.create()
        current_step_id = entry_points[0].step_id
        while current_step_id:
            step = self.steps[current_step_id]
            if isinstance(step, Termination):
                break
            state = step.run(state, self.state_schema, resource)
            snapshot = Snapshot.create(copy.deepcopy(state), self.state_schema, current_step_id)
            current_run.add_snapshot(snapshot)
            transitions = self.transitions.get(current_step_id, [])
            next_steps = []
            for t in transitions:
                next_steps += t.resolve(state)
            if not next_steps:
                raise Exception(f"No transitions from step: {current_step_id}")
            if len(next_steps) > 1:
                raise NotImplementedError("Parallel execution not implemented")
            current_step_id = next_steps[0]
        current_run.complete()
        return current_run
