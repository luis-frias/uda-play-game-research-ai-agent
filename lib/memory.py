from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
import copy


class SessionNotFoundError(Exception):
    pass


@dataclass
class ShortTermMemory:
    sessions: Dict[str, List[Any]] = field(default_factory=dict)

    def __post_init__(self):
        self.create_session("default")

    def create_session(self, session_id: str) -> bool:
        if session_id in self.sessions:
            return False
        self.sessions[session_id] = []
        return True

    def _validate_session(self, session_id: str):
        if session_id not in self.sessions:
            raise SessionNotFoundError(f"Session '{session_id}' not found")

    def add(self, obj: Any, session_id: Optional[str] = None):
        session_id = session_id or "default"
        self._validate_session(session_id)
        self.sessions[session_id].append(copy.deepcopy(obj))

    def get_all_objects(self, session_id: Optional[str] = None) -> List[Any]:
        session_id = session_id or "default"
        self._validate_session(session_id)
        return [copy.deepcopy(o) for o in self.sessions[session_id]]

    def get_last_object(self, session_id: Optional[str] = None) -> Optional[Any]:
        objs = self.get_all_objects(session_id)
        return objs[-1] if objs else None

    def reset(self, session_id: Optional[str] = None):
        if session_id is None:
            for sid in self.sessions:
                self.sessions[sid] = []
        else:
            self._validate_session(session_id)
            self.sessions[session_id] = []
