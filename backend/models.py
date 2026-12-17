from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"


class AuthLogin(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=1024)


class MouseSummary(BaseModel):
    mouse: str
    latest_session: str | None = None
    latest_behavior_session: str | None = None
    behavior_sessions: int = 0
    task_sessions: int = 0
    ephys_sessions: int = 0
    openfield_sessions: int = 0
    protocol_counts: dict[str, int] = Field(default_factory=dict)
    category_counts: dict[str, int] = Field(default_factory=dict)


class HomeTotals(BaseModel):
    mice: int = 0
    behavior_sessions: int = 0
    task_sessions: int = 0
    ephys_sessions: int = 0
    single_insertions: int = 0
    double_insertions: int = 0
    openfield_sessions: int = 0


class TimelineEvent(BaseModel):
    date: str
    mouse: str
    kind: str
    label: str


class MiceResponse(BaseModel):
    items: list[MouseSummary]
    totals: HomeTotals
    timeline: list[TimelineEvent] = Field(default_factory=list)
    timeline_source: str = "Alyx"
    local_db_updated: str | None = None


class AgentMessage(BaseModel):
    role: str
    content: str


class AgentRequest(BaseModel):
    prompt: str
    history: list[AgentMessage] = Field(default_factory=list)


class AgentStreamRequest(BaseModel):
    prompt: str
    session_id: str | None = None


class AlignmentConfidence(BaseModel):
    """How coherent the Alignment tab is for a probe; None clears it."""
    confidence: Literal["high", "medium", "low"] | None
    note: str | None = Field(default=None, max_length=500)


class AlignmentChoice(BaseModel):
    """Alignment used for a probe: the manual (histology) one or the auto-alignment proposal."""
    choice: Literal["manual", "auto"]
    #: Shift of the manual alignment along the track, µm (multiple of 50, > 0 towards the surface); None keeps the saved one.
    manual_shift_um: int | None = None
