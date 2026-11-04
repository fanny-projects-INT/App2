from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExecutionRequest:
    code: str
    input_mounts: tuple[Path, ...] = ()
    timeout_seconds: int = 60
    network: bool = False


@dataclass(frozen=True)
class ExecutionResult:
    exit_code: int
    stdout: str
    stderr: str
    artifacts: tuple[Path, ...] = ()


class SandboxBackend(ABC):
    """Contract for a real isolated backend (Docker or remote sandbox).

    No host-process implementation is provided intentionally: generated Python must never
    fall back to direct execution on the host.
    """

    @abstractmethod
    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        raise NotImplementedError


class DisabledSandbox(SandboxBackend):
    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        raise RuntimeError("L'exécution autonome est désactivée dans le MVP.")

