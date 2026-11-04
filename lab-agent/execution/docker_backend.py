from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .sandbox import ExecutionRequest, ExecutionResult, SandboxBackend


class DockerSandbox(SandboxBackend):
    """Execute generated Python only inside a locked-down Docker container."""

    def __init__(self, allowed_mounts: tuple[Path, ...], image: str = "python:3.12-slim"):
        self.allowed_mounts = tuple(path.resolve() for path in allowed_mounts)
        self.image = image

    def _validated_mounts(self, mounts: tuple[Path, ...]) -> list[Path]:
        validated: list[Path] = []
        for mount in mounts:
            candidate = mount.resolve()
            if not any(candidate == allowed or allowed in candidate.parents for allowed in self.allowed_mounts):
                raise ValueError(f"Mount is outside the execution allow-list: {candidate}")
            validated.append(candidate)
        return validated

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        docker = shutil.which("docker")
        if not docker:
            local_app_data = os.getenv("LOCALAPPDATA")
            if local_app_data:
                candidate = Path(local_app_data) / "Programs" / "DockerDesktop" / "resources" / "bin" / "docker.exe"
                if candidate.is_file():
                    docker = str(candidate)
        if not docker:
            raise RuntimeError("Docker is not installed; refusing to execute code on the host.")
        if request.timeout_seconds < 1 or request.timeout_seconds > 600:
            raise ValueError("Execution timeout must be between 1 and 600 seconds.")
        mounts = self._validated_mounts(request.input_mounts)
        with tempfile.TemporaryDirectory(prefix="lab-agent-run-") as temp:
            code_path = Path(temp) / "main.py"
            code_path.write_text(request.code, encoding="utf-8")
            command = [
                docker, "run", "--rm", "--network", "none", "--read-only",
                "--cpus", "2", "--memory", "4g", "--pids-limit", "128",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=256m",
                "--mount", f"type=bind,src={code_path},dst=/work/main.py,readonly",
            ]
            for index, mount in enumerate(mounts):
                command += ["--mount", f"type=bind,src={mount},dst=/mnt/data/{index},readonly"]
            command += [self.image, "python", "/work/main.py"]
            try:
                completed = subprocess.run(
                    command, capture_output=True, text=True, timeout=request.timeout_seconds, check=False
                )
            except subprocess.TimeoutExpired as exc:
                return ExecutionResult(124, exc.stdout or "", "Execution timed out.")
        return ExecutionResult(completed.returncode, completed.stdout, completed.stderr)
