import os
import unittest
from pathlib import Path
from unittest.mock import patch

from execution.docker_backend import DockerSandbox
from execution.sandbox import ExecutionRequest


class SandboxTests(unittest.TestCase):
    def test_rejects_mounts_outside_allow_list(self):
        sandbox = DockerSandbox((Path("C:/allowed"),))
        with self.assertRaises(ValueError):
            sandbox._validated_mounts((Path("C:/other"),))

    def test_never_falls_back_to_host_execution(self):
        sandbox = DockerSandbox(())
        with patch("execution.docker_backend.shutil.which", return_value=None), patch.dict(
            os.environ, {"LOCALAPPDATA": "C:/nonexistent"}
        ):
            with self.assertRaisesRegex(RuntimeError, "Docker"):
                sandbox.execute(ExecutionRequest("print(1)"))


if __name__ == "__main__":
    unittest.main()
