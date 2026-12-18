import os
import tempfile
import unittest
from pathlib import Path

from execution.local_backend import LocalSandbox
from execution.sandbox import ExecutionRequest


def run(sandbox: LocalSandbox, code: str, timeout: int = 60):
    return sandbox.execute(ExecutionRequest(code=code, timeout_seconds=timeout))


class LocalSandboxTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name).resolve()
        self.protected = self.root / "protected"
        self.protected.mkdir()
        (self.protected / "key.txt").write_text("top", encoding="utf-8")
        (self.root / "data.csv").write_text("a\n1\n", encoding="utf-8")
        (self.root / "secrets.toml").write_text("k='v'", encoding="utf-8")
        self.sandbox = LocalSandbox((self.protected,))

    def tearDown(self):
        self.folder.cleanup()

    def test_reads_data_and_writes_only_in_its_folder(self):
        result = run(self.sandbox, f"""
import os
print(open(r"{self.root / 'data.csv'}").read().split()[1])
open("scratch.txt", "w").write("ok")
for label, action in [
    ("write", lambda: open(r"{self.root / 'new.txt'}", "w")),
    ("append", lambda: open(r"{self.root / 'data.csv'}", "a")),
    ("delete", lambda: os.remove(r"{self.root / 'data.csv'}")),
    ("rename", lambda: os.rename(r"{self.root / 'data.csv'}", "moved.csv")),
]:
    try:
        action(); print(label, "allowed")
    except PermissionError:
        print(label, "blocked")
""")
        self.assertEqual(result.exit_code, 0, result.stderr)
        self.assertIn("1", result.stdout.splitlines()[0])
        for label in ("write", "append", "delete", "rename"):
            self.assertIn(f"{label} blocked", result.stdout)
        self.assertTrue((self.root / "data.csv").is_file())
        self.assertFalse((self.root / "new.txt").exists())

    @unittest.skipUnless(os.name == "nt", "Windows integrity levels")
    def test_windows_refuses_writes_that_get_around_the_audit_hook(self):
        # _winapi.CreateFile is not one of the events the audit hook checks: only the Low
        # integrity level stops it from creating a file outside the run folder.
        target = self.root / "hostile.txt"
        result = run(self.sandbox, f"""
import _winapi
GENERIC_WRITE, CREATE_ALWAYS = 0x40000000, 2
try:
    handle = _winapi.CreateFile(r"{target}", GENERIC_WRITE, 0, 0, CREATE_ALWAYS, 0, 0)
    _winapi.CloseHandle(handle); print("outside allowed")
except OSError as error:
    print("outside refused", error.winerror)
handle = _winapi.CreateFile("inside.txt", GENERIC_WRITE, 0, 0, CREATE_ALWAYS, 0, 0)
_winapi.CloseHandle(handle); print("inside allowed")
print(open(r"{self.root / 'data.csv'}").read().split()[0])
""")
        self.assertEqual(result.exit_code, 0, result.stderr)
        self.assertIn("outside refused 5", result.stdout)
        self.assertIn("inside allowed", result.stdout)
        self.assertIn("a", result.stdout.splitlines()[-1])
        self.assertFalse(target.exists())

    def test_protected_files_subprocess_and_network_are_blocked(self):
        result = run(self.sandbox, f"""
import socket, subprocess
for label, action in [
    ("protected dir", lambda: open(r"{self.protected / 'key.txt'}").read()),
    ("protected name", lambda: open(r"{self.root / 'secrets.toml'}").read()),
    ("subprocess", lambda: subprocess.run(["cmd", "/c", "echo hi"])),
    ("network", lambda: socket.create_connection(("127.0.0.1", 9), timeout=1)),
]:
    try:
        action(); print(label, "allowed")
    except PermissionError:
        print(label, "blocked")
""")
        self.assertEqual(result.exit_code, 0, result.stderr)
        for label in ("protected dir", "protected name", "subprocess", "network"):
            self.assertIn(f"{label} blocked", result.stdout)

    def test_no_app_secret_in_environment(self):
        result = run(self.sandbox, "import os; print(sorted(k for k in os.environ if 'KEY' in k or 'TOKEN' in k))")
        self.assertEqual(result.stdout.strip(), "[]")

    def test_memory_cap_stops_a_large_allocation(self):
        capped = LocalSandbox((), memory_limit_bytes=512 * 1024 ** 2)
        result = run(capped, "b = bytearray(1024 ** 3); print('allocated')")
        self.assertNotEqual(result.exit_code, 0)
        self.assertNotIn("allocated", result.stdout)

    def test_timeout_stops_the_run(self):
        result = run(self.sandbox, "import time; time.sleep(30)", timeout=2)
        self.assertEqual(result.exit_code, 124)


if __name__ == "__main__":
    unittest.main()
