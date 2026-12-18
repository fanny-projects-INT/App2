"""Run the agent's Python directly on the host, without Docker (2026-12-17, user's choice).

The code runs as the app's Windows account, so it reads everything that account reads,
the NAS included. A Python audit hook installed before the code runs adds guardrails:
- files can be written, renamed or deleted only inside the run's temporary folder, so the
  NAS, the repositories and the app are read-only;
- protected files (app secrets, credentials, SSH/cloud keys, browser profiles) cannot be read;
- no subprocess, no network connection, no registry change, no foreign DLL through ctypes.

An audit hook is a guardrail against mistakes and prompt injection, not a security boundary
like a container: deliberately hostile code could get around it.

On Windows the run also drops to Low integrity before the code starts (2026-12-18): Windows
itself then refuses every write to the account's files (repositories, app, documents), even
through ctypes, because they are Medium integrity. Reading is unchanged. Only the run folder,
labelled Low, stays writable. The run is refused if the drop fails. Not covered: network
shares (the NAS) keep the account's own rights there, so they rely on the audit hook only.

To spare the host (the lab PC that also serves the app): at most LAB_AGENT_MAX_PARALLEL_PYTHON
runs at once (default 2, the others wait), below-normal CPU priority, and a memory cap per run
(LAB_AGENT_PYTHON_MEMORY_GB, default 8) through a Windows job object.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .sandbox import ExecutionRequest, ExecutionResult, SandboxBackend


# Runs inside the child process: installs the audit hook, then executes the agent's code.
_BOOTSTRAP = r'''
import fnmatch, json, os, sys

WORKDIR = os.path.normcase(os.path.abspath(sys.argv[1]))
CODE_FILE = sys.argv[2]
_config = json.loads(os.environ.pop("LAB_AGENT_GUARD", "{}"))
PROTECTED_DIRS = [os.path.normcase(os.path.abspath(p)) for p in _config.get("protected_dirs", [])]
PROTECTED_NAMES = [n.casefold() for n in _config.get("protected_names", [])]
DLL_ROOTS = [os.path.normcase(os.path.abspath(p)) for p in (sys.prefix, sys.base_prefix)]
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
BLOCKED = {
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.startfile",
    "os.kill", "_winapi.CreateProcess", "socket.connect", "socket.bind", "socket.sendto",
    "winreg.CreateKey", "winreg.DeleteKey", "winreg.DeleteValue", "winreg.SetValue",
    "webbrowser.open",
}
DESTINATION_ONLY = {"shutil.copyfile", "shutil.copytree"}
MUTATIONS = {
    "os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod", "os.link",
    "os.symlink", "os.utime", "os.chflags", "shutil.rmtree", "shutil.move",
} | DESTINATION_ONLY


def _norm(path):
    if path is None or isinstance(path, int):
        return None
    return os.path.normcase(os.path.abspath(os.fsdecode(path)))


def _inside(path, root):
    return path == root or path.startswith(root.rstrip("\\/") + os.sep)


def _protected(path):
    if any(_inside(path, d) for d in PROTECTED_DIRS):
        return True
    if any(_inside(path, r) for r in DLL_ROOTS):
        return False  # Python's own files (the stdlib has a secrets.py module)
    name = os.path.basename(path).casefold()
    return any(fnmatch.fnmatch(name, n) for n in PROTECTED_NAMES)


def _guard(event, args):
    if event == "open":
        path = _norm(args[0])
        if path is None:
            return
        mode, flags = args[1], args[2] or 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(flags & WRITE_FLAGS)
        if writing and not _inside(path, WORKDIR):
            raise PermissionError(f"Lab agent: files are read-only outside the run folder ({args[0]})")
        if _protected(path):
            raise PermissionError(f"Lab agent: this file is protected ({args[0]})")
    elif event in MUTATIONS:
        targets = args[1:2] if event in DESTINATION_ONLY else args[:2]
        for target in targets:
            path = _norm(target) if isinstance(target, (str, bytes, os.PathLike)) else None
            if path is not None and not _inside(path, WORKDIR):
                raise PermissionError(f"Lab agent: {event} is allowed only inside the run folder ({target})")
    elif event in BLOCKED or (event == "winreg.ConnectRegistry" and args[0] is not None):
        # The local registry may be read (dateutil reads the time zone at import).
        raise PermissionError(f"Lab agent: {event} is not allowed")
    elif event == "ctypes.dlopen":
        name = args[0]
        path = _norm(name) if name and os.path.isabs(os.fsdecode(name)) else None
        if name and (path is None or not any(_inside(path, r) for r in DLL_ROOTS)):
            raise PermissionError(f"Lab agent: loading {name} through ctypes is not allowed")


import ctypes  # noqa: F401  loads kernel32 once, before the hook (NumPy imports ctypes)


def _drop_to_low_integrity():
    """Lower this process to Low integrity (a process may lower, never raise, its own level)."""
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

    class SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]

    class TOKEN_MANDATORY_LABEL(ctypes.Structure):
        _fields_ = [("Label", SID_AND_ATTRIBUTES)]

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.SetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    token, sid = wintypes.HANDLE(), ctypes.c_void_p()
    TOKEN_QUERY, TOKEN_ADJUST_DEFAULT, TOKEN_INTEGRITY_LEVEL, SE_GROUP_INTEGRITY = 0x0008, 0x0080, 25, 0x20
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), TOKEN_QUERY | TOKEN_ADJUST_DEFAULT, ctypes.byref(token)):
        raise SystemExit(f"Lab agent: cannot open the process token ({ctypes.get_last_error()}); run refused.")
    if not advapi32.ConvertStringSidToSidW("S-1-16-4096", ctypes.byref(sid)):  # Low mandatory level
        raise SystemExit(f"Lab agent: cannot build the Low integrity SID ({ctypes.get_last_error()}); run refused.")
    label = TOKEN_MANDATORY_LABEL(SID_AND_ATTRIBUTES(sid, SE_GROUP_INTEGRITY))
    if not advapi32.SetTokenInformation(token, TOKEN_INTEGRITY_LEVEL, ctypes.byref(label), ctypes.sizeof(label)):
        raise SystemExit(f"Lab agent: cannot drop to Low integrity ({ctypes.get_last_error()}); run refused.")
    kernel32.LocalFree(sid)
    kernel32.CloseHandle(token)


if os.name == "nt" and _config.get("low_integrity", True):
    _drop_to_low_integrity()

with open(CODE_FILE, encoding="utf-8") as handle:
    _code = compile(handle.read(), "main.py", "exec")
sys.argv = ["main.py"]
sys.addaudithook(_guard)
exec(_code, {"__name__": "__main__", "__builtins__": __builtins__})
'''

# Never readable by the agent's code, wherever they are (matched on the file name).
PROTECTED_NAMES = (
    ".env", ".env.*", "secrets.*", "*secrets*.toml", "credentials*", "*.pem", "*.key", "*.pfx",
    "id_rsa*", "id_ed25519*", ".git-credentials", ".netrc", "*.kdbx", ".vft_alyx_credentials.json",
    # These two db_builder notebooks hard-code the NAS password (found 2026-12-17).
    "test_vf077_flexiflipping_binary_loader.ipynb", "update_flexiflipping_csv_and_database.ipynb",
)


def default_protected_dirs(app_root: Path) -> tuple[Path, ...]:
    home = Path.home()
    local = Path(os.getenv("LOCALAPPDATA", home / "AppData" / "Local"))
    roaming = Path(os.getenv("APPDATA", home / "AppData" / "Roaming"))
    return (
        app_root / ".secrets", app_root / ".lab-agent-claude", app_root / ".streamlit",
        home / ".ssh", home / ".aws", home / ".azure", home / ".claude", home / ".docker",
        home / ".config", roaming / "GitHub CLI", roaming / "gh",
        roaming / "Microsoft" / "Credentials", local / "Microsoft" / "Credentials",
        roaming / "Microsoft" / "Protect", local / "Google" / "Chrome" / "User Data",
        local / "Microsoft" / "Edge" / "User Data", roaming / "Mozilla",
    )


MAX_PARALLEL = max(1, int(os.getenv("LAB_AGENT_MAX_PARALLEL_PYTHON", "2")))
MEMORY_LIMIT_BYTES = int(float(os.getenv("LAB_AGENT_PYTHON_MEMORY_GB", "8")) * 1024 ** 3)
QUEUE_SECONDS = 300
_slots = threading.BoundedSemaphore(MAX_PARALLEL)


def _limit_memory(process: subprocess.Popen, limit_bytes: int):
    """Put the process in a Windows job object capped at limit_bytes and killed with the job.
    Returns the job handle (keep it until the process ends) or None where unsupported."""
    if os.name != "nt" or limit_bytes <= 0:
        return None
    import ctypes
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = 0x100 | 0x2000  # PROCESS_MEMORY | KILL_ON_JOB_CLOSE
    info.ProcessMemoryLimit = limit_bytes
    ok = kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))  # extended limits
    ok = ok and kernel32.AssignProcessToJobObject(job, wintypes.HANDLE(int(process._handle)))
    if not ok:
        kernel32.CloseHandle(wintypes.HANDLE(job))
        return None
    return job


def _label_low_integrity(folder: Path) -> None:
    """Give the run folder (and what is created in it) the Low integrity label, so the Low
    integrity run can write there and nowhere else."""
    import ctypes
    from ctypes import wintypes
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    advapi32.GetSecurityDescriptorSacl.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(wintypes.BOOL), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.BOOL)]
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    descriptor, sacl = ctypes.c_void_p(), ctypes.c_void_p()
    present, defaulted = wintypes.BOOL(), wintypes.BOOL()
    # Low mandatory label, inherited by files and subfolders, no write-up.
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW("S:(ML;OICI;NW;;;LW)", 1, ctypes.byref(descriptor), None):
        raise OSError(ctypes.get_last_error(), "Cannot build the Low integrity label")
    try:
        if not advapi32.GetSecurityDescriptorSacl(descriptor, ctypes.byref(present), ctypes.byref(sacl), ctypes.byref(defaulted)):
            raise OSError(ctypes.get_last_error(), "Cannot read the Low integrity label")
        SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION = 1, 0x10
        error = advapi32.SetNamedSecurityInfoW(str(folder), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, None, None, None, sacl)
        if error:
            raise OSError(error, f"Cannot label {folder} Low integrity")
    finally:
        kernel32.LocalFree(descriptor)


def _close_job(job) -> None:
    if job:
        import ctypes
        from ctypes import wintypes
        ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(job))


class LocalSandbox(SandboxBackend):
    """Run generated Python in a separate host process with read-only guardrails."""

    def __init__(self, protected_dirs: tuple[Path, ...] = (), python: str | None = None,
                 memory_limit_bytes: int = MEMORY_LIMIT_BYTES, low_integrity: bool = True):
        self.protected_dirs = tuple(protected_dirs)
        self.python = python or sys.executable
        self.memory_limit_bytes = memory_limit_bytes
        self.low_integrity = low_integrity and os.name == "nt"

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        if request.timeout_seconds < 1 or request.timeout_seconds > 600:
            raise ValueError("Execution timeout must be between 1 and 600 seconds.")
        if not _slots.acquire(timeout=QUEUE_SECONDS):
            raise RuntimeError(f"The lab server is busy ({MAX_PARALLEL} Python runs already going). Try again in a few minutes.")
        try:
            return self._execute(request)
        finally:
            _slots.release()

    def _execute(self, request: ExecutionRequest) -> ExecutionResult:
        with tempfile.TemporaryDirectory(prefix="lab-agent-run-") as short_temp:
            # resolve() expands Windows 8.3 names (ADMABE~1.A): the guard compares long paths.
            workdir = Path(short_temp).resolve()
            temp = str(workdir)
            if self.low_integrity:
                _label_low_integrity(workdir)  # before writing, so the files inherit it
            (workdir / "bootstrap.py").write_text(_BOOTSTRAP, encoding="utf-8")
            (workdir / "main.py").write_text(request.code, encoding="utf-8")
            system_root = os.getenv("SystemRoot", r"C:\Windows")
            env = {
                # Only what Python needs: no API key or token of the app reaches the code.
                "SystemRoot": system_root, "WINDIR": system_root,
                "PATH": os.pathsep.join([str(Path(self.python).parent), str(Path(system_root) / "System32")]),
                "TEMP": temp, "TMP": temp, "HOME": temp, "USERPROFILE": temp,
                "APPDATA": temp, "LOCALAPPDATA": temp, "MPLCONFIGDIR": temp, "MPLBACKEND": "Agg",
                "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                "LAB_AGENT_GUARD": json.dumps({
                    "protected_dirs": [str(p) for p in self.protected_dirs],
                    "protected_names": list(PROTECTED_NAMES),
                    "low_integrity": self.low_integrity,
                }),
            }
            process = subprocess.Popen(
                [self.python, "-I", "-X", "utf8", str(workdir / "bootstrap.py"), temp, str(workdir / "main.py")],
                cwd=temp, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
            )
            job = _limit_memory(process, self.memory_limit_bytes)
            try:
                stdout, stderr = process.communicate(timeout=request.timeout_seconds)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
                return ExecutionResult(124, stdout or "", (stderr or "") + "\nExecution timed out.")
            finally:
                _close_job(job)
        if job and process.returncode != 0 and "MemoryError" not in (stderr or "") and process.returncode in (-1073741801, 3221225495):
            stderr = (stderr or "") + f"\nStopped: the run exceeded its {self.memory_limit_bytes // 1024 ** 3} GB memory limit."
        return ExecutionResult(process.returncode, stdout, stderr)
