"""Time-limited Python subprocess sandbox. Hosts must still use containers or VMs for untrusted multi-tenant code."""

import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    error: str | None
    timed_out: bool
    elapsed_ms: float


def _limits(seconds, memory_mb):
    import resource

    limits = dict(
        CPU=math.ceil(seconds),
        AS=memory_mb << 20,
        DATA=memory_mb << 20,
        FSIZE=0,
        CORE=0,
        NOFILE=32,
        NPROC=0,
    )
    for name, cap in limits.items():
        kind = getattr(resource, "RLIMIT_" + name, None)
        if kind is not None:
            with suppress(OSError, ValueError):
                _, hard = resource.getrlimit(kind)
                limit = cap if hard == resource.RLIM_INFINITY else min(hard, cap)
                resource.setrlimit(kind, (limit, limit))


def _worker():
    """Install limits only in the isolated worker; compile tests separately so answer comments or strings cannot swallow them."""
    import ast
    import builtins
    import importlib

    code, tests, seconds, memory = json.load(sys.stdin)
    _limits(seconds, memory)
    allowed = set(
        [
            "math",
            "cmath",
            "decimal",
            "fractions",
            "statistics",
            "random",
            "itertools",
            "functools",
            "operator",
            "collections",
            "collections.abc",
            "heapq",
            "bisect",
            "array",
            "string",
            "re",
            "typing",
            "copy",
            "dataclasses",
            "datetime",
            "calendar",
            "time",
            "enum",
            "numbers",
            "pprint",
            "json",
            "hashlib",
            "__future__",
        ]
    )
    programs = []
    for source, name in ((code, "<answer>"), (tests, "<tests>")):
        tree = ast.parse(source, filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                raise PermissionError("Access to private attributes is forbidden")
            if isinstance(node, ast.ImportFrom) and any(a.name.startswith("_") for a in node.names):
                raise PermissionError("Importing private attributes is forbidden")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = (
                    [node.module]
                    if isinstance(node, ast.ImportFrom)
                    else [a.name for a in node.names]
                )
                for module in modules:
                    if module not in allowed:
                        raise PermissionError(f"Importing {module} is forbidden")
                    importlib.import_module(module)
        programs.append(compile(tree, name, "exec"))

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in allowed:
            raise PermissionError("Importing this module is forbidden")
        return builtins.__import__(name, globals, locals, fromlist)

    def guard(event, args):
        if event.startswith(
            ("os.", "socket.", "subprocess.", "ctypes.", "sys.", "resource.", "shutil.")
        ) or event in ("open", "compile", "import"):
            raise PermissionError(f"Operation {event} is forbidden")
        if event == "exec" and args[0] not in programs:
            raise PermissionError("Dynamic code execution is forbidden")

    blocked = [
        "open",
        "input",
        "exec",
        "eval",
        "compile",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "help",
        "exit",
        "quit",
        "memoryview",
        "__loader__",
        "__spec__",
    ]
    safe = {k: v for k, v in vars(builtins).items() if k not in blocked}
    safe["__import__"] = safe_import
    namespace = {"__builtins__": safe, "__name__": "__main__"}
    sys.addaudithook(guard)
    for program in programs:
        exec(program, namespace)


def _mac_rss(pid):
    """Darwin may ignore RLIMIT_AS; read child resident bytes directly via proc_taskinfo."""
    import ctypes

    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    info = (ctypes.c_uint64 * 12)()
    if lib.proc_pidinfo(pid, 4, 0, info, ctypes.sizeof(info)) > 0:
        return info[1]
    return 0


def _capture(process, deadline, limit, memory_mb):
    """Continuously drain both pipes while retaining a bounded prefix so output floods still obey wall-clock limits."""
    buffers = [bytearray(), bytearray()]
    error = None
    monitor = sys.platform == "darwin"
    with selectors.DefaultSelector() as selector:
        for stream, buffer in zip((process.stdout, process.stderr), buffers, strict=True):
            selector.register(stream, selectors.EVENT_READ, buffer)
        try:
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    error = "timeout"
                    break
                if monitor and _mac_rss(process.pid) > memory_mb << 20:
                    error = "memory_limit"
                    break
                for key, _ in selector.select(min(0.01, remaining) if monitor else remaining):
                    data = os.read(key.fd, 65536)
                    if data:
                        key.data.extend(data[: 4 * limit - len(key.data)])
                    else:
                        selector.unregister(key.fileobj)
            if not error:
                process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            error = "timeout"
        finally:
            if process.poll() is None or error:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    stdout, stderr = (b.decode("utf-8", errors="replace")[:limit] for b in buffers)
    if process.returncode == -signal.SIGXCPU:
        error = "timeout"
    if not error and process.returncode:
        error = stderr.strip().splitlines()[-1] if stderr.strip() else f"exit {process.returncode}"
    return stdout, stderr, error


@dataclass(frozen=True)
class PythonSandbox:
    timeout_s: float = 3.0
    memory_mb: int = 256
    max_output_chars: int = 4096

    def __post_init__(self):
        if (
            not math.isfinite(self.timeout_s)
            or min(self.timeout_s, self.memory_mb, self.max_output_chars) <= 0
        ):
            raise ValueError("timeout_s, memory_mb, and max_output_chars must be positive")

    def run(self, code: str, *, test_code: str = "") -> SandboxResult:
        start = time.monotonic()
        command = [sys.executable, "-I", "-S", "-B", "-u", str(Path(__file__).resolve())]
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as source:
            source.write(json.dumps([code, test_code, self.timeout_s, self.memory_mb]).encode())
            source.seek(0)
            with subprocess.Popen(
                command,
                stdin=source,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=directory,
                env={"LC_ALL": "C"},
                start_new_session=True,
            ) as process:
                out, err, error = _capture(
                    process, start + self.timeout_s, self.max_output_chars, self.memory_mb
                )
        return SandboxResult(
            error is None, out, err, error, error == "timeout", (time.monotonic() - start) * 1000
        )


def extract_tool_call(text: str) -> str | None:
    """Extract the last complete Python tool call, supporting both raw code and JSON payloads."""
    calls = re.findall(r"<\|tool_call\|>(.*?)</tool_call>", text, re.S)
    if not calls:
        return None
    body = calls[-1].strip()
    if body.startswith("{"):
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return None
        if payload.get("name") != "python" or not isinstance(payload.get("code"), str):
            return None
        body = payload["code"].strip()
    fence = re.fullmatch(r"```(?:python|py)?\s*(.*?)\s*```", body, re.S | re.I)
    return (fence[1] if fence else body) or None


def format_tool_response(result: SandboxResult) -> str:
    body = result.stdout
    if not result.ok:
        body += ("\n" if body else "") + (
            result.error if result.timed_out else result.stderr or result.error
        )
    # Forged closing tags in tool output must not prematurely re-enable assistant supervision.
    body = re.sub(r"<(?=\||/(?:think|tool_call|tool_response)>)", "&lt;", body)
    return f"<|tool_response|>{body}</tool_response>"


if __name__ == "__main__":
    try:
        _worker()
    except BaseException as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
