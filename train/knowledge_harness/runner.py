"""Pluggable answer-verification runner (stage 3 attestation + stage 4 emit).

An emitted row's `assistant` answer is only admitted if it *executes cleanly*
in a real Qiskit interpreter. That check must not be hard-wired to one host, so
this module offers several `Runner` backends behind one interface:

    LocalRunner        run `python code.py` in a subprocess on the current host
    ShellTemplateRunner execute via a configurable shell command template
                        (e.g. `ssh $HOST python3 -` or huanxin `run_shell`)
    HttpExecRunner     POST {"command": ...} to an exec daemon (box.py / Huanxin
                        ASI*/localbox style); endpoint+port from config

Selection is by config string, so a future environment is one line of config,
not a code change:

    local
    shell:ssh $BOX python3 -
    http:http://127.0.0.1:20654

A runner only needs `run_python(source: str) -> (ok: bool, detail: str)`.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass


class Runner:
    def run_python(self, source: str, timeout_s: int = 90) -> tuple[bool, str]:
        raise NotImplementedError


@dataclass
class LocalRunner(Runner):
    python: str = sys.executable
    extra_env: dict | None = None

    def run_python(self, source: str, timeout_s: int = 90) -> tuple[bool, str]:
        env = dict(os.environ)
        if self.extra_env:
            env.update(self.extra_env)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(source)
            path = f.name
        try:
            p = subprocess.run([self.python, path], capture_output=True,
                               text=True, timeout=timeout_s, env=env)
            if p.returncode == 0:
                return True, ""
            tail = (p.stderr or p.stdout or "").strip().splitlines()
            return False, (tail[-1][:240] if tail else "<no output>")
        except subprocess.TimeoutExpired:
            return False, "EXEC_TIMEOUT"
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass


@dataclass
class ShellTemplateRunner(Runner):
    """Feed the program on stdin to a command template.

    `template` is a shell command run with `/bin/sh -c`; the python source is
    written to a temp file whose path is appended as the final arg, so the
    template should end with something that reads it (e.g. `python3`).
    """
    template: str
    timeout_s: int = 120

    def run_python(self, source: str, timeout_s: int = 90) -> tuple[bool, str]:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(source)
            path = f.name
        try:
            cmd = f"{self.template} {shlex.quote(path)}"
            p = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True,
                               text=True, timeout=timeout_s or self.timeout_s)
            if p.returncode == 0:
                return True, ""
            tail = (p.stderr or p.stdout or "").strip().splitlines()
            return False, (tail[-1][:240] if tail else "<no output>")
        except subprocess.TimeoutExpired:
            return False, "EXEC_TIMEOUT"
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass


@dataclass
class HttpExecRunner(Runner):
    """POST {"command": ...} to an exec daemon; expects {"output": ...}."""
    base: str
    timeout_s: int = 180

    def run_python(self, source: str, timeout_s: int = 90) -> tuple[bool, str]:
        # wrap source in a heredoc so no shell quoting of the body is needed
        command = "python3 - <<'__KH_PROGRAM__'\n" + source + "\n__KH_PROGRAM__"
        body = json.dumps({"command": command}).encode()
        req = urllib.request.Request(
            self.base.rstrip("/") + "/exec", data=body,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as r:
                d = json.load(r)
        except Exception as e:  # network/unreachable -> verification FAIL (fail-closed)
            return False, f"RUNNER_UNREACHABLE: {type(e).__name__}: {e}"
        status = d.get("commandStatus") or d.get("exitCode") or d.get("returncode")
        ok = (status in (0, "0", None)) and not d.get("error")
        out = d.get("output", "")
        return ok, ("" if ok else out.strip()[-240:])


def build_runner(spec: str | None) -> Runner:
    """Build a runner from a config string (see module docstring)."""
    spec = (spec or "local").strip()
    if spec == "local":
        return LocalRunner()
    if spec.startswith("shell:"):
        return ShellTemplateRunner(template=spec[len("shell:"):])
    if spec.startswith("http:"):
        return HttpExecRunner(base=spec[len("http:"):])
    raise SystemExit(f"unknown runner spec: {spec!r} "
                     f"(use local | shell:<cmd> | http:<url>)")
