"""Sandboxed runners for Pluck and ProbLog programs.

Each runner takes program text and returns a SolverResult with:
  ok        -- the program ran and produced a result
  value     -- the probability the program computes (float) or None
  feedback  -- the text shown to the LLM (result summary or error message)
  secs      -- wall-clock seconds spent in the solver
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, asdict

import glob
import resource
import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Memory caps (MiB). ProbLog's knowledge compilation can exhaust RAM and crash WSL, so every solver
# process gets a hard address-space limit (inherited by children such as dsharp).
PROBLOG_MEM_MB = int(os.environ.get("PROBLOG_MEM_MB", "4096"))
PLUCK_MEM_MB = int(os.environ.get("PLUCK_MEM_MB", "4096"))   # Pluck's own --memory-limit
PLUCK_AS_MB = int(os.environ.get("PLUCK_AS_MB", "8192"))     # hard backstop for the Pluck process

# Call the engine binary directly (the .venv/bin/pluck wrapper is a Python script, and killing it
# on timeout would leave the engine running).
PLUCK = (glob.glob(os.path.join(ROOT, ".venv", "lib", "python*", "site-packages", "pluck", "bin", "pluck"))
         or [os.path.join(ROOT, ".venv", "bin", "pluck")])[0]
PROBLOG = os.path.join(ROOT, ".venv", "bin", "problog")
MAX_FEEDBACK = 2000


@dataclass
class SolverResult:
    ok: bool
    value: float | None
    feedback: str
    secs: float
    timeout: bool = False

    def to_dict(self):
        return asdict(self)


def _limit(mb: int):
    def set_limit():
        resource.setrlimit(resource.RLIMIT_AS, (mb << 20, mb << 20))
    return set_limit


_OOM_MARKERS = ("MemoryError", "bad_alloc", "Cannot allocate memory", "memory limit", "out of memory")


def _is_oom(rc, text: str) -> bool:
    return any(m in text for m in _OOM_MARKERS) or rc in (-9, 137) and not text.strip()


def _run(cmd: list[str], timeout: float, mem_mb: int):
    """Run cmd in its own process group with an address-space limit; on timeout kill the whole
    group. Returns (returncode, stdout, stderr) or None on timeout."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True, preexec_fn=_limit(mem_mb))
    try:
        out, err = p.communicate(timeout=timeout)
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return None


def _clip(s: str) -> str:
    s = s.strip()
    return s if len(s) <= MAX_FEEDBACK else s[:MAX_FEEDBACK] + "\n...[truncated]"


def _bool_prob(items: list[dict]) -> float | None:
    for g in items:
        if g["display"] == "True":
            return g["probability"]
    if items and all(g["display"] in ("True", "False") for g in items):
        return 0.0
    return None


def run_pluck(code: str, timeout: float = 30.0) -> SolverResult:
    """Run every query in a Pluck program. The value is taken from the query named
    `answer` (density query -> its probability; Boolean query -> P(True))."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "program.pk")
        with open(path, "w") as f:
            f.write(code)
        t = time.time()
        res = _run([PLUCK, "--json", "--time-limit", str(int(timeout)), "--memory-limit", str(PLUCK_MEM_MB), path],
                   timeout + 5, PLUCK_AS_MB)
        if res is None:
            return SolverResult(False, None, f"Error: the program ran for more than {timeout:.0f} seconds and was stopped.",
                                time.time() - t, timeout=True)
        secs = time.time() - t
    rc, stdout, stderr = res
    try:
        results = json.loads(stdout)
    except Exception:
        if rc != 0 and _is_oom(rc, stdout + stderr):
            return SolverResult(False, None, f"Error: the program exceeded the memory limit ({PLUCK_MEM_MB} MB) and was "
                                "stopped (exact inference is too expensive for this program as written).", secs, timeout=True)
        msg = (stderr or stdout or "unknown error").replace(path, "program.pk")
        return SolverResult(False, None, _clip("Error:\n" + msg), secs)

    lines, value, timed_out = [], None, False
    for res in results:
        name, kind = res.get("query"), res.get("kind", {})
        rk = kind.get("result_kind")
        if rk == "density":
            v = kind["value"]
            lines.append(f"{name}: probability = {v:.10g}")
            if name == "answer":
                value = v
        elif rk == "distribution":
            grouped = kind.get("grouped", [])
            shown = ", ".join(f"{g['display']}: {g['probability']:.10g}" for g in grouped[:12])
            more = f" ... ({len(grouped)} outcomes)" if len(grouped) > 12 else ""
            lines.append(f"{name}: distribution {{{shown}}}{more}")
            if name == "answer":
                value = _bool_prob(grouped)
        else:
            text = json.dumps(kind)
            if "limit" in text:
                timed_out = True
            lines.append(f"{name}: ERROR {kind.get('message') or text[:600]}")
    if stderr.strip():
        lines.append("stderr: " + stderr.strip()[:600])
    if value is None and not any(res.get("query") == "answer" for res in results):
        lines.append("Note: no query named `answer` was found; name the final query `answer`.")
    return SolverResult(value is not None, value, _clip("\n".join(lines)), secs, timeout=timed_out)


_PL_LINE = re.compile(r"^\s*(.+?):\s+([0-9.eE+-]+)\s*$")


def run_problog(code: str, timeout: float = 30.0) -> SolverResult:
    """Run a ProbLog program. The value is the probability of the query `answer`
    (or the only query, if there is exactly one)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "program.pl")
        with open(path, "w") as f:
            f.write(code)
        t = time.time()
        res = _run([PROBLOG, path], timeout, PROBLOG_MEM_MB)
        if res is None:
            return SolverResult(False, None, f"Error: the program ran for more than {timeout:.0f} seconds and was stopped.",
                                time.time() - t, timeout=True)
        secs = time.time() - t
    rc, stdout, stderr = res
    out = stdout.strip()
    err = "\n".join(l for l in stderr.splitlines() if "Warning" not in l and "warn" not in l).strip()
    if rc != 0 and _is_oom(rc, out + err):
        return SolverResult(False, None, f"Error: the program exceeded the memory limit ({PROBLOG_MEM_MB} MB) and was "
                            "stopped (exact inference is too expensive for this program as written).", secs, timeout=True)
    if rc == 0 and not out and not err:
        return SolverResult(False, None, "Error: ProbLog produced no results because the program contains no "
                            "`query(...)` statement. Define `answer` and add `query(answer).`", secs)
    if rc != 0 or not out:
        msg = (out + "\n" + err).strip().replace(path, "program.pl") or "unknown error"
        return SolverResult(False, None, _clip("Error:\n" + msg), secs)
    probs = {}
    for line in out.splitlines():
        m = _PL_LINE.match(line)
        if m:
            probs[m.group(1).strip()] = float(m.group(2))
    value = probs.get("answer")
    if value is None and len(probs) == 1:
        value = next(iter(probs.values()))
    fb = "\n".join(f"{k}: probability = {v:.10g}" for k, v in probs.items()) or out
    if value is None:
        fb += "\nNote: no query named `answer` was found; add `query(answer).`"
    return SolverResult(value is not None, value, _clip(fb), secs)


RUNNERS = {"pluck": run_pluck, "problog": run_problog}
