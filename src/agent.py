"""Agent loop: an LLM (served by Ollama) answers a probability question, optionally by
writing programs and running them through a solver tool.

Methods
  direct         -- no tools; reason and answer
  pluck          -- Pluck skill (skills/pluck/SKILL.md) + run_pluck tool
  problog        -- ProbLog skill (skills/problog/SKILL.md) + run_problog tool
  pluck_noskill  -- run_pluck tool with only a one-paragraph description (ablation)
"""
from __future__ import annotations

import os
import re
import time

import requests

from solvers import RUNNERS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

ANSWER_RE = re.compile(r"ANSWER:\s*\**\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(%?)")
CODE_RE = re.compile(r"```(?:[a-zA-Z]*)\n(.*?)```", re.S)

BASE = ("You are an expert at probabilistic reasoning. You will be given a description of a random process "
        "and a question asking for a probability. Your final message must end with a line of the form "
        "`ANSWER: <probability>` where <probability> is a decimal number between 0 and 1.")

DIRECT = BASE + " Work out the exact probability step by step, then give the final answer."

NOSKILL_PLUCK = (BASE + " You have a tool, run_pluck, that runs programs in Pluck, a probabilistic programming "
                 "language with Python-like syntax that computes exact probabilities. Write a program whose final "
                 "query is named `answer`, run it, and report the probability it computes.")

TOOL_HINT = {"pluck": "Use the Pluck skill below. Write a Pluck program, run it with the run_pluck tool, "
                      "fix any errors, and report the probability it computes.",
             "problog": "Use the ProbLog skill below. Write a ProbLog program, run it with the run_problog tool, "
                        "fix any errors, and report the probability it computes."}


def skill_text(lang: str) -> str:
    with open(os.path.join(ROOT, "skills", lang, "SKILL.md")) as f:
        return f.read()


def tool_spec(lang: str) -> dict:
    name = f"run_{lang}"
    desc = {"pluck": "Run a complete Pluck program and return the results of its queries (or an error message).",
            "problog": "Run a complete ProbLog program and return the probabilities of its queries (or an error message)."}[lang]
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": f"The full {lang} program text."}},
            "required": ["code"]}}}


def system_prompt(method: str) -> tuple[str, str | None]:
    """Returns (system prompt, solver language or None)."""
    if method == "direct":
        return DIRECT, None
    if method == "pluck_noskill":
        return NOSKILL_PLUCK, "pluck"
    if method in ("pluck", "problog"):
        return BASE + " " + TOOL_HINT[method] + "\n\n" + skill_text(method), method
    if method == "problog_v2":  # ProbLog skill with the CPT rule clarified (see README.md)
        return BASE + " " + TOOL_HINT["problog"] + "\n\n" + skill_text("problog_v2"), "problog"
    raise ValueError(method)


def chat(model: str, messages: list, tools: list | None, think, options: dict, timeout: float = 1800) -> dict:
    body = {"model": model, "messages": messages, "stream": False, "think": think,
            "options": options, "keep_alive": "30m"}
    if tools:
        body["tools"] = tools
    # Retry transient errors once. A repeated HTTP 500 is usually Ollama failing to parse the
    # model's tool-call markup (deterministic for a fixed seed), so it is raised as
    # ToolParseError and handled by the caller (see solve()).
    for attempt in range(3):
        try:
            r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else 0
            if code < 500:
                raise
            if attempt >= 1:
                raise ToolParseError(str(e)) if tools else e
            time.sleep(5)
        except requests.ConnectionError:
            if attempt == 2:
                raise
            time.sleep(30)


class ToolParseError(RuntimeError):
    """Ollama returned HTTP 500 for a request with tools (tool-call markup it could not parse)."""


def parse_answer(text: str) -> float | None:
    m = None
    for m in ANSWER_RE.finditer(text or ""):
        pass
    if not m:
        return None
    v = float(m.group(1))
    if m.group(2) == "%" or v > 1.0 and v <= 100.0:
        v /= 100.0
    return v


def solve(question: str, model: str, method: str, *, think=True, max_tool_calls: int = 6,
          max_turns: int = 9, solver_timeout: float = 30.0, options: dict | None = None) -> dict:
    """Run one episode. Returns a record with the answer and full trace/metrics."""
    sys_prompt, lang = system_prompt(method)
    if lang is None:
        max_turns = 2  # direct: one long reasoning turn, plus one nudge to state the answer
    tools = [tool_spec(lang)] if lang else None
    runner = RUNNERS[lang] if lang else None
    opts = {"num_ctx": 32768, "num_predict": int(os.environ.get("NUM_PREDICT", "8192")), "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 0}
    opts.update(options or {})
    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": question}]

    rec = {"method": method, "model": model, "turns": [], "tool_calls": 0, "tool_errors": 0,
           "solver_secs": 0.0, "llm_secs": 0.0, "prompt_tokens": 0, "output_tokens": 0,
           "answer": None, "answer_source": None, "last_tool_value": None, "error": None,
           "first_tool_ok": None, "solver_timeouts": 0}
    t0 = time.time()
    try:
        for turn in range(max_turns):
            t_call = time.time()
            # After a length cut-off, ask for the answer with thinking off so the model must commit.
            nudge = rec["turns"] and rec["turns"][-1]["done_reason"] == "length"
            try:
                resp = chat(model, messages, tools, False if nudge else think, opts)
            except ToolParseError:
                # Same fallback for every language: switch to fenced code blocks, which the
                # harness runs (see the fenced-code path below), and vary the seed.
                rec["tool_parse_fallbacks"] = rec.get("tool_parse_fallbacks", 0) + 1
                tools = None
                opts = {**opts, "seed": opts.get("seed", 0) + 1}
                messages.append({"role": "user", "content": (
                    f"(The system could not read your last tool call. Do not call the tool. Instead write "
                    f"the complete {lang} program in a single fenced code block; it will be run for you "
                    f"and you will see its output.)")})
                resp = chat(model, messages, None, False if nudge else think, opts)
            msg = resp["message"]
            rec["llm_secs"] += time.time() - t_call  # includes queueing / model load
            rec["ollama_secs"] = rec.get("ollama_secs", 0.0) + resp.get("total_duration", 0) / 1e9
            rec["prompt_tokens"] += resp.get("prompt_eval_count", 0)
            rec["output_tokens"] += resp.get("eval_count", 0)
            content, thinking = msg.get("content", "") or "", msg.get("thinking", "") or ""
            calls = msg.get("tool_calls") or []
            trace = {"content": content, "thinking_chars": len(thinking), "thinking": thinking[-4000:],
                     "eval_count": resp.get("eval_count", 0), "done_reason": resp.get("done_reason"),
                     "tool_calls": []}
            rec["turns"].append(trace)
            assistant = {"role": "assistant", "content": content}
            if calls:
                assistant["tool_calls"] = calls
            messages.append(assistant)

            # Fallback: model wrote a fenced program instead of calling the tool.
            fenced = False
            if lang and not calls and parse_answer(content) is None:
                blocks = CODE_RE.findall(content)
                if blocks and rec["tool_calls"] < max_tool_calls:
                    calls = [{"function": {"name": f"run_{lang}", "arguments": {"code": blocks[-1]}}}]
                    fenced = True

            if calls and lang:
                for call in calls:
                    if rec["tool_calls"] >= max_tool_calls:
                        out = "Tool budget exhausted. Give your final answer now as `ANSWER: <probability>`."
                        res = None
                    else:
                        args = call.get("function", {}).get("arguments", {}) or {}
                        code = args.get("code", "") if isinstance(args, dict) else str(args)
                        res = runner(code, timeout=solver_timeout)
                        rec["tool_calls"] += 1
                        rec["solver_secs"] += res.secs
                        rec["solver_timeouts"] += int(res.timeout)
                        if rec["first_tool_ok"] is None:
                            rec["first_tool_ok"] = res.ok
                        if res.ok:
                            rec["last_tool_value"] = res.value
                        else:
                            rec["tool_errors"] += 1
                        out = res.feedback
                        if res.timeout:
                            out += ("\nHint: the program is too expensive as written. See the Performance section "
                                    "of the skill and restructure it before trying again.") if method in ("pluck", "problog", "problog_v2") \
                                else "\nHint: the program is too expensive as written; restructure it."
                        trace["tool_calls"].append({"code": code, "ok": res.ok, "value": res.value,
                                                    "feedback": res.feedback, "secs": res.secs, "fenced": fenced})
                    if fenced:
                        messages.append({"role": "user", "content": f"Output of run_{lang}:\n{out}"})
                    else:
                        messages.append({"role": "tool", "content": out, "tool_name": f"run_{lang}"})
                continue

            ans = parse_answer(content)
            if ans is not None:
                rec["answer"], rec["answer_source"] = ans, "stated"
                break
            if resp.get("done_reason") == "length":
                messages.append({"role": "user", "content": "You ran out of space. Give your final answer now as `ANSWER: <probability>`."})
            else:
                messages.append({"role": "user", "content": "Please finish with a line `ANSWER: <probability>`."})
    except Exception as e:  # network errors, model crash, etc.
        rec["error"] = f"{type(e).__name__}: {e}"
    if rec["answer"] is None and rec["last_tool_value"] is not None:
        rec["answer"], rec["answer_source"] = rec["last_tool_value"], "last_tool"
    rec["wall_secs"] = time.time() - t0
    return rec
