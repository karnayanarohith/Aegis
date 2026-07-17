"""
aegis/graph/daily_agent.py

The Daily Assistant agent node — rewritten for full natural language execution.

Flow for every input:
    1. LLM decides: does this need a shell command or just a text answer?
    2. If command needed: LLM writes the command(s)
    3. Commands execute on local Ubuntu
    4. LLM reads the output and explains it in plain English
    5. Response returned to user

No keyword matching. No intent buckets.
The LLM handles all routing decisions naturally.
"""

from __future__ import annotations

import os
import re
import json
import subprocess
import platform
import logging
import requests
from typing import Any, Optional

from .state import AegisState, SystemContext, add_message

logger = logging.getLogger("aegis.daily")

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_MODEL_NAME = os.getenv(
    "AEGIS_MODEL", "huihui_ai/qwen2.5-coder-abliterate:7b"
).replace("ollama/", "")

_DESTRUCTIVE_PATTERNS = [
    r"\brm\s+-rf\s+/\b",
    r"\brm\s+-rf\s+~\b",
    r"\bmkfs\b",
    r"\bdd\s+if=.*of=/dev/",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bpoweroff\b",
    r":\(\)\{.*\|.*&\};:",
    r"\bchmod\s+-R\s+777\s+/\b",
    r"\bchown\s+-R.*\s+/\b",
]

_MAX_OUTPUT = 10_000


def _is_destructive(command: str) -> bool:
    return any(re.search(p, command, re.I) for p in _DESTRUCTIVE_PATTERNS)


def _truncate(text: str) -> str:
    if len(text) <= _MAX_OUTPUT:
        return text
    return text[:_MAX_OUTPUT] + f"\n... [{len(text) - _MAX_OUTPUT} chars truncated]"


def _get_system_context() -> SystemContext:
    return SystemContext(
        username=os.getenv("USER", "unknown"),
        hostname=platform.node(),
        cwd=os.getcwd(),
        platform=f"{platform.system()} {platform.release()}",
    )


def _execute(command: str, timeout: int = 30) -> dict[str, Any]:
    if _is_destructive(command):
        return {
            "command": command,
            "stdout": "",
            "stderr": "BLOCKED: Potentially destructive command detected.",
            "exit_code": -1,
            "success": False,
        }
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.getcwd(),
        )
        return {
            "command": command,
            "stdout": _truncate(result.stdout),
            "stderr": _truncate(result.stderr),
            "exit_code": result.returncode,
            "success": result.returncode == 0,
        }
    except subprocess.TimeoutExpired:
        return {
            "command": command,
            "stdout": "",
            "stderr": f"Timed out after {timeout}s",
            "exit_code": -1,
            "success": False,
        }
    except Exception as e:
        return {
            "command": command,
            "stdout": "",
            "stderr": str(e),
            "exit_code": -1,
            "success": False,
        }


def _llm(messages: list[dict], max_tokens: int = 1024, temperature: float = 0.2) -> str:
    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": _MODEL_NAME,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            },
            timeout=180,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return f"(LLM unavailable: {e})"


_DECIDE_SYSTEM = """You are the decision layer of Aegis, a local AI agent on Ubuntu.

Your only job: decide if the user's request needs a shell command to be run, or if it can be answered directly from knowledge.

Respond ONLY with valid JSON — no explanation, no markdown:
{"needs_command": true or false, "reason": "one short sentence"}

needs_command = true when:
- User asks about their system state (files, processes, disk, RAM, network)
- User wants to create, move, delete, or find files
- User wants to install something, run something, or automate something
- User asks "what's in X", "show me X", "list X", "check X" about their machine

needs_command = false when:
- User asks a general knowledge question
- User wants text written, explained, or summarised
- User is having a conversation"""


def _decide_needs_command(user_input: str, conversation_history: list[dict]) -> bool:
    recent = conversation_history[-4:] if conversation_history else []
    messages = [{"role": "system", "content": _DECIDE_SYSTEM}]
    messages.extend(recent)
    messages.append({"role": "user", "content": user_input})

    raw = _llm(messages, max_tokens=100, temperature=0.0)
    raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

    try:
        parsed = json.loads(raw)
        return bool(parsed.get("needs_command", False))
    except (json.JSONDecodeError, KeyError):
        lowered = user_input.lower()
        command_words = [
            "list", "show", "find", "search", "create", "delete", "move",
            "copy", "run", "install", "check", "what files", "how much",
            "disk", "memory", "cpu", "ram", "process", "service", "network",
        ]
        return any(w in lowered for w in command_words)


def _generate_commands(
    user_input: str,
    system_ctx: SystemContext,
    conversation_history: list[dict],
) -> list[str]:
    system_prompt = f"""You are Aegis, a local AI agent running on Ubuntu.
Current user: {system_ctx.get('username')}
Current directory: {system_ctx.get('cwd')}
OS: {system_ctx.get('platform')}

Write ONLY the bash command(s) needed inside a ```bash code block.
One command per line. No explanation — just the code block.
Use safe, non-destructive commands."""

    recent = conversation_history[-4:] if conversation_history else []
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(recent)
    messages.append({"role": "user", "content": user_input})

    raw = _llm(messages, max_tokens=300, temperature=0.1)

    code_match = re.search(r'```(?:bash|shell|sh)?\n(.*?)```', raw, re.DOTALL)
    if not code_match:
        lines = [line.strip() for line in raw.strip().split('\n')
                 if line.strip() and not line.startswith('#')]
        return lines[:5]

    code = code_match.group(1).strip()
    commands = [
        line.strip()
        for line in code.split('\n')
        if line.strip() and not line.startswith('#')
    ]
    return commands[:5]


def _explain_output(
    user_input: str,
    commands_and_results: list[dict],
    conversation_history: list[dict],
) -> str:
    execution_summary = []
    for r in commands_and_results:
        entry = f"Command: {r['command']}\n"
        if r["success"] and r["stdout"].strip():
            entry += f"Output:\n{r['stdout'].strip()}"
        elif not r["success"]:
            entry += f"Error: {r['stderr'].strip()}"
        else:
            entry += "Output: (completed successfully, no output)"
        execution_summary.append(entry)

    summary_text = "\n\n".join(execution_summary)

    system_prompt = """You are Aegis, a local AI assistant.
You just ran shell commands on the user's Ubuntu machine and got results.
Explain the output clearly and directly. Highlight anything important.
If there was an error, explain what went wrong and suggest a fix.
Be concise — no filler."""

    recent = conversation_history[-4:] if conversation_history else []
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(recent)
    messages.append({
        "role": "user",
        "content": f"I asked: {user_input!r}\n\nExecution results:\n{summary_text}"
    })

    return _llm(messages, max_tokens=600, temperature=0.2)


def _direct_answer(
    user_input: str,
    system_ctx: SystemContext,
    conversation_history: list[dict],
) -> str:
    system_prompt = f"""You are Aegis, a helpful local AI assistant running on Ubuntu.
User: {system_ctx.get('username')}@{system_ctx.get('hostname')}
OS: {system_ctx.get('platform')}

You also have cybersecurity capabilities:
  Blue Team: deepfake forensics, file recovery, firewall inspection
  Red Team: port scanning, OSINT, vulnerability analysis (via Kali SSH)

Answer accurately and concisely. No filler."""

    recent = conversation_history[-6:] if conversation_history else []
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(recent)
    messages.append({"role": "user", "content": user_input})

    return _llm(messages, max_tokens=1200, temperature=0.3)


def daily_agent_node(state: AegisState) -> AegisState:
    """
    LangGraph node. Full natural language to execution flow.

    1. LLM decides if command needed
    2. If yes: generate commands -> execute -> explain output
    3. If no: answer directly
    """
    user_input = state.get("user_input", "")
    conversation_history = state.get("messages", [])
    system_ctx = _get_system_context()

    updated_state = dict(state)
    updated_state["system_context"] = system_ctx

    needs_command = _decide_needs_command(user_input, conversation_history)

    if needs_command:
        commands = _generate_commands(user_input, system_ctx, conversation_history)

        if not commands:
            response = _direct_answer(user_input, system_ctx, conversation_history)
            updated_state["response"] = response
            return add_message(updated_state, "assistant", response)

        results = []
        artifacts = []

        for cmd in commands:
            result = _execute(cmd)
            results.append(result)
            file_match = re.search(r'>\s*([^\s|&;]+)', cmd)
            if file_match and result["success"]:
                artifacts.append(file_match.group(1))

        if results:
            last = results[-1]
            updated_state["system_context"] = {
                **system_ctx,
                "last_command": last.get("command", ""),
                "last_output": last.get("stdout", "")[:500],
                "last_exit_code": last.get("exit_code", 0),
            }

        if artifacts:
            current = updated_state.get("artifacts", [])
            updated_state["artifacts"] = current + artifacts

        response = _explain_output(user_input, results, conversation_history)

        output_blocks = []
        for r in results:
            if r["stdout"].strip():
                output_blocks.append(f"```\n$ {r['command']}\n{r['stdout'].strip()}\n```")
            elif not r["success"] and r["stderr"].strip():
                output_blocks.append(f"```\n$ {r['command']}\n[error] {r['stderr'].strip()}\n```")

        if output_blocks:
            response = response + "\n\n" + "\n".join(output_blocks)

    else:
        response = _direct_answer(user_input, system_ctx, conversation_history)

    updated_state["response"] = response
    updated_state["task_complete"] = True

    return add_message(updated_state, "assistant", response)


def clarify_node(state: AegisState) -> AegisState:
    """Called when router could not determine intent."""
    user_input = state.get("user_input", "")
    conversation_history = state.get("messages", [])

    messages = [
        {
            "role": "system",
            "content": (
                "You are Aegis. You weren't sure what the user wants. "
                "Ask ONE clear question to clarify. "
                "Mention your three modes: daily tasks, Blue Team security, Red Team offensive. "
                "Keep it to 2 sentences max."
            ),
        }
    ]
    messages.extend(conversation_history[-4:])
    messages.append({"role": "user", "content": user_input})

    response = _llm(messages, max_tokens=150)

    updated_state = dict(state)
    updated_state["response"] = response
    return add_message(updated_state, "assistant", response)
