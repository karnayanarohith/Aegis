"""
aegis/graph/router.py

The router node — first node in the graph after the firewall gate.
Reads user_input, makes one LLM call, sets mode + confidence + reasoning.

Routing logic:
    daily      — general assistant, file ops, system tasks, "help me with X"
    blue_team  — forensics, file recovery, anomaly detection, log analysis,
                 "analyse this image", "recover files from", "check this alert"
    red_team   — offensive recon, scanning, exploitation, "scan", "enumerate",
                 "find vulnerabilities", "test this target"
    unknown    — fallback, router asks for clarification

The router uses a structured prompt that forces the LLM to output JSON.
It never routes to red_team without an explicit offensive keyword.
"""

from __future__ import annotations

import json
import re
import os
import requests
from typing import Any

from .state import AegisState, Mode


# ── Ollama config ─────────────────────────────────────────────────────────────

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("AEGIS_MODEL", "ollama/huihui_ai/qwen2.5-coder-abliterate:7b")
# Strip the "ollama/" prefix for the raw Ollama API
_MODEL_NAME = OLLAMA_MODEL.replace("ollama/", "")


# ── Routing keywords (fast path before LLM) ──────────────────────────────────

_RED_TEAM_KEYWORDS = [
    "nmap", "scan", "enumerate", "gobuster", "ffuf", "nikto", "sqlmap",
    "metasploit", "exploit", "payload", "reverse shell", "bind shell",
    "theHarvester", "recon", "osint", "subdomain", "brute force",
    "brute-force", "password crack", "hashcat", "john", "vulnerability",
    "vuln", "penetration", "pentest", "pen test", "red team",
    "attack", "target", "port scan", "service scan", "cve",
    "shodan", "censys", "whois", "dns enum", "zone transfer",
]

_BLUE_TEAM_KEYWORDS = [
    "forensic", "analyse image", "analyze image", "deepfake", "detect fake",
    "recover file", "file recovery", "deleted file", "carve", "disk image",
    "firewall", "alert", "anomaly", "log analysis", "incident", "malware",
    "suspicious", "ioc", "indicator", "hash check", "virustotal",
    "blue team", "defend", "monitor", "audit", "check this file",
    "is this real", "is this fake", "verify image", "image forensics",
]

_DAILY_KEYWORDS = [
    "list", "show", "open", "create", "delete", "move", "copy", "find",
    "search", "run", "execute", "install", "update", "download",
    "help me", "how do i", "what is", "explain", "write", "edit",
    "schedule", "remind", "set up", "configure", "check my", "what's my",
    "system", "cpu", "ram", "disk", "process", "service", "network",
]


def _keyword_route(user_input: str) -> Mode | None:
    """
    Fast-path routing using keyword matching.
    Returns a mode if confident, None if LLM should decide.
    """
    lowered = user_input.lower()

    # Red team keywords are explicit — any match routes to red_team
    for kw in _RED_TEAM_KEYWORDS:
        if kw in lowered:
            return "red_team"

    # Blue team keywords
    blue_hits = sum(1 for kw in _BLUE_TEAM_KEYWORDS if kw in lowered)
    if blue_hits >= 1:
        return "blue_team"

    # Daily — only if no ambiguity
    daily_hits = sum(1 for kw in _DAILY_KEYWORDS if kw in lowered)
    if daily_hits >= 1 and blue_hits == 0:
        return "daily"

    return None  # defer to LLM


# ── Router prompt ─────────────────────────────────────────────────────────────

_ROUTER_SYSTEM = """You are the routing component of Aegis, a cybersecurity AI agent.
Your only job is to classify the user's intent into exactly one of these modes:

  daily      - General assistant tasks: file management, system commands, automation,
               answering questions, writing, scheduling, anything not security-specific.

  blue_team  - Defensive security: analysing images for deepfakes, recovering deleted
               files, checking firewall alerts, log analysis, malware detection,
               incident response, anomaly detection.

  red_team   - Offensive security: port scanning, service enumeration, OSINT research,
               vulnerability scanning, exploitation assistance, recon operations.
               Only use this if the user is EXPLICITLY asking for offensive work.

  unknown    - The intent is completely unclear and you need more information.

Respond ONLY with valid JSON. No explanation, no markdown, no preamble.
Format:
{
  "mode": "daily" | "blue_team" | "red_team" | "unknown",
  "confidence": 0.0 to 1.0,
  "reasoning": "one sentence explaining why"
}"""


def _llm_route(user_input: str, conversation_history: list[dict]) -> dict[str, Any]:
    """
    Calls Ollama to classify intent.
    Returns parsed JSON dict with mode, confidence, reasoning.
    """
    # Build context from last 3 messages (don't send full history)
    context = ""
    if conversation_history:
        recent = conversation_history[-3:]
        context = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in recent
        )
        context = f"\nRecent conversation context:\n{context}\n"

    user_prompt = f"{context}Classify this user message:\n\"{user_input}\""

    payload = {
        "model": _MODEL_NAME,
        "messages": [
            {"role": "system", "content": _ROUTER_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,      # low temperature — we want deterministic routing
            "num_predict": 150,      # short response, just JSON
        },
    }

    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()["message"]["content"].strip()

        # Strip markdown code fences if the model wrapped it
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

        parsed = json.loads(raw)

        # Validate required fields
        mode = parsed.get("mode", "unknown")
        if mode not in ("daily", "blue_team", "red_team", "unknown"):
            mode = "unknown"

        return {
            "mode": mode,
            "confidence": float(parsed.get("confidence", 0.5)),
            "reasoning": parsed.get("reasoning", "LLM classification"),
        }

    except requests.exceptions.ConnectionError:
        # Ollama not running — fallback to daily
        return {
            "mode": "daily",
            "confidence": 0.3,
            "reasoning": "Ollama unreachable — defaulting to daily mode",
        }
    except (json.JSONDecodeError, KeyError, ValueError):
        # Bad LLM output — unknown
        return {
            "mode": "unknown",
            "confidence": 0.0,
            "reasoning": "Could not parse LLM routing response",
        }


# ── Router node ───────────────────────────────────────────────────────────────

def router_node(state: AegisState) -> AegisState:
    """
    LangGraph node. Reads user_input, sets mode + confidence + reasoning.

    Strategy:
    1. Try keyword fast-path first (< 1ms, no LLM call)
    2. If keywords are ambiguous, call LLM for classification
    3. If LLM fails, default to daily mode with low confidence

    Red team routing requires EITHER:
    - An explicit red team keyword in the input, OR
    - LLM confidence >= 0.8 for red_team classification
    This prevents accidental offensive routing.
    """
    # If mode is already forced (e.g. via CLI or user command), preserve it
    current_mode = state.get("mode", "unknown")
    if current_mode in ("daily", "blue_team", "red_team"):
        return state

    user_input = state.get("user_input", "").strip()

    if not user_input:
        return {
            **state,
            "mode": "unknown",
            "router_confidence": 0.0,
            "router_reasoning": "Empty input",
        }

    # ── Step 1: keyword fast-path ─────────────────────────────────────────────
    keyword_mode = _keyword_route(user_input)

    if keyword_mode is not None:
        # Keywords are confident enough for daily and blue_team
        # For red_team, keywords are always explicit so confidence is high
        confidence = 0.9 if keyword_mode != "unknown" else 0.0
        reasoning = f"Keyword match → {keyword_mode} mode"

        return {
            **state,
            "mode": keyword_mode,
            "router_confidence": confidence,
            "router_reasoning": reasoning,
        }

    # ── Step 2: LLM classification ────────────────────────────────────────────
    conversation_history = state.get("messages", [])
    llm_result = _llm_route(user_input, conversation_history)

    mode: Mode = llm_result["mode"]
    confidence: float = llm_result["confidence"]
    reasoning: str = llm_result["reasoning"]

    # ── Safety gate: red_team requires high confidence ────────────────────────
    # If LLM thinks it's red_team but confidence is low, downgrade to unknown
    # User must be explicit to trigger offensive mode
    if mode == "red_team" and confidence < 0.8:
        mode = "unknown"
        reasoning = (
            f"Red team intent detected (confidence {confidence:.0%}) "
            f"but below threshold. Original: {reasoning}"
        )
        confidence = 0.0

    return {
        **state,
        "mode": mode,
        "router_confidence": confidence,
        "router_reasoning": reasoning,
    }


# ── Conditional edge function ─────────────────────────────────────────────────

def route_to_mode(state: AegisState) -> str:
    """
    LangGraph conditional edge function.
    Called after router_node to decide which node to go to next.

    Returns the name of the next node as a string.
    These strings must match the node names registered in the graph.
    """
    # Firewall blocked — go straight to response, skip all agents
    if state.get("firewall_blocked", False):
        return "respond"

    mode = state.get("mode", "unknown")

    if mode == "daily":
        return "daily_agent"
    elif mode == "blue_team":
        return "blue_team_agent"
    elif mode == "red_team":
        return "red_team_agent"
    else:
        # unknown — ask for clarification
        return "clarify"
