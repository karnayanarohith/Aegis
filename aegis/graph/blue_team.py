"""
aegis/graph/blue_team.py

The Blue Team agent node.
Handles all defensive security operations:
    - Deepfake / image forensics analysis
    - File recovery from raw disk
    - Prompt injection firewall inspection
    - Log analysis and anomaly detection (future)
    - Incident response coordination (future)

This node:
1. Reads user_input + state to understand what Blue Team operation is needed
2. Calls the appropriate tool(s)
3. Writes structured results back into state
4. Generates a human-readable response
5. Creates a Finding for ChromaDB memory storage
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import requests
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .state import (
    AegisState,
    Finding,
    ForensicsResult,
    RecoveryResult,
    FirewallResult,
    add_finding,
    add_message,
)


# ── Ollama config ─────────────────────────────────────────────────────────────

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("AEGIS_MODEL", "huihui_ai/qwen2.5-coder-abliterate:7b")
_MODEL_NAME = OLLAMA_MODEL.replace("ollama/", "")

# ── Module paths ──────────────────────────────────────────────────────────────

# Forensics module — adjust if your layout differs
_FORENSICS_DIR = Path(__file__).resolve().parents[1] / "modules" / "forensics"

# Aegis-guard firewall — installed as a package
_AEGIS_GUARD_AVAILABLE = False
try:
    from aegis_guard.engine import FirewallEngine
    _AEGIS_GUARD_AVAILABLE = True
except ImportError:
    pass

# File recovery binary
_RECOVERY_BINARY = Path(__file__).resolve().parents[3] / "FileRecovery" / "aegis-recover"


# ── Intent classification within Blue Team ────────────────────────────────────

_FORENSICS_HINTS = [
    "forensic", "deepfake", "fake", "real", "authentic", "manipulate",
    "analyse image", "analyze image", "check image", "verify image",
    "is this real", "is this fake", "image forensic",
]

_RECOVERY_HINTS = [
    "recover", "recovery", "deleted", "lost file", "carve", "disk",
    "partition", "raw device", "ext4", "file recovery",
]

_FIREWALL_HINTS = [
    "firewall", "check prompt", "inspect", "injection", "safe prompt",
    "is this safe", "scan prompt", "prompt injection",
]

_LOG_HINTS = [
    "log", "alert", "anomaly", "suspicious", "incident", "siem",
    "monitor", "detect", "intrusion",
]


def _classify_blue_intent(user_input: str) -> str:
    """
    Returns: 'forensics' | 'recovery' | 'firewall' | 'log_analysis' | 'general'
    """
    lowered = user_input.lower()

    if any(h in lowered for h in _FORENSICS_HINTS):
        return "forensics"
    if any(h in lowered for h in _RECOVERY_HINTS):
        return "recovery"
    if any(h in lowered for h in _FIREWALL_HINTS):
        return "firewall"
    if any(h in lowered for h in _LOG_HINTS):
        return "log_analysis"

    return "general"


# ── Tool: Forensics ───────────────────────────────────────────────────────────

def _run_forensics(image_path: str) -> ForensicsResult:
    """
    Calls the forensics module tool.py directly via Python import.
    Falls back to subprocess if import path isn't on sys.path.
    """
    # Add forensics dir to path if needed
    forensics_str = str(_FORENSICS_DIR)
    if forensics_str not in sys.path:
        sys.path.insert(0, forensics_str)

    try:
        from tool import forensics_tool  # type: ignore

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        raw = forensics_tool(image_bytes=image_bytes)

        return ForensicsResult(
            verdict=raw.get("verdict", "UNCERTAIN"),
            confidence=raw.get("confidence", 0.0),
            confidence_interval=raw.get("confidence_interval", [0.0, 1.0]),
            top_indicators=raw.get("top_indicators", []),
            ela_score=raw.get("techniques", {}).get("ela", {}).get("score", 0.0),
            fft_score=raw.get("techniques", {}).get("fft", {}).get("score", 0.0),
            noise_score=raw.get("techniques", {}).get("noise", {}).get("score", 0.0),
            compression_score=raw.get("techniques", {}).get("compression", {}).get("score", 0.0),
            metadata_flags=raw.get("metadata", {}).get("flags", []),
            adversarial_flag=raw.get("adversarial_flag", False),
            image_path=image_path,
        )

    except Exception as e:
        return ForensicsResult(
            verdict="UNCERTAIN",
            confidence=0.0,
            confidence_interval=[0.0, 1.0],
            top_indicators=[f"Forensics module error: {str(e)}"],
            image_path=image_path,
        )


# ── Tool: File Recovery ───────────────────────────────────────────────────────

def _run_recovery_scan(device: str) -> RecoveryResult:
    """
    Calls the aegis-recover binary with --scan.
    Parses the index.txt it generates.
    """
    if not _RECOVERY_BINARY.exists():
        return RecoveryResult(
            device=device,
            files_found=0,
            files_recovered=[],
            index_path="",
        )

    try:
        result = subprocess.run(
            ["sudo", str(_RECOVERY_BINARY), "--scan", device],
            capture_output=True,
            text=True,
            timeout=300,  # 5 min max for large disks
        )

        # Parse index.txt from working directory
        index_path = Path("recovered") / "index.txt"
        files = []

        if index_path.exists():
            with open(index_path) as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        files.append({
                            "id": int(parts[0]),
                            "type": parts[1],
                            "offset": parts[2],
                            "block": int(parts[3]),
                            "est_size": int(parts[4]),
                        })

        return RecoveryResult(
            device=device,
            files_found=len(files),
            files_recovered=files,
            index_path=str(index_path),
        )

    except subprocess.TimeoutExpired:
        return RecoveryResult(
            device=device,
            files_found=0,
            files_recovered=[],
            index_path="",
        )
    except Exception as e:
        return RecoveryResult(
            device=device,
            files_found=0,
            files_recovered=[],
            index_path=str(e),
        )


def _run_recovery_preview(device: str, file_id: int) -> str:
    """Calls aegis-recover --preview and returns raw output."""
    if not _RECOVERY_BINARY.exists():
        return "Recovery binary not found."
    try:
        result = subprocess.run(
            ["sudo", str(_RECOVERY_BINARY), "--preview", device, str(file_id)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.stdout or result.stderr
    except Exception as e:
        return str(e)


def _run_recovery_recover(device: str, file_id: int) -> str:
    """Calls aegis-recover --recover and returns status."""
    if not _RECOVERY_BINARY.exists():
        return "Recovery binary not found."
    try:
        result = subprocess.run(
            ["sudo", str(_RECOVERY_BINARY), "--recover", device, str(file_id)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return result.stdout or result.stderr
    except Exception as e:
        return str(e)


# ── Tool: Firewall inspection ─────────────────────────────────────────────────

def _run_firewall(text_to_inspect: str) -> FirewallResult:
    """
    Runs aegis-guard on a given text.
    Uses the Python API if available, falls back to subprocess CLI.
    """
    if _AEGIS_GUARD_AVAILABLE:
        try:
            fw = FirewallEngine()
            result = fw.inspect(text_to_inspect)
            return FirewallResult(
                action=result.action.lower(),
                score=result.score,
                audit_id=result.audit_id,
            )
        except Exception:
            pass

    # Fallback: CLI subprocess
    try:
        result = subprocess.run(
            ["aegis-guard", "inspect", text_to_inspect, "--json"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        data = json.loads(result.stdout)
        return FirewallResult(
            action=data.get("action", "allow").lower(),
            score=data.get("score", 0.0),
            audit_id=data.get("audit_id", ""),
        )
    except Exception as e:
        return FirewallResult(
            action="allow",
            score=0.0,
            audit_id="",
        )


# ── LLM reasoning ─────────────────────────────────────────────────────────────

def _llm_reason(
    user_input: str,
    tool_results: dict[str, Any],
    conversation_history: list[dict],
) -> str:
    """
    Calls the LLM to generate a human-readable response
    given the tool results. The LLM reasons about findings,
    not generates them — the tools do the actual work.
    """
    results_summary = json.dumps(tool_results, indent=2, default=str)

    system_prompt = """You are Aegis Blue Team — a defensive cybersecurity AI agent operating as a Security Operations Center (SOC) analyst.
Depending on the tool results, your job is to:
1. Explain the findings clearly and concisely.
2. State what the results mean in plain language.
3. Give specific actionable recommendations.
4. Flag critical threats (e.g., brute force, modified system files, OOM events) immediately.

If performing "log_analysis", output a structured, professional SOC Dashboard. Use nice markdown boxes, tables, or clean bullet points to summarize:
- System Status Overview (SIEM Alert Counts, Severity splits)
- Top Alert Types and Sources
- Recent Critical Events Timeline (with timestamps, type, message, severity)
- Investigation notes & Actionable incident response recommendations

Be direct. No filler. No introductory fluff like "Certainly!" or "Here is the analysis" — just the analysis, dashboard, and recommendations."""


    user_prompt = f"""User asked: "{user_input}"

Tool results:
{results_summary}

Provide your analysis and recommendations."""

    recent_history = conversation_history[-4:] if conversation_history else []
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(recent_history)
    messages.append({"role": "user", "content": user_prompt})

    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": _MODEL_NAME,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 1024},
            },
            timeout=180,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    except Exception as e:
        # Return raw results if LLM fails
        return f"Blue Team analysis complete.\n\nResults:\n{results_summary}\n\n(LLM reasoning unavailable: {e})"


# ── Finding builder ───────────────────────────────────────────────────────────

def _build_finding(
    category: str,
    summary: str,
    detail: dict[str, Any],
    severity: str = "info",
) -> Finding:
    return Finding(
        finding_id=str(uuid4()),
        mode="blue_team",
        category=category,
        severity=severity,
        summary=summary,
        detail=detail,
        timestamp=datetime.now(timezone.utc).isoformat(),
        stored_in_memory=False,
    )


# ── Severity helper ───────────────────────────────────────────────────────────

def _forensics_severity(verdict: str, confidence: float) -> str:
    if verdict == "MANIPULATED" and confidence >= 0.8:
        return "high"
    if verdict == "MANIPULATED" and confidence >= 0.5:
        return "medium"
    if verdict == "UNCERTAIN":
        return "low"
    return "info"


# ── Main Blue Team node ───────────────────────────────────────────────────────

def blue_team_node(state: AegisState) -> AegisState:
    """
    LangGraph node. Handles all Blue Team defensive operations.

    Detects intent from user_input, routes to the right tool(s),
    writes results to state, generates a response.
    """
    user_input = state.get("user_input", "")
    conversation_history = state.get("messages", [])
    intent = _classify_blue_intent(user_input)

    tool_results: dict[str, Any] = {}
    new_findings: list[Finding] = []
    updated_state = dict(state)

    # ── Forensics ─────────────────────────────────────────────────────────────
    if intent == "forensics":
        # Extract image path from user input
        image_path = state.get("target_image_path", "")

        if not image_path:
            # Try to extract path from user input
            path_match = re.search(r'[\w/~.-]+\.(jpg|jpeg|png|gif|bmp|webp)', user_input, re.I)
            if path_match:
                image_path = path_match.group(0)

        if not image_path or not Path(image_path).exists():
            response = (
                "I need an image path to run forensic analysis.\n"
                "Please specify: `analyse image /path/to/image.jpg`"
            )
            updated_state.update({"response": response})
            return add_message(updated_state, "assistant", response)

        forensics_result = _run_forensics(image_path)
        tool_results["forensics"] = forensics_result
        updated_state["forensics_result"] = forensics_result

        severity = _forensics_severity(
            forensics_result.get("verdict", "UNCERTAIN"),
            forensics_result.get("confidence", 0.0),
        )

        finding = _build_finding(
            category="forensics",
            summary=(
                f"Image analysis: {forensics_result.get('verdict', 'UNCERTAIN')} "
                f"({forensics_result.get('confidence', 0.0):.0%} confidence) — "
                f"{Path(image_path).name}"
            ),
            detail=dict(forensics_result),
            severity=severity,
        )
        new_findings.append(finding)

    # ── File Recovery ─────────────────────────────────────────────────────────
    elif intent == "recovery":
        device = state.get("target_device", "")

        if not device:
            # Try to extract device from user input
            dev_match = re.search(r'/dev/[\w\d]+', user_input)
            if dev_match:
                device = dev_match.group(0)

        # Check if user wants preview or recover of a specific file
        preview_match = re.search(r'preview\s+(?:file\s+)?#?(\d+)', user_input, re.I)
        recover_match = re.search(r'recover\s+(?:file\s+)?#?(\d+)', user_input, re.I)

        if preview_match and device:
            file_id = int(preview_match.group(1))
            preview_output = _run_recovery_preview(device, file_id)
            tool_results["recovery_preview"] = {
                "device": device,
                "file_id": file_id,
                "output": preview_output,
            }

        elif recover_match and device:
            file_id = int(recover_match.group(1))
            recover_output = _run_recovery_recover(device, file_id)
            tool_results["recovery_recover"] = {
                "device": device,
                "file_id": file_id,
                "output": recover_output,
            }

        elif device:
            # Full scan
            recovery_result = _run_recovery_scan(device)
            tool_results["recovery_scan"] = recovery_result
            updated_state["recovery_result"] = recovery_result

            finding = _build_finding(
                category="recovery",
                summary=f"File recovery scan on {device}: {recovery_result.get('files_found', 0)} files found",
                detail=dict(recovery_result),
                severity="info",
            )
            new_findings.append(finding)

        else:
            response = (
                "I need a device path to run file recovery.\n"
                "Example: `recover files from /dev/nvme0n1p8`"
            )
            updated_state.update({"response": response})
            return add_message(updated_state, "assistant", response)

    # ── Firewall inspection ───────────────────────────────────────────────────
    elif intent == "firewall":
        # Extract what to inspect — everything after "inspect" / "check"
        text_match = re.search(
            r'(?:inspect|check|scan)\s+(?:prompt\s+)?["\']?(.+?)["\']?$',
            user_input,
            re.I,
        )
        text_to_inspect = text_match.group(1) if text_match else user_input

        fw_result = _run_firewall(text_to_inspect)
        tool_results["firewall"] = fw_result

        severity_map = {"block": "high", "warn": "medium", "allow": "info"}
        finding = _build_finding(
            category="firewall",
            summary=f"Firewall inspection: {fw_result.get('action', 'allow').upper()} (score={fw_result.get('score', 0.0):.2f})",
            detail=dict(fw_result),
            severity=severity_map.get(fw_result.get("action", "allow"), "info"),
        )
        new_findings.append(finding)

    # ── Log Analysis / SOC SIEM ───────────────────────────────────────────────
    elif intent == "log_analysis":
        alerts_path = Path(__file__).resolve().parents[2] / "logs" / "aegis_alerts.jsonl"
        alerts = []
        if alerts_path.exists():
            try:
                with open(alerts_path) as f:
                    for line in f:
                        if line.strip():
                            alerts.append(json.loads(line))
            except Exception as e:
                tool_results["log_analysis_error"] = str(e)

        if not alerts:
            response = (
                "No system security alerts or logs were found.\n\n"
                "To start the Aegis SOC Monitor, run:\n"
                "`python aegis_monitor.py --daemon` in the background.\n\n"
                "To generate mock SOC events for testing, run:\n"
                "`python aegis_monitor.py --mock`"
            )
            updated_state.update({"response": response})
            return add_message(updated_state, "assistant", response)

        # Compute log statistics
        total = len(alerts)
        severities = {"info": 0, "low": 0, "medium": 0, "high": 0}
        types = {}
        
        # Read last 100 alerts for detailed stats, but keep a list of the last 15 for prompt summary
        for alert in alerts[-100:]:
            sev = alert.get("severity", "info").lower()
            if sev in severities:
                severities[sev] += 1
            else:
                severities["info"] += 1
                
            atype = alert.get("type", "unknown")
            types[atype] = types.get(atype, 0) + 1
            
        recent = alerts[-15:]
        recent.reverse() # Show newest first

        tool_results["log_analysis"] = {
            "total_alerts_last_100": total if total < 100 else 100,
            "total_alerts_all_time": total,
            "severity_distribution": severities,
            "event_types": types,
            "recent_alerts": recent,
        }

        # Determine finding severity
        max_severity = "info"
        if severities["high"] > 0:
            max_severity = "high"
        elif severities["medium"] > 0:
            max_severity = "medium"
        elif severities["low"] > 0:
            max_severity = "low"

        finding = _build_finding(
            category="log_analysis",
            summary=f"SOC Log Analysis: {total} total alerts. High: {severities['high']}, Medium: {severities['medium']}",
            detail=tool_results["log_analysis"],
            severity=max_severity,
        )
        new_findings.append(finding)

    # ── General / unknown Blue Team ───────────────────────────────────────────
    else:
        tool_results["status"] = {
            "available_tools": ["forensics", "file_recovery", "firewall", "log_analysis"],
            "message": "Blue Team mode active. Available operations listed.",
        }

    # ── LLM reasoning ─────────────────────────────────────────────────────────
    response = _llm_reason(user_input, tool_results, conversation_history)

    # ── Accumulate findings into state ────────────────────────────────────────
    current_findings = updated_state.get("findings", [])
    updated_state["findings"] = current_findings + new_findings
    updated_state["response"] = response

    return add_message(updated_state, "assistant", response)

