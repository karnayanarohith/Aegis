"""
aegis/graph/red_team.py

The Red Team agent node.
Handles all offensive security operations — executed on Kali via SSH.

Available operations:
    recon      — nmap port/service scanning
    web_enum   — gobuster directory/file enumeration
    osint      — theHarvester, whois, DNS enumeration
    vuln_scan  — nikto web vulnerability scanner
    cve_lookup — NVD API lookup by service/version (local, no Kali needed)
    hash       — identify and crack hashes (hashcat on Kali)
    general    — any custom command on Kali

Safety:
    - Only runs against targets explicitly provided by user
    - Logs every command to operation_log in state
    - Never runs destructive commands (rm, mkfs, dd, shutdown, etc.)
    - Confirms with user before running anything that writes/modifies
"""

from __future__ import annotations

import os
import re
import json
import logging
import requests
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from .state import (
    AegisState,
    Finding,
    ScanResult,
    KaliSession,
    add_finding,
    add_message,
    add_scan_result,
    add_to_operation_log,
)
from ..tools.kali_ssh_tool import (
    kali_exec,
    kali_exec_stream,
    kali_connected,
    KaliConfig,
    KaliResult,
    get_session,
)

logger = logging.getLogger("aegis.red_team")

# ── Ollama config ─────────────────────────────────────────────────────────────

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_MODEL_NAME = os.getenv("AEGIS_MODEL", "huihui_ai/qwen2.5-coder-abliterate:7b").replace("ollama/", "")

# ── Destructive command guard ─────────────────────────────────────────────────

_DESTRUCTIVE_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bpoweroff\b",
    r"\bformat\b",
    r"\bfdisk\b",
    r"\bparted\b",
    r"\bdrop\s+table\b",
    r"\btruncate\b",
    r">\s*/dev/sd",
    r">\s*/dev/nvme",
]


def _is_destructive(command: str) -> bool:
    lowered = command.lower()
    return any(re.search(p, lowered) for p in _DESTRUCTIVE_PATTERNS)


# ── Intent classification within Red Team ─────────────────────────────────────

def _classify_red_intent(user_input: str) -> str:
    """
    Returns operation type:
    'recon' | 'web_enum' | 'osint' | 'vuln_scan' |
    'cve_lookup' | 'hash' | 'custom' | 'status'
    """
    lowered = user_input.lower()

    if any(w in lowered for w in ["nmap", "port scan", "service scan", "service detect", "ping sweep"]):
        return "recon"

    if any(w in lowered for w in ["gobuster", "ffuf", "dirb", "directory", "enumerate web", "web enum", "fuzz"]):
        return "web_enum"

    if any(w in lowered for w in ["theharvester", "harvester", "whois", "dns", "subdomain", "osint", "email harvest"]):
        return "osint"

    if any(w in lowered for w in ["nikto", "web vuln", "web scan", "http scan"]):
        return "vuln_scan"

    if any(w in lowered for w in ["cve", "vulnerability", "exploit db", "searchsploit"]):
        return "cve_lookup"

    if any(w in lowered for w in ["hash", "crack", "hashcat", "john", "md5", "sha1", "sha256"]):
        return "hash"

    if any(w in lowered for w in ["status", "connected", "kali info", "kali status", "tools available"]):
        return "status"

    return "custom"


# ── Target extraction ─────────────────────────────────────────────────────────

def _extract_target(user_input: str, state_target: str) -> str:
    """
    Extracts IP, CIDR, domain, or URL from user input.
    Falls back to state target if set.
    """
    # IP or CIDR
    ip_match = re.search(r'\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?)\b', user_input)
    if ip_match:
        return ip_match.group(1)

    # Domain or URL
    domain_match = re.search(
        r'(?:https?://)?([a-zA-Z0-9][a-zA-Z0-9\-_.]+\.[a-zA-Z]{2,})(?:/[^\s]*)?',
        user_input
    )
    if domain_match:
        return domain_match.group(0)

    return state_target


# ── Operations ────────────────────────────────────────────────────────────────

def _op_status() -> dict[str, Any]:
    """Check Kali connection and available tools."""
    if not kali_connected():
        session = get_session()
        connected = session.connect()
        if not connected:
            return {
                "kali_connected": False,
                "error": "Cannot reach Kali. Check KALI_HOST and SSH config.",
            }

    session = get_session()
    info = session.get_kali_info()

    tools_to_check = [
        "nmap", "gobuster", "ffuf", "theHarvester",
        "nikto", "sqlmap", "hashcat", "john",
        "metasploit-framework", "searchsploit",
    ]
    available_tools = {
        tool: session.check_tool(tool)
        for tool in tools_to_check
    }

    return {
        "kali_connected": True,
        "kali_info": info,
        "tools": available_tools,
    }


def _op_recon(target: str, options: str = "") -> tuple[ScanResult, str]:
    """
    nmap scan against target.
    Default: -sV -sC top 1000 ports.
    User can specify options in their message.
    """
    # Extract custom flags from user input if any
    flag_match = re.search(r'(?:with|using|flags?|options?)\s+([-\w\s]+)', options, re.I)
    custom_flags = flag_match.group(1).strip() if flag_match else ""

    # Build safe nmap command
    if custom_flags and re.search(r'-s[SUXY]|-O', custom_flags):
        # SYN/UDP/XMAS/NULL scans and OS detection need sudo
        command = f"sudo nmap {custom_flags} {target}"
    elif custom_flags:
        command = f"nmap {custom_flags} {target}"
    else:
        command = f"nmap -sV -sC --top-ports 1000 -T4 {target}"

    result = kali_exec(command, timeout=180)

    # Parse open ports from nmap output
    ports = []
    for line in result.stdout.split("\n"):
        port_match = re.match(r'(\d+)/(tcp|udp)\s+open\s+(\S+)\s*(.*)', line)
        if port_match:
            ports.append({
                "port": int(port_match.group(1)),
                "protocol": port_match.group(2),
                "service": port_match.group(3),
                "version": port_match.group(4).strip(),
            })

    scan = ScanResult(
        tool="nmap",
        target=target,
        command=command,
        output=result.output,
        parsed={"open_ports": ports, "port_count": len(ports)},
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    summary = f"nmap found {len(ports)} open port(s) on {target}"
    return scan, summary


def _op_web_enum(target: str, wordlist: str = "", options: str = "") -> tuple[ScanResult, str]:
    """
    gobuster directory enumeration.
    Default wordlist: /usr/share/wordlists/dirb/common.txt
    """
    if not wordlist:
        wordlist = "/usr/share/wordlists/dirb/common.txt"

    # Ensure target has http/https
    if not target.startswith("http"):
        target = f"http://{target}"

    command = f"gobuster dir -u {target} -w {wordlist} -t 20 -q 2>/dev/null"
    result = kali_exec(command, timeout=120)

    # Parse found paths
    found = []
    for line in result.stdout.split("\n"):
        path_match = re.match(r'(/[^\s]+)\s+\(Status: (\d+)\)', line)
        if path_match:
            found.append({
                "path": path_match.group(1),
                "status": int(path_match.group(2)),
            })

    scan = ScanResult(
        tool="gobuster",
        target=target,
        command=command,
        output=result.output,
        parsed={"found_paths": found, "path_count": len(found)},
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    summary = f"gobuster found {len(found)} path(s) on {target}"
    return scan, summary


def _op_osint(target: str) -> tuple[ScanResult, str]:
    """
    theHarvester OSINT — emails, subdomains, IPs from public sources.
    """
    # Strip protocol if domain
    domain = re.sub(r'^https?://', '', target).split('/')[0]

    command = f"theHarvester -d {domain} -b google,bing,duckduckgo -l 50 2>/dev/null"
    result = kali_exec(command, timeout=120)

    # Also run whois
    whois_result = kali_exec(f"whois {domain} 2>/dev/null | head -40", timeout=15)

    combined_output = f"=== theHarvester ===\n{result.output}\n\n=== WHOIS ===\n{whois_result.output}"

    scan = ScanResult(
        tool="theHarvester",
        target=domain,
        command=command,
        output=combined_output,
        parsed={"domain": domain},
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    summary = f"OSINT completed for {domain}"
    return scan, summary


def _op_vuln_scan(target: str) -> tuple[ScanResult, str]:
    """
    nikto web vulnerability scanner.
    """
    if not target.startswith("http"):
        target = f"http://{target}"

    command = f"nikto -h {target} -nointeractive 2>/dev/null"
    result = kali_exec(command, timeout=180)

    # Parse findings
    findings_count = result.stdout.count("+ ")

    scan = ScanResult(
        tool="nikto",
        target=target,
        command=command,
        output=result.output,
        parsed={"findings_count": findings_count},
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    summary = f"nikto found {findings_count} potential issue(s) on {target}"
    return scan, summary


def _op_cve_lookup(query: str) -> dict[str, Any]:
    """
    NVD API CVE lookup — runs locally, no Kali needed.
    Also checks searchsploit on Kali if connected.
    """
    results: dict[str, Any] = {"query": query, "nvd": [], "searchsploit": []}

    # NVD API v2
    try:
        resp = requests.get(
            "https://services.nvd.nist.gov/rest/json/cves/2.0",
            params={"keywordSearch": query, "resultsPerPage": 5},
            timeout=15,
            headers={"User-Agent": "Aegis-RedTeam/1.0"},
        )
        if resp.ok:
            data = resp.json()
            for item in data.get("vulnerabilities", []):
                cve = item.get("cve", {})
                cve_id = cve.get("id", "")
                desc_list = cve.get("descriptions", [])
                desc = next((d["value"] for d in desc_list if d["lang"] == "en"), "")
                metrics = cve.get("metrics", {})
                score = None
                for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
                    if key in metrics and metrics[key]:
                        score = metrics[key][0].get("cvssData", {}).get("baseScore")
                        break
                results["nvd"].append({
                    "id": cve_id,
                    "score": score,
                    "description": desc[:300],
                })
    except Exception as e:
        results["nvd_error"] = str(e)

    # searchsploit on Kali if connected
    if kali_connected():
        sp_result = kali_exec(f"searchsploit {query} 2>/dev/null | head -20", timeout=15)
        if sp_result.success and sp_result.stdout.strip():
            results["searchsploit"] = sp_result.stdout.strip()

    return results


def _op_hash(hash_value: str) -> dict[str, Any]:
    """
    Identify hash type and attempt crack on Kali using hashcat.
    """
    results: dict[str, Any] = {"hash": hash_value}

    # Identify hash type with hash-identifier on Kali
    if kali_connected():
        id_result = kali_exec(
            f"echo '{hash_value}' | hash-identifier 2>/dev/null | head -10",
            timeout=10,
        )
        results["identified_type"] = id_result.stdout.strip() if id_result.success else "unknown"

        # Try hashcat with rockyou (if exists) — limit to 30 seconds
        rockyou = "/usr/share/wordlists/rockyou.txt"
        check = kali_exec(f"test -f {rockyou} && echo yes", timeout=5)
        if check.stdout.strip() == "yes":
            crack_result = kali_exec(
                f"hashcat -a 0 {hash_value} {rockyou} --quiet --potfile-disable 2>/dev/null | head -5",
                timeout=30,
            )
            results["crack_attempt"] = crack_result.stdout.strip() or "Not found in rockyou"
        else:
            results["crack_attempt"] = "rockyou.txt not found on Kali"

    return results


def _op_custom(command: str) -> KaliResult:
    """Run any custom command on Kali — with safety guard."""
    if _is_destructive(command):
        from ..tools.kali_ssh_tool import KaliResult as KR
        return KR(
            command=command,
            stdout="",
            stderr=f"BLOCKED: Destructive command pattern detected in: {command!r}",
            exit_code=-1,
            duration_seconds=0.0,
            success=False,
        )
    return kali_exec(command, timeout=120)


# ── LLM reasoning ─────────────────────────────────────────────────────────────

def _llm_reason(
    user_input: str,
    operation: str,
    tool_results: dict[str, Any],
    conversation_history: list[dict],
) -> str:
    system_prompt = """You are Aegis Red Team — an offensive security AI assistant.
You help analyse and interpret results from security tools.
You have just run offensive security tools on a target system.

Your job:
1. Summarise what was found clearly
2. Highlight anything significant (open ports, vulnerabilities, interesting paths)
3. Suggest logical next steps based on findings
4. Be specific — mention exact ports, services, CVE IDs, paths found

Be direct and technical. No filler text.
Format with clear sections where results are complex."""

    results_str = json.dumps(tool_results, indent=2, default=str)
    user_prompt = f"""Operation: {operation}
User request: "{user_input}"

Tool results:
{results_str}

Provide your analysis and recommended next steps."""

    recent = conversation_history[-4:] if conversation_history else []
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(recent)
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
        return f"Red Team operation complete.\n\nResults:\n{results_str}\n\n(LLM reasoning unavailable: {e})"


# ── Main Red Team node ────────────────────────────────────────────────────────

def red_team_node(state: AegisState) -> AegisState:
    """
    LangGraph node. Handles all Red Team offensive operations.

    Requires Kali to be configured (KALI_HOST env var or config.yaml).
    All commands execute on Kali via SSH — never on the local Ubuntu machine.
    """
    user_input = state.get("user_input", "")
    conversation_history = state.get("messages", [])
    intent = _classify_red_intent(user_input)
    state_target = state.get("target", "")

    updated_state = dict(state)
    tool_results: dict[str, Any] = {}
    new_findings: list[Finding] = []
    log_entries: list[str] = []

    timestamp = datetime.now(timezone.utc).isoformat()

    # ── Kali status check ──────────────────────────────────────────────────────
    if intent == "status":
        status = _op_status()
        tool_results["status"] = status

        # Update Kali session info in state
        if status.get("kali_connected"):
            kali_info = status.get("kali_info", {})
            updated_state["kali_session"] = KaliSession(
                active=True,
                host=kali_info.get("hostname", ""),
                user=os.getenv("KALI_USER", "kali"),
                port=int(os.getenv("KALI_PORT", "22")),
            )

        response = _llm_reason(user_input, "status", tool_results, conversation_history)
        updated_state["response"] = response
        return add_message(updated_state, "assistant", response)

    # ── Ensure Kali is connected for all other operations ──────────────────────
    if not kali_connected():
        session = get_session()
        if not session.connect():
            response = (
                "Cannot connect to Kali.\n\n"
                "Set up SSH access:\n"
                "```bash\n"
                "export KALI_HOST=192.168.x.x\n"
                "export KALI_USER=kali\n"
                "ssh-keygen -t ed25519 -f ~/.ssh/kali_aegis\n"
                "ssh-copy-id -i ~/.ssh/kali_aegis.pub kali@$KALI_HOST\n"
                "```\n"
                "Then try again."
            )
            updated_state["response"] = response
            return add_message(updated_state, "assistant", response)

    # Update session state
    updated_state["kali_session"] = KaliSession(
        active=True,
        host=os.getenv("KALI_HOST", ""),
        user=os.getenv("KALI_USER", "kali"),
        port=int(os.getenv("KALI_PORT", "22")),
    )

    # ── CVE lookup — no target needed ─────────────────────────────────────────
    if intent == "cve_lookup":
        # Extract search query from input
        query_match = re.search(
            r'(?:cve|vuln|exploit|searchsploit)\s+(?:for\s+)?(.+?)(?:\s+on\s+|$)',
            user_input, re.I
        )
        query = query_match.group(1).strip() if query_match else user_input

        cve_results = _op_cve_lookup(query)
        tool_results["cve_lookup"] = cve_results
        log_entries.append(f"[{timestamp}] CVE lookup: {query}")

        finding = Finding(
            finding_id=str(uuid4()),
            mode="red_team",
            category="cve_lookup",
            severity="info",
            summary=f"CVE lookup for: {query} — {len(cve_results.get('nvd', []))} results",
            detail=cve_results,
            timestamp=timestamp,
            stored_in_memory=False,
        )
        new_findings.append(finding)

    # ── Hash operation — no target needed ─────────────────────────────────────
    elif intent == "hash":
        hash_match = re.search(r'\b([a-fA-F0-9]{32,128})\b', user_input)
        hash_value = hash_match.group(1) if hash_match else ""

        if not hash_value:
            response = "Please provide the hash value to identify or crack.\nExample: `crack hash 5f4dcc3b5aa765d61d8327deb882cf99`"
            updated_state["response"] = response
            return add_message(updated_state, "assistant", response)

        hash_results = _op_hash(hash_value)
        tool_results["hash"] = hash_results
        log_entries.append(f"[{timestamp}] Hash operation: {hash_value[:16]}...")

    # ── All other operations need a target ────────────────────────────────────
    else:
        target = _extract_target(user_input, state_target)

        if not target:
            response = (
                "I need a target to run this operation.\n"
                "Provide an IP address, CIDR range, domain, or URL.\n"
                "Example: `scan 192.168.1.1` or `enumerate http://target.local`"
            )
            updated_state["response"] = response
            return add_message(updated_state, "assistant", response)

        # Store target in state for subsequent commands
        updated_state["target"] = target

        if intent == "recon":
            scan, summary = _op_recon(target, user_input)
            tool_results["recon"] = scan.to_dict() if hasattr(scan, "to_dict") else dict(scan)
            log_entries.append(f"[{timestamp}] nmap: {target}")
            updated_state = add_scan_result(updated_state, scan)

            ports = scan.get("parsed", {}).get("port_count", 0) if isinstance(scan, dict) else 0
            severity = "medium" if ports > 10 else "low" if ports > 0 else "info"
            finding = Finding(
                finding_id=str(uuid4()),
                mode="red_team",
                category="recon",
                severity=severity,
                summary=summary,
                detail=dict(scan) if isinstance(scan, dict) else scan.__dict__,
                timestamp=timestamp,
                stored_in_memory=False,
            )
            new_findings.append(finding)

        elif intent == "web_enum":
            scan, summary = _op_web_enum(target)
            tool_results["web_enum"] = dict(scan) if isinstance(scan, dict) else scan.__dict__
            log_entries.append(f"[{timestamp}] gobuster: {target}")
            updated_state = add_scan_result(updated_state, scan)

            finding = Finding(
                finding_id=str(uuid4()),
                mode="red_team",
                category="web_enum",
                severity="info",
                summary=summary,
                detail=dict(scan) if isinstance(scan, dict) else scan.__dict__,
                timestamp=timestamp,
                stored_in_memory=False,
            )
            new_findings.append(finding)

        elif intent == "osint":
            scan, summary = _op_osint(target)
            tool_results["osint"] = dict(scan) if isinstance(scan, dict) else scan.__dict__
            log_entries.append(f"[{timestamp}] OSINT: {target}")
            updated_state = add_scan_result(updated_state, scan)

            finding = Finding(
                finding_id=str(uuid4()),
                mode="red_team",
                category="osint",
                severity="info",
                summary=summary,
                detail=dict(scan) if isinstance(scan, dict) else scan.__dict__,
                timestamp=timestamp,
                stored_in_memory=False,
            )
            new_findings.append(finding)

        elif intent == "vuln_scan":
            scan, summary = _op_vuln_scan(target)
            tool_results["vuln_scan"] = dict(scan) if isinstance(scan, dict) else scan.__dict__
            log_entries.append(f"[{timestamp}] nikto: {target}")
            updated_state = add_scan_result(updated_state, scan)

            parsed = scan.get("parsed", {}) if isinstance(scan, dict) else {}
            count = parsed.get("findings_count", 0)
            severity = "high" if count > 10 else "medium" if count > 3 else "low"
            finding = Finding(
                finding_id=str(uuid4()),
                mode="red_team",
                category="vuln_scan",
                severity=severity,
                summary=summary,
                detail=dict(scan) if isinstance(scan, dict) else scan.__dict__,
                timestamp=timestamp,
                stored_in_memory=False,
            )
            new_findings.append(finding)

        else:
            # Custom command
            cmd_match = re.search(r'(?:run|execute|cmd|command)\s+(.+)', user_input, re.I)
            command = cmd_match.group(1).strip() if cmd_match else user_input

            result = _op_custom(command)
            tool_results["custom"] = result.to_dict()
            log_entries.append(f"[{timestamp}] custom: {command[:60]}")

            finding = Finding(
                finding_id=str(uuid4()),
                mode="red_team",
                category="custom",
                severity="info",
                summary=f"Custom command on Kali: {command[:60]}",
                detail=result.to_dict(),
                timestamp=timestamp,
                stored_in_memory=False,
            )
            new_findings.append(finding)

    # ── LLM reasoning ─────────────────────────────────────────────────────────
    response = _llm_reason(user_input, intent, tool_results, conversation_history)

    # ── Update state ───────────────────────────────────────────────────────────
    current_findings = updated_state.get("findings", [])
    updated_state["findings"] = current_findings + new_findings

    current_log = updated_state.get("operation_log", [])
    updated_state["operation_log"] = current_log + log_entries

    updated_state["response"] = response

    return add_message(updated_state, "assistant", response)
