"""
aegis/graph/state.py

The shared state schema for the Aegis agent graph.
Every node reads from this, every node writes to this.
Nothing else is passed between nodes.

Modes:
    daily      — system tasks, file ops, automation, general assistant
    blue_team  — forensics, file recovery, firewall, anomaly detection
    red_team   — offensive recon, scanning, exploitation (Kali via SSH)
    unknown    — router hasn't decided yet (initial state)
"""

from __future__ import annotations

from typing import Any, Literal, Optional
from typing_extensions import TypedDict


# ── Type aliases ──────────────────────────────────────────────────────────────

Mode = Literal["daily", "blue_team", "red_team", "unknown"]
Action = Literal["allow", "warn", "block"]


# ── Sub-schemas ───────────────────────────────────────────────────────────────

class FirewallResult(TypedDict, total=False):
    """Result from aegis-guard firewall inspection."""
    action: Action          # allow / warn / block
    score: float            # 0.0 – 1.0
    matched_rules: list[str]
    l1_score: float
    l2_score: float
    l3_score: float
    l4_score: float
    audit_id: str


class ForensicsResult(TypedDict, total=False):
    """Result from deepfake forensics module."""
    verdict: Literal["AUTHENTIC", "MANIPULATED", "UNCERTAIN"]
    confidence: float
    confidence_interval: list[float]   # [lower, upper]
    top_indicators: list[str]
    ela_score: float
    fft_score: float
    noise_score: float
    compression_score: float
    metadata_flags: list[str]
    adversarial_flag: bool
    image_path: str


class RecoveryResult(TypedDict, total=False):
    """Result from file recovery tool."""
    device: str
    files_found: int
    files_recovered: list[dict[str, Any]]  # [{id, type, size, offset}]
    index_path: str


class KaliSession(TypedDict, total=False):
    """SSH connection state for Kali."""
    active: bool
    host: str
    user: str
    port: int
    last_command: str
    last_output: str
    last_exit_code: int


class ScanResult(TypedDict, total=False):
    """Result from any offensive scan (nmap, gobuster, etc.)."""
    tool: str               # nmap / gobuster / theHarvester / nikto / sqlmap
    target: str
    command: str
    output: str
    parsed: dict[str, Any]  # structured parse of raw output
    timestamp: str


class Finding(TypedDict, total=False):
    """A single notable finding stored in ChromaDB."""
    finding_id: str
    mode: Mode
    category: str           # forensics / firewall / recovery / recon / vuln
    severity: Literal["info", "low", "medium", "high", "critical"]
    summary: str
    detail: dict[str, Any]
    timestamp: str
    stored_in_memory: bool


class SystemContext(TypedDict, total=False):
    """Ubuntu system context for daily mode."""
    username: str
    hostname: str
    cwd: str
    platform: str
    last_command: str
    last_output: str
    last_exit_code: int


# ── Main state schema ─────────────────────────────────────────────────────────

class AegisState(TypedDict, total=False):
    """
    Complete shared state for the Aegis agent graph.

    Fields marked with # ROUTER are set by the router node.
    Fields marked with # BLUE  are set by the blue team node.
    Fields marked with # RED   are set by the red team node.
    Fields marked with # DAILY are set by the daily assistant node.
    Fields marked with # ALL   are read/written by any node.
    """

    # ── Core conversation ────────────────────────────────────────────────────
    messages: list[dict[str, str]]      # ALL   — full conversation history
    user_input: str                     # ALL   — current raw user message
    response: str                       # ALL   — final response to user
    error: Optional[str]                # ALL   — last error if any

    # ── Routing ──────────────────────────────────────────────────────────────
    mode: Mode                          # ROUTER — which agent handles this
    router_confidence: float            # ROUTER — 0.0–1.0 routing confidence
    router_reasoning: str               # ROUTER — why this mode was chosen

    # ── Firewall ─────────────────────────────────────────────────────────────
    firewall_result: FirewallResult     # ALL   — aegis-guard result
    firewall_blocked: bool              # ALL   — True = pipeline stops here

    # ── Blue Team ────────────────────────────────────────────────────────────
    forensics_result: ForensicsResult   # BLUE  — deepfake analysis result
    recovery_result: RecoveryResult     # BLUE  — file recovery result
    target_image_path: str             # BLUE  — image path for forensics
    target_device: str                 # BLUE  — device for file recovery

    # ── Red Team ─────────────────────────────────────────────────────────────
    kali_session: KaliSession           # RED   — SSH session to Kali
    target: str                         # RED   — IP / domain / URL being tested
    scan_results: list[ScanResult]      # RED   — accumulated scan results
    operation_log: list[str]            # RED   — ordered log of operations

    # ── Daily assistant ──────────────────────────────────────────────────────
    system_context: SystemContext       # DAILY — Ubuntu system state
    task_complete: bool                 # DAILY — True when task is done
    artifacts: list[str]               # DAILY — files created/modified

    # ── Memory ───────────────────────────────────────────────────────────────
    findings: list[Finding]             # ALL   — accumulated findings this session
    memory_query: str                   # ALL   — what to retrieve from ChromaDB
    memory_results: list[dict[str, Any]] # ALL  — retrieved past findings
    session_id: str                     # ALL   — unique session identifier


# ── Default state factory ─────────────────────────────────────────────────────

def initial_state(user_input: str, session_id: str) -> AegisState:
    """
    Creates a fresh state for a new user message.
    Call this at the entry point before routing.
    """
    return AegisState(
        messages=[],
        user_input=user_input,
        response="",
        error=None,

        mode="unknown",
        router_confidence=0.0,
        router_reasoning="",

        firewall_blocked=False,

        scan_results=[],
        operation_log=[],

        task_complete=False,
        artifacts=[],

        findings=[],
        memory_query="",
        memory_results=[],
        session_id=session_id,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def add_finding(state: AegisState, finding: Finding) -> AegisState:
    """
    Appends a finding to state.
    Use this instead of mutating state directly.
    """
    current = state.get("findings", [])
    return {**state, "findings": current + [finding]}


def add_scan_result(state: AegisState, result: ScanResult) -> AegisState:
    """Appends a scan result for Red Team operations."""
    current = state.get("scan_results", [])
    return {**state, "scan_results": current + [result]}


def add_to_operation_log(state: AegisState, entry: str) -> AegisState:
    """Appends an entry to the Red Team operation log."""
    current = state.get("operation_log", [])
    return {**state, "operation_log": current + [entry]}


def add_message(state: AegisState, role: str, content: str) -> AegisState:
    """Appends a message to the conversation history."""
    current = state.get("messages", [])
    return {**state, "messages": current + [{"role": role, "content": content}]}
