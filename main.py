"""
main.py

Aegis  — Entry point and LangGraph graph definition.

Graph structure:
    [user input]
         │
    [firewall]  ← aegis-guard runs first, always
         │
    [router]    ← classifies intent into mode
         │
    ┌────┴─────────────────┐
    │           │           │
[daily]   [blue_team]  [red_team]
    │           │           │
    └────┬──────┘───────────┘
         │
    [memory]   ← stores findings to ChromaDB
         │
    [respond]  ← formats and returns final response

Run:
    python main.py                    # interactive chat loop
    python main.py "scan 192.168.1.1" # single command
    python main.py --mode blue_team   # force mode
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import uuid
from typing import Any

# ── Logging setup ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.WARNING,  # suppress debug noise
    format="%(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("aegis")

# ── LangGraph imports ─────────────────────────────────────────────────────────

try:
    from langgraph.graph import StateGraph, END
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False
    print(
        "LangGraph not installed. Install with:\n"
        "  pip install langgraph\n"
    )
    sys.exit(1)

# ── Aegis imports ─────────────────────────────────────────────────────────────

from aegis.graph.state import AegisState, initial_state
from aegis.graph.router import router_node, route_to_mode
from aegis.graph.blue_team import blue_team_node
from aegis.graph.red_team import red_team_node
from aegis.graph.daily_agent import daily_agent_node, clarify_node
from aegis.memory.chroma_store import AegisMemory, memory_node, summarise_and_store_session

# ── Firewall ──────────────────────────────────────────────────────────────────

_FIREWALL_AVAILABLE = False
_firewall_engine = None

try:
    from aegis_guard.engine import FirewallEngine
    from aegis_guard.config import FirewallConfig as _FWConfig
    _fw_config_path = "/home/rohith/Documents/projects/Agentic_firewall/aegis-guard/config.yaml"
    _firewall_engine = FirewallEngine(config=_FWConfig.from_yaml(_fw_config_path))
    _FIREWALL_AVAILABLE = True
except (ImportError, Exception) as e:
    logger.warning(f"Firewall init failed: {e}")


def firewall_node(state: AegisState) -> AegisState:
    """
    Gate node — runs aegis-guard on the user input.
    If blocked, sets firewall_blocked=True and writes a response.
    All subsequent nodes check this flag.
    """
    user_input = state.get("user_input", "")
    updated_state = dict(state)

    if not _FIREWALL_AVAILABLE or not _firewall_engine:
        # Firewall not installed — pass through
        updated_state["firewall_blocked"] = False
        return updated_state

    try:
        result = _firewall_engine.inspect(user_input)
        action = result.action.lower()

        updated_state["firewall_result"] = {
            "action": action,
            "score": result.score,
            "audit_id": getattr(result, "audit_id", ""),
        }

        if action == "block":
            updated_state["firewall_blocked"] = True
            updated_state["response"] = (
                f"⚠️  Input blocked by Aegis-Guard (score: {result.score:.2f})\n"
                f"Potential prompt injection detected. Request denied."
            )
        else:
            updated_state["firewall_blocked"] = False
            if action == "warn":
                # Allow but flag it
                logger.warning(
                    f"Firewall WARN on input (score={result.score:.2f}): "
                    f"{user_input[:80]!r}"
                )

    except Exception as e:
        logger.error(f"Firewall error: {e}")
        updated_state["firewall_blocked"] = False

    return updated_state


def respond_node(state: AegisState) -> AegisState:
    """
    Terminal node — just passes through.
    The response is already set by whichever agent ran.
    This exists as a named END node for the graph.
    """
    return state


# ── Memory node factory ───────────────────────────────────────────────────────

def make_memory_node(memory: AegisMemory):
    """
    Returns a memory node function closed over the memory instance.
    LangGraph nodes must be plain functions — this is the workaround.
    """
    def _memory_node(state: AegisState) -> AegisState:
        return memory_node(state, memory)
    return _memory_node


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_graph(memory: AegisMemory) -> Any:
    """
    Constructs and compiles the Aegis LangGraph state machine.

    Nodes:
        firewall     — injection guard (always first)
        router       — intent classification
        daily_agent  — general assistant
        blue_team    — defensive security
        red_team     — offensive security (Kali SSH)
        clarify      — asks for clarification on unknown intent
        memory       — saves findings to ChromaDB
        respond      — terminal node

    Edges:
        firewall → router (or respond if blocked)
        router → [daily|blue_team|red_team|clarify] (conditional)
        [daily|blue_team|red_team|clarify] → memory → respond
    """
    graph = StateGraph(AegisState)

    # ── Register nodes ─────────────────────────────────────────────────────────
    graph.add_node("firewall", firewall_node)
    graph.add_node("router", router_node)
    graph.add_node("daily_agent", daily_agent_node)
    graph.add_node("blue_team_agent", blue_team_node)
    graph.add_node("red_team_agent", red_team_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("memory", make_memory_node(memory))
    graph.add_node("respond", respond_node)

    # ── Entry point ────────────────────────────────────────────────────────────
    graph.set_entry_point("firewall")

    # ── Firewall → router or respond ───────────────────────────────────────────
    graph.add_conditional_edges(
        "firewall",
        lambda state: "respond" if state.get("firewall_blocked") else "router",
        {
            "router": "router",
            "respond": "respond",
        },
    )

    # ── Router → agent nodes ───────────────────────────────────────────────────
    graph.add_conditional_edges(
        "router",
        route_to_mode,
        {
            "daily_agent": "daily_agent",
            "blue_team_agent": "blue_team_agent",
            "red_team_agent": "red_team_agent",
            "clarify": "clarify",
            "respond": "respond",
        },
    )

    # ── Agent nodes → memory ───────────────────────────────────────────────────
    for node in ["daily_agent", "blue_team_agent", "red_team_agent", "clarify"]:
        graph.add_edge(node, "memory")

    # ── Memory → respond ───────────────────────────────────────────────────────
    graph.add_edge("memory", "respond")

    # ── Respond → END ─────────────────────────────────────────────────────────
    graph.add_edge("respond", END)

    return graph.compile()


# ── Runner ────────────────────────────────────────────────────────────────────

def run_once(
    graph: Any,
    user_input: str,
    session_id: str,
    conversation_history: list[dict],
    force_mode: str = "",
) -> tuple[str, AegisState]:
    """
    Runs the graph for a single user input.
    Returns (response_text, final_state).
    """
    state = initial_state(user_input, session_id)
    state["messages"] = conversation_history.copy()

    # Force mode if specified (overrides router)
    if force_mode in ("daily", "blue_team", "red_team"):
        state["mode"] = force_mode
        state["router_confidence"] = 1.0
        state["router_reasoning"] = f"Mode forced via CLI: {force_mode}"

    final_state = graph.invoke(state)
    response = final_state.get("response", "(no response)")
    return response, final_state


# ── CLI ───────────────────────────────────────────────────────────────────────

_BANNER = """
╔═══════════════════════════════════════════════════════════╗
║                        AEGIS v2                           ║
║         Local AI Agent — Daily • Blue Team • Red Team     ║
╚═══════════════════════════════════════════════════════════╝
  Type your request. 'exit' or Ctrl+C to quit.
  Commands: /mode daily|blue_team|red_team  /memory  /clear  /status
"""

_HELP = """
Built-in commands:
  /mode daily        Force daily assistant mode
  /mode blue_team    Force Blue Team mode
  /mode red_team     Force Red Team mode (requires Kali SSH)
  /mode auto         Return to automatic routing
  /memory            Show recent findings from ChromaDB
  /clear             Clear conversation history
  /status            Show system status
  /exit              Quit Aegis
"""


def _handle_slash_command(
    cmd: str,
    memory: AegisMemory,
    conversation_history: list[dict],
    force_mode: list,
) -> tuple[bool, str]:
    """
    Handles built-in /commands.
    Returns (handled, output_text).
    """
    cmd = cmd.strip().lower()

    if cmd in ("/exit", "/quit"):
        return True, "__exit__"

    if cmd.startswith("/mode "):
        mode = cmd.split(" ", 1)[1].strip()
        if mode in ("daily", "blue_team", "red_team"):
            force_mode[0] = mode
            return True, f"Mode forced to: {mode}"
        elif mode == "auto":
            force_mode[0] = ""
            return True, "Routing set back to automatic"
        return True, f"Unknown mode: {mode}. Use: daily, blue_team, red_team, auto"

    if cmd == "/memory":
        findings = memory.get_recent_findings(n=5)
        if not findings:
            return True, "No findings in memory yet."
        lines = ["Recent findings:"]
        for f in findings:
            ts = f.get("timestamp", "")[:19]
            lines.append(
                f"  [{ts}] [{f.get('mode','?')}] {f.get('severity','?').upper()}: {f.get('summary','')}"
            )
        return True, "\n".join(lines)

    if cmd == "/clear":
        conversation_history.clear()
        return True, "Conversation history cleared."

    if cmd == "/status":
        mem_stats = memory.stats()
        fw_status = "enabled" if _FIREWALL_AVAILABLE else "not installed"
        kali_host = os.getenv("KALI_HOST", "not configured")
        model = os.getenv("AEGIS_MODEL", "huihui_ai/qwen2.5-coder-abliterate:7b")
        lines = [
            f"Aegis v2 Status",
            f"  Model:    {model}",
            f"  Firewall: {fw_status}",
            f"  Kali:     {kali_host}",
            f"  Memory:   {'ChromaDB' if mem_stats.get('available') else 'in-memory fallback'}",
        ]
        if mem_stats.get("available"):
            lines.append(f"    Findings stored: {mem_stats.get('findings_count', 0)}")
            lines.append(f"    Sessions stored: {mem_stats.get('sessions_count', 0)}")
        return True, "\n".join(lines)

    if cmd in ("/help", "/?"):
        return True, _HELP

    return False, ""


def interactive_loop(
    graph: Any,
    memory: AegisMemory,
    force_mode_init: str = "",
) -> None:
    """Main interactive chat loop."""
    print(_BANNER)

    session_id = str(uuid.uuid4())[:8]
    conversation_history: list[dict] = []
    force_mode = [force_mode_init]  # list so _handle_slash_command can mutate it

    print(f"Session: {session_id}")
    if _FIREWALL_AVAILABLE:
        print("Firewall: active")
    if os.getenv("KALI_HOST"):
        print(f"Kali: {os.getenv('KALI_HOST')} (configured)")
    print()

    while True:
        try:
            mode_indicator = f"[{force_mode[0]}] " if force_mode[0] else ""
            user_input = input(f"Aegis {mode_indicator}> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nSaving session and exiting...")
            break

        if not user_input:
            continue

        # Slash commands
        if user_input.startswith("/"):
            handled, output = _handle_slash_command(
                user_input, memory, conversation_history, force_mode
            )
            if handled:
                if output == "__exit__":
                    print("Saving session and exiting...")
                    break
                print(f"\n{output}\n")
                continue

        # Add user message to history
        conversation_history.append({"role": "user", "content": user_input})

        print()  # spacing before response

        try:
            response, final_state = run_once(
                graph=graph,
                user_input=user_input,
                session_id=session_id,
                conversation_history=conversation_history[:-1],  # exclude current
                force_mode=force_mode[0],
            )

            print(response)

            # Show routing info if verbose
            if os.getenv("AEGIS_VERBOSE"):
                mode = final_state.get("mode", "?")
                confidence = final_state.get("router_confidence", 0)
                reasoning = final_state.get("router_reasoning", "")
                print(f"\n[debug] mode={mode} confidence={confidence:.0%} — {reasoning}")

            # Add assistant response to history
            conversation_history.append({"role": "assistant", "content": response})

            # Keep history manageable (last 20 exchanges)
            if len(conversation_history) > 40:
                conversation_history = conversation_history[-40:]

        except Exception as e:
            logger.error(f"Graph execution error: {e}", exc_info=True)
            print(f"\nError: {e}\n")

        print()  # spacing after response

    # End of session — store summary
    if conversation_history:
        # Build final state for summarisation
        final_state_for_summary = {
            "session_id": session_id,
            "findings": [],
            "messages": conversation_history,
            "mode": force_mode[0] or "mixed",
        }
        summarise_and_store_session(final_state_for_summary, memory)
        print(f"Session {session_id} saved to memory.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Aegis v2 — Local AI Agent (Daily • Blue Team • Red Team)"
    )
    parser.add_argument(
        "command",
        nargs="?",
        help="Single command to run (non-interactive mode)",
    )
    parser.add_argument(
        "--mode",
        choices=["daily", "blue_team", "red_team", "auto"],
        default="auto",
        help="Force routing mode (default: auto)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show routing debug info",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output response as JSON (non-interactive mode only)",
    )

    args = parser.parse_args()

    if args.verbose:
        os.environ["AEGIS_VERBOSE"] = "1"

    # Init memory
    memory = AegisMemory()

    # Build graph
    graph = build_graph(memory)

    force_mode = "" if args.mode == "auto" else args.mode

    # Single command mode
    if args.command:
        session_id = str(uuid.uuid4())[:8]
        response, final_state = run_once(
            graph=graph,
            user_input=args.command,
            session_id=session_id,
            conversation_history=[],
            force_mode=force_mode,
        )

        if args.json:
            output = {
                "response": response,
                "mode": final_state.get("mode"),
                "confidence": final_state.get("router_confidence"),
                "findings": final_state.get("findings", []),
            }
            print(json.dumps(output, indent=2, default=str))
        else:
            print(response)

        return

    # Interactive mode
    interactive_loop(graph, memory, force_mode_init=force_mode)


if __name__ == "__main__":
    main()
