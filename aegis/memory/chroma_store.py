"""
aegis/memory/chroma_store.py

Persistent memory for Aegis using ChromaDB.
Stores findings, scan results, and conversation summaries
so the agent can recall past operations across sessions.

Collections:
    findings        — Blue/Red team findings with full detail
    conversations   — summarised conversation history per session
    targets         — known targets and their scan history

Usage pattern:
    store = AegisMemory()

    # Store a finding
    store.save_finding(finding)

    # Recall relevant past findings
    results = store.recall("open ports on 192.168.1.1")

    # At end of session
    store.save_session_summary(session_id, summary_text)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

logger = logging.getLogger("aegis.memory")

# ── ChromaDB import ───────────────────────────────────────────────────────────

try:
    import chromadb
    from chromadb.config import Settings
    _CHROMA_AVAILABLE = True
except ImportError:
    _CHROMA_AVAILABLE = False
    logger.warning(
        "chromadb not installed. Memory will not persist across sessions.\n"
        "Install with: pip install chromadb"
    )

# ── Embedding model ───────────────────────────────────────────────────────────

try:
    from chromadb.utils import embedding_functions
    _EMBEDDING_AVAILABLE = True
except ImportError:
    _EMBEDDING_AVAILABLE = False

# ── Config ────────────────────────────────────────────────────────────────────

_DEFAULT_DB_PATH = str(
    Path(__file__).resolve().parents[2] / "data" / "chromadb"
)

CHROMA_PATH = os.getenv("AEGIS_CHROMA_PATH", _DEFAULT_DB_PATH)
EMBEDDING_MODEL = os.getenv(
    "AEGIS_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)


# ── Collection names ──────────────────────────────────────────────────────────

COLLECTION_FINDINGS      = "aegis_findings"
COLLECTION_CONVERSATIONS = "aegis_conversations"
COLLECTION_TARGETS       = "aegis_targets"


# ── Memory class ──────────────────────────────────────────────────────────────

class AegisMemory:
    """
    Persistent ChromaDB-backed memory for Aegis.

    Designed to be instantiated once and passed to nodes that need memory.
    Falls back to in-memory (non-persistent) mode if ChromaDB is unavailable.
    """

    def __init__(self, db_path: str = CHROMA_PATH):
        self.db_path = db_path
        self._client = None
        self._findings_col = None
        self._conversations_col = None
        self._targets_col = None
        self._ef = None
        self._in_memory_fallback: list[dict] = []

        self._init_client()

    def _init_client(self) -> None:
        if not _CHROMA_AVAILABLE:
            logger.warning("ChromaDB unavailable — using in-memory fallback")
            return

        try:
            Path(self.db_path).mkdir(parents=True, exist_ok=True)

            self._client = chromadb.PersistentClient(
                path=self.db_path,
                settings=Settings(anonymized_telemetry=False),
            )

            # Use sentence-transformers embedding if available
            if _EMBEDDING_AVAILABLE:
                try:
                    self._ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                        model_name=EMBEDDING_MODEL
                    )
                except Exception:
                    self._ef = None

            # Get or create collections
            self._findings_col = self._get_or_create(
                COLLECTION_FINDINGS,
                "Aegis security findings — Blue and Red Team results",
            )
            self._conversations_col = self._get_or_create(
                COLLECTION_CONVERSATIONS,
                "Aegis session conversation summaries",
            )
            self._targets_col = self._get_or_create(
                COLLECTION_TARGETS,
                "Known targets and their accumulated scan history",
            )

            logger.info(f"ChromaDB initialised at {self.db_path}")

        except Exception as e:
            logger.error(f"ChromaDB init failed: {e} — using in-memory fallback")
            self._client = None

    def _get_or_create(self, name: str, description: str):
        """Get existing collection or create it."""
        try:
            kwargs = {"name": name, "metadata": {"description": description}}
            if self._ef:
                kwargs["embedding_function"] = self._ef
            return self._client.get_or_create_collection(**kwargs)
        except Exception as e:
            logger.error(f"Could not get/create collection {name!r}: {e}")
            return None

    @property
    def available(self) -> bool:
        return self._client is not None and self._findings_col is not None

    # ── Findings ──────────────────────────────────────────────────────────────

    def save_finding(self, finding: dict[str, Any]) -> bool:
        """
        Saves a finding to ChromaDB.
        The finding dict should match the Finding TypedDict from state.py.

        Returns True on success.
        """
        if not self.available:
            # In-memory fallback
            self._in_memory_fallback.append(finding)
            return True

        try:
            finding_id = finding.get("finding_id", str(uuid4()))
            mode = finding.get("mode", "unknown")
            category = finding.get("category", "general")
            severity = finding.get("severity", "info")
            summary = finding.get("summary", "")
            timestamp = finding.get("timestamp", datetime.now(timezone.utc).isoformat())
            detail = finding.get("detail", {})

            # Build embedding-friendly text
            document = self._finding_to_text(finding)

            metadata = {
                "finding_id": finding_id,
                "mode": mode,
                "category": category,
                "severity": severity,
                "timestamp": timestamp,
                # Store detail as JSON string — ChromaDB metadata is flat
                "detail_json": json.dumps(detail, default=str)[:2000],
            }

            self._findings_col.upsert(
                ids=[finding_id],
                documents=[document],
                metadatas=[metadata],
            )

            logger.debug(f"Saved finding {finding_id} ({category}/{severity})")
            return True

        except Exception as e:
            logger.error(f"Failed to save finding: {e}")
            return False

    def recall(
        self,
        query: str,
        n_results: int = 5,
        mode_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
        min_severity: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Semantic search over past findings.

        Args:
            query:           Natural language query
            n_results:       Max results to return
            mode_filter:     'blue_team' | 'red_team' | None for all
            category_filter: 'forensics' | 'recon' | 'recovery' etc | None for all
            min_severity:    'info' | 'low' | 'medium' | 'high' | 'critical'

        Returns list of finding dicts with added 'relevance_score'.
        """
        if not self.available:
            return self._in_memory_search(query)

        try:
            where: dict[str, Any] = {}

            if mode_filter:
                where["mode"] = {"$eq": mode_filter}

            if category_filter:
                where["category"] = {"$eq": category_filter}

            query_kwargs: dict[str, Any] = {
                "query_texts": [query],
                "n_results": min(n_results, self._findings_col.count() or 1),
            }
            if where:
                query_kwargs["where"] = where

            results = self._findings_col.query(**query_kwargs)

            findings = []
            for i, doc in enumerate(results.get("documents", [[]])[0]):
                meta = results.get("metadatas", [[]])[0][i]
                distance = results.get("distances", [[]])[0][i]
                relevance = max(0.0, 1.0 - distance)

                # Deserialise detail
                detail = {}
                if "detail_json" in meta:
                    try:
                        detail = json.loads(meta["detail_json"])
                    except json.JSONDecodeError:
                        pass

                findings.append({
                    "finding_id": meta.get("finding_id", ""),
                    "mode": meta.get("mode", ""),
                    "category": meta.get("category", ""),
                    "severity": meta.get("severity", "info"),
                    "timestamp": meta.get("timestamp", ""),
                    "summary": doc,
                    "detail": detail,
                    "relevance_score": round(relevance, 3),
                })

            # Apply severity filter post-query (ChromaDB doesn't support ordered comparisons)
            if min_severity:
                severity_order = ["info", "low", "medium", "high", "critical"]
                min_idx = severity_order.index(min_severity) if min_severity in severity_order else 0
                findings = [
                    f for f in findings
                    if severity_order.index(f.get("severity", "info")) >= min_idx
                ]

            return sorted(findings, key=lambda x: x["relevance_score"], reverse=True)

        except Exception as e:
            logger.error(f"Recall failed: {e}")
            return []

    def get_recent_findings(
        self,
        n: int = 10,
        mode_filter: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Returns the N most recent findings, optionally filtered by mode."""
        if not self.available:
            results = self._in_memory_fallback[-n:]
            if mode_filter:
                results = [f for f in results if f.get("mode") == mode_filter]
            return results

        try:
            where = {}
            if mode_filter:
                where = {"mode": {"$eq": mode_filter}}

            total = self._findings_col.count()
            if total == 0:
                return []

            get_kwargs: dict[str, Any] = {
                "limit": min(n, total),
                "include": ["documents", "metadatas"],
            }
            if where:
                get_kwargs["where"] = where

            results = self._findings_col.get(**get_kwargs)

            findings = []
            docs = results.get("documents", [])
            metas = results.get("metadatas", [])

            for doc, meta in zip(docs, metas):
                detail = {}
                if "detail_json" in meta:
                    try:
                        detail = json.loads(meta["detail_json"])
                    except json.JSONDecodeError:
                        pass

                findings.append({
                    "finding_id": meta.get("finding_id", ""),
                    "mode": meta.get("mode", ""),
                    "category": meta.get("category", ""),
                    "severity": meta.get("severity", "info"),
                    "timestamp": meta.get("timestamp", ""),
                    "summary": doc,
                    "detail": detail,
                })

            # Sort by timestamp descending
            findings.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
            return findings[:n]

        except Exception as e:
            logger.error(f"get_recent_findings failed: {e}")
            return []

    # ── Conversations ──────────────────────────────────────────────────────────

    def save_session_summary(
        self,
        session_id: str,
        summary: str,
        mode: str = "mixed",
        finding_count: int = 0,
    ) -> bool:
        """
        Saves a summary of a completed session.
        Called at end of session by main.py.
        """
        if not self.available:
            return True

        try:
            doc_id = f"session_{session_id}"
            self._conversations_col.upsert(
                ids=[doc_id],
                documents=[summary],
                metadatas=[{
                    "session_id": session_id,
                    "mode": mode,
                    "finding_count": finding_count,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }],
            )
            return True
        except Exception as e:
            logger.error(f"save_session_summary failed: {e}")
            return False

    def recall_sessions(self, query: str, n_results: int = 3) -> list[dict[str, Any]]:
        """Search past session summaries."""
        if not self.available:
            return []

        try:
            total = self._conversations_col.count()
            if total == 0:
                return []

            results = self._conversations_col.query(
                query_texts=[query],
                n_results=min(n_results, total),
            )

            sessions = []
            for i, doc in enumerate(results.get("documents", [[]])[0]):
                meta = results.get("metadatas", [[]])[0][i]
                distance = results.get("distances", [[]])[0][i]
                sessions.append({
                    "session_id": meta.get("session_id", ""),
                    "summary": doc,
                    "mode": meta.get("mode", ""),
                    "finding_count": meta.get("finding_count", 0),
                    "timestamp": meta.get("timestamp", ""),
                    "relevance": round(max(0.0, 1.0 - distance), 3),
                })

            return sessions

        except Exception as e:
            logger.error(f"recall_sessions failed: {e}")
            return []

    # ── Targets ───────────────────────────────────────────────────────────────

    def save_target(
        self,
        target: str,
        scan_summary: str,
        scan_type: str,
        findings: list[dict],
    ) -> bool:
        """
        Upserts a target entry.
        If target was scanned before, merges findings.
        """
        if not self.available:
            return True

        try:
            target_id = "target_" + hashlib.md5(target.encode()).hexdigest()[:12]

            document = (
                f"Target: {target}\n"
                f"Scan type: {scan_type}\n"
                f"Summary: {scan_summary}\n"
                f"Findings: {len(findings)}"
            )

            self._targets_col.upsert(
                ids=[target_id],
                documents=[document],
                metadatas=[{
                    "target": target,
                    "scan_type": scan_type,
                    "finding_count": len(findings),
                    "last_scanned": datetime.now(timezone.utc).isoformat(),
                    "findings_json": json.dumps(findings, default=str)[:2000],
                }],
            )
            return True

        except Exception as e:
            logger.error(f"save_target failed: {e}")
            return False

    def get_target_history(self, target: str) -> Optional[dict[str, Any]]:
        """Returns past scan history for a specific target."""
        if not self.available:
            return None

        try:
            total = self._targets_col.count()
            if total == 0:
                return None

            results = self._targets_col.query(
                query_texts=[f"target {target}"],
                n_results=1,
                where={"target": {"$eq": target}},
            )

            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]

            if not docs:
                return None

            meta = metas[0]
            findings = []
            if "findings_json" in meta:
                try:
                    findings = json.loads(meta["findings_json"])
                except json.JSONDecodeError:
                    pass

            return {
                "target": meta.get("target", target),
                "scan_type": meta.get("scan_type", ""),
                "finding_count": meta.get("finding_count", 0),
                "last_scanned": meta.get("last_scanned", ""),
                "findings": findings,
            }

        except Exception as e:
            logger.error(f"get_target_history failed: {e}")
            return None

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """Returns memory usage statistics."""
        if not self.available:
            return {
                "available": False,
                "in_memory_count": len(self._in_memory_fallback),
            }

        try:
            return {
                "available": True,
                "db_path": self.db_path,
                "findings_count": self._findings_col.count() if self._findings_col else 0,
                "sessions_count": self._conversations_col.count() if self._conversations_col else 0,
                "targets_count": self._targets_col.count() if self._targets_col else 0,
                "embedding_model": EMBEDDING_MODEL if self._ef else "none (keyword fallback)",
            }
        except Exception as e:
            return {"available": False, "error": str(e)}

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _finding_to_text(self, finding: dict[str, Any]) -> str:
        """
        Converts a finding dict to embedding-friendly text.
        This is what gets semantically indexed.
        """
        parts = []

        summary = finding.get("summary", "")
        if summary:
            parts.append(summary)

        mode = finding.get("mode", "")
        category = finding.get("category", "")
        severity = finding.get("severity", "")
        if mode or category or severity:
            parts.append(f"Mode: {mode} | Category: {category} | Severity: {severity}")

        detail = finding.get("detail", {})
        if isinstance(detail, dict):
            # Pull out the most useful fields for embedding
            for key in ("top_indicators", "output", "command", "target", "verdict"):
                value = detail.get(key)
                if value:
                    if isinstance(value, list):
                        parts.append("; ".join(str(v) for v in value[:3]))
                    else:
                        parts.append(str(value)[:200])

        return "\n".join(parts)

    def _in_memory_search(self, query: str) -> list[dict[str, Any]]:
        """Simple keyword search for in-memory fallback."""
        query_lower = query.lower()
        results = []
        for finding in self._in_memory_fallback:
            summary = finding.get("summary", "").lower()
            if any(word in summary for word in query_lower.split()):
                results.append({**finding, "relevance_score": 0.5})
        return results[:5]


# ── LangGraph memory node ─────────────────────────────────────────────────────

def memory_node(state: dict, memory: AegisMemory) -> dict:
    """
    LangGraph node that handles memory operations.

    Runs AFTER the main agent node to:
    1. Store any new findings from this turn
    2. Retrieve relevant past findings if requested

    The memory instance is created once in main.py and
    passed via closure to this node.
    """
    updated_state = dict(state)

    # ── Save new findings ──────────────────────────────────────────────────────
    findings = state.get("findings", [])
    for finding in findings:
        if not finding.get("stored_in_memory", False):
            success = memory.save_finding(finding)
            if success:
                finding["stored_in_memory"] = True

            # Also update target history for Red Team findings
            if finding.get("mode") == "red_team":
                target = state.get("target", "")
                if target:
                    memory.save_target(
                        target=target,
                        scan_summary=finding.get("summary", ""),
                        scan_type=finding.get("category", "recon"),
                        findings=[finding],
                    )

    updated_state["findings"] = findings

    # ── Retrieve relevant past findings if query set ───────────────────────────
    memory_query = state.get("memory_query", "")
    if memory_query:
        past_findings = memory.recall(memory_query, n_results=5)
        updated_state["memory_results"] = past_findings
        updated_state["memory_query"] = ""  # clear after use

    return updated_state


# ── Session summariser (called at end of session) ─────────────────────────────

def summarise_and_store_session(
    state: dict,
    memory: AegisMemory,
    llm_summary: Optional[str] = None,
) -> bool:
    """
    Generates and stores a session summary.
    Call this when the user ends a session.

    If llm_summary is provided (generated by the LLM), uses that.
    Otherwise generates a simple structured summary from state.
    """
    session_id = state.get("session_id", str(uuid4()))
    findings = state.get("findings", [])
    mode = state.get("mode", "mixed")

    if llm_summary:
        summary = llm_summary
    else:
        # Auto-generate summary from findings
        finding_summaries = [f.get("summary", "") for f in findings if f.get("summary")]
        target = state.get("target", "")
        messages_count = len(state.get("messages", []))

        summary_parts = [
            f"Session {session_id}",
            f"Mode: {mode}",
            f"Messages: {messages_count}",
            f"Findings: {len(findings)}",
        ]

        if target:
            summary_parts.append(f"Target: {target}")

        if finding_summaries:
            summary_parts.append("Key findings:")
            summary_parts.extend(f"  - {s}" for s in finding_summaries[:5])

        summary = "\n".join(summary_parts)

    modes_used = list(set(f.get("mode", "unknown") for f in findings))
    primary_mode = modes_used[0] if len(modes_used) == 1 else "mixed"

    return memory.save_session_summary(
        session_id=session_id,
        summary=summary,
        mode=primary_mode,
        finding_count=len(findings),
    )
