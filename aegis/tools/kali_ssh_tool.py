"""
aegis/tools/kali_ssh_tool.py

SSH connection manager for Kali Linux.
All Red Team operations go through this — it is the only file
that knows how to talk to Kali.

Every offensive tool (nmap, gobuster, theHarvester, etc.)
calls kali_exec() from this module. Nothing else touches SSH directly.

Connection is persistent within a session — connect once, reuse.
Auto-reconnects if the connection drops.

Config comes from config.yaml or environment variables:
    KALI_HOST     — IP or hostname of Kali machine
    KALI_USER     — SSH username (default: kali)
    KALI_PORT     — SSH port (default: 22)
    KALI_KEY_PATH — path to private key file
    KALI_PASSWORD — password (use key auth instead, this is a fallback)
"""

from __future__ import annotations

import os
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("aegis.kali_ssh")

# ── Paramiko import ───────────────────────────────────────────────────────────

try:
    import paramiko
    _PARAMIKO_AVAILABLE = True
except ImportError:
    _PARAMIKO_AVAILABLE = False
    logger.warning(
        "paramiko not installed. SSH to Kali will not work.\n"
        "Install with: pip install paramiko"
    )


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class KaliConfig:
    host: str = field(default_factory=lambda: os.getenv("KALI_HOST", ""))
    user: str = field(default_factory=lambda: os.getenv("KALI_USER", "kali"))
    port: int = field(default_factory=lambda: int(os.getenv("KALI_PORT", "2222")))
    key_path: str = field(
        default_factory=lambda: os.getenv(
            "KALI_KEY_PATH",
            str(Path.home() / ".ssh" / "kali_aegis"),
        )
    )
    password: Optional[str] = field(
        default_factory=lambda: os.getenv("KALI_PASSWORD", None)
    )
    timeout: int = 30           # connection timeout seconds
    command_timeout: int = 300  # max seconds for any single command


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class KaliResult:
    command: str
    stdout: str
    stderr: str
    exit_code: int
    duration_seconds: float
    success: bool

    @property
    def output(self) -> str:
        """Combined stdout + stderr for convenience."""
        parts = []
        if self.stdout.strip():
            parts.append(self.stdout.strip())
        if self.stderr.strip():
            parts.append(f"[stderr] {self.stderr.strip()}")
        return "\n".join(parts) if parts else "(no output)"

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "exit_code": self.exit_code,
            "duration_seconds": round(self.duration_seconds, 2),
            "success": self.success,
            "output": self.output,
        }


# ── SSH Client ────────────────────────────────────────────────────────────────

class KaliSSHClient:
    """
    Persistent SSH connection to Kali.
    One instance per Aegis session.
    """

    def __init__(self, config: Optional[KaliConfig] = None):
        self.config = config or KaliConfig()
        self._client: Optional["paramiko.SSHClient"] = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        if not self._connected or self._client is None:
            return False
        transport = self._client.get_transport()
        return transport is not None and transport.is_active()

    def connect(self) -> bool:
        """
        Establishes SSH connection to Kali.
        Returns True on success, False on failure.
        Tries key auth first, falls back to password.
        """
        if not _PARAMIKO_AVAILABLE:
            logger.error("paramiko not installed — cannot connect to Kali")
            return False

        if not self.config.host:
            logger.error(
                "KALI_HOST not set. Set it in config.yaml or environment:\n"
                "  export KALI_HOST=192.168.1.x"
            )
            return False

        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

            connect_kwargs: dict = {
                "hostname": self.config.host,
                "username": self.config.user,
                "port": self.config.port,
                "timeout": self.config.timeout,
                "allow_agent": True,
                "look_for_keys": True,
            }

            # Try key auth first
            key_path = Path(self.config.key_path)
            if key_path.exists():
                connect_kwargs["key_filename"] = str(key_path)
                logger.info(f"Connecting to Kali at {self.config.host} using key {key_path}")
            elif self.config.password:
                connect_kwargs["password"] = self.config.password
                logger.info(f"Connecting to Kali at {self.config.host} using password auth")
            else:
                logger.warning(
                    f"No key at {key_path} and no password set.\n"
                    f"Generate a key with:\n"
                    f"  ssh-keygen -t ed25519 -f {key_path}\n"
                    f"  ssh-copy-id -i {key_path}.pub {self.config.user}@{self.config.host}"
                )
                # Still try — agent auth might work
                pass

            client.connect(**connect_kwargs)
            self._client = client
            self._connected = True
            logger.info(f"Connected to Kali at {self.config.host}:{self.config.port}")
            return True

        except paramiko.AuthenticationException:
            logger.error(
                f"Authentication failed for {self.config.user}@{self.config.host}\n"
                f"Check your key or password."
            )
            return False
        except paramiko.SSHException as e:
            logger.error(f"SSH error connecting to Kali: {e}")
            return False
        except OSError as e:
            logger.error(
                f"Cannot reach Kali at {self.config.host}:{self.config.port}\n"
                f"Check that Kali is running and SSH is enabled: {e}"
            )
            return False

    def disconnect(self) -> None:
        if self._client:
            self._client.close()
            self._client = None
        self._connected = False
        logger.info("Disconnected from Kali")

    def exec(
        self,
        command: str,
        timeout: Optional[int] = None,
        sudo: bool = False,
    ) -> KaliResult:
        """
        Executes a command on Kali and returns structured result.

        Args:
            command:  Shell command to run on Kali
            timeout:  Override default command timeout
            sudo:     Prepend sudo if True (requires NOPASSWD sudo on Kali)

        Returns:
            KaliResult with stdout, stderr, exit_code, duration
        """
        if sudo and not command.startswith("sudo"):
            command = f"sudo {command}"

        # Auto-reconnect if needed
        if not self.is_connected:
            logger.info("Connection lost — reconnecting to Kali...")
            if not self.connect():
                return KaliResult(
                    command=command,
                    stdout="",
                    stderr="Not connected to Kali. Check KALI_HOST configuration.",
                    exit_code=-1,
                    duration_seconds=0.0,
                    success=False,
                )

        effective_timeout = timeout or self.config.command_timeout
        start = time.time()

        try:
            stdin, stdout, stderr = self._client.exec_command(
                command,
                timeout=effective_timeout,
            )

            # Read output (blocking until command completes or times out)
            stdout_data = stdout.read().decode("utf-8", errors="replace")
            stderr_data = stderr.read().decode("utf-8", errors="replace")
            exit_code = stdout.channel.recv_exit_status()
            duration = time.time() - start

            result = KaliResult(
                command=command,
                stdout=stdout_data,
                stderr=stderr_data,
                exit_code=exit_code,
                duration_seconds=duration,
                success=(exit_code == 0),
            )

            logger.debug(
                f"Kali command: {command!r} "
                f"exit={exit_code} "
                f"duration={duration:.1f}s"
            )
            return result

        except Exception as e:
            duration = time.time() - start
            logger.error(f"Command failed on Kali: {command!r} — {e}")
            return KaliResult(
                command=command,
                stdout="",
                stderr=str(e),
                exit_code=-1,
                duration_seconds=duration,
                success=False,
            )

    def exec_stream(self, command: str, sudo: bool = False):
        """
        Generator that yields output lines as they arrive.
        Use for long-running commands (nmap large ranges, gobuster, etc.)
        where you want live output.

        Usage:
            for line in kali.exec_stream("nmap -sV 192.168.1.0/24"):
                print(line)
        """
        if sudo and not command.startswith("sudo"):
            command = f"sudo {command}"

        if not self.is_connected:
            if not self.connect():
                yield "[ERROR] Not connected to Kali"
                return

        try:
            transport = self._client.get_transport()
            channel = transport.open_session()
            channel.exec_command(command)

            buffer = ""
            while True:
                if channel.recv_ready():
                    chunk = channel.recv(4096).decode("utf-8", errors="replace")
                    buffer += chunk
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        yield line
                elif channel.exit_status_ready():
                    # Flush remaining buffer
                    if buffer:
                        yield buffer
                    break
                else:
                    time.sleep(0.05)

            channel.close()

        except Exception as e:
            yield f"[ERROR] Stream failed: {e}"

    def check_tool(self, tool_name: str) -> bool:
        """Returns True if a tool is available on Kali."""
        result = self.exec(f"which {tool_name}", timeout=5)
        return result.success and bool(result.stdout.strip())

    def get_kali_info(self) -> dict:
        """Returns basic Kali system info."""
        info = {}
        checks = {
            "hostname": "hostname",
            "ip": "hostname -I | awk '{print $1}'",
            "os": "cat /etc/os-release | grep PRETTY_NAME | cut -d= -f2",
            "whoami": "whoami",
            "uptime": "uptime -p",
        }
        for key, cmd in checks.items():
            result = self.exec(cmd, timeout=5)
            info[key] = result.stdout.strip() if result.success else "unknown"
        return info


# ── Module-level singleton ────────────────────────────────────────────────────
# One connection shared across all tool calls in a session

_session: Optional[KaliSSHClient] = None


def get_session(config: Optional[KaliConfig] = None) -> KaliSSHClient:
    """
    Returns the module-level Kali SSH session.
    Creates and connects it on first call.
    """
    global _session
    if _session is None:
        _session = KaliSSHClient(config)
    return _session


def kali_exec(
    command: str,
    timeout: Optional[int] = None,
    sudo: bool = False,
    config: Optional[KaliConfig] = None,
) -> KaliResult:
    """
    Module-level convenience function.
    All offensive tools call this — they never instantiate KaliSSHClient directly.

    Usage:
        from aegis.tools.kali_ssh_tool import kali_exec

        result = kali_exec("nmap -sV -p 80,443 192.168.1.1")
        print(result.output)
    """
    session = get_session(config)
    if not session.is_connected:
        session.connect()
    return session.exec(command, timeout=timeout, sudo=sudo)


def kali_exec_stream(command: str, sudo: bool = False, config: Optional[KaliConfig] = None):
    """
    Module-level streaming convenience function.
    Use for long-running commands where you want live output.
    """
    session = get_session(config)
    if not session.is_connected:
        session.connect()
    yield from session.exec_stream(command, sudo=sudo)


def kali_connected() -> bool:
    """Quick check — is Kali reachable right now?"""
    global _session
    return _session is not None and _session.is_connected


def kali_disconnect() -> None:
    """Cleanly close the SSH session. Call at end of session."""
    global _session
    if _session:
        _session.disconnect()
        _session = None
