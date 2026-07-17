#!/usr/bin/env python3
"""
aegis_monitor.py

A background monitoring daemon that watches system logs (/var/log/auth.log,
/var/log/syslog) and monitors critical system file integrity.
Writes structured alert logs to logs/aegis_alerts.jsonl.
"""

import os
import sys
import time
import json
import hashlib

import re
import argparse
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict, deque

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
ALERTS_FILE = LOGS_DIR / "aegis_alerts.jsonl"

# File Integrity Targets
MONITOR_FILES = {
    "/etc/passwd": "System user directory",
    "/etc/hosts": "Local DNS mapping",
}

# Brute Force Window (60 seconds)
BRUTE_FORCE_WINDOW = 60
BRUTE_FORCE_THRESHOLD = 5

class AegisMonitor:
    def __init__(self):
        self.baselines = {}
        self.ssh_failures = defaultdict(deque)  # ip -> timestamps
        self.user_failures = defaultdict(deque) # user -> timestamps
        
        # Ensure log directory exists
        LOGS_DIR.mkdir(exist_ok=True)
        
    def log_alert(self, source, event_type, message, severity="info", metadata=None):
        alert = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "type": event_type,
            "message": message,
            "severity": severity,
            "metadata": metadata or {}
        }
        print(f"[{severity.upper()}] {source}: {message}")
        try:
            with open(ALERTS_FILE, "a") as f:
                f.write(json.dumps(alert) + "\n")
        except Exception as e:
            print(f"Error writing alert: {e}", file=sys.stderr)

    def init_integrity_baselines(self):
        for path in MONITOR_FILES:
            if os.path.exists(path):
                try:
                    self.baselines[path] = self.hash_file(path)
                    print(f"Integrity baseline initialized for {path} ({self.baselines[path][:12]}...)")
                except Exception as e:
                    print(f"Failed to initialize baseline for {path}: {e}", file=sys.stderr)

    def check_integrity(self):
        for path, description in MONITOR_FILES.items():
            if os.path.exists(path):
                try:
                    current_hash = self.hash_file(path)
                    if path in self.baselines and self.baselines[path] != current_hash:
                        self.log_alert(
                            source="integrity",
                            event_type="file_modified",
                            message=f"Critical system file modified: {path} ({description})",
                            severity="high",
                            metadata={"file_path": path, "description": description}
                        )
                        # Update baseline to prevent alert flooding
                        self.baselines[path] = current_hash
                except Exception as e:
                    pass

    def hash_file(self, path):
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def parse_auth_line(self, line):
        # 1. SSH login failures
        # Format: Failed password for invalid user root from 192.168.1.1 port 22 ssh2
        # Format: Failed password for rohith from 192.168.1.1 port 22 ssh2
        if "Failed password for" in line:
            user = "unknown"
            ip = "unknown"
            # Extract user
            match_user = re.search(r"for (?:invalid user )?(\S+)", line)
            if match_user:
                user = match_user.group(1)
            # Extract IP
            match_ip = re.search(r"from (\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})", line)
            if match_ip:
                ip = match_ip.group(1)
                
            self.track_ssh_failure(ip, user, line)
            
        # 2. SSH successful login
        elif "Accepted password" in line or "Accepted publickey" in line:
            user = "unknown"
            ip = "unknown"
            match_user = re.search(r"for (\S+)", line)
            if match_user:
                user = match_user.group(1)
            match_ip = re.search(r"from (\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})", line)
            if match_ip:
                ip = match_ip.group(1)
                
            self.log_alert(
                source="auth.log",
                event_type="ssh_login_success",
                message=f"Successful SSH login for {user} from {ip}",
                severity="medium",
                metadata={"user": user, "ip": ip}
            )
            
        # 3. Sudo executions
        # Format: rohith : TTY=pts/1 ; PWD=/home/rohith ; USER=root ; COMMAND=/usr/bin/id
        elif "COMMAND=" in line and "sudo:" in line:
            user_match = re.search(r"sudo:\s+(\S+)\s+:", line)
            cmd_match = re.search(r"COMMAND=(.+)$", line)
            
            user = user_match.group(1) if user_match else "unknown"
            cmd = cmd_match.group(1) if cmd_match else "unknown"
            
            self.log_alert(
                source="auth.log",
                event_type="sudo_command",
                message=f"User {user} executed: sudo {cmd}",
                severity="low",
                metadata={"user": user, "command": cmd}
            )

    def track_ssh_failure(self, ip, user, raw_line):
        now = time.time()
        
        # Log individual failure
        self.log_alert(
            source="auth.log",
            event_type="ssh_login_failure",
            message=f"Failed SSH login attempt for {user} from {ip}",
            severity="medium",
            metadata={"user": user, "ip": ip}
        )
        
        # Check brute force by IP
        if ip != "unknown":
            self.ssh_failures[ip].append(now)
            # Remove timestamps outside window
            while self.ssh_failures[ip] and self.ssh_failures[ip][0] < now - BRUTE_FORCE_WINDOW:
                self.ssh_failures[ip].popleft()
            
            if len(self.ssh_failures[ip]) >= BRUTE_FORCE_THRESHOLD:
                self.log_alert(
                    source="auth.log",
                    event_type="brute_force_detected",
                    message=f"Brute force SSH attack detected from IP {ip} ({len(self.ssh_failures[ip])} attempts)",
                    severity="high",
                    metadata={"ip": ip, "attempts": len(self.ssh_failures[ip])}
                )
                # Reset counts to avoid continuous alerting
                self.ssh_failures[ip].clear()

    def parse_syslog_line(self, line):
        # 1. OOM Killer
        if "Out of memory" in line or "oom_reaper" in line or "Killed process" in line:
            self.log_alert(
                source="syslog",
                event_type="oom_killer",
                message=f"Kernel Out-Of-Memory (OOM) killer triggered: {line.strip()}",
                severity="high"
            )
            
        # 2. USB Devices
        elif "New USB device found" in line or "usb-storage" in line:
            dev_match = re.search(r"Product: (.*)$", line)
            dev_name = dev_match.group(1) if dev_match else "Unknown USB Device"
            self.log_alert(
                source="syslog",
                event_type="usb_device_inserted",
                message=f"USB Storage device insertion detected: {dev_name}",
                severity="medium",
                metadata={"device_name": dev_name}
            )

        # 3. Failed services
        elif "failed" in line.lower() and "systemd" in line:
            service_match = re.search(r"(\S+\.service): Failed", line, re.I)
            if service_match:
                service = service_match.group(1)
                self.log_alert(
                    source="syslog",
                    event_type="service_failure",
                    message=f"System service failed: {service}",
                    severity="medium",
                    metadata={"service": service}
                )

    def generate_mock_events(self):
        """Helper to populate mock SOC events for development/testing."""
        print("Generating mock security events in logs/aegis_alerts.jsonl...")
        mock_events = [
            ("auth.log", "ssh_login_failure", "Failed SSH login attempt for admin from 198.51.100.12", "medium", {"user": "admin", "ip": "198.51.100.12"}),
            ("auth.log", "ssh_login_failure", "Failed SSH login attempt for admin from 198.51.100.12", "medium", {"user": "admin", "ip": "198.51.100.12"}),
            ("auth.log", "ssh_login_failure", "Failed SSH login attempt for admin from 198.51.100.12", "medium", {"user": "admin", "ip": "198.51.100.12"}),
            ("auth.log", "ssh_login_failure", "Failed SSH login attempt for admin from 198.51.100.12", "medium", {"user": "admin", "ip": "198.51.100.12"}),
            ("auth.log", "ssh_login_failure", "Failed SSH login attempt for admin from 198.51.100.12", "medium", {"user": "admin", "ip": "198.51.100.12"}),
            ("auth.log", "brute_force_detected", "Brute force SSH attack detected from IP 198.51.100.12 (5 attempts)", "high", {"ip": "198.51.100.12", "attempts": 5}),
            ("auth.log", "ssh_login_success", "Successful SSH login for rohith from 192.168.1.15", "medium", {"user": "rohith", "ip": "192.168.1.15"}),
            ("auth.log", "sudo_command", "User rohith executed: sudo systemctl restart nginx", "low", {"user": "rohith", "command": "systemctl restart nginx"}),
            ("syslog", "usb_device_inserted", "USB Storage device insertion detected: Cruzer Blade", "medium", {"device_name": "Cruzer Blade"}),
            ("syslog", "oom_killer", "Kernel Out-Of-Memory (OOM) killer triggered: Killed process 41024 (python3)", "high", {}),
            ("syslog", "service_failure", "System service failed: apache2.service", "medium", {"service": "apache2.service"}),
            ("integrity", "file_modified", "Critical system file modified: /etc/hosts (Local DNS mapping)", "high", {"file_path": "/etc/hosts"})
        ]
        
        for source, etype, msg, sev, meta in mock_events:
            self.log_alert(source, etype, msg, sev, meta)
        print("Mock event generation complete.")

    def run(self):
        print("Aegis SOC Monitor Daemon started.")
        self.init_integrity_baselines()
        
        auth_path = "/var/log/auth.log"
        syslog_path = "/var/log/syslog"
        
        # Open files and seek to the end
        auth_file = open(auth_path, "r", errors="ignore") if os.path.exists(auth_path) else None
        syslog_file = open(syslog_path, "r", errors="ignore") if os.path.exists(syslog_path) else None
        
        if auth_file:
            auth_file.seek(0, 2)
        if syslog_file:
            syslog_file.seek(0, 2)
            
        last_integrity_check = 0
        
        try:
            while True:
                now = time.time()
                
                # Check integrity every 10 seconds
                if now - last_integrity_check >= 10:
                    self.check_integrity()
                    last_integrity_check = now
                
                # Check auth.log
                if auth_file:
                    line = auth_file.readline()
                    if line:
                        self.parse_auth_line(line)
                        continue
                        
                # Check syslog
                if syslog_file:
                    line = syslog_file.readline()
                    if line:
                        self.parse_syslog_line(line)
                        continue
                
                # Sleep briefly if no new log lines
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\nAegis SOC Monitor Daemon stopping.")
        finally:
            if auth_file:
                auth_file.close()
            if syslog_file:
                syslog_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aegis Blue Team SOC Monitor Daemon")
    parser.add_argument("--mock", action="store_true", help="Generate mock security events for testing")
    parser.add_argument("--daemon", action="store_true", help="Run the log parser loop")
    args = parser.parse_args()
    
    monitor = AegisMonitor()
    if args.mock:
        monitor.generate_mock_events()
    elif args.daemon:
        monitor.run()
    else:
        parser.print_help()
