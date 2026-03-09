#!/usr/bin/env python3
"""
Part 1 — Enhanced eslogger stream processor.

Usage:
    sudo eslogger exec fork open rename exit pty_grant pty_close login_login \
        | python3 eslogger_enhanced.py [--min-euid 0] [--max-gb 10]

Writes enriched JSONL to user_behavior_dataset.jsonl.
Each line contains the flattened fields the downstream pipeline needs.
"""
import sys
import json
import os
import argparse
from datetime import datetime, timezone
from typing import Optional

# ── Helpers ─────────────────────────────────────────────────────────────

def _resolve(d: dict, dotpath: str):
    """Walk a nested dict by dot-separated keys. Returns None on miss."""
    for key in dotpath.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def detect_event_name(event_data: dict) -> str:
    """Return the first key in the 'event' dict — this is the event name."""
    for key in event_data:
        return key
    return "unknown"


def extract_target_path(event_name: str, event_body: dict) -> Optional[str]:
    """
    Given the event name and the body under that key,
    extract the most meaningful target path.
    """
    from config import EVENT_TARGET_PATHS

    spec = EVENT_TARGET_PATHS.get(event_name)
    if spec is None:
        return None

    if event_name == "lookup":
        # Special: join source_dir.path + relative_target
        source = _resolve(event_body, "source_dir.path") or ""
        rel    = event_body.get("relative_target", "")
        return os.path.join(source, rel) if rel else None

    # Generic single-path extraction — try each spec entry until one works
    for dotpath in spec:
        val = _resolve(event_body, dotpath)
        if val:
            return val
    return None


def normalize_path(path) -> Optional[str]:
    """Strip /private prefix, replace /Users/<name> with ~."""
    # 1. If path is None or not a string, return it as a string or None
    if path is None:
        return None
    if not isinstance(path, str):
        path = str(path)
        
    # 2. Clean up prefixes
    for prefix in ("/private/var", "/private/etc", "/private/tmp"):
        if path.startswith(prefix):
            path = path[len("/private"):]
            break
            
    # 3. Mask the specific username
    if path.startswith("/Users/"):
        parts = path.split("/")
        if len(parts) >= 3:
            parts[2] = "~"
            path = "/".join(parts)
    return path


def parse_timestamp(iso: str):
    """Return (hour_int, day_of_week_int) from an ISO timestamp."""
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return dt.hour, dt.weekday()  # weekday: 0=Mon … 6=Sun
    except Exception:
        return 0, 0


# ── Main loop ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-euid", type=int, default=0,
                        help="Drop events with euid below this (500 = human users only)")
    parser.add_argument("--max-gb", type=int, default=10)
    parser.add_argument("--output", type=str, default="user_behavior_dataset.jsonl")
    args = parser.parse_args()

    MAX_BYTES = args.max_gb * 1024**3
    UPDATE_EVERY = 100 * 1024**2   # 100 MB
    bytes_written = 0
    last_update   = 0

    print(f"[*] Enhanced eslogger collector → {args.output}  "
          f"(euid ≥ {args.min_euid}, max {args.max_gb} GB)")

    with open(args.output, "a") as out:
        for raw_line in sys.stdin:
            try:
                raw = json.loads(raw_line)

                # ── Filter by EUID ──────────────────────────────────
                euid = raw["process"]["audit_token"]["euid"]
                if euid < args.min_euid:
                    continue

                # ── Identify event ──────────────────────────────────
                event_data = raw.get("event", {})
                event_name = detect_event_name(event_data)
                event_body = event_data.get(event_name, {})

                # ── Extract target ──────────────────────────────────
                target_path = normalize_path(
                    extract_target_path(event_name, event_body)
                )

                # ── Extract actor info ──────────────────────────────
                actor_path = raw["process"]["executable"]["path"]
                actor_name = os.path.basename(actor_path)

                # ── Temporal features ───────────────────────────────
                timestamp = raw.get("time", "")
                hour, dow = parse_timestamp(timestamp)

                # ── Build enriched record ───────────────────────────
                record = {
                    "timestamp":      timestamp,
                    "event_type":     event_name,
                    "event_type_id":  raw.get("event_type"),
                    "euid":           euid,
                    "pid":            raw["process"]["audit_token"]["pid"],
                    "ppid":           raw["process"]["ppid"],
                    "session_id":     raw["process"]["audit_token"]["asid"],
                    "actor_path":     actor_path,
                    "actor_name":     actor_name,
                    "signing_id":     raw["process"].get("signing_id"),
                    "is_platform_binary": raw["process"].get("is_platform_binary", False),
                    "target_path":    target_path,
                    "target_name":    os.path.basename(target_path) if target_path else None,
                    "hour":           hour,
                    "day_of_week":    dow,
                    "global_seq_num": raw.get("global_seq_num"),
                }

                line = json.dumps(record) + "\n"
                size = len(line.encode("utf-8"))

                if bytes_written + size > MAX_BYTES:
                    print(f"\n[!] Reached {args.max_gb} GB limit.")
                    break

                out.write(line)
                bytes_written += size

                if bytes_written - last_update >= UPDATE_EVERY:
                    mb = bytes_written / 1024**2
                    print(f"[*] {mb:.1f} MB written …")
                    last_update = bytes_written

            except (json.JSONDecodeError, KeyError):
                continue
            except KeyboardInterrupt:
                print("\n[!] Interrupted. Exiting gracefully.")
                break

    print(f"[✓] Collection finished. {bytes_written/1024**2:.1f} MB total.")


if __name__ == "__main__":
    main()