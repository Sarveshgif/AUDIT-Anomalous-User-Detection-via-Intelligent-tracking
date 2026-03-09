"""
AUDIT Pipeline — Section 1: Data Ingestion & Pre-processing
============================================================
Parser for user_behavior_ENHANCED.jsonl

Supports three run modes:
  --mode batch       Process entire file once and exit
  --mode checkpoint  Process only new lines since last run (persists byte offset)
  --mode tail        Continuously watch file and process new lines as they arrive

Usage:
  python audit_parser.py --file /path/to/user_behavior_ENHANCED.jsonl --mode batch
  python audit_parser.py --file /path/to/user_behavior_ENHANCED.jsonl --mode checkpoint
  python audit_parser.py --file /path/to/user_behavior_ENHANCED.jsonl --mode tail
"""

import json
import os
import time
import argparse
import logging
import pickle
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Iterator
import pandas as pd

# ── Logging ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("audit.parser")


# ── Schema ───────────────────────────────────────────────────────────────────

# Fields required by the roadmap (Section 1 — Feature Selection)
REQUIRED_FIELDS = {
    "timestamp", "event_type_id", "actor_name",
    "target_path", "hour", "day_of_week",
    "is_platform_binary", "session_id", "global_seq_num",
}

# Fields kept for context / grouping (not model features)
CONTEXT_FIELDS = {
    "event_type", "euid", "pid", "ppid",
    "actor_path", "signing_id", "target_name",
}

ALL_EXPECTED_FIELDS = REQUIRED_FIELDS | CONTEXT_FIELDS


@dataclass
class ParsedEvent:
    """
    A single parsed, validated event record.
    All roadmap-required fields are present and typed.
    Nullable fields (target_path, target_name) are explicitly Optional.
    """
    # --- Identifiers / grouping ---
    global_seq_num: int
    session_id: int
    timestamp: datetime

    # --- Model features ---
    event_type_id: int
    actor_name: str
    target_path: Optional[str]
    hour: int
    day_of_week: int
    is_platform_binary: bool

    # --- Context (not model features) ---
    event_type: str
    euid: int
    pid: int
    ppid: int
    actor_path: str
    signing_id: str
    target_name: Optional[str]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


# ── Parsing Utilities ─────────────────────────────────────────────────────────

class ParseError(Exception):
    """Raised when a line cannot be parsed or fails validation."""
    pass


def _parse_line(line: str, line_num: int) -> ParsedEvent:
    """
    Parse and validate a single JSONL line into a ParsedEvent.
    Raises ParseError on any failure so callers can log and continue.
    """
    line = line.strip()
    if not line:
        raise ParseError("empty line")

    try:
        raw: dict = json.loads(line)
    except json.JSONDecodeError as e:
        raise ParseError(f"invalid JSON: {e}") from e

    # Check for missing required fields
    missing = REQUIRED_FIELDS - raw.keys()
    if missing:
        raise ParseError(f"missing required fields: {missing}")

    # Warn about unexpected extra fields (schema drift)
    unexpected = raw.keys() - ALL_EXPECTED_FIELDS
    if unexpected:
        log.debug("Line %d — unexpected fields (schema drift?): %s", line_num, unexpected)

    # Parse timestamp — nanosecond precision in source, Python datetime handles up to microseconds
    try:
        ts_str = raw["timestamp"]
        # Truncate nanoseconds to microseconds for Python datetime compatibility
        if "." in ts_str:
            base, frac_and_tz = ts_str.split(".", 1)
            # Separate fractional seconds from timezone (Z or +offset)
            if "Z" in frac_and_tz:
                frac, tz = frac_and_tz.split("Z", 1)
                tz = "Z"
            elif "+" in frac_and_tz:
                frac, tz = frac_and_tz.split("+", 1)
                tz = "+" + tz
            else:
                frac, tz = frac_and_tz, ""
            frac = frac[:6].ljust(6, "0")  # truncate/pad to microseconds
            ts_str = f"{base}.{frac}{tz}"

        # Replace trailing Z with +00:00 for fromisoformat compatibility
        ts_str = ts_str.replace("Z", "+00:00")
        timestamp = datetime.fromisoformat(ts_str)
    except (ValueError, KeyError) as e:
        raise ParseError(f"bad timestamp '{raw.get('timestamp')}': {e}") from e

    # Validate hour and day_of_week ranges
    hour = int(raw["hour"])
    if not (0 <= hour <= 23):
        raise ParseError(f"hour out of range: {hour}")
    dow = int(raw["day_of_week"])
    if not (0 <= dow <= 6):
        raise ParseError(f"day_of_week out of range: {dow}")

    return ParsedEvent(
        global_seq_num   = int(raw["global_seq_num"]),
        session_id       = int(raw["session_id"]),
        timestamp        = timestamp,
        event_type_id    = int(raw["event_type_id"]),
        actor_name       = str(raw["actor_name"]),
        target_path      = raw.get("target_path"),       # nullable
        hour             = hour,
        day_of_week      = dow,
        is_platform_binary = bool(raw["is_platform_binary"]),
        event_type       = str(raw.get("event_type", "")),
        euid             = int(raw.get("euid", -1)),
        pid              = int(raw.get("pid", -1)),
        ppid             = int(raw.get("ppid", -1)),
        actor_path       = str(raw.get("actor_path", "")),
        signing_id       = str(raw.get("signing_id", "")),
        target_name      = raw.get("target_name"),       # nullable
    )


# ── File Readers ──────────────────────────────────────────────────────────────

def _iter_lines_from_offset(filepath: Path, start_offset: int = 0) -> Iterator[tuple[int, str, int]]:
    """
    Yield (line_number, line_text, end_byte_offset) for each complete line
    starting from start_offset. Skips any incomplete final line (partial write).
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        fh.seek(start_offset)
        line_num = 0
        while True:
            pos_before = fh.tell()
            line = fh.readline()
            if not line:
                break
            # Only yield complete lines (end with newline)
            if line.endswith("\n"):
                line_num += 1
                yield line_num, line, fh.tell()
            else:
                # Partial last line — stop here; next run will re-read from pos_before
                log.debug("Partial line at offset %d — skipping (mid-write)", pos_before)
                break


# ── Checkpoint Persistence ────────────────────────────────────────────────────

CHECKPOINT_FILE = Path(".audit_parser_checkpoint.pkl")


def _load_checkpoint() -> int:
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "rb") as f:
            data = pickle.load(f)
            offset = data.get("byte_offset", 0)
            log.info("Checkpoint loaded — resuming from byte offset %d", offset)
            return offset
    return 0


def _save_checkpoint(byte_offset: int) -> None:
    with open(CHECKPOINT_FILE, "wb") as f:
        pickle.dump({"byte_offset": byte_offset, "saved_at": datetime.now()}, f)
    log.debug("Checkpoint saved at byte offset %d", byte_offset)


# ── Batch Processing ──────────────────────────────────────────────────────────

class BatchStats:
    def __init__(self):
        self.total_lines   = 0
        self.parsed_ok     = 0
        self.dropped       = 0
        self.drop_reasons  = {}

    def record_drop(self, reason: str):
        self.dropped += 1
        key = reason.split(":")[0].strip()  # group by error type
        self.drop_reasons[key] = self.drop_reasons.get(key, 0) + 1

    @property
    def drop_rate(self) -> float:
        return self.dropped / self.total_lines if self.total_lines else 0.0

    def report(self):
        log.info("─" * 60)
        log.info("Parse Summary")
        log.info("  Total lines read : %d", self.total_lines)
        log.info("  Parsed OK        : %d", self.parsed_ok)
        log.info("  Dropped          : %d  (drop rate: %.2f%%)", self.dropped, self.drop_rate * 100)
        if self.drop_reasons:
            log.info("  Drop breakdown   :")
            for reason, count in sorted(self.drop_reasons.items(), key=lambda x: -x[1]):
                log.info("    %-40s %d", reason, count)
        log.info("─" * 60)


def process_events(events: list[ParsedEvent]) -> pd.DataFrame:
    """
    Convert a list of ParsedEvent objects into a Pandas DataFrame.
    Applies final post-processing:
      - Sort by timestamp (ascending) within each session
      - Compute inter-event delta (Δt in seconds) per session — used by Time2Vec
      - Flag null target_path rows (they are valid, e.g. exit events)
    """
    if not events:
        return pd.DataFrame()

    df = pd.DataFrame([e.to_dict() for e in events])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df.sort_values(["session_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Inter-event time delta (Δt) per session — required for Time2Vec in Section 3
    df["delta_t_seconds"] = (
        df.groupby("session_id")["timestamp"]
        .diff()
        .dt.total_seconds()
        .fillna(0.0)
    )

    # Null target_path flag — useful for downstream masking
    df["target_path_null"] = df["target_path"].isna()

    return df


# ── Run Modes ─────────────────────────────────────────────────────────────────

def run_batch(filepath: Path) -> pd.DataFrame:
    """Process entire file once, return DataFrame, print stats."""
    log.info("MODE: batch — processing %s", filepath)
    stats = BatchStats()
    events = []

    for line_num, line, _ in _iter_lines_from_offset(filepath, start_offset=0):
        stats.total_lines += 1
        try:
            event = _parse_line(line, line_num)
            events.append(event)
            stats.parsed_ok += 1
        except ParseError as e:
            log.warning("Line %d dropped — %s", line_num, e)
            stats.record_drop(str(e))

    stats.report()
    df = process_events(events)
    log.info("DataFrame shape: %s", df.shape)
    return df


def run_checkpoint(filepath: Path) -> pd.DataFrame:
    """Process only new lines since last checkpoint, save new offset."""
    log.info("MODE: checkpoint — processing %s", filepath)
    offset = _load_checkpoint()
    stats = BatchStats()
    events = []
    last_offset = offset

    for line_num, line, end_offset in _iter_lines_from_offset(filepath, start_offset=offset):
        stats.total_lines += 1
        try:
            event = _parse_line(line, line_num)
            events.append(event)
            stats.parsed_ok += 1
        except ParseError as e:
            log.warning("Line %d dropped — %s", line_num, e)
            stats.record_drop(str(e))
        last_offset = end_offset

    if last_offset > offset:
        _save_checkpoint(last_offset)

    stats.report()
    df = process_events(events)
    log.info("New events this run: %d | DataFrame shape: %s", len(events), df.shape)
    return df


def run_tail(filepath: Path, poll_interval: float = 1.0) -> None:
    """
    Continuously watch file for new lines. Processes and prints summaries.
    Ctrl+C to stop.
    """
    log.info("MODE: tail — watching %s  (poll every %.1fs, Ctrl+C to stop)", filepath, poll_interval)
    offset = 0
    batch_buffer = []

    try:
        while True:
            new_events = []
            stats = BatchStats()

            for line_num, line, end_offset in _iter_lines_from_offset(filepath, start_offset=offset):
                stats.total_lines += 1
                try:
                    event = _parse_line(line, line_num)
                    new_events.append(event)
                    stats.parsed_ok += 1
                except ParseError as e:
                    log.warning("Line %d dropped — %s", line_num, e)
                    stats.record_drop(str(e))
                offset = end_offset

            if new_events:
                batch_buffer.extend(new_events)
                log.info(
                    "Tail: +%d new events  |  total buffered: %d  |  drop rate: %.2f%%",
                    len(new_events), len(batch_buffer), stats.drop_rate * 100
                )

            time.sleep(poll_interval)

    except KeyboardInterrupt:
        log.info("Tail stopped. Total events buffered: %d", len(batch_buffer))
        if batch_buffer:
            df = process_events(batch_buffer)
            log.info("Final DataFrame shape: %s", df.shape)


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AUDIT Pipeline — Section 1: JSONL Ingestion & Pre-processing"
    )
    parser.add_argument(
        "--file", required=True,
        help="Path to user_behavior_ENHANCED.jsonl"
    )
    parser.add_argument(
        "--mode", choices=["batch", "checkpoint", "tail"], default="batch",
        help="Run mode: batch | checkpoint | tail  (default: batch)"
    )
    parser.add_argument(
        "--poll", type=float, default=1.0,
        help="Poll interval in seconds for tail mode (default: 1.0)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional path to save parsed DataFrame as CSV"
    )
    args = parser.parse_args()

    filepath = Path(args.file)
    if not filepath.exists():
        log.error("File not found: %s", filepath)
        return

    if args.mode == "batch":
        df = run_batch(filepath)
    elif args.mode == "checkpoint":
        df = run_checkpoint(filepath)
    elif args.mode == "tail":
        run_tail(filepath, poll_interval=args.poll)
        return

    if args.output and not df.empty:
        out_path = Path(args.output)
        df.to_csv(out_path, index=False)
        log.info("DataFrame saved to %s", out_path)

    # Preview
    if not df.empty:
        print("\n── DataFrame Preview (first 5 rows) ──────────────────────────────")
        print(df[["global_seq_num", "session_id", "actor_name",
                   "event_type", "target_path", "hour",
                   "day_of_week", "is_platform_binary",
                   "delta_t_seconds"]].head().to_string(index=False))
        print(f"\nTotal events loaded: {len(df)}")
        print(f"Unique sessions    : {df['session_id'].nunique()}")
        print(f"Unique actors      : {df['actor_name'].nunique()}")
        print(f"Event type IDs     : {sorted(df['event_type_id'].unique().tolist())}")
        print(f"Null target_path   : {df['target_path_null'].sum()} rows")
        print(f"Δt range (seconds) : {df['delta_t_seconds'].min():.3f} – {df['delta_t_seconds'].max():.3f}")


if __name__ == "__main__":
    main()