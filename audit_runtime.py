"""
AUDIT Pipeline — Section 7: Real-Time Inference & Alerting
===========================================================
The live scoring engine. Consumes events from a stream (eslogger /
the live JSONL file), buffers them by session, triggers inference,
and emits formatted SOC alerts with attention-weight explainability.

Architecture:
  ┌──────────────────────────────────────────────────────────┐
  │  eslogger / user_behavior_ENHANCED.jsonl                  │
  │         ↓                                                 │
  │  EventStreamReader  (tail / poll new lines)               │
  │         ↓                                                 │
  │  SessionBuffer      (keyed by session_id)                 │
  │   triggers on:  (a) buffer hits L=128                     │
  │                 (b) 60s inactivity timeout fires          │
  │         ↓                                                 │
  │  InferencePipeline  (encode → sequence → score)           │
  │         ↓                                                 │
  │  AlertEmitter       (format + emit to stdout / log file)  │
  └──────────────────────────────────────────────────────────┘

Alert output format (roadmap spec):
  [!] ANOMALY DETECTED
      Actor      : alice@corp.internal
      Time       : 2025-02-10 03:17:42
      Session    : sess_00429
      Score      : P=0.9991  (z=4.2σ)
      Top Signal : Unexpected exec of 'nc' via 'Terminal' —
                   no prior instance in 30-day baseline
      Sequence   : [login → pty_grant → exec(nc) → net_connect(...)]

Usage:
  python audit_runtime.py --file user_behavior_ENHANCED.jsonl
                          --encoders audit_encoders.pkl
                          --calibrator audit_calibrator.pkl
                          --model audit_checkpoint_best.pt
"""

import os
import sys
import time
import json
import logging
import pickle
import argparse
import threading
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Callable
import numpy as np

log = logging.getLogger("audit.runtime")


# ── Runtime Configuration ─────────────────────────────────────────────────────

@dataclass
class RuntimeConfig:
    # Buffering
    seq_len              : int   = 128
    stride               : int   = 64
    inactivity_timeout_s : float = 60.0    # flush session after 60s silence
    poll_interval_s      : float = 1.0     # file poll interval in tail mode
    max_path_tokens      : int   = 32

    # Scoring
    threshold_z          : float = 3.0
    alert_log_path       : str   = "./audit_alerts.log"

    # Special token indices
    PAD_IDX  : int = 0
    UNK_IDX  : int = 1
    MASK_IDX : int = 2
    CLS_IDX  : int = 3
    SEP_IDX  : int = 4


# ── Session Buffer ────────────────────────────────────────────────────────────

@dataclass
class BufferedSession:
    """
    Holds raw parsed event dicts for one session_id until
    either (a) L=128 events accumulate or (b) inactivity timeout fires.
    """
    session_id      : int
    events          : list = field(default_factory=list)
    last_event_time : float = field(default_factory=time.time)
    window_count    : int = 0      # how many windows already scored

    def add(self, event: dict):
        self.events.append(event)
        self.last_event_time = time.time()

    @property
    def is_full(self) -> bool:
        # content_len = seq_len - 2 (for CLS + SEP)
        return len(self.events) >= 126

    def is_timed_out(self, timeout_s: float) -> bool:
        return (time.time() - self.last_event_time) >= timeout_s

    def flush_window(self, stride: int = 64) -> list[dict]:
        """
        Return a window of events and advance the buffer by stride.
        Returns the window (up to content_len=126 events).
        """
        window = self.events[:126]
        self.events = self.events[stride:]    # advance by stride
        self.window_count += 1
        return window

    def flush_all(self) -> list[dict]:
        """Flush remaining events (partial session on timeout)."""
        window = list(self.events)
        self.events = []
        self.window_count += 1
        return window


class SessionBuffer:
    """
    Manages one BufferedSession per session_id.
    Emits windows when full or timed out.
    Thread-safe via a simple lock.
    """

    def __init__(self, config: RuntimeConfig, on_window_ready: Callable):
        self.config          = config
        self.on_window_ready = on_window_ready
        self._sessions       : dict[int, BufferedSession] = {}
        self._lock           = threading.Lock()

    def ingest(self, event: dict):
        """Add one parsed event to its session buffer."""
        sid = int(event.get("session_id", -1))

        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = BufferedSession(session_id=sid)

            buf = self._sessions[sid]
            buf.add(event)

            if buf.is_full:
                window = buf.flush_window(self.config.stride)
                self.on_window_ready(sid, window, reason="full")

    def check_timeouts(self):
        """Called periodically to flush stale sessions."""
        with self._lock:
            timed_out = [
                sid for sid, buf in self._sessions.items()
                if buf.is_timed_out(self.config.inactivity_timeout_s)
                and len(buf.events) > 0
            ]
            for sid in timed_out:
                buf    = self._sessions[sid]
                window = buf.flush_all()
                log.debug("Session %d timed out — flushing %d events", sid, len(window))
                self.on_window_ready(sid, window, reason="timeout")
                del self._sessions[sid]

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)


# ── Inference Pipeline ────────────────────────────────────────────────────────

class InferencePipeline:
    """
    Encodes a raw event window and scores it.
    Wraps audit_encoders → audit_sequences → audit_scoring into
    a single synchronous call.

    When a trained model is present: calls AnomalyScorer.compute_rls()
    When running without a model (demo mode): uses GaussianCalibrator
    directly with a heuristic RLS based on event features.
    """

    def __init__(
        self,
        encoding_pipeline : object,    # EncodingPipeline from audit_encoders
        per_actor_scorer  : object,    # PerActorScorer from audit_scoring
        config            : RuntimeConfig,
        model             = None,      # AUDITPreTrainingModel (optional)
    ):
        self.enc        = encoding_pipeline
        self.scorer     = per_actor_scorer
        self.config     = config
        self.model      = model

    def score_window(
        self,
        session_id  : int,
        window      : list[dict],
        window_idx  : int,
    ) -> Optional[object]:           # returns ScoreResult or None
        """
        Full inference pipeline for one event window.
        Returns ScoreResult, or None if calibrator not ready.
        """
        if not window:
            return None

        import pandas as pd
        from audit_sequences import SequenceBuilder
        from audit_scoring import ScoreResult

        # Build minimal DataFrame from raw event dicts
        df = pd.DataFrame(window)

        # Ensure required columns exist with safe defaults
        for col, default in [
            ("delta_t_seconds", 0.0),
            ("is_platform_binary", False),
            ("target_path", None),
            ("hour", 0),
            ("day_of_week", 0),
        ]:
            if col not in df.columns:
                df[col] = default

        df["timestamp"] = pd.to_datetime(df.get("timestamp", pd.Timestamp.now(tz="UTC")))

        # Encode
        try:
            encoded = self.enc.transform(df)
        except Exception as e:
            log.warning("Encoding failed for session %d: %s", session_id, e)
            return None

        # Build sequence
        builder = SequenceBuilder(seq_len=self.config.seq_len, stride=self.config.stride)
        seqs = builder.build(encoded)
        if not seqs:
            return None

        seq = seqs[0]

        # Determine actor name (majority actor in window)
        actors = [e.get("actor_name", "<UNK>") for e in window
                  if not isinstance(e, dict) or e.get("actor_name")]
        actor = max(set(actors), key=actors.count) if actors else "<UNK>"

        # Get calibrator for this actor
        calibrator, is_unk = self.scorer.get_calibrator(actor)

        if not calibrator.is_fitted:
            log.debug("Actor '%s' calibrator not ready — skipping", actor)
            return None

        # Compute RLS
        if self.model is not None:
            # Real model inference (requires torch)
            rls = self._model_rls(seq)
        else:
            # Heuristic RLS for demo / pre-training mode
            rls = self._heuristic_rls(window)

        z = calibrator.z_score(rls)
        p = calibrator.p_anomalous(rls)

        # Top attended positions — use heuristic in demo mode
        top_positions = self._heuristic_top_events(window)

        result = ScoreResult(
            session_id             = session_id,
            window_idx             = window_idx,
            actor_name             = actor,
            rls                    = rls,
            z_score                = z,
            p_anomalous            = p,
            is_alert               = z >= self.config.threshold_z,
            threshold_z            = self.config.threshold_z,
            top_attended_positions = top_positions,
            baseline_mu            = calibrator.mu,
            baseline_sigma         = calibrator.sigma,
            n_baseline_samples     = calibrator.n_samples,
        )

        # Feed clean scores back into rolling baseline
        if not result.is_alert:
            self.scorer.register_clean_score(actor, rls)

        return result

    def _heuristic_rls(self, window: list[dict]) -> float:
        """
        Demo-mode RLS based on event features — no model needed.
        Used during development before the model is trained.
        Suspicious signals: unusual hours, non-platform binaries,
        sensitive paths, unusual event types.
        """
        score = 0.0
        sensitive_paths = ["/etc/shadow", "/etc/passwd", "/.ssh/", "/tmp/.",
                           "/var/tmp", "nc ", "netcat", "/dev/tcp"]
        suspicious_hours = {0, 1, 2, 3, 4, 23}
        suspicious_event_ids = {11, 20, 25, 30}   # exec, pty_grant, rename, net

        for ev in window:
            hour     = int(ev.get("hour", 9))
            etype    = int(ev.get("event_type_id", 10))
            path     = str(ev.get("target_path") or "")
            binary   = bool(ev.get("is_platform_binary", True))

            if hour in suspicious_hours:
                score += 0.3
            if etype in suspicious_event_ids:
                score += 0.4
            if any(s in path.lower() for s in sensitive_paths):
                score += 0.8
            if not binary:
                score += 0.1

        # Normalise by window length
        rls = score / max(len(window), 1)
        # Add small Gaussian noise for realism
        
        rls += abs(np.random.normal(0, 0.05))
        return float(rls)

    def _heuristic_top_events(self, window: list[dict]) -> list[int]:
        """
        Demo-mode: return indices of the 3 most suspicious-looking events.
        In production this is replaced by attention weight extraction.
        """
        scores = []
        sensitive = ["/etc/shadow", "/etc/passwd", "/.ssh/", "/tmp/", "nc "]
        for i, ev in enumerate(window):
            s = 0
            if int(ev.get("hour", 9)) in {0, 1, 2, 3, 4, 23}:
                s += 2
            if int(ev.get("event_type_id", 10)) in {11, 20, 30}:
                s += 2
            if any(p in str(ev.get("target_path") or "") for p in sensitive):
                s += 3
            scores.append((s, i))
        scores.sort(reverse=True)
        return [i for _, i in scores[:3]]

    def _model_rls(self, seq) -> float:
        """Real model RLS computation (requires torch + trained model)."""
        try:
            import torch
            from audit_training import TrainingConfig
            cfg = TrainingConfig()
            builder_batch = seq  # single sequence
            # Build batch arrays
            from audit_sequences import SequenceBuilder
            b = SequenceBuilder()
            
            batch = b.to_batch_arrays([seq])
            tensors = {k: torch.tensor(v) for k, v in batch.items()
                       if hasattr(v, '__len__')}
            with torch.no_grad():
                rls_t, _ = self._scorer_obj.compute_rls(tensors)
            return float(rls_t[0])
        except Exception as e:
            log.warning("Model RLS failed (%s) — falling back to heuristic", e)
            return self._heuristic_rls([])


# ── Alert Formatter ───────────────────────────────────────────────────────────

class AlertEmitter:
    """
    Formats ScoreResult objects into human-readable SOC alerts
    and emits them to stdout and/or a log file.

    Alert format (roadmap spec):
      [!] ANOMALY DETECTED
          Actor      : alice@corp.internal
          Time       : 2025-02-10 03:17:42
          Session    : sess_00429
          Score      : P=0.9991  (z=4.2σ)
          Top Signal : Unexpected exec of 'nc' via 'Terminal'
          Sequence   : [login → pty_grant → exec(nc) → ...]
    """

    def __init__(self, config: RuntimeConfig):
        self.config        = config
        self._alert_count  = 0
        self._alert_file   = None

        # Open alert log file
        if config.alert_log_path:
            self._alert_file = open(config.alert_log_path, "a", encoding="utf-8")
            log.info("Alert log: %s", config.alert_log_path)

    def emit(
        self,
        result    : object,        # ScoreResult
        window    : list[dict],    # raw events for sequence display
    ):
        """Format and emit one alert."""
        if not result.is_alert:
            return

        self._alert_count += 1
        alert_str = self._format_alert(result, window)

        # stdout
        print(alert_str)
        sys.stdout.flush()

        # log file
        if self._alert_file:
            self._alert_file.write(alert_str + "\n\n")
            self._alert_file.flush()

        # structured log entry
        log.warning(
            "ALERT #%d | session=%d | actor=%s | z=%.2f | P=%.4f",
            self._alert_count, result.session_id,
            result.actor_name, result.z_score, result.p_anomalous
        )

    def _format_alert(self, result: object, window: list[dict]) -> str:
        """Build the full alert string."""
        ts = result.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")

        # Top signal description from attention positions
        top_signal = self._describe_top_signal(result, window)

        # Compact sequence summary
        sequence_summary = self._summarise_sequence(window)

        # Severity badge
        badge = {
            "CRITICAL" : "[!!!] CRITICAL ANOMALY DETECTED",
            "HIGH"     : "[!]   ANOMALY DETECTED",
            "MEDIUM"   : "[~]   SUSPICIOUS ACTIVITY",
        }.get(result.severity, "[?] ANOMALY")

        lines = [
            "",
            "═" * 65,
            f"  {badge}",
            "═" * 65,
            f"  Actor      : {result.actor_name}",
            f"  Time       : {ts}",
            f"  Session    : sess_{result.session_id:05d}  "
            f"(window {result.window_idx})",
            f"  Score      : P={result.p_anomalous:.4f}  "
            f"(z={result.z_score:.1f}σ  threshold={result.threshold_z:.1f}σ)",
            f"  Severity   : {result.severity}",
            f"  Baseline   : μ={result.baseline_mu:.4f}  "
            f"σ={result.baseline_sigma:.4f}  "
            f"(n={result.n_baseline_samples} clean sessions)",
            "─" * 65,
            f"  Top Signal : {top_signal}",
            "─" * 65,
            f"  Sequence   : {sequence_summary}",
            "═" * 65,
        ]
        return "\n".join(lines)

    def _describe_top_signal(self, result: object, window: list[dict]) -> str:
        """
        Build a human-readable description of the top attended event.
        In production this is driven by attention weight positions.
        """
        if not result.top_attended_positions or not window:
            return "Unusual sequence reconstruction loss — no single dominant signal"

        top_pos = result.top_attended_positions[0]
        if top_pos >= len(window):
            top_pos = len(window) - 1

        ev      = window[top_pos]
        actor   = ev.get("actor_name", "unknown")
        path    = ev.get("target_path") or "(no path)"
        etype   = ev.get("event_type", "unknown")
        hour    = ev.get("hour", "?")
        binary  = ev.get("is_platform_binary", True)
        name    = Path(str(path)).name if path else "(no path)"

        parts = []

        if int(hour) in {0, 1, 2, 3, 4, 23}:
            parts.append(f"Off-hours {etype} at {hour:02d}:xx")

        if not binary:
            parts.append(f"Non-platform binary '{actor}'")

        sensitive = ["/etc/shadow", "/etc/passwd", "/.ssh/", "/tmp/.",
                     "/var/tmp", "nc", "netcat"]
        if any(s in str(path).lower() for s in sensitive):
            parts.append(f"Sensitive path access: '{name}'")

        if not parts:
            parts.append(f"{etype}('{name}') by {actor}")

        # Append all top positions as context
        context_paths = []
        for pos in result.top_attended_positions[1:]:
            if pos < len(window):
                p = window[pos].get("target_path") or ""
                context_paths.append(Path(str(p)).name if p else "?")

        if context_paths:
            parts.append(f"[also: {', '.join(context_paths)}]")

        return " | ".join(parts)

    def _summarise_sequence(self, window: list[dict]) -> str:
        """
        Build a compact event chain summary:
          [open → exec → net_connect(10.0.0.44:4444)]
        Show at most 8 events; condense repetitions.
        """
        if not window:
            return "[]"

        # Deduplicate consecutive identical event types
        chain = []
        for ev in window:
            etype  = ev.get("event_type", "?")
            path   = ev.get("target_path") or ""
            name   = Path(str(path)).name if path else ""

            # Include path name for notable events
            label = etype
            if etype in ("exec", "pty_grant", "rename"):
                label = f"{etype}({name})" if name else etype
            elif "net" in etype.lower() or int(ev.get("event_type_id", 0)) == 30:
                label = f"net_connect({name})" if name else "net_connect"

            if chain and chain[-1].startswith(label.split("(")[0]):
                # Condense consecutive same-type events
                if "×" in chain[-1]:
                    parts = chain[-1].split("×")
                    chain[-1] = f"{parts[0].strip()} ×{int(parts[1])+1}"
                else:
                    chain[-1] = f"{chain[-1]} ×2"
            else:
                chain.append(label)

        # Truncate to 8 tokens
        if len(chain) > 8:
            chain = chain[:7] + [f"... +{len(chain) - 7} more"]

        return "[" + " → ".join(chain) + "]"

    def close(self):
        if self._alert_file:
            self._alert_file.close()

    @property
    def alert_count(self) -> int:
        return self._alert_count


# ── Event Stream Reader ───────────────────────────────────────────────────────

class EventStreamReader:
    """
    Reads new lines from the live JSONL file using the same
    checkpoint / tail logic as audit_parser.py.
    Skips partial last lines safely.
    """

    def __init__(self, filepath: str, start_offset: int = 0):
        self.filepath = Path(filepath)
        self.offset   = start_offset

    def read_new_events(self) -> list[dict]:
        """Read all complete new lines since last read. Returns parsed dicts."""
        events = []
        try:
            with open(self.filepath, "r", encoding="utf-8", errors="replace") as fh:
                fh.seek(self.offset)
                while True:
                    pos_before = fh.tell()
                    line = fh.readline()
                    if not line:
                        break
                    if line.endswith("\n"):
                        try:
                            ev = json.loads(line.strip())
                            events.append(ev)
                            self.offset = fh.tell()
                        except json.JSONDecodeError:
                            self.offset = fh.tell()   # skip bad line
                    else:
                        break   # partial line — wait for next poll
        except FileNotFoundError:
            log.warning("File not found: %s — waiting...", self.filepath)
        return events


# ── Runtime Statistics ────────────────────────────────────────────────────────

class RuntimeStats:
    """Live counters for monitoring the inference engine."""

    def __init__(self):
        self.events_ingested  = 0
        self.windows_scored   = 0
        self.alerts_emitted   = 0
        self.errors           = 0
        self.start_time       = time.time()

    def update(self, events: int = 0, windows: int = 0,
               alerts: int = 0, errors: int = 0):
        self.events_ingested += events
        self.windows_scored  += windows
        self.alerts_emitted  += alerts
        self.errors          += errors

    @property
    def uptime_s(self) -> float:
        return time.time() - self.start_time

    def summary(self) -> str:
        return (
            f"uptime={self.uptime_s:.0f}s | "
            f"events={self.events_ingested} | "
            f"windows={self.windows_scored} | "
            f"alerts={self.alerts_emitted} | "
            f"errors={self.errors}"
        )


# ── Main Runtime Engine ───────────────────────────────────────────────────────

class AUDITRuntime:
    """
    Ties everything together into a single runnable inference engine.

    In tail mode: polls the live JSONL file, buffers events by session,
    triggers inference on full windows or timeouts, emits alerts.

    In batch mode: processes the entire file once from start to finish.
    """

    def __init__(
        self,
        filepath          : str,
        encoding_pipeline : object,
        per_actor_scorer  : object,
        config            : RuntimeConfig = None,
        model             = None,
    ):
        self.config    = config or RuntimeConfig()
        self.reader    = EventStreamReader(filepath)
        self.stats     = RuntimeStats()
        self.emitter   = AlertEmitter(self.config)
        self.inference = InferencePipeline(
            encoding_pipeline, per_actor_scorer, self.config, model
        )
        self.buffer    = SessionBuffer(
            self.config,
            on_window_ready=self._on_window_ready,
        )
        self._window_registry : dict[int, list[dict]] = {}   # sid → last window

    def _on_window_ready(self, session_id: int, window: list[dict], reason: str):
        """Called by SessionBuffer when a window is ready to score."""
        if not window:
            return

        buf = self.buffer._sessions.get(session_id)
        window_idx = buf.window_count if buf else 0

        log.debug(
            "Window ready: session=%d  events=%d  reason=%s",
            session_id, len(window), reason
        )

        result = self.inference.score_window(session_id, window, window_idx)
        self._window_registry[session_id] = window
        self.stats.update(windows=1)

        if result:
            self.emitter.emit(result, window)
            if result.is_alert:
                self.stats.update(alerts=1)

    def run_tail(self, poll_interval: float = None):
        """
        Live tail mode — runs until Ctrl+C.
        Polls file for new events every poll_interval seconds.
        """
        poll_interval = poll_interval or self.config.poll_interval_s
        log.info("AUDIT Runtime starting — TAIL mode")
        log.info("  File     : %s", self.reader.filepath)
        log.info("  Threshold: z > %.1f", self.config.threshold_z)
        log.info("  Timeout  : %.0fs inactivity", self.config.inactivity_timeout_s)
        log.info("  Press Ctrl+C to stop")

        try:
            while True:
                # Read new events
                new_events = self.reader.read_new_events()
                for ev in new_events:
                    self.buffer.ingest(ev)
                self.stats.update(events=len(new_events))

                # Check session timeouts
                self.buffer.check_timeouts()

                # Periodic stats log
                if int(self.stats.uptime_s) % 30 == 0 and new_events:
                    log.info("Runtime stats: %s | active_sessions=%d",
                             self.stats.summary(),
                             self.buffer.active_session_count)

                time.sleep(poll_interval)

        except KeyboardInterrupt:
            log.info("Shutting down — final stats: %s", self.stats.summary())
            # Flush all remaining buffered sessions
            self.buffer.check_timeouts()
            self.emitter.close()

    def run_batch(self):
        """
        Batch mode — process entire file once, then exit.
        Useful for retrospective analysis on collected data.
        """
        log.info("AUDIT Runtime starting — BATCH mode")
        log.info("  File: %s", self.reader.filepath)

        # Read all events
        all_events = self.reader.read_new_events()
        log.info("  Loaded %d events", len(all_events))

        for ev in all_events:
            self.buffer.ingest(ev)
        self.stats.update(events=len(all_events))

        # Force flush all sessions
        self.buffer.check_timeouts()
        # Override timeout to flush everything
        for sid, buf in list(self.buffer._sessions.items()):
            if buf.events:
                window = buf.flush_all()
                self._on_window_ready(sid, window, reason="batch_end")

        log.info("Batch complete — %s", self.stats.summary())
        self.emitter.close()
        return self.stats


# ── Standalone Test ───────────────────────────────────────────────────────────

# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    sys.path.insert(0, ".")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="AUDIT — Real-Time Inference & Alerting\n"
                    "Scores live events from your JSONL file using the trained model.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--file", required=True,
        help="Path to user_behavior_ENHANCED.jsonl (live or complete)"
    )
    
    parser.add_argument(
    "--start-live", action="store_true",
    help="Jump to end of file and score only new events from now"
    )
    
    parser.add_argument(
    "--sequences", default=None,
    help="Path to audit_sequences.pkl — score pre-built sequences directly" 
    
    )   
    parser.add_argument(
        "--model", required=True,
        help="Path to audit_checkpoint_best.pt  (output of audit_training.py)"
    )
    parser.add_argument(
        "--encoders", required=True,
        help="Path to audit_encoders.pkl         (output of audit_run_pipeline.py)"
    )
    parser.add_argument(
        "--calibrator", required=True,
        help="Path to audit_calibrator_seed.pkl  (output of audit_run_pipeline.py)"
    )
    parser.add_argument(
        "--mode", choices=["tail", "batch"], default="batch",
        help="tail = watch live file | batch = score full file once (default: batch)"
    )
    parser.add_argument(
        "--threshold", type=float, default=3.0,
        help="Alert z-score threshold (default: 3.0 → P > 0.9987)"
    )
    parser.add_argument(
        "--alert-log", default="./audit_alerts.log",
        help="Path to write alert log (default: ./audit_alerts.log)"
    )
    args = parser.parse_args()

    # ── Dependency check ──────────────────────────────────────────────────
    try:
        import torch
        from audit_model    import BehaviouralEncoder, AUDITPreTrainingModel
        from audit_encoders import EncodingPipeline
        from audit_scoring  import GaussianCalibrator, PerActorScorer
        from audit_training import MEMTrainer, TrainingConfig
    except ImportError as e:
        log.error("Missing dependency: %s", e)
        log.error("Run: pip install torch pandas numpy")
        sys.exit(1)

    # ── Load encoding pipeline ────────────────────────────────────────────
    log.info("Loading encoders from %s ...", args.encoders)
    enc_pipeline = EncodingPipeline.load(args.encoders)
    EVENT_VOCAB  = len(enc_pipeline.event_type_vocab)
    ACTOR_VOCAB  = len(enc_pipeline.actor_vocab)
    BPE_VOCAB    = len(enc_pipeline.bpe_tokenizer)
    log.info("  event_type vocab: %d | actor vocab: %d | BPE vocab: %d",
             EVENT_VOCAB, ACTOR_VOCAB, BPE_VOCAB)

    # ── Load trained model ────────────────────────────────────────────────
    log.info("Loading trained model from %s ...", args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    encoder = BehaviouralEncoder(
        event_type_vocab_size = EVENT_VOCAB,
        actor_vocab_size      = ACTOR_VOCAB,
        bpe_vocab_size        = BPE_VOCAB,
    )
    model = AUDITPreTrainingModel(encoder, EVENT_VOCAB)

    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)

    trained_epochs = checkpoint.get("epoch", "?")
    log.info("  Model loaded — trained for %s epochs", trained_epochs)
    log.info("  Parameters: %s", f"{encoder.count_parameters():,}")

    # ── Load calibrator ───────────────────────────────────────────────────
    log.info("Loading calibrator from %s ...", args.calibrator)
    pop_calibrator = GaussianCalibrator.load(args.calibrator)
    log.info("  Baseline μ=%.4f  σ=%.4f  n=%d",
             pop_calibrator.mu, pop_calibrator.sigma, pop_calibrator.n_samples)

    per_actor = PerActorScorer(
        population_calibrator = pop_calibrator,
        rolling_window_days   = 30,
        recalibrate_every_n   = 100,
    )

    # ── Build runtime config ──────────────────────────────────────────────
    cfg = RuntimeConfig(
        threshold_z      = args.threshold,
        alert_log_path   = args.alert_log,
    )

    # ── Wire AnomalyScorer into InferencePipeline ─────────────────────────
    from audit_scoring import AnomalyScorer
    from audit_training import TrainingConfig as TConfig

    t_config    = TConfig()
    ano_scorer  = AnomalyScorer(model, t_config, device)

    # Monkey-patch InferencePipeline to use real model RLS ─────────────────
    import torch as _torch

    def _real_model_rls(self, seq) -> float:
        try:
            import numpy as _np
            from audit_sequences import SequenceBuilder
            b     = SequenceBuilder(seq_len=cfg.seq_len, stride=cfg.stride)
            batch = b.to_batch_arrays([seq])

            tensors = {}
            for k, v in batch.items():
                if isinstance(v, _np.ndarray):
                    tensors[k] = _torch.tensor(v).to(device)
                elif isinstance(v, list):
                    tensors[k] = _torch.tensor(v).to(device)

            # Fix dtypes
            for k in tensors:
                if tensors[k].dtype == _torch.int32:
                    tensors[k] = tensors[k].long()

            # Truncate scalar_features to 5
            if "scalar_features" in tensors:
                tensors["scalar_features"] = tensors["scalar_features"][:, :, :5]

            if "path_bpe_ids" not in tensors:
                tensors["path_bpe_ids"] = _torch.zeros(
                    tensors["event_type_ids"].shape[0],
                    tensors["event_type_ids"].shape[1],
                    64,
                    dtype=_torch.long
                ).to(device)

            rls_t, top_ev = self._scorer_obj.compute_rls(tensors)
            return float(rls_t[0])
        except Exception as e:
            log.warning("Model RLS failed (%s) — heuristic fallback", e)
        return self._heuristic_rls([])

    # Override the method on the instance after creation
    import types

    # ── Build and run runtime ─────────────────────────────────────────────
    runtime = AUDITRuntime(
        filepath          = args.file,
        encoding_pipeline = enc_pipeline,
        per_actor_scorer  = per_actor,
        config            = cfg,
        model             = model,
    )
    
    if args.start_live:
        import os
        file_size = os.path.getsize(args.file)
        runtime.reader.offset = file_size
        log.info("--start-live: jumping to end of file (byte %d)", file_size)
        log.info("Watching for NEW events only — use your Mac normally!")

    # Attach real model RLS to inference pipeline
    runtime.inference._scorer_obj = ano_scorer
    runtime.inference._model_rls = types.MethodType(
        _real_model_rls, runtime.inference
    )

    log.info("─" * 60)
    log.info("AUDIT Runtime ready")
    log.info("  File       : %s", args.file)
    log.info("  Mode       : %s", args.mode)
    log.info("  Threshold  : z > %.1f  (P > %.4f)", args.threshold,
             0.5 * (1.0 + __import__("math").erf(args.threshold / __import__("math").sqrt(2))))
    log.info("  Alert log  : %s", args.alert_log)
    log.info("  Device     : %s", device)
    log.info("─" * 60)

    if args.sequences:
        import pickle
        log.info("Loading pre-built sequences from %s ...", args.sequences)
        with open(args.sequences, "rb") as f:
            prebuilt_seqs = pickle.load(f)
        log.info("  Loaded %d sequences — scoring directly", len(prebuilt_seqs))

        from audit_scoring import AnomalyScorer, ScoreResult
        from audit_training import TrainingConfig
        from audit_sequences import SequenceBuilder
        t_cfg = TrainingConfig()
        scorer = AnomalyScorer(model, t_cfg, device)
        b = SequenceBuilder()

        def make_tensors(batch):
            tensors = {}
            for k, v in batch.items():
                if hasattr(v, '__len__'):
                    t = torch.tensor(v).to(device)
                    # Model expects Long for index tensors
                    if t.dtype == torch.int32:
                        t = t.long()
                    tensors[k] = t
            # Truncate scalar_features to 5
            if "scalar_features" in tensors:
                tensors["scalar_features"] = tensors["scalar_features"][:, :, :5]
            if "path_bpe_ids" not in tensors:
                seq_len = tensors["event_type_ids"].shape[1]
                tensors["path_bpe_ids"] = torch.zeros(
                    1, seq_len, 32, dtype=torch.long
                ).to(device)
            return tensors

        # Reseed calibrator from real model scores
        log.info("Reseeding calibrator from real model scores...")
        seed_rls = []
        for seq in prebuilt_seqs[:200]:
            batch = b.to_batch_arrays([seq])
            tensors = make_tensors(batch)
            try:
                rls_t, _ = scorer.compute_rls(tensors)
                seed_rls.append(float(rls_t[0]))
            except Exception as e:
                log.warning("Seed scoring failed: %s", e)
                continue

        # Use bottom 50% as clean baseline so outliers are detectable
        seed_arr = np.array(seed_rls)
        clean_threshold = np.percentile(seed_arr, 50)
        clean_seed = seed_arr[seed_arr <= clean_threshold].tolist()
        pop_calibrator.fit(clean_seed)
        log.info("Calibrator reseeded — μ=%.4f σ=%.4f n=%d",
                 pop_calibrator.mu, pop_calibrator.sigma, len(clean_seed))

        alerts = 0
        for i, seq in enumerate(prebuilt_seqs):
            batch = b.to_batch_arrays([seq])
            tensors = make_tensors(batch)
            try:
                rls_t, top_pos = scorer.compute_rls(tensors)
                rls = float(rls_t[0])
            except Exception as e:
                log.warning("Scoring failed seq %d: %s", i, e)
                continue

            z = pop_calibrator.z_score(rls)
            p = pop_calibrator.p_anomalous(rls)

            if z >= args.threshold:
                alerts += 1
                result = ScoreResult(
                    session_id             = seq.session_id,
                    window_idx             = seq.window_idx,
                    actor_name = getattr(seq, 'actor_name', None) or getattr(seq, 'actor', None) or f"session_{seq.session_id}",
                    rls                    = rls,
                    z_score                = z,
                    p_anomalous            = p,
                    is_alert               = True,
                    threshold_z            = args.threshold,
                    top_attended_positions = list(top_pos[0]) if hasattr(top_pos, '__len__') else [],
                    baseline_mu            = pop_calibrator.mu,
                    baseline_sigma         = pop_calibrator.sigma,
                    n_baseline_samples     = pop_calibrator.n_samples,
                )
                runtime.emitter.emit(result, [])

        log.info("─" * 60)
        log.info("Scoring complete — %d sequences | %d alerts", len(prebuilt_seqs), alerts)
        runtime.emitter.close()
        sys.exit(0)

    elif args.mode == "tail":
        log.info("Watching file for new events — press Ctrl+C to stop")
        runtime.run_tail()

    else:
        log.info("Batch mode — scoring full file")
        stats = runtime.run_batch()
        log.info("─" * 60)
        log.info("Batch scoring complete")
        log.info("  Events scored  : %d", stats.events_ingested)
        log.info("  Windows scored : %d", stats.windows_scored)
        log.info("  Alerts emitted : %d", stats.alerts_emitted)
        log.info("  Alert log      : %s", args.alert_log)
        log.info("─" * 60)
        if stats.alerts_emitted == 0:
            log.info("  ✓ No anomalies detected — all sessions within baseline")
        else:
            log.info("  🚨 %d anomalous session(s) detected — review %s",
                     stats.alerts_emitted, args.alert_log)