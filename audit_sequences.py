"""
AUDIT Pipeline — Section 2: Sequence Construction
==================================================
Takes the encoded DataFrame from audit_encoders.py and produces
model-ready sequences per session.

What this module does:
  1. Groups events by session_id, sorted by timestamp
  2. Prepends [CLS] and appends [SEP] to every sequence
  3. Short sessions  (< L=128) → right-pad to L with [PAD] + generate padding mask
  4. Long sessions   (> L=128) → sliding window (stride=64) → multiple sub-sequences
  5. Packs all per-event feature vectors into a single tensor-ready structure
  6. Returns a list of Sequence objects ready for the Transformer encoder

Output per sequence:
  ┌─────────────────────────────────────────────────────────────┐
  │  [CLS] e1  e2  e3  ...  eN  [SEP]  [PAD] ... [PAD]         │
  │   ↑                               ↑                         │
  │  always first                  padding mask = False here    │
  └─────────────────────────────────────────────────────────────┘

Usage:
  from audit_sequences import SequenceBuilder
  builder = SequenceBuilder(seq_len=128, stride=64)
  sequences = builder.build(encoded_df)
"""

import logging
import math
import numpy as np
import pandas as pd
import pickle

from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

log = logging.getLogger("audit.sequences")

# ── Constants ─────────────────────────────────────────────────────────────────

SEQ_LEN     = 128    # fixed sequence length L (roadmap spec)
STRIDE      = 64     # sliding window stride (50% overlap)

# Special token indices — must match Vocabulary in audit_encoders.py
PAD_IDX     = 0
UNK_IDX     = 1
MASK_IDX    = 2
CLS_IDX     = 3
SEP_IDX     = 4

# Per-event feature vector layout (what gets packed into each timestep)
# Dimensions must match audit_encoders output + Section 3 d_model projection
FEATURE_LAYOUT = {
    "event_type_id_idx"  : 1,   # int  → embedding dim 32  (in model)
    "actor_name_idx"     : 1,   # int  → embedding dim 64  (in model)
    "target_path_bpe"    : None,# list → projected to dim 64 (in model)
    "hour_sin"           : 1,   # float
    "hour_cos"           : 1,   # float
    "dow_sin"            : 1,   # float
    "dow_cos"            : 1,   # float
    "is_platform_binary" : 1,   # int  0/1
    "delta_t_seconds"    : 1,   # float → Time2Vec input
}


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class EventVector:
    """
    All encoded fields for a single event at one timestep.
    This is what gets passed to the feature fusion layer before the Transformer.
    """
    event_type_id_idx  : int
    actor_name_idx     : int
    target_path_bpe    : list[int]   # variable length BPE list
    hour_sin           : float
    hour_cos           : float
    dow_sin            : float
    dow_cos            : float
    is_platform_binary : int         # 0 or 1
    delta_t_seconds    : float

    # Metadata (not model inputs — kept for explainability & alerting)
    global_seq_num     : int
    session_id         : int
    actor_name         : str
    event_type         : str
    target_path        : Optional[str]
    is_special_token   : bool = False  # True for CLS / SEP / PAD


@dataclass
class Sequence:
    """
    A single model-ready sequence of length SEQ_LEN.

    Attributes:
        session_id      : Source session
        window_idx      : 0 for non-windowed; 0,1,2... for sliding windows
        events          : List of EventVector objects, length == seq_len
        padding_mask    : Boolean array, True = real event, False = PAD position
        seq_len         : Always SEQ_LEN (128)
        source_range    : (global_seq_num_start, global_seq_num_end) for traceability
    """
    session_id    : int
    window_idx    : int
    events        : list[EventVector]
    padding_mask  : np.ndarray       # shape (seq_len,) dtype bool
    seq_len       : int
    source_range  : tuple[int, int]

    @property
    def num_real_events(self) -> int:
        """Number of non-PAD positions."""
        return int(self.padding_mask.sum())

    @property
    def is_padded(self) -> bool:
        return self.num_real_events < self.seq_len

    def get_scalar_array(self) -> np.ndarray:
        """
        Returns a (seq_len, 7) float32 array of scalar features only:
          [hour_sin, hour_cos, dow_sin, dow_cos,
           is_platform_binary, delta_t_seconds,
           is_special_token_flag]
        Suitable for quick inspection / non-embedding baselines.
        BPE and embedding lookups handled separately in the model.
        """
        rows = []
        for ev in self.events:
            rows.append([
                ev.hour_sin,
                ev.hour_cos,
                ev.dow_sin,
                ev.dow_cos,
                float(ev.is_platform_binary),
                ev.delta_t_seconds,
                float(ev.is_special_token),
            ])
        return np.array(rows, dtype=np.float32)

    def get_index_array(self) -> dict[str, np.ndarray]:
        """
        Returns embedding lookup index arrays:
          event_type_ids : (seq_len,) int32
          actor_name_ids : (seq_len,) int32
        """
        return {
            "event_type_ids": np.array(
                [ev.event_type_id_idx for ev in self.events], dtype=np.int32
            ),
            "actor_name_ids": np.array(
                [ev.actor_name_idx for ev in self.events], dtype=np.int32
            ),
        }


# ── Special Token Factories ───────────────────────────────────────────────────

def _make_cls_token(session_id: int) -> EventVector:
    return EventVector(
        event_type_id_idx  = CLS_IDX,
        actor_name_idx     = CLS_IDX,
        target_path_bpe    = [CLS_IDX],
        hour_sin           = 0.0,
        hour_cos           = 1.0,
        dow_sin            = 0.0,
        dow_cos            = 1.0,
        is_platform_binary = 0,
        delta_t_seconds    = 0.0,
        global_seq_num     = -1,
        session_id         = session_id,
        actor_name         = "<CLS>",
        event_type         = "<CLS>",
        target_path        = None,
        is_special_token   = True,
    )


def _make_sep_token(session_id: int) -> EventVector:
    return EventVector(
        event_type_id_idx  = SEP_IDX,
        actor_name_idx     = SEP_IDX,
        target_path_bpe    = [SEP_IDX],
        hour_sin           = 0.0,
        hour_cos           = 1.0,
        dow_sin            = 0.0,
        dow_cos            = 1.0,
        is_platform_binary = 0,
        delta_t_seconds    = 0.0,
        global_seq_num     = -2,
        session_id         = session_id,
        actor_name         = "<SEP>",
        event_type         = "<SEP>",
        target_path        = None,
        is_special_token   = True,
    )


def _make_pad_token(session_id: int) -> EventVector:
    return EventVector(
        event_type_id_idx  = PAD_IDX,
        actor_name_idx     = PAD_IDX,
        target_path_bpe    = [PAD_IDX],
        hour_sin           = 0.0,
        hour_cos           = 1.0,
        dow_sin            = 0.0,
        dow_cos            = 1.0,
        is_platform_binary = 0,
        delta_t_seconds    = 0.0,
        global_seq_num     = -3,
        session_id         = session_id,
        actor_name         = "<PAD>",
        event_type         = "<PAD>",
        target_path        = None,
        is_special_token   = True,
    )


# ── Row → EventVector ─────────────────────────────────────────────────────────

def _row_to_event_vector(row: pd.Series) -> EventVector:
    """Convert a single encoded DataFrame row into an EventVector."""
    return EventVector(
        event_type_id_idx  = int(row["event_type_id_idx"]),
        actor_name_idx     = int(row["actor_name_idx"]),
        target_path_bpe    = row["target_path_bpe"]
                             if isinstance(row["target_path_bpe"], list)
                             else [UNK_IDX],
        hour_sin           = float(row["hour_sin"]),
        hour_cos           = float(row["hour_cos"]),
        dow_sin            = float(row["dow_sin"]),
        dow_cos            = float(row["dow_cos"]),
        is_platform_binary = int(row["is_platform_binary"]),
        delta_t_seconds    = float(row["delta_t_seconds"]),
        global_seq_num     = int(row["global_seq_num"]),
        session_id         = int(row["session_id"]),
        actor_name         = str(row.get("actor_name", "")),
        event_type         = str(row.get("event_type", "")),
        target_path        = row.get("target_path", None),
        is_special_token   = False,
    )


# ── Core Sequence Builder ─────────────────────────────────────────────────────

class SequenceBuilder:
    """
    Converts an encoded DataFrame into a list of model-ready Sequence objects.

    Steps per session:
      1. Sort events by timestamp
      2. Convert rows → EventVector list
      3. Prepend [CLS], append [SEP]
      4. If total length <= SEQ_LEN  → pad to SEQ_LEN
      5. If total length >  SEQ_LEN  → sliding window with STRIDE
      6. Build padding mask for each window
    """

    def __init__(self, seq_len: int = SEQ_LEN, stride: int = STRIDE):
        self.seq_len = seq_len
        self.stride  = stride
        # Usable content slots = seq_len - 2 (for [CLS] and [SEP])
        self.content_len = seq_len - 2

    def build(self, encoded_df: pd.DataFrame) -> list[Sequence]:
        """
        Main entry point. Takes the full encoded DataFrame,
        returns a flat list of Sequence objects across all sessions.
        """
        if encoded_df.empty:
            log.warning("Empty DataFrame passed to SequenceBuilder")
            return []

        all_sequences: list[Sequence] = []
        sessions = encoded_df.groupby("session_id")

        log.info("Building sequences for %d sessions (seq_len=%d, stride=%d)...",
                 sessions.ngroups, self.seq_len, self.stride)

        stats = defaultdict(int)

        for session_id, group in sessions:
            group = group.sort_values("timestamp").reset_index(drop=True)
            event_vectors = [_row_to_event_vector(row) for _, row in group.iterrows()]
            seqs = self._build_session_sequences(int(session_id), event_vectors)
            all_sequences.extend(seqs)

            if len(event_vectors) <= self.content_len:
                stats["padded"] += 1
            else:
                stats["windowed"] += 1

        log.info(
            "Sequence construction complete — "
            "%d total sequences | %d padded sessions | %d windowed sessions",
            len(all_sequences), stats["padded"], stats["windowed"]
        )
        return all_sequences

    def _build_session_sequences(
        self,
        session_id: int,
        events: list[EventVector]
    ) -> list[Sequence]:
        """Build sequences for a single session."""

        if len(events) <= self.content_len:
            # ── Short session: single padded sequence ────────────────────────
            return [self._make_padded_sequence(session_id, events, window_idx=0)]
        else:
            # ── Long session: sliding window ─────────────────────────────────
            return self._make_windowed_sequences(session_id, events)

    def _make_padded_sequence(
        self,
        session_id: int,
        events: list[EventVector],
        window_idx: int,
    ) -> Sequence:
        """
        Construct a single [CLS] + events + [SEP] + [PAD...] sequence.
        Padding mask: True for real positions, False for PAD.
        """
        cls_tok = _make_cls_token(session_id)
        sep_tok = _make_sep_token(session_id)

        content = [cls_tok] + events + [sep_tok]
        n_real  = len(content)
        n_pad   = self.seq_len - n_real

        pad_tokens = [_make_pad_token(session_id)] * n_pad
        full_sequence = content + pad_tokens

        # Padding mask: True = attend, False = ignore
        padding_mask = np.array(
            [True] * n_real + [False] * n_pad,
            dtype=bool
        )

        seq_nums = [ev.global_seq_num for ev in events if ev.global_seq_num > 0]
        source_range = (min(seq_nums), max(seq_nums)) if seq_nums else (-1, -1)

        return Sequence(
            session_id   = session_id,
            window_idx   = window_idx,
            events       = full_sequence,
            padding_mask = padding_mask,
            seq_len      = self.seq_len,
            source_range = source_range,
        )

    def _make_windowed_sequences(
        self,
        session_id: int,
        events: list[EventVector],
    ) -> list[Sequence]:
        """
        Sliding window over long sessions.
        Each window is content_len events, stride = self.stride.
        Final window may be shorter → padded to seq_len.
        """
        sequences = []
        n = len(events)
        window_idx = 0
        start = 0

        while start < n:
            end = min(start + self.content_len, n)
            window_events = events[start:end]
            seq = self._make_padded_sequence(session_id, window_events, window_idx)
            sequences.append(seq)

            log.debug(
                "Session %d | window %d | events[%d:%d] → %d real tokens",
                session_id, window_idx, start, end, seq.num_real_events
            )

            if end == n:
                break

            start += self.stride
            window_idx += 1

        return sequences

    # ── Batch Assembly ────────────────────────────────────────────────────────

    def to_batch_arrays(
        self,
        sequences: list["Sequence"]
    ) -> dict[str, np.ndarray]:
        """
        Stack a list of Sequences into batch numpy arrays ready for the model.

        Returns a dict with:
          event_type_ids   : (batch, seq_len)  int32
          actor_name_ids   : (batch, seq_len)  int32
          scalar_features  : (batch, seq_len, 7) float32
          padding_mask     : (batch, seq_len)  bool
          delta_t          : (batch, seq_len)  float32  ← Time2Vec input
          session_ids      : (batch,)          int32
          window_indices   : (batch,)          int32
        """
        if not sequences:
            return {}

        batch_size = len(sequences)
        event_type_ids  = np.zeros((batch_size, self.seq_len), dtype=np.int32)
        actor_name_ids  = np.zeros((batch_size, self.seq_len), dtype=np.int32)
        scalar_features = np.zeros((batch_size, self.seq_len, 7), dtype=np.float32)
        padding_mask    = np.zeros((batch_size, self.seq_len), dtype=bool)
        delta_t         = np.zeros((batch_size, self.seq_len), dtype=np.float32)
        session_ids     = np.zeros(batch_size, dtype=np.int32)
        window_indices  = np.zeros(batch_size, dtype=np.int32)

        for i, seq in enumerate(sequences):
            idx_arrays = seq.get_index_array()
            event_type_ids[i]  = idx_arrays["event_type_ids"]
            actor_name_ids[i]  = idx_arrays["actor_name_ids"]
            scalar_features[i] = seq.get_scalar_array()
            padding_mask[i]    = seq.padding_mask
            delta_t[i]         = np.array(
                [ev.delta_t_seconds for ev in seq.events], dtype=np.float32
            )
            session_ids[i]    = seq.session_id
            window_indices[i] = seq.window_idx

        return {
            "event_type_ids"  : event_type_ids,
            "actor_name_ids"  : actor_name_ids,
            "scalar_features" : scalar_features,
            "padding_mask"    : padding_mask,
            "delta_t"         : delta_t,
            "session_ids"     : session_ids,
            "window_indices"  : window_indices,
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_sequences(self, sequences: list[Sequence], path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(sequences, f)
        log.info("Saved %d sequences to %s", len(sequences), path)

    @staticmethod
    def load_sequences(path: str) -> list[Sequence]:
        with open(path, "rb") as f:
            sequences = pickle.load(f)
        log.info("Loaded %d sequences from %s", len(sequences), path)
        return sequences


# ── Standalone Test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    from audit_encoders import EncodingPipeline
    import pandas as pd

    # ── Build a synthetic encoded DataFrame ──────────────────────────────────
    # Simulates output from audit_parser → audit_encoders pipeline

    def make_event(seq, session, actor, etype, etype_id, path, hour, dow, binary, dt):
        return {
            "global_seq_num"    : seq,
            "session_id"        : session,
            "actor_name"        : actor,
            "event_type"        : etype,
            "event_type_id"     : etype_id,
            "target_path"       : path,
            "hour"              : hour,
            "day_of_week"       : dow,
            "is_platform_binary": binary,
            "delta_t_seconds"   : dt,
            "timestamp"         : pd.Timestamp("2026-03-07 23:00:00", tz="UTC")
                                  + pd.Timedelta(seconds=seq),
        }

    rows = []
    # Session A — short (10 events, will be padded)
    for i in range(10):
        rows.append(make_event(i, 100003, "Notion", "open", 10,
                               f"/Users/~/Library/Notion/file_{i}.db",
                               23, 5, False, float(i * 0.2)))

    # Session B — long (200 events, will be windowed)
    for i in range(200):
        rows.append(make_event(1000 + i, 100028, "Finder", "open", 10,
                               f"/Users/~/Desktop/file_{i}.txt",
                               9, 1, True, float(i * 0.5)))

    df_raw = pd.DataFrame(rows)

    # Encode
    pipeline = EncodingPipeline(bpe_vocab_size=500)
    pipeline.fit(df_raw)
    encoded_df = pipeline.transform(df_raw)

    # ── Build sequences ───────────────────────────────────────────────────────
    builder = SequenceBuilder(seq_len=128, stride=64)
    sequences = builder.build(encoded_df)

    print("\n── Sequence Summary ────────────────────────────────────────────")
    session_counts = defaultdict(int)
    for seq in sequences:
        session_counts[seq.session_id] += 1

    for session_id, count in session_counts.items():
        print(f"  Session {session_id}: {count} sequence(s)")

    print(f"\n  Total sequences : {len(sequences)}")

    # ── Inspect padded sequence (Session A) ──────────────────────────────────
    padded_seq = next(s for s in sequences if s.session_id == 100003)
    print(f"\n── Padded Sequence (session 100003) ────────────────────────────")
    print(f"  seq_len         : {padded_seq.seq_len}")
    print(f"  real events     : {padded_seq.num_real_events}  (10 events + CLS + SEP = 12)")
    print(f"  PAD positions   : {padded_seq.seq_len - padded_seq.num_real_events}")
    print(f"  padding_mask    : {padded_seq.padding_mask[:15]}...")
    print(f"  source_range    : global_seq {padded_seq.source_range[0]} → {padded_seq.source_range[1]}")
    print(f"  first token     : {padded_seq.events[0].event_type} (should be <CLS>)")
    print(f"  last real token : {padded_seq.events[padded_seq.num_real_events - 1].event_type} (should be <SEP>)")
    print(f"  first PAD token : {padded_seq.events[padded_seq.num_real_events].event_type} (should be <PAD>)")

    # ── Inspect windowed sequences (Session B) ───────────────────────────────
    windowed_seqs = [s for s in sequences if s.session_id == 100028]
    print(f"\n── Windowed Sequences (session 100028, 200 events) ─────────────")
    print(f"  Expected windows: ceil((200 - 126) / 64) + 1 = {math.ceil((200 - 126) / 64) + 1}")
    print(f"  Actual windows  : {len(windowed_seqs)}")
    for ws in windowed_seqs:
        print(f"    Window {ws.window_idx}: {ws.num_real_events} real tokens | "
              f"padded={ws.is_padded} | "
              f"seq_range={ws.source_range}")

    # ── Batch array assembly ──────────────────────────────────────────────────
    batch = builder.to_batch_arrays(sequences[:4])
    print(f"\n── Batch Array Shapes (first 4 sequences) ──────────────────────")
    for key, arr in batch.items():
        print(f"  {key:20s}: {arr.shape}  dtype={arr.dtype}")

    # ── Verify [CLS] is always at position 0 ─────────────────────────────────
    cls_check = all(seq.events[0].event_type == "<CLS>" for seq in sequences)
    sep_check = all(
        seq.events[seq.num_real_events - 1].event_type == "<SEP>"
        for seq in sequences
    )
    print(f"\n── Structural Integrity Checks ─────────────────────────────────")
    print(f"  [CLS] always at position 0 : {'✓' if cls_check else '✗'}")
    print(f"  [SEP] always at last real  : {'✓' if sep_check else '✗'}")
    print(f"  All seqs length == {SEQ_LEN}    : {'✓' if all(len(s.events) == SEQ_LEN for s in sequences) else '✗'}")

    builder.save_sequences(sequences, "/tmp/audit_sequences.pkl")
    loaded = SequenceBuilder.load_sequences("/tmp/audit_sequences.pkl")
    print(f"  Serialise → reload ({len(loaded)} seqs): ✓")