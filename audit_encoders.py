"""
AUDIT Pipeline — Section 1: Encoding Layer
===========================================
Handles all field-level encodings as per the roadmap:

  Field              Encoding
  ─────────────────────────────────────────────────────
  event_type_id    → Integer index into learned embedding vocabulary
  actor_name       → Integer index + <UNK> token for cold-start
  target_path      → BPE token IDs (vocab ~8k)
  hour             → [sin, cos] cyclical encoding
  day_of_week      → [sin, cos] cyclical encoding
  is_platform_binary → 0 / 1 integer scalar
  delta_t_seconds  → Raw float (passed to Time2Vec in Section 3)

Usage:
  from audit_encoders import EncodingPipeline
  pipeline = EncodingPipeline()
  pipeline.fit(df)                  # build vocabs from data
  encoded_df = pipeline.transform(df)
  pipeline.save("audit_encoders.pkl")

  # Later / at inference:
  pipeline = EncodingPipeline.load("audit_encoders.pkl")
  encoded_df = pipeline.transform(new_df)
"""

import json
import math
import logging
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np

log = logging.getLogger("audit.encoders")

# ── Special Tokens ────────────────────────────────────────────────────────────

PAD_TOKEN   = "<PAD>"    # sequence padding  (index 0 by convention)
UNK_TOKEN   = "<UNK>"    # unknown actor / event type
MASK_TOKEN  = "<MASK>"   # used during MEM training (Section 4)
CLS_TOKEN   = "<CLS>"    # sequence start
SEP_TOKEN   = "<SEP>"    # sequence end

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, MASK_TOKEN, CLS_TOKEN, SEP_TOKEN]


# ── Vocabulary ────────────────────────────────────────────────────────────────

class Vocabulary:
    """
    Simple token → integer index vocabulary.
    Always reserves SPECIAL_TOKENS at the front so their indices are stable.
    """

    def __init__(self, name: str, min_freq: int = 1):
        self.name = name
        self.min_freq = min_freq
        self._token2idx: dict[str, int] = {}
        self._idx2token: dict[int, str] = {}
        self._built = False

        # Pre-insert special tokens at fixed positions
        for tok in SPECIAL_TOKENS:
            self._add(tok)

    def _add(self, token: str) -> int:
        if token not in self._token2idx:
            idx = len(self._token2idx)
            self._token2idx[token] = idx
            self._idx2token[idx] = token
        return self._token2idx[token]

    def build(self, tokens: list[str]) -> None:
        """Build vocab from a flat list of token strings."""
        counts = Counter(tokens)
        for token, freq in sorted(counts.items(), key=lambda x: -x[1]):
            if freq >= self.min_freq:
                self._add(token)
        self._built = True
        log.info(
            "Vocabulary '%s' built — %d tokens (min_freq=%d, %d below threshold)",
            self.name, len(self._token2idx), self.min_freq,
            sum(1 for f in counts.values() if f < self.min_freq)
        )

    def encode(self, token: str) -> int:
        """Return index, mapping unknowns to <UNK>. Logs each <UNK> hit."""
        if token not in self._token2idx:
            log.debug("[UNK] '%s' vocab='%s' → mapped to <UNK>", token, self.name)
            return self._token2idx[UNK_TOKEN]
        return self._token2idx[token]

    def decode(self, idx: int) -> str:
        return self._idx2token.get(idx, UNK_TOKEN)

    def __len__(self) -> int:
        return len(self._token2idx)

    @property
    def unk_index(self) -> int:
        return self._token2idx[UNK_TOKEN]

    @property
    def pad_index(self) -> int:
        return self._token2idx[PAD_TOKEN]


# ── BPE Tokenizer for target_path ─────────────────────────────────────────────

class PathBPETokenizer:
    """
    Lightweight Byte-Pair Encoding tokenizer trained on target_path values.
    
    Why BPE for paths?
      Paths share sub-structure: /usr/bin, /tmp, /Library/Preferences, etc.
      BPE naturally discovers these shared sub-strings as reusable tokens,
      giving the model structural priors about path semantics.

    Target vocab size: ~8,000 tokens (roadmap spec).
    Unknown paths at inference: gracefully handled via character-level fallback.
    """

    def __init__(self, vocab_size: int = 8000, max_token_length: int = 32):
        self.vocab_size = vocab_size
        self.max_token_length = max_token_length
        self.merges: list[tuple[str, str]] = []        # ordered BPE merge rules
        self.vocab: dict[str, int] = {}                 # token → index
        self._built = False

        # Special tokens
        for i, tok in enumerate(SPECIAL_TOKENS):
            self.vocab[tok] = i

        # Path-specific special characters treated as split boundaries
        self.split_pattern = re.compile(r'(/|\.|\s+|-|_)')

    # ── Training ──────────────────────────────────────────────────────────────

    def _tokenize_to_chars(self, path: str) -> list[str]:
        """Split a path into character-level tokens with split markers preserved."""
        if not path:
            return [UNK_TOKEN]
        # Replace null-like values
        if path in (None, "null", "None", "nan"):
            return [UNK_TOKEN]
        # Initial split: keep separators as tokens, explode to characters
        parts = self.split_pattern.split(path)
        chars = []
        for part in parts:
            if self.split_pattern.match(part):
                chars.append(part)  # keep / . - _ as atomic tokens
            else:
                chars.extend(list(part))  # explode to characters
        return [c for c in chars if c]

    def _get_pair_counts(self, corpus: list[list[str]]) -> Counter:
        counts = Counter()
        for tokens in corpus:
            for a, b in zip(tokens, tokens[1:]):
                counts[(a, b)] += 1
        return counts

    def _apply_merge(self, corpus: list[list[str]], pair: tuple[str, str]) -> list[list[str]]:
        merged = "".join(pair)
        new_corpus = []
        for tokens in corpus:
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            new_corpus.append(new_tokens)
        return new_corpus

    def fit(self, paths: list[str]) -> None:
        """Train BPE on a list of path strings."""
        log.info("Training BPE tokenizer on %d paths (target vocab: %d)...", len(paths), self.vocab_size)

        # Filter nulls, deduplicate for efficiency
        clean_paths = list({p for p in paths if p and str(p) not in ("None", "nan", "null")})
        corpus = [self._tokenize_to_chars(p) for p in clean_paths]

        # Seed vocabulary with all characters seen
        all_chars = {c for tokens in corpus for c in tokens}
        for c in sorted(all_chars):
            if c not in self.vocab:
                self.vocab[c] = len(self.vocab)

        # BPE merge loop
        target = self.vocab_size
        iteration = 0
        while len(self.vocab) < target:
            pair_counts = self._get_pair_counts(corpus)
            if not pair_counts:
                break
            best_pair = max(pair_counts, key=pair_counts.get)
            if pair_counts[best_pair] < 2:
                break  # no pair appears more than once — stop

            merged = "".join(best_pair)
            if len(merged) <= self.max_token_length:
                self.merges.append(best_pair)
                if merged not in self.vocab:
                    self.vocab[merged] = len(self.vocab)

            corpus = self._apply_merge(corpus, best_pair)
            iteration += 1

            if iteration % 500 == 0:
                log.info("  BPE iteration %d — vocab size: %d / %d", iteration, len(self.vocab), target)

        self._built = True
        log.info("BPE training complete — final vocab size: %d, merge rules: %d", len(self.vocab), len(self.merges))

    # ── Encoding ──────────────────────────────────────────────────────────────

    def encode(self, path: str) -> list[int]:
        """Encode a path string to a list of BPE token indices."""
        if not path or str(path) in ("None", "nan", "null"):
            return [self.vocab.get(UNK_TOKEN, 1)]

        tokens = self._tokenize_to_chars(path)
        # Apply learned merges in order
        for pair in self.merges:
            tokens = self._apply_merge([tokens], pair)[0]

        # Map to indices, unknown chars → UNK
        unk_idx = self.vocab.get(UNK_TOKEN, 1)
        return [self.vocab.get(t, unk_idx) for t in tokens]

    def decode(self, indices: list[int]) -> str:
        idx2tok = {v: k for k, v in self.vocab.items()}
        return "".join(idx2tok.get(i, "?") for i in indices)

    def __len__(self) -> int:
        return len(self.vocab)


# ── Cyclical Encoders ─────────────────────────────────────────────────────────

def cyclical_encode(value: float, period: float) -> tuple[float, float]:
    """
    Encode a value with known period into (sin, cos) pair.
    Preserves wrap-around continuity: e.g. hour 23 ≈ hour 0.

    Args:
        value:  The raw value (e.g. hour=23, day_of_week=6)
        period: The full cycle length (24 for hours, 7 for days)

    Returns:
        (sin_val, cos_val) both in [-1, 1]
    """
    angle = 2 * math.pi * value / period
    return math.sin(angle), math.cos(angle)


def encode_hour(hour: int) -> tuple[float, float]:
    return cyclical_encode(hour, period=24)


def encode_day_of_week(dow: int) -> tuple[float, float]:
    return cyclical_encode(dow, period=7)


# ── Main Encoding Pipeline ────────────────────────────────────────────────────

class EncodingPipeline:
    """
    Fits and applies all field-level encodings from the roadmap.
    Call .fit(df) once on training data, then .transform(df) on any data.

    Output columns added to the DataFrame:
      event_type_id_idx    → int   (vocab index for embedding lookup)
      actor_name_idx       → int   (vocab index for embedding lookup)
      actor_is_unk         → bool  (True if actor was unseen at fit time)
      target_path_bpe      → list  (BPE token ID list — stored as object col)
      hour_sin, hour_cos   → float (cyclical)
      dow_sin,  dow_cos    → float (cyclical)
      is_platform_binary   → int   (0 or 1, cast from bool)
      delta_t_seconds      → float (passthrough, fed to Time2Vec in Section 3)
    """

    def __init__(self, bpe_vocab_size: int = 8000):
        self.event_type_vocab  = Vocabulary(name="event_type_id", min_freq=1)
        self.actor_vocab       = Vocabulary(name="actor_name",    min_freq=1)
        self.bpe_tokenizer     = PathBPETokenizer(vocab_size=bpe_vocab_size)
        self._fitted           = False
        self._unk_actor_log: list[str] = []   # track UNK actor hits

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "EncodingPipeline":
        """Build all vocabularies from training data."""
        log.info("Fitting EncodingPipeline on %d events...", len(df))

        # 1. event_type_id vocabulary (numeric → index)
        event_type_tokens = [str(v) for v in df["event_type_id"].dropna().tolist()]
        self.event_type_vocab.build(event_type_tokens)

        # 2. actor_name vocabulary
        actor_tokens = [str(v) for v in df["actor_name"].dropna().tolist()]
        self.actor_vocab.build(actor_tokens)

        # 3. BPE tokenizer on target_path corpus
        paths = [str(v) for v in df["target_path"].dropna().tolist()]
        self.bpe_tokenizer.fit(paths)

        self._fitted = True
        log.info("EncodingPipeline fitted.")
        self._print_summary()
        return self

    def _print_summary(self):
        log.info("─" * 55)
        log.info("Encoding Pipeline Summary")
        log.info("  event_type vocab size : %d", len(self.event_type_vocab))
        log.info("  actor_name vocab size : %d", len(self.actor_vocab))
        log.info("  BPE vocab size        : %d", len(self.bpe_tokenizer))
        log.info("  Special tokens        : %s", SPECIAL_TOKENS)
        log.info("─" * 55)

    # ── Transform ─────────────────────────────────────────────────────────────

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all encodings. Returns a new DataFrame with encoded columns."""
        if not self._fitted:
            raise RuntimeError("Call .fit() before .transform()")

        df = df.copy()

        # 1. event_type_id → vocab index
        df["event_type_id_idx"] = df["event_type_id"].apply(
            lambda x: self.event_type_vocab.encode(str(x))
        )

        # 2. actor_name → vocab index + UNK flag
        def _encode_actor(name: str) -> tuple[int, bool]:
            idx = self.actor_vocab.encode(str(name))
            is_unk = (idx == self.actor_vocab.unk_index)
            if is_unk:
                self._unk_actor_log.append(str(name))
            return idx, is_unk

        encoded_actors = df["actor_name"].apply(_encode_actor)
        df["actor_name_idx"] = encoded_actors.apply(lambda x: x[0])
        df["actor_is_unk"]   = encoded_actors.apply(lambda x: x[1])

        # Log UNK actor summary
        if self._unk_actor_log:
            unk_counts = Counter(self._unk_actor_log)
            log.warning(
                "[UNK] %d unknown actor hits across %d distinct unseen actors: %s",
                len(self._unk_actor_log),
                len(unk_counts),
                dict(unk_counts.most_common(10))
            )

        # 3. target_path → BPE token list (None/NaN → [UNK_IDX])
        df["target_path_bpe"] = df["target_path"].apply(
            lambda p: self.bpe_tokenizer.encode(str(p)) if pd.notna(p) else [self.bpe_tokenizer.vocab.get(UNK_TOKEN, 1)]
        )

        # 4. hour → (sin, cos)
        hour_encoded = df["hour"].apply(encode_hour)
        df["hour_sin"] = hour_encoded.apply(lambda x: x[0])
        df["hour_cos"] = hour_encoded.apply(lambda x: x[1])

        # 5. day_of_week → (sin, cos)
        dow_encoded = df["day_of_week"].apply(encode_day_of_week)
        df["dow_sin"] = dow_encoded.apply(lambda x: x[0])
        df["dow_cos"] = dow_encoded.apply(lambda x: x[1])

        # 6. is_platform_binary → 0 / 1
        df["is_platform_binary"] = df["is_platform_binary"].astype(int)

        # 7. delta_t_seconds — passthrough, just ensure float type
        df["delta_t_seconds"] = df["delta_t_seconds"].astype(float)

        log.info("Transform complete — encoded %d events", len(df))
        return df

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)
        log.info("EncodingPipeline saved to %s", path)

    @staticmethod
    def load(path: str) -> "EncodingPipeline":
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        log.info("EncodingPipeline loaded from %s", path)
        return pipeline

    def get_unk_actor_report(self) -> dict:
        return dict(Counter(self._unk_actor_log))


# ── Standalone Test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    # Minimal synthetic DataFrame to test all encodings
    test_data = [
        {"global_seq_num": 41, "session_id": 100003, "event_type_id": 10, "actor_name": "Siri",
         "target_path": "/var/db/eligibilityd/eligibility.plist", "hour": 23, "day_of_week": 5,
         "is_platform_binary": True, "delta_t_seconds": 0.0},
        {"global_seq_num": 42, "session_id": 100003, "event_type_id": 10, "actor_name": "Notion",
         "target_path": "/Users/~/Library/Application Support/Notion/IndexedDB", "hour": 23, "day_of_week": 5,
         "is_platform_binary": False, "delta_t_seconds": 0.197},
        {"global_seq_num": 56, "session_id": 100028, "event_type_id": 15, "actor_name": "mdworker_shared",
         "target_path": None, "hour": 23, "day_of_week": 5,
         "is_platform_binary": True, "delta_t_seconds": 0.0},
        {"global_seq_num": 60, "session_id": 100003, "event_type_id": 25, "actor_name": "WhatsApp",
         "target_path": "/Users/~/Library/Containers/net.whatsapp.WhatsApp/Data/tmp/SyncHistory.plist",
         "hour": 0, "day_of_week": 0, "is_platform_binary": False, "delta_t_seconds": 1.654},
        # Simulate an unknown actor at inference time
        {"global_seq_num": 99, "session_id": 100003, "event_type_id": 10, "actor_name": "SuspiciousProcess",
         "target_path": "/etc/shadow", "hour": 3, "day_of_week": 6,
         "is_platform_binary": False, "delta_t_seconds": 0.5},
    ]

    df = pd.DataFrame(test_data)

    # Fit on first 4 rows (training data), transform all 5 (inference includes unknown actor)
    pipeline = EncodingPipeline(bpe_vocab_size=200)  # small vocab for test
    pipeline.fit(df.iloc[:4])
    encoded = pipeline.transform(df)

    print("\n── Encoded Output ────────────────────────────────────────────────")
    display_cols = [
        "global_seq_num", "actor_name",
        "event_type_id_idx", "actor_name_idx", "actor_is_unk",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "is_platform_binary", "delta_t_seconds"
    ]
    print(encoded[display_cols].to_string(index=False))

    print("\n── BPE Encoding (target_path) ────────────────────────────────────")
    for _, row in encoded.iterrows():
        print(f"  [{row['actor_name']:20s}]  {str(row['target_path'])[:55]:55s}  →  {row['target_path_bpe'][:8]}...")

    print("\n── UNK Actor Report ──────────────────────────────────────────────")
    print("  UNK hits:", pipeline.get_unk_actor_report())

    print("\n── Cyclical Encoding Sanity Check ────────────────────────────────")
    print("  hour=0  :", encode_hour(0))
    print("  hour=12 :", encode_hour(12))
    print("  hour=23 :", encode_hour(23))
    print("  → hour 23 and hour 0 should be close in sin/cos space:")
    h0  = np.array(encode_hour(0))
    h23 = np.array(encode_hour(23))
    h12 = np.array(encode_hour(12))
    print(f"    dist(23→0) = {np.linalg.norm(h23 - h0):.4f}  (small ✓)")
    print(f"    dist(0→12) = {np.linalg.norm(h0  - h12):.4f}  (large ✓)")

    pipeline.save("/tmp/audit_encoders.pkl")
    loaded = EncodingPipeline.load("/tmp/audit_encoders.pkl")
    print("\n── Pipeline serialisation: save → load ✓ ────────────────────────")