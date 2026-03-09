"""
AUDIT Pipeline — Orchestrator
==============================
Chains all pre-training preparation stages in order:

  Stage 1 — Parse      : JSONL → clean DataFrame (audit_parser)
  Stage 2 — Encode     : DataFrame → encoded DataFrame (audit_encoders)
  Stage 3 — Sequence   : encoded DataFrame → model-ready sequences (audit_sequences)
  Stage 4 — Summary    : print readiness report + save all artefacts

Saves:
  parsed.csv                  ← full parsed event log (for inspection)
  audit_encoders.pkl          ← fitted EncodingPipeline (reuse at inference)
  audit_sequences.pkl         ← model-ready sequence objects (fed to training)
  audit_calibrator_seed.pkl   ← seed GaussianCalibrator from clean data
  audit_pipeline_report.txt   ← human-readable readiness report

Usage:
  python3 audit_run_pipeline.py --file user_behavior_ENHANCED.jsonl
"""

import os
import sys
import time
import pickle
import logging
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import Counter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("audit.orchestrator")

# ── Helpers ───────────────────────────────────────────────────────────────────

def section(title: str):
    log.info("─" * 60)
    log.info("  %s", title)
    log.info("─" * 60)


def elapsed(start: float) -> str:
    s = time.time() - start
    return f"{s:.1f}s" if s < 60 else f"{s/60:.1f}min"


# ── Stage 1: Parse ────────────────────────────────────────────────────────────

def stage_parse(jsonl_path: str, output_dir: Path) -> "pd.DataFrame":
    import pandas as pd
    from audit_parser import run_batch

    section("Stage 1 — Parsing JSONL")
    t = time.time()

    df = run_batch(Path(jsonl_path))

    if df.empty:
        log.error("Parser returned empty DataFrame. Check your JSONL file.")
        sys.exit(1)

    # Save parsed CSV for inspection
    csv_path = output_dir / "parsed.csv"
    df.to_csv(csv_path, index=False)
    log.info("Parsed CSV saved → %s  (%s)", csv_path, elapsed(t))

    return df


# ── Stage 2: Encode ───────────────────────────────────────────────────────────

def stage_encode(df: "pd.DataFrame", output_dir: Path) -> tuple:
    from audit_encoders import EncodingPipeline, PathBPETokenizer
    import numpy as np
    import pandas as pd

    section("Stage 2 — Fitting Encoding Pipeline")
    t = time.time()

    # Cap massive sessions BEFORE anything else
    MAX_EVENTS = 5000
    capped_parts = []
    for sid, group in df.groupby("session_id"):
        capped_parts.append(group.head(MAX_EVENTS))
    df_capped = pd.concat(capped_parts).reset_index(drop=True)
    log.info("DataFrame capped: %d → %d rows", len(df), len(df_capped))

    # Save session_ids before transform (transform may drop them)
    session_ids = df_capped["session_id"].values.copy()

    # Sample 5000 paths for BPE, fit vocabs on full capped df
    sample_paths = df_capped["target_path"].dropna().unique()[:5000].tolist()
    df_for_fit = df_capped.copy()
    df_for_fit["target_path"] = np.resize(sample_paths, len(df_for_fit))

    pipeline = EncodingPipeline(bpe_vocab_size=1000)
    pipeline.fit(df_for_fit)

    # Transform full capped df
    encoded_df = pipeline.transform(df_capped)

    # Restore session_id
    encoded_df["session_id"] = session_ids

    # Save fitted pipeline
    enc_path = output_dir / "audit_encoders.pkl"
    pipeline.save(str(enc_path))
    log.info("EncodingPipeline saved → %s  (%s)", enc_path, elapsed(t))

    return pipeline, encoded_df


# ── Stage 3: Build Sequences ──────────────────────────────────────────────────

def stage_sequences(
    encoded_df : "pd.DataFrame",
    output_dir : Path,
) -> list:
    from audit_sequences import SequenceBuilder

    section("Stage 3 — Building Sequences")
    t = time.time()

    builder   = SequenceBuilder(seq_len=128, stride=64)
    sequences = builder.build(encoded_df)

    if not sequences:
        log.error("No sequences built. Check encoded DataFrame.")
        sys.exit(1)

    seq_path = output_dir / "audit_sequences.pkl"
    builder.save_sequences(sequences, str(seq_path))
    log.info("Sequences saved → %s  (%s)", seq_path, elapsed(t))

    return sequences


# ── Stage 4: Seed Calibrator ──────────────────────────────────────────────────

def stage_seed_calibrator(sequences: list, output_dir: Path):
    """
    Build a seed GaussianCalibrator from the heuristic RLS scores
    of clean-looking sequences. This gives the scorer a starting
    baseline before the model is trained.
    """
    from audit_scoring import GaussianCalibrator
    from audit_runtime import InferencePipeline, RuntimeConfig
    from audit_encoders import EncodingPipeline

    section("Stage 4 — Seeding Calibrator")
    t = time.time()

    # Load the fitted encoder pipeline
    enc_path = output_dir / "audit_encoders.pkl"
    enc_pipe = EncodingPipeline.load(str(enc_path))

    cfg = RuntimeConfig()

    # Use a dummy PerActorScorer with no fitted calibrators yet
    # We'll compute heuristic RLS scores and use those to seed the calibrator
    from audit_scoring import PerActorScorer, GaussianCalibrator as GC

    # Temp population calibrator to bootstrap InferencePipeline
    temp_cal = GC(min_samples=10)
    temp_cal.mu    = 1.5
    temp_cal.sigma = 0.3
    temp_cal._fitted = True
    temp_cal._raw_scores = [1.5] * 10

    per_actor = PerActorScorer(population_calibrator=temp_cal)
    inf = InferencePipeline(enc_pipe, per_actor, cfg)

    # Score a sample of sequences to build a real baseline
    sample_size = min(500, len(sequences))
    import random
    random.seed(42)
    sample_seqs = random.sample(sequences, sample_size)

    rls_scores = []
    log.info("Computing heuristic RLS for %d sample sequences...", sample_size)

    for seq in sample_seqs:
        # Reconstruct raw event dicts from EventVector objects
        window = []
        for ev in seq.events:
            if ev.is_special_token:
                continue
            window.append({
                "actor_name"        : ev.actor_name,
                "event_type"        : ev.event_type,
                "event_type_id"     : ev.event_type_id_idx,
                "target_path"       : ev.target_path,
                "hour"              : round(
                    np.arctan2(ev.hour_sin, ev.hour_cos) * 24 / (2 * np.pi)
                ) % 24,
                "day_of_week"       : 1,
                "is_platform_binary": bool(ev.is_platform_binary),
                "delta_t_seconds"   : ev.delta_t_seconds,
            })
        if window:
            rls = inf._heuristic_rls(window)
            rls_scores.append(rls)

    if len(rls_scores) < 30:
        log.warning("Too few RLS samples (%d) — using synthetic baseline", len(rls_scores))
        rls_scores = list(np.random.normal(1.5, 0.3, 100))

    # Fit real calibrator
    calibrator = GaussianCalibrator(min_samples=30)
    calibrator.fit(rls_scores)

    cal_path = output_dir / "audit_calibrator_seed.pkl"
    calibrator.save(str(cal_path))
    log.info("Seed calibrator saved → %s  (%s)", cal_path, elapsed(t))

    return calibrator, rls_scores


# ── Stage 5: Readiness Report ─────────────────────────────────────────────────

def stage_report(
    df          : "pd.DataFrame",
    pipeline    : object,
    sequences   : list,
    calibrator  : object,
    rls_scores  : list,
    output_dir  : Path,
) -> str:
    import pandas as pd

    section("Stage 5 — Pipeline Readiness Report")

    # Session stats
    session_sizes = df.groupby("session_id").size()
    actor_counts  = df["actor_name"].value_counts()
    event_counts  = df["event_type_id"].value_counts()

    # Sequence stats
    n_padded   = sum(1 for s in sequences if s.is_padded)
    n_windowed = len(sequences) - n_padded
    avg_real   = np.mean([s.num_real_events for s in sequences])

    # Per-actor session counts
    actor_sessions = df.groupby("actor_name")["session_id"].nunique().sort_values(ascending=False)

    # Benchmark readiness
    n_seqs         = len(sequences)
    n_actors       = df["actor_name"].nunique()
    cal_ready      = calibrator.is_fitted
    enough_seqs    = n_seqs >= 100
    enough_actors  = n_actors >= 10
    bpe_vocab      = len(pipeline.bpe_tokenizer)
    bpe_ready      = bpe_vocab >= 1000

    event_type_map = {
        9: "create", 10: "open", 11: "exec",
        15: "exit",  25: "rename", 83: "clone", 84: "copyfile"
    }

    lines = [
        "=" * 65,
        "  AUDIT Pipeline — Readiness Report",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 65,
        "",
        "  DATA SUMMARY",
        f"    Total events         : {len(df):,}",
        f"    Unique sessions      : {df['session_id'].nunique()}",
        f"    Unique actors        : {n_actors}",
        f"    Null target_path     : {df['target_path'].isna().sum():,} "
        f"({df['target_path'].isna().mean()*100:.1f}%)",
        f"    Δt range (seconds)   : "
        f"{df['delta_t_seconds'].min():.3f} – {df['delta_t_seconds'].max():.1f}",
        "",
        "  EVENT TYPE BREAKDOWN",
    ]

    for eid, count in sorted(event_counts.items()):
        name = event_type_map.get(int(eid), f"type_{eid}")
        lines.append(f"    ID {eid:2d}  {name:12s} : {count:,}")

    lines += [
        "",
        "  SESSION SIZE DISTRIBUTION",
        f"    Min events/session   : {session_sizes.min()}",
        f"    Median events/session: {session_sizes.median():.0f}",
        f"    Max events/session   : {session_sizes.max()}",
        f"    Sessions > 128 events: "
        f"{(session_sizes > 128).sum()} (will be windowed)",
        "",
        "  TOP 10 ACTORS BY EVENT COUNT",
    ]

    for actor, count in actor_counts.head(10).items():
        sessions = actor_sessions.get(actor, 0)
        lines.append(f"    {actor:35s} {count:7,} events  {sessions} sessions")

    lines += [
        "",
        "  ENCODING PIPELINE",
        f"    event_type vocab size : {len(pipeline.event_type_vocab)}",
        f"    actor_name vocab size : {len(pipeline.actor_vocab)}",
        f"    BPE vocab size        : {bpe_vocab}  "
        f"{'✓' if bpe_ready else '⚠ low — increase data'}",
        "",
        "  SEQUENCE CONSTRUCTION",
        f"    Total sequences       : {n_seqs}  "
        f"{'✓' if enough_seqs else '⚠ need ≥ 100'}",
        f"    Padded sequences      : {n_padded}  "
        f"(<128 events — single window)",
        f"    Windowed sequences    : {n_windowed}  "
        f"(>128 events — sliding window)",
        f"    Avg real tokens/seq   : {avg_real:.1f}",
        "",
        "  CALIBRATOR",
        f"    Seed RLS scores       : {len(rls_scores)}",
        f"    Baseline μ            : {calibrator.mu:.4f}",
        f"    Baseline σ            : {calibrator.sigma:.4f}",
        f"    Status                : {'✓ fitted' if cal_ready else '✗ not fitted'}",
        "",
        "  TRAINING READINESS",
        f"    Sequences             : {'✓' if enough_seqs else '✗'}  ({n_seqs})",
        f"    Actor diversity       : {'✓' if enough_actors else '✗'}  ({n_actors} actors)",
        f"    BPE vocab             : {'✓' if bpe_ready else '⚠'}  ({bpe_vocab} tokens)",
        f"    Calibrator seeded     : {'✓' if cal_ready else '✗'}",
        "",
    ]

    if enough_seqs and enough_actors and cal_ready:
        lines += [
            "  ✅  PIPELINE READY — proceed to training:",
            "      python3 audit_training.py \\",
            "        --sequences audit_sequences.pkl \\",
            "        --encoders  audit_encoders.pkl \\",
            "        --epochs    10",
        ]
    else:
        lines += [
            "  ⚠️   NOT READY — collect more data and re-run this script",
        ]

    lines.append("=" * 65)

    report = "\n".join(lines)

    # Print to terminal
    print("\n" + report)

    # Save to file
    report_path = output_dir / "audit_pipeline_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    log.info("Report saved → %s", report_path)

    return report


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AUDIT Orchestrator — parse → encode → sequence → report"
    )
    parser.add_argument(
        "--file", required=True,
        help="Path to user_behavior_ENHANCED.jsonl"
    )
    parser.add_argument(
        "--output", default=".",
        help="Output directory for all artefacts (default: current dir)"
    )
    parser.add_argument(
        "--skip-parse", action="store_true",
        help="Skip parsing and load existing parsed.csv instead"
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_start = time.time()
    log.info("AUDIT Orchestrator starting")
    log.info("  Input  : %s", args.file)
    log.info("  Output : %s", output_dir.resolve())

    # ── Stage 1: Parse ────────────────────────────────────────────────────
    if args.skip_parse:
        import pandas as pd
        csv_path = output_dir / "parsed.csv"
        log.info("Skipping parse — loading %s", csv_path)
        df = pd.read_csv(csv_path)
        log.info("Loaded %d events from CSV", len(df))
        # Restore list type for target_path_bpe if present
    else:
        df = stage_parse(args.file, output_dir)

    # ── Stage 2: Encode ───────────────────────────────────────────────────
    pipeline, encoded_df = stage_encode(df, output_dir)

    # ── Stage 3: Sequences ────────────────────────────────────────────────
    sequences = stage_sequences(encoded_df, output_dir)

    # ── Stage 4: Seed Calibrator ──────────────────────────────────────────
    calibrator, rls_scores = stage_seed_calibrator(sequences, output_dir)

    # ── Stage 5: Report ───────────────────────────────────────────────────
    stage_report(df, pipeline, sequences, calibrator, rls_scores, output_dir)

    log.info("─" * 60)
    log.info("  All stages complete in %s", elapsed(total_start))
    log.info("─" * 60)
    log.info("  Artefacts saved:")
    log.info("    parsed.csv")
    log.info("    audit_encoders.pkl")
    log.info("    audit_sequences.pkl")
    log.info("    audit_calibrator_seed.pkl")
    log.info("    audit_pipeline_report.txt")
    log.info("─" * 60)
    log.info("  Next step:")
    log.info("    python3 audit_training.py \\")
    log.info("      --sequences audit_sequences.pkl \\")
    log.info("      --encoders  audit_encoders.pkl \\")
    log.info("      --epochs    10")
    log.info("─" * 60)


if __name__ == "__main__":
    main()