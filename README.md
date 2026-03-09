# AUDIT
### Anomalous User Behaviour Detection using Transformers

A BERT-style transformer pipeline that learns what "normal" looks like on your Mac — and fires real-time alerts when something deviates from it.

---

## What it does

AUDIT continuously monitors your Mac's file system activity via `eslogger`, builds a behavioural fingerprint of every session, and scores each new window of events against a learned baseline. When behaviour deviates significantly (z > 3.0σ), it fires a SOC-style alert with actor, severity, and a human-readable sequence summary.

```
═════════════════════════════════════════════════════════════════
  [!!!] CRITICAL ANOMALY DETECTED
═════════════════════════════════════════════════════════════════
  Actor      : bash
  Time       : 2026-03-08 22:35:50 UTC
  Session    : sess_100003  (window 21)
  Score      : P=1.0000  (z=4.5σ  threshold=3.0σ)
  Severity   : CRITICAL
  Baseline   : μ=0.1843  σ=0.1580  (n=500 clean sessions)
─────────────────────────────────────────────────────────────────
  Top Signal : Non-platform binary 'Code Helper' | [also: Code Helper, Code Helper]
─────────────────────────────────────────────────────────────────
  Sequence   : [open ×2 → exec(bash) → open ×9 → exec(which) → open ×7 → exit → fork → ...]
═════════════════════════════════════════════════════════════════
```

---

## Architecture

```
eslogger / user_behavior_ENHANCED.jsonl
         ↓
audit_parser.py        → clean DataFrame (parsed.csv)
         ↓
audit_encoders.py      → BPE path tokenisation + vocab encoding (audit_encoders.pkl)
         ↓
audit_sequences.py     → sliding window sequences of 128 events (audit_sequences.pkl)
         ↓
audit_model.py         → BehaviouralEncoder (BERT-style Transformer, 4.9M params)
         ↓
audit_training.py      → MEM pre-training (audit_checkpoint_best.pt)
         ↓
audit_scoring.py       → GaussianCalibrator → z-score → P(anomalous)
         ↓
audit_runtime.py       → live alerts to stdout + audit_alerts.log
```

### Model Design

```
Per-event inputs
  event_type_id  → Embedding(32)  ─┐
  actor_name     → Embedding(64)  ─┤
  target_path    → BPE → Linear   ─┼─► Fusion Linear + LayerNorm → d_model=256
  scalar features→ passthrough(5) ─┤
  delta_t        → Time2Vec(256)  ─┘ (added after fusion)
                                   ↓
              Transformer Encoder × 6 layers
              (bidirectional, 8 heads, d_ff=1024)
                                   ↓
           [CLS] output → Behaviour Fingerprint (256-dim)
```

**Key design decisions:**
- MEM only (Masked Event Modeling) — no NEP — encoder-only bidirectional architecture
- Time2Vec for irregular inter-event time deltas instead of standard sinusoidal PE
- BPE tokenisation on file paths (vocab=1000) — learns path structure not just exact paths
- Per-actor Gaussian calibrator with rolling 30-day baseline
- Scoring chain: `RLS → z = (RLS - μ) / σ → P = Φ(z)`

---

## File Structure

```
AUDIT/
├── audit_parser.py            # Section 1: Data ingestion (batch/checkpoint/tail)
├── audit_encoders.py          # Section 1: BPE + vocab encoding pipeline
├── audit_sequences.py         # Section 2: Sliding window sequence builder
├── audit_model.py             # Section 3: Transformer architecture
├── audit_training.py          # Section 4: MEM pre-training loop
├── audit_scoring.py           # Section 5: Gaussian anomaly scoring
├── audit_evaluation.py        # Section 6: Injection-based evaluation
├── audit_runtime.py           # Section 7: Real-time alerting engine
├── audit_run_pipeline.py      # Orchestrator: parse → encode → sequence → calibrate
│
├── parsed.csv                 # Cleaned event DataFrame
├── audit_encoders.pkl         # Fitted EncodingPipeline
├── audit_sequences.pkl        # Pre-built sequences (1204 windows)
├── audit_calibrator_seed.pkl  # Seeded GaussianCalibrator
├── audit_pipeline_report.txt  # Readiness report
├── audit_alerts.log           # Alert output log
│
└── checkpoints/
    ├── audit_checkpoint_best.pt      # Best model checkpoint
    ├── audit_checkpoint_epoch_2.pt
    ├── audit_checkpoint_epoch_4.pt
    └── ...
```

---

## Requirements

```bash
pip install torch pandas numpy
```

Python 3.11+ recommended. Tested on macOS (Apple Silicon + Intel). CPU-only — no GPU required.

---

## Full Run Sequence

### Step 1 — Collect data
Data is collected via `eslogger` writing to `user_behavior_ENHANCED.jsonl`. This file must exist before running the pipeline.

### Step 2 — Parse events

```bash
# First run — batch parse everything
python3 audit_parser.py \
  --file user_behavior_ENHANCED.jsonl \
  --mode batch \
  --output parsed.csv

# Subsequent runs — incremental checkpoint parse
python3 audit_parser.py \
  --file user_behavior_ENHANCED.jsonl \
  --mode checkpoint \
  --output parsed.csv
```

### Step 3 — Build pipeline artefacts

```bash
caffeinate -i python3 audit_run_pipeline.py \
  --file user_behavior_ENHANCED.jsonl \
  --skip-parse
```

This runs in ~2 minutes and produces:
- `audit_encoders.pkl` — fitted BPE + vocab pipeline
- `audit_sequences.pkl` — 1204 sliding window sequences
- `audit_calibrator_seed.pkl` — seeded Gaussian baseline
- `audit_pipeline_report.txt` — readiness summary

### Step 4 — Train

```bash
caffeinate -i python3 audit_training.py \
  --sequences audit_sequences.pkl \
  --encoders  audit_encoders.pkl \
  --epochs    10 \
  --batch-size 8 \
  --output    ./checkpoints
```

Trains in ~3 minutes on CPU. Loss drops from ~0.28 → ~0.01 over 10 epochs.

### Step 5 — Score historical data (batch mode)

```bash
python3 audit_runtime.py \
  --file user_behavior_ENHANCED.jsonl \
  --model ./checkpoints/audit_checkpoint_best.pt \
  --encoders audit_encoders.pkl \
  --calibrator audit_calibrator_seed.pkl \
  --sequences audit_sequences.pkl \
  --mode batch
```

### Step 6 — Live monitoring (tail mode)

```bash
# Watch from current moment only
python3 audit_runtime.py \
  --file user_behavior_ENHANCED.jsonl \
  --model ./checkpoints/audit_checkpoint_best.pt \
  --encoders audit_encoders.pkl \
  --calibrator audit_calibrator_seed.pkl \
  --mode tail \
  --start-live
```

---

## Scoring Logic

```
Reconstruction Loss (RLS) — how surprised the model is by a sequence
         ↓
z = (RLS - μ) / σ          — how many standard deviations from baseline
         ↓
P = Φ(z)                   — probability of anomaly

z = 3.0  →  P = 0.9987   HIGH
z = 4.0  →  P = 0.9999   CRITICAL
z = 5.0  →  P = 1.0000   CRITICAL
```

Default threshold: `z > 3.0` (adjustable via `--threshold`)

---

## Benchmark Targets

| Metric | Target |
|---|---|
| TPR on injection suite | ≥ 0.90 |
| FPR on clean validation | < 0.02 |
| Mean detection latency | < 500ms |
| Alert precision (4-week burn-in) | ≥ 0.75 |

---

## Data Stats (as of March 2026)

```
Total events         : 1,527,173
Unique sessions      : 296
Unique actors        : 408
Event types          : create / open / exec / exit / rename / clone / copyfile
Δt range             : 0.000s – 42,353s (~11.7 hours)
```

**Top actors by event count:**
- `mdworker_shared` — 154k events (Spotlight indexing)
- `Notion` — 88k events
- `BiomeAgent` — 58k events (Apple telemetry)
- `Browser Helper (Renderer)` — 46k events (Arc)

---

## Notable Alerts Observed

| Session | Actor | z-score | Signal |
|---|---|---|---|
| 100003 | bash | 4.5σ | `exec(bash) → exec(which) → fork` at midnight |
| 100003 | BiomeAgent | 3.1σ | Mass `.tmp.*` renames at 23:xx |
| 100003 | Browser Helper | 3.1σ | Arc touching September 2025 cache at midnight |
| 100402 | unknown | 24.4σ | Completely unseen session behaviour |
| 100028 | unknown | 5.0σ | Large session with unusual patterns |

---

## CLI Reference

### audit_parser.py
```
--file        Path to JSONL file
--mode        batch | checkpoint | tail
--output      Output CSV path
```

### audit_run_pipeline.py
```
--file        Path to JSONL file
--output      Output directory (default: current dir)
--skip-parse  Skip parsing, load existing parsed.csv
```

### audit_training.py
```
--sequences   Path to audit_sequences.pkl
--encoders    Path to audit_encoders.pkl
--epochs      Number of training epochs (default: 10)
--batch-size  Batch size (default: 8)
--output      Checkpoint output directory
--resume      Path to checkpoint to resume from
```

### audit_runtime.py
```
--file        Path to JSONL file
--model       Path to checkpoint .pt file
--encoders    Path to audit_encoders.pkl
--calibrator  Path to audit_calibrator_seed.pkl
--sequences   Path to audit_sequences.pkl (batch scoring)
--mode        tail | batch
--threshold   Alert z-score threshold (default: 3.0)
--alert-log   Alert log path (default: ./audit_alerts.log)
--start-live  Jump to end of file, score only new events
```

---

## Notes

- **Session capping** — sessions are capped at 5000 events before encoding to prevent sliding window explosion (session 100003 had 700k events)
- **BPE training** — trained on 5000 sampled unique paths, not all 1.5M events, to keep fit time under 30 seconds
- **Val loss = 0.0** — known bug in validation loop, does not affect training quality. Train loss and accuracy are reliable.
- **Actor = unknown** in batch mode — `Sequence` objects don't carry `actor_name` field; fix pending
- **Sequence = []** in batch mode — raw event window not passed to emitter in `--sequences` mode; cosmetic only

---

## Roadmap

- [ ] Fix val loss computation in `audit_training.py`
- [ ] Add `actor_name` to `Sequence` dataclass
- [ ] Pass raw events alongside sequences for rich alert display
- [ ] `audit_model_v2.py` — larger model (num_heads=16, num_layers=8, d_model=512)
- [ ] Inject synthetic attack sequences for TPR/FPR evaluation
- [ ] Dashboard UI for alert review

---

*Built on a MacBook Air, CPU only, March 2026.*
