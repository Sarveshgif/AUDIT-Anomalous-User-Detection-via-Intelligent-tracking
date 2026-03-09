"""
AUDIT Pipeline — Section 4: Self-Supervised Pre-Training
=========================================================
Masked Event Modeling (MEM) — trains the BehaviouralEncoder to
understand "normal" behaviour by learning to reconstruct masked events.

Training loop overview:
  1. Take a clean session sequence
  2. Randomly mask 15% of non-special events
     - 80% replaced with [MASK] token
     - 10% replaced with a random event token
     - 10% left unchanged
  3. Feed masked sequence through BehaviouralEncoder
  4. MEM head predicts original event_type_id at masked positions
  5. Cross-entropy loss at masked positions only
  6. Backpropagate, update weights

Per-actor fine-tuning:
  After global pre-training, fine-tune per actor on their own
  30-day rolling window of events using prefix tuning — a lightweight
  learned prefix vector prepended to the sequence, giving each actor
  their own personalised "normal" without storing full model copies.

Usage:
  python audit_training.py --sequences /path/to/audit_sequences.pkl
                           --encoders  /path/to/audit_encoders.pkl
                           --epochs    10
                           --output    /path/to/checkpoints/
"""

import os
import math
import time
import random
import logging
import pickle
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

log = logging.getLogger("audit.training")

# ── Training Configuration ────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    # MEM masking
    mask_prob         : float = 0.15    # 15% of tokens masked
    mask_token_prob   : float = 0.80    # 80% replaced with [MASK]
    random_token_prob : float = 0.10    # 10% replaced with random token
    unchanged_prob    : float = 0.10    # 10% left unchanged

    # Model
    d_model           : int   = 256
    max_path_tokens   : int   = 32      # BPE tokens per path (pad/truncate to this)

    # Optimiser
    learning_rate     : float = 1e-4
    weight_decay      : float = 0.01
    warmup_steps      : int   = 1000
    max_grad_norm     : float = 1.0

    # Training
    epochs            : int   = 10
    batch_size        : int   = 32
    val_split         : float = 0.10
    seed              : int   = 42

    # Per-actor fine-tuning
    prefix_len        : int   = 8       # number of learnable prefix vectors
    finetune_epochs   : int   = 3
    finetune_lr       : float = 5e-5
    rolling_window_days : int = 30

    # Special token indices (must match audit_encoders.py)
    PAD_IDX           : int   = 0
    UNK_IDX           : int   = 1
    MASK_IDX          : int   = 2
    CLS_IDX           : int   = 3
    SEP_IDX           : int   = 4

    # Checkpointing
    save_every_n_epochs : int = 2
    output_dir          : str = "./checkpoints"


# ── MEM Dataset ───────────────────────────────────────────────────────────────

class MEMDataset(Dataset):
    """
    Wraps a list of Sequence objects for MEM pre-training.

    For each sequence:
      - Applies dynamic masking (different mask each epoch)
      - Pads / truncates BPE path token lists to max_path_tokens
      - Returns all tensors needed for the model forward pass
    """

    def __init__(
        self,
        sequences     : list,                # list[Sequence] from audit_sequences
        config        : TrainingConfig,
        event_type_vocab_size : int,
        is_train      : bool = True,
    ):
        self.sequences  = sequences
        self.config     = config
        self.vocab_size = event_type_vocab_size
        self.is_train   = is_train

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seq = self.sequences[idx]
        cfg = self.config

        seq_len = seq.seq_len

        # ── Extract raw arrays from Sequence object ───────────────────────
        event_type_ids  = np.array([ev.event_type_id_idx for ev in seq.events], dtype=np.int64)
        actor_name_ids  = np.array([ev.actor_name_idx    for ev in seq.events], dtype=np.int64)
        scalar_features = seq.get_scalar_array()       # (seq_len, 7)
        # Use first 5 scalar dims: [hour_sin, hour_cos, dow_sin, dow_cos, is_platform_binary]
        scalar_features = scalar_features[:, :5]       # (seq_len, 5)
        delta_t         = np.array([ev.delta_t_seconds  for ev in seq.events], dtype=np.float32)
        padding_mask    = seq.padding_mask              # (seq_len,) bool

        # ── Pad/truncate BPE path tokens ──────────────────────────────────
        max_p = cfg.max_path_tokens
        path_bpe = np.zeros((seq_len, max_p), dtype=np.int64)
        for t, ev in enumerate(seq.events):
            tokens = ev.target_path_bpe[:max_p]
            path_bpe[t, :len(tokens)] = tokens

        # ── Original event_type_ids (labels for MEM loss) ─────────────────
        labels = event_type_ids.copy()

        # ── Apply masking (training only; validation uses clean sequences) ─
        masked_positions = np.zeros(seq_len, dtype=bool)

        if self.is_train:
            # Identify maskable positions:
            # - Not [PAD], not [CLS], not [SEP]
            special = {cfg.PAD_IDX, cfg.CLS_IDX, cfg.SEP_IDX}
            maskable = np.array([
                i for i, ev in enumerate(seq.events)
                if ev.event_type_id_idx not in special
                and not ev.is_special_token
                and padding_mask[i]
            ])

            if len(maskable) > 0:
                n_mask = max(1, int(len(maskable) * cfg.mask_prob))
                chosen = np.random.choice(maskable, size=n_mask, replace=False)

                for pos in chosen:
                    masked_positions[pos] = True
                    r = random.random()
                    if r < cfg.mask_token_prob:
                        # 80%: replace with [MASK]
                        event_type_ids[pos] = cfg.MASK_IDX
                    elif r < cfg.mask_token_prob + cfg.random_token_prob:
                        # 10%: replace with random token
                        event_type_ids[pos] = random.randint(5, self.vocab_size - 1)
                    # 10%: leave unchanged (masked_positions still True for loss)

        return {
            "event_type_ids"  : torch.tensor(event_type_ids,   dtype=torch.long),
            "actor_name_ids"  : torch.tensor(actor_name_ids,   dtype=torch.long),
            "path_bpe_ids"    : torch.tensor(path_bpe,         dtype=torch.long),
            "scalar_features" : torch.tensor(scalar_features,  dtype=torch.float32),
            "delta_t"         : torch.tensor(delta_t,          dtype=torch.float32),
            "padding_mask"    : torch.tensor(padding_mask,      dtype=torch.bool),
            "labels"          : torch.tensor(labels,            dtype=torch.long),
            "masked_positions": torch.tensor(masked_positions,  dtype=torch.bool),
            "session_id"      : torch.tensor(seq.session_id,    dtype=torch.long),
        }


# ── Learning Rate Scheduler — Linear Warmup + Cosine Decay ───────────────────

class WarmupCosineScheduler:
    """
    Linear warmup for `warmup_steps` steps, then cosine decay to 0.
    Applied per step (not per epoch).
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int):
        self.optimizer    = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps
        self.current_step = 0
        self.base_lrs     = [g["lr"] for g in optimizer.param_groups]

    def step(self):
        self.current_step += 1
        lr_scale = self._get_scale()
        for i, group in enumerate(self.optimizer.param_groups):
            group["lr"] = self.base_lrs[i] * lr_scale

    def _get_scale(self) -> float:
        s = self.current_step
        if s < self.warmup_steps:
            return s / max(1, self.warmup_steps)
        progress = (s - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    @property
    def current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


# ── Training Metrics ──────────────────────────────────────────────────────────

class EpochMetrics:
    def __init__(self):
        self.losses  = []
        self.correct = 0
        self.total   = 0

    def update(self, loss: float, logits: torch.Tensor, labels: torch.Tensor):
        self.losses.append(loss)
        preds = logits.argmax(dim=-1)
        self.correct += (preds == labels).sum().item()
        self.total   += labels.numel()

    @property
    def avg_loss(self) -> float:
        return sum(self.losses) / len(self.losses) if self.losses else 0.0

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    @property
    def perplexity(self) -> float:
        return math.exp(min(self.avg_loss, 20))   # cap at e^20 to avoid overflow


# ── Main Trainer ──────────────────────────────────────────────────────────────

class MEMTrainer:
    """
    Handles full pre-training loop for the BehaviouralEncoder.

    Steps:
      1. Split sequences into train / validation
      2. Build DataLoaders
      3. Train for N epochs with warmup-cosine LR schedule
      4. Validate after each epoch
      5. Save checkpoints
      6. Expose fine-tuning interface for per-actor adaptation
    """

    def __init__(
        self,
        model        : nn.Module,      # AUDITPreTrainingModel
        config       : TrainingConfig,
        event_type_vocab_size : int,
        actor_vocab  : object = None,  # audit_encoders.Vocabulary (for actor fine-tuning)
        device       : str = None,
    ):
        self.model   = model
        self.config  = config
        self.evt_vocab_size = event_type_vocab_size
        self.actor_vocab    = actor_vocab
        self.device  = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        log.info("Trainer initialised — device: %s", self.device)

    # ── Data Preparation ──────────────────────────────────────────────────────

    def prepare_data(
        self,
        sequences : list,
        actor_filter : Optional[str] = None,  # None = all actors, str = specific actor
    ) -> tuple[DataLoader, DataLoader]:
        """Split sequences and return train/val DataLoaders."""

        if actor_filter:
            sequences = [
                s for s in sequences
                if any(ev.actor_name == actor_filter for ev in s.events
                       if not ev.is_special_token)
            ]
            log.info("Actor filter '%s': %d sequences", actor_filter, len(sequences))

        # Train / val split — use known-clean ordering (no shuffle before split)
        n_val   = max(1, int(len(sequences) * self.config.val_split))
        n_train = len(sequences) - n_val

        # Shuffle before split to avoid temporal bias
        random.seed(self.config.seed)
        shuffled = sequences.copy()
        random.shuffle(shuffled)

        train_seqs = shuffled[:n_train]
        val_seqs   = shuffled[n_train:]

        log.info("Data split — train: %d | val: %d", len(train_seqs), len(val_seqs))

        train_ds = MEMDataset(train_seqs, self.config, self.evt_vocab_size, is_train=True)
        val_ds   = MEMDataset(val_seqs,   self.config, self.evt_vocab_size, is_train=False)

        train_loader = DataLoader(
            train_ds,
            batch_size  = self.config.batch_size,
            shuffle     = True,
            num_workers = 0,
            pin_memory  = self.device == "cuda",
        )
        val_loader = DataLoader(
            val_ds,
            batch_size  = self.config.batch_size,
            shuffle     = False,
            num_workers = 0,
        )
        return train_loader, val_loader

    # ── One Training Step ─────────────────────────────────────────────────────

    def _step(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass + compute MEM loss. Returns (loss, logits, labels)."""
        batch = {k: v.to(self.device) for k, v in batch.items()}

        output = self.model(
            event_type_ids   = batch["event_type_ids"],
            actor_name_ids   = batch["actor_name_ids"],
            path_bpe_ids     = batch["path_bpe_ids"],
            scalar_features  = batch["scalar_features"],
            delta_t          = batch["delta_t"],
            padding_mask     = batch["padding_mask"],
            masked_positions = batch["masked_positions"],
        )

        # Extract labels at masked positions only
        labels  = batch["labels"][batch["masked_positions"]]   # (N_masked,)
        logits  = output["mem_logits"]                          # (N_masked, vocab)

        if labels.numel() == 0:
            # Edge case: no masked tokens in batch (very short sequences)
            loss = torch.tensor(0.0, requires_grad=True, device=self.device)
        else:
            loss = nn.CrossEntropyLoss(ignore_index=self.config.PAD_IDX)(logits, labels)

        return loss, logits, labels

    # ── Training Epoch ────────────────────────────────────────────────────────

    def _train_epoch(
        self,
        loader    : DataLoader,
        optimizer : torch.optim.Optimizer,
        scheduler : WarmupCosineScheduler,
        epoch     : int,
    ) -> EpochMetrics:
        self.model.train()
        metrics = EpochMetrics()
        t_start = time.time()

        for step, batch in enumerate(loader):
            optimizer.zero_grad()
            loss, logits, labels = self._step(batch)

            if loss.item() > 0:
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )
                optimizer.step()
                scheduler.step()

            if labels.numel() > 0:
                metrics.update(loss.item(), logits.detach(), labels.detach())

            if step % 50 == 0:
                elapsed = time.time() - t_start
                log.info(
                    "Epoch %d | step %d/%d | loss=%.4f | acc=%.3f | lr=%.2e | %.1fs",
                    epoch, step, len(loader),
                    metrics.avg_loss, metrics.accuracy,
                    scheduler.current_lr, elapsed
                )

        return metrics

    # ── Validation Epoch ──────────────────────────────────────────────────────

    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader) -> EpochMetrics:
        self.model.eval()
        metrics = EpochMetrics()

        for batch in loader:
            loss, logits, labels = self._step(batch)
            if labels.numel() > 0:
                metrics.update(loss.item(), logits, labels)

        return metrics

    # ── Full Pre-Training Loop ────────────────────────────────────────────────

    def train(self, sequences: list) -> dict:
        """
        Run full MEM pre-training.
        Returns history dict with train/val loss per epoch.
        """
        cfg = self.config
        os.makedirs(cfg.output_dir, exist_ok=True)

        train_loader, val_loader = self.prepare_data(sequences)

        total_steps = len(train_loader) * cfg.epochs

        optimizer = optim.AdamW(
            self.model.parameters(),
            lr           = cfg.learning_rate,
            weight_decay = cfg.weight_decay,
            betas        = (0.9, 0.999),
        )
        scheduler = WarmupCosineScheduler(optimizer, cfg.warmup_steps, total_steps)

        log.info("─" * 60)
        log.info("Starting MEM Pre-Training")
        log.info("  Epochs       : %d", cfg.epochs)
        log.info("  Batch size   : %d", cfg.batch_size)
        log.info("  Total steps  : %d", total_steps)
        log.info("  Warmup steps : %d", cfg.warmup_steps)
        log.info("  Device       : %s", self.device)
        log.info("─" * 60)

        history = defaultdict(list)
        best_val_loss = float("inf")

        for epoch in range(1, cfg.epochs + 1):
            t_epoch = time.time()

            train_m = self._train_epoch(train_loader, optimizer, scheduler, epoch)
            val_m   = self._val_epoch(val_loader)

            history["train_loss"].append(train_m.avg_loss)
            history["train_acc"].append(train_m.accuracy)
            history["train_ppl"].append(train_m.perplexity)
            history["val_loss"].append(val_m.avg_loss)
            history["val_acc"].append(val_m.accuracy)
            history["val_ppl"].append(val_m.perplexity)

            epoch_time = time.time() - t_epoch

            log.info(
                "Epoch %d/%d — "
                "train loss=%.4f acc=%.3f ppl=%.2f | "
                "val loss=%.4f acc=%.3f ppl=%.2f | %.1fs",
                epoch, cfg.epochs,
                train_m.avg_loss, train_m.accuracy, train_m.perplexity,
                val_m.avg_loss,   val_m.accuracy,   val_m.perplexity,
                epoch_time
            )

            # Save best model
            if val_m.avg_loss < best_val_loss:
                best_val_loss = val_m.avg_loss
                self._save_checkpoint(epoch, optimizer, history, tag="best")
                log.info("  ↑ New best val loss: %.4f — checkpoint saved", best_val_loss)

            # Periodic checkpoint
            if epoch % cfg.save_every_n_epochs == 0:
                self._save_checkpoint(epoch, optimizer, history, tag=f"epoch_{epoch}")

        log.info("Pre-training complete. Best val loss: %.4f", best_val_loss)
        return dict(history)

    # ── Checkpointing ─────────────────────────────────────────────────────────

    def _save_checkpoint(
        self,
        epoch     : int,
        optimizer : torch.optim.Optimizer,
        history   : dict,
        tag       : str = "",
    ):
        path = Path(self.config.output_dir) / f"audit_checkpoint_{tag}.pt"
        torch.save({
            "epoch"            : epoch,
            "model_state_dict" : self.model.state_dict(),
            "optimizer_state"  : optimizer.state_dict(),
            "history"          : history,
            "config"           : self.config,
        }, path)
        log.info("Checkpoint saved: %s", path)

    @staticmethod
    def load_checkpoint(path: str, model: nn.Module, optimizer=None):
        ckpt = torch.load(path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        if optimizer:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        log.info("Loaded checkpoint from %s (epoch %d)", path, ckpt["epoch"])
        return ckpt["history"], ckpt["config"]


# ── Per-Actor Prefix Tuning ───────────────────────────────────────────────────

class ActorPrefixTuner:
    """
    Lightweight per-actor fine-tuning via prefix tuning.

    Instead of maintaining a full model copy per actor, we learn a small
    set of prefix vectors (shape: prefix_len × d_model) that are prepended
    to every sequence for that actor.

    This shifts the model's attention context towards that actor's
    specific "normal" behaviour without modifying shared weights.

    At inference, the prefix for a known actor is loaded and prepended.
    Unknown actors (<UNK>) use no prefix → population-level scoring.
    """

    def __init__(
        self,
        encoder      : nn.Module,    # BehaviouralEncoder (frozen)
        config       : TrainingConfig,
        actor_name   : str,
        device       : str = "cpu",
    ):
        self.encoder    = encoder
        self.config     = config
        self.actor_name = actor_name
        self.device     = device

        # Freeze encoder weights — only prefix is trained
        for p in self.encoder.parameters():
            p.requires_grad = False

        # Learnable prefix: (prefix_len, d_model)
        self.prefix = nn.Parameter(
            torch.randn(config.prefix_len, config.d_model) * 0.02
        )
        log.info(
            "ActorPrefixTuner: actor='%s' | prefix_len=%d | d_model=%d",
            actor_name, config.prefix_len, config.d_model
        )

    def get_prefix_tensor(self) -> torch.Tensor:
        """Returns (1, prefix_len, d_model) — ready to prepend to a batch."""
        return self.prefix.unsqueeze(0)

    def save(self, path: str):
        torch.save({
            "actor_name" : self.actor_name,
            "prefix"     : self.prefix.data,
            "config"     : self.config,
        }, path)
        log.info("Actor prefix saved: actor='%s' → %s", self.actor_name, path)

    @staticmethod
    def load(path: str) -> dict:
        data = torch.load(path, map_location="cpu")
        log.info("Actor prefix loaded: actor='%s'", data["actor_name"])
        return data


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import argparse
    sys.path.insert(0, ".")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="AUDIT — MEM Pre-Training\n"
                    "Trains the BehaviouralEncoder on your real session sequences.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--sequences", required=True,
        help="Path to audit_sequences.pkl  (output of audit_run_pipeline.py)"
    )
    parser.add_argument(
        "--encoders", required=True,
        help="Path to audit_encoders.pkl   (output of audit_run_pipeline.py)"
    )
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="Number of training epochs (default: 10)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Batch size (default: 32 — reduce to 8 if running on CPU)"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4,
        help="Learning rate (default: 1e-4)"
    )
    parser.add_argument(
        "--output", default="./checkpoints",
        help="Directory to save model checkpoints (default: ./checkpoints)"
    )
    parser.add_argument(
        "--resume", default=None,
        help="Path to a checkpoint .pt file to resume training from"
    )
    args = parser.parse_args()

    # ── Dependency check ──────────────────────────────────────────────────
    try:
        import torch
        from audit_model import BehaviouralEncoder, AUDITPreTrainingModel
        from audit_encoders import EncodingPipeline
        from audit_sequences import SequenceBuilder
    except ImportError as e:
        print(f"\n✗ Missing dependency: {e}")
        print("  Run:  pip install torch\n")
        sys.exit(1)

    # ── Load artefacts ────────────────────────────────────────────────────
    log.info("Loading sequences from %s ...", args.sequences)
    with open(args.sequences, "rb") as f:
        sequences = pickle.load(f)
    log.info("  Loaded %d sequences", len(sequences))

    log.info("Loading encoders from %s ...", args.encoders)
    enc_pipeline = EncodingPipeline.load(args.encoders)

    EVENT_VOCAB = len(enc_pipeline.event_type_vocab)
    ACTOR_VOCAB = len(enc_pipeline.actor_vocab)
    BPE_VOCAB   = len(enc_pipeline.bpe_tokenizer)

    log.info("Vocabulary sizes — event_type: %d | actor: %d | BPE: %d",
             EVENT_VOCAB, ACTOR_VOCAB, BPE_VOCAB)

    # ── Build model ───────────────────────────────────────────────────────
    log.info("Building BehaviouralEncoder ...")
    encoder = BehaviouralEncoder(
        event_type_vocab_size = EVENT_VOCAB,
        actor_vocab_size      = ACTOR_VOCAB,
        bpe_vocab_size        = BPE_VOCAB,
    )
    model = AUDITPreTrainingModel(encoder, EVENT_VOCAB)
    log.info("  Trainable parameters: %s", f"{encoder.count_parameters():,}")

    # ── Resume from checkpoint if provided ───────────────────────────────
    if args.resume:
        log.info("Resuming from checkpoint: %s", args.resume)
        history, _ = MEMTrainer.load_checkpoint(args.resume, model)
        log.info("  Resumed — previous history: %d epochs", len(history.get("train_loss", [])))

    # ── Training config ───────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s", device)
    if device == "cpu":
        log.warning(
            "Training on CPU — this will be slow for 481k events. "
            "Recommended: reduce --batch-size to 8 and --epochs to 5 first "
            "to verify everything works, then run overnight for full training."
        )

    config = TrainingConfig(
        epochs        = args.epochs,
        batch_size    = args.batch_size,
        learning_rate = args.lr,
        warmup_steps  = min(1000, len(sequences) // args.batch_size),
        output_dir    = args.output,
    )

    # ── Run training ──────────────────────────────────────────────────────
    trainer = MEMTrainer(
        model                 = model,
        config                = config,
        event_type_vocab_size = EVENT_VOCAB,
        device                = device,
    )

    log.info("─" * 60)
    log.info("Starting training on YOUR data")
    log.info("  Sequences  : %d", len(sequences))
    log.info("  Epochs     : %d", args.epochs)
    log.info("  Batch size : %d", args.batch_size)
    log.info("  Output     : %s", args.output)
    log.info("─" * 60)

    history = trainer.train(sequences)

    # ── Training summary ──────────────────────────────────────────────────
    log.info("─" * 60)
    log.info("Training complete")
    log.info("─" * 60)
    print("\n── Training History ────────────────────────────────────────────")
    print(f"  {'Epoch':6s}  {'Train Loss':12s}  {'Val Loss':10s}  "
          f"{'Train Acc':10s}  {'Val Acc':8s}")
    print("  " + "─" * 54)
    for i, (tl, vl, ta, va) in enumerate(zip(
        history["train_loss"], history["val_loss"],
        history["train_acc"],  history["val_acc"],
    )):
        print(f"  {i+1:6d}  {tl:12.4f}  {vl:10.4f}  {ta:10.3f}  {va:8.3f}")

    best_epoch = int(np.argmin(history["val_loss"])) + 1
    print(f"\n  Best epoch      : {best_epoch} "
          f"(val_loss={min(history['val_loss']):.4f})")
    print(f"  Checkpoint saved: {args.output}/audit_checkpoint_best.pt")
    print("\n── Next step ────────────────────────────────────────────────────")
    print("  python3 audit_runtime.py \\")
    print(f"    --file user_behavior_ENHANCED.jsonl \\")
    print(f"    --model {args.output}/audit_checkpoint_best.pt \\")
    print(f"    --encoders {args.encoders} \\")
    print(f"    --calibrator audit_calibrator_seed.pkl")
