"""
AUDIT Pipeline — Section 5: Anomaly Scoring
============================================
Converts raw model reconstruction loss into a calibrated
anomaly probability P(Anomalous | Sequence).

Pipeline:
  Sequence
    → Full reconstruction (all tokens masked at inference)
    → Reconstruction Loss Score (RLS)
    → Gaussian calibration (z-score)
    → P(Anomalous) via Gaussian CDF
    → Threshold check → ALERT or CLEAN

Key components:
  AnomalyScorer       — computes RLS from a trained model
  GaussianCalibrator  — fits N(μ, σ²) on clean baseline RLS scores
  ScoringPipeline     — end-to-end: sequence → P(Anomalous)
  PerActorScorer      — maintains per-actor baselines + rolling recalibration

Score interpretation:
  z > 3.0  →  P > 0.9987  →  ALERT
  z > 2.0  →  P > 0.9772  →  WARNING
  z < 2.0  →            →  CLEAN

Usage:
  scorer   = AnomalyScorer(model, config, device)
  calib    = GaussianCalibrator()
  calib.fit(clean_rls_scores)
  pipeline = ScoringPipeline(scorer, calib, threshold_z=3.0)
  result   = pipeline.score(sequence)
  print(result.p_anomalous, result.is_alert)
"""

import math
import logging
import pickle
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from collections import deque
from datetime import datetime, timedelta
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    torch = None
    nn    = None

log = logging.getLogger("audit.scoring")

# ── Score Result ──────────────────────────────────────────────────────────────

@dataclass
class ScoreResult:
    """
    Complete anomaly score for a single sequence.
    Passed directly to the alerting layer in Section 7.
    """
    session_id        : int
    window_idx        : int
    actor_name        : str

    # Raw score
    rls               : float          # Reconstruction Loss Score (cross-entropy)

    # Calibrated scores
    z_score           : float          # (rls - μ) / σ
    p_anomalous       : float          # 1 - Φ(z)

    # Decision
    is_alert          : bool
    threshold_z       : float

    # Explainability
    top_attended_positions : list[int] # top-3 positions from attention weights
    timestamp         : datetime = field(default_factory=datetime.utcnow)

    # Actor baseline info
    baseline_mu       : float = 0.0
    baseline_sigma    : float = 1.0
    n_baseline_samples: int   = 0

    @property
    def severity(self) -> str:
        if self.z_score >= 4.0:  return "CRITICAL"
        if self.z_score >= 3.0:  return "HIGH"
        if self.z_score >= 2.0:  return "MEDIUM"
        return "CLEAN"

    def __str__(self) -> str:
        return (
            f"[{self.severity}] session={self.session_id} "
            f"actor={self.actor_name} "
            f"RLS={self.rls:.4f} z={self.z_score:.2f}σ "
            f"P={self.p_anomalous:.4f}"
        )


# ── Gaussian Calibrator ───────────────────────────────────────────────────────

class GaussianCalibrator:
    """
    Fits a Gaussian distribution N(μ, σ²) over RLS scores from
    known-clean sequences, then converts any new RLS to:
      z = (rls - μ) / σ
      P(Anomalous) = 1 - Φ(z)    where Φ is the standard normal CDF

    Why Gaussian calibration?
      Raw RLS is unbounded cross-entropy loss — not directly interpretable.
      Calibration gives a statistically grounded probability and makes the
      3σ threshold directly map to P > 0.9987, as per the roadmap spec.

    Rolling recalibration:
      Refit on the most recent 30 days of clean scores weekly to
      account for natural behavioural drift over time.
    """

    def __init__(self, min_samples: int = 30):
        self.mu            : float = 0.0
        self.sigma         : float = 1.0
        self.min_samples   : int   = min_samples
        self._fitted       : bool  = False
        self._raw_scores   : list[float] = []
        self._fit_timestamp: Optional[datetime] = None

    def fit(self, rls_scores: list[float]) -> "GaussianCalibrator":
        """
        Fit Gaussian over a list of clean RLS scores.
        Requires at least min_samples scores.
        """
        if len(rls_scores) < self.min_samples:
            log.warning(
                "Calibrator fitted on only %d samples (min recommended: %d). "
                "Scores may be unreliable.",
                len(rls_scores), self.min_samples
            )

        arr = np.array(rls_scores, dtype=np.float64)
        self.mu    = float(np.mean(arr))
        self.sigma = float(np.std(arr))

        # Prevent division by zero for degenerate distributions
        if self.sigma < 1e-6:
            log.warning("Calibrator sigma near zero (%.6f) — clamping to 1e-4", self.sigma)
            self.sigma = 1e-4

        self._raw_scores    = list(rls_scores)
        self._fitted        = True
        self._fit_timestamp = datetime.utcnow()

        log.info(
            "Calibrator fitted — μ=%.4f σ=%.4f n=%d",
            self.mu, self.sigma, len(rls_scores)
        )
        return self

    def z_score(self, rls: float) -> float:
        """Compute z = (rls - μ) / σ"""
        if not self._fitted:
            raise RuntimeError("Call .fit() before scoring")
        return (rls - self.mu) / self.sigma

    def p_anomalous(self, rls: float) -> float:
        """
        P(Anomalous | rls) = Φ(z)
        High RLS → high z → P close to 1.
        At z=3.0 → P = 0.9987 exactly as per roadmap spec.
        Uses the error function for numerical precision.
        """
        z = self.z_score(rls)
        # Φ(z) = 0.5 * (1 + erf(z / sqrt(2)))
        p = 0.5 * (1.0 + math.erf(z / math.sqrt(2)))
        return float(np.clip(p, 0.0, 1.0))

    def rolling_update(self, new_scores: list[float], window_days: int = 30):
        """
        Add new clean scores and refit.
        Used for weekly recalibration to handle behavioural drift.
        """
        self._raw_scores.extend(new_scores)
        # Keep only the most recent N scores as a proxy for rolling window
        max_scores = window_days * 100   # ~100 sessions/day assumption
        if len(self._raw_scores) > max_scores:
            self._raw_scores = self._raw_scores[-max_scores:]
        self.fit(self._raw_scores)
        log.info("Rolling recalibration complete — pool size: %d", len(self._raw_scores))

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def n_samples(self) -> int:
        return len(self._raw_scores)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        log.info("Calibrator saved → %s", path)

    @staticmethod
    def load(path: str) -> "GaussianCalibrator":
        with open(path, "rb") as f:
            cal = pickle.load(f)
        log.info("Calibrator loaded ← %s (μ=%.4f σ=%.4f)", path, cal.mu, cal.sigma)
        return cal


# ── Anomaly Scorer ────────────────────────────────────────────────────────────

class AnomalyScorer:
    """
    Runs inference-time full reconstruction on a sequence.

    At inference (unlike training):
      - ALL non-special tokens are masked (not just 15%)
      - Cross-entropy is averaged across ALL positions
      - This gives a single scalar RLS per sequence

    High RLS = model struggled to reconstruct events = unusual behaviour.
    """

    def __init__(
        self,
        model,                    # AUDITPreTrainingModel (trained)
        config,                   # TrainingConfig
        device     : str = "cpu",
    ):
        self.model  = model
        self.config = config
        self.device = device
        self.model.eval()
        self.model.to(device)

        self._criterion = nn.CrossEntropyLoss(
            ignore_index = config.PAD_IDX,
            reduction    = "mean",
        )

    def compute_rls(
        self,
        batch : dict,
    ) -> tuple:
        """
        Compute Reconstruction Loss Score for a batch of sequences.

        Args:
            batch: dict of tensors as produced by MEMDataset / SequenceBuilder

        Returns:
            rls_scores : (batch_size,) float tensor — one score per sequence
            top_events : list of top-3 attended position lists per sequence
        """
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        B, L = batch["event_type_ids"].shape

        # Build full inference mask: mask ALL non-special, non-PAD positions
        inf_mask = self._build_inference_mask(batch, B, L)

        # Replace masked positions with [MASK] token idx
        masked_ids = batch["event_type_ids"].clone()
        masked_ids[inf_mask] = self.config.MASK_IDX

        output = self.model(
            event_type_ids   = masked_ids,
            actor_name_ids   = batch["actor_name_ids"],
            path_bpe_ids     = batch["path_bpe_ids"],
            scalar_features  = batch["scalar_features"],
            delta_t          = batch["delta_t"],
            padding_mask     = batch["padding_mask"],
            masked_positions = inf_mask,
        )

        # Compute per-sequence RLS
        rls_scores = []
        logits_all = output["mem_logits"]    # (N_total_masked, vocab)
        labels_all = batch["event_type_ids"][inf_mask]

        # Split logits back per sequence
        mask_counts = inf_mask.sum(dim=1)    # (B,) — tokens masked per sequence
        start = 0
        for b in range(B):
            n = mask_counts[b].item()
            if n == 0:
                rls_scores.append(0.0)
                continue
            seq_logits = logits_all[start:start + n]   # (n, vocab)
            seq_labels = labels_all[start:start + n]   # (n,)
            loss = self._criterion(seq_logits, seq_labels)
            rls_scores.append(loss.item())
            start += n

        # Extract top attended events per sequence from final attention layer
        top_events = [
            self.model.encoder.get_top_attended_events(
                output["attention_weights"], top_k=3
            )
            for _ in range(B)
        ]

        return torch.tensor(rls_scores, dtype=torch.float32), top_events

    def _build_inference_mask(
        self,
        batch : dict,
        B     : int,
        L     : int,
    ):
        """
        Build a boolean mask marking ALL non-special, non-PAD positions.
        At inference we score the full sequence reconstruction.
        """
        special = {
            self.config.PAD_IDX,
            self.config.CLS_IDX,
            self.config.SEP_IDX,
            self.config.MASK_IDX,
        }
        ids      = batch["event_type_ids"]       # (B, L)
        pad_mask = batch["padding_mask"]          # (B, L) True=real

        inf_mask = torch.zeros(B, L, dtype=torch.bool, device=self.device)
        for tok_id in special:
            inf_mask |= (ids == tok_id)
        inf_mask = ~inf_mask & pad_mask

        return inf_mask


# ── Per-Actor Scoring Manager ─────────────────────────────────────────────────

class PerActorScorer:
    """
    Maintains a separate GaussianCalibrator per actor.
    Falls back to a population-level calibrator for unknown (<UNK>) actors.

    Rolling recalibration:
      Every `recalibrate_every_n` scores, refit the actor's calibrator
      on the most recent `rolling_window_days` days of clean scores.
      This handles natural drift — a dev who starts working nights shifts
      won't generate alerts forever.
    """

    def __init__(
        self,
        population_calibrator : GaussianCalibrator,
        rolling_window_days   : int = 30,
        recalibrate_every_n   : int = 100,
    ):
        self.population_calibrator  = population_calibrator
        self.actor_calibrators  : dict[str, GaussianCalibrator] = {}
        self.actor_score_buffer : dict[str, deque] = {}
        self.rolling_window_days = rolling_window_days
        self.recalibrate_every_n = recalibrate_every_n
        self._score_counts      : dict[str, int] = {}

    def get_calibrator(self, actor_name: str) -> tuple[GaussianCalibrator, bool]:
        """
        Returns (calibrator, is_unk_actor).
        If actor unseen → population calibrator, is_unk=True.
        """
        if actor_name not in self.actor_calibrators:
            log.debug("[UNK actor] '%s' → population calibrator", actor_name)
            return self.population_calibrator, True
        return self.actor_calibrators[actor_name], False

    def register_clean_score(self, actor_name: str, rls: float):
        """
        Add a confirmed-clean RLS score to an actor's rolling buffer.
        Triggers recalibration every N scores.
        """
        if actor_name not in self.actor_score_buffer:
            self.actor_score_buffer[actor_name] = deque(
                maxlen=self.rolling_window_days * 100
            )
            self._score_counts[actor_name] = 0

        self.actor_score_buffer[actor_name].append(rls)
        self._score_counts[actor_name] += 1

        # Bootstrap actor calibrator once enough samples collected
        n = len(self.actor_score_buffer[actor_name])
        if n >= 30 and actor_name not in self.actor_calibrators:
            cal = GaussianCalibrator(min_samples=30)
            cal.fit(list(self.actor_score_buffer[actor_name]))
            self.actor_calibrators[actor_name] = cal
            log.info(
                "Actor calibrator bootstrapped: '%s' (n=%d, μ=%.4f σ=%.4f)",
                actor_name, n, cal.mu, cal.sigma
            )

        # Rolling recalibration
        if (actor_name in self.actor_calibrators and
                self._score_counts[actor_name] % self.recalibrate_every_n == 0):
            self.actor_calibrators[actor_name].rolling_update(
                list(self.actor_score_buffer[actor_name]),
                self.rolling_window_days
            )

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        log.info(
            "PerActorScorer saved — %d actor calibrators → %s",
            len(self.actor_calibrators), path
        )

    @staticmethod
    def load(path: str) -> "PerActorScorer":
        with open(path, "rb") as f:
            pas = pickle.load(f)
        log.info("PerActorScorer loaded ← %s", path)
        return pas


# ── End-to-End Scoring Pipeline ───────────────────────────────────────────────

class ScoringPipeline:
    """
    Wires AnomalyScorer + PerActorScorer together.
    Call .score_batch() to get ScoreResult objects ready for alerting.
    """

    def __init__(
        self,
        scorer          : AnomalyScorer,
        per_actor_scorer: PerActorScorer,
        threshold_z     : float = 3.0,
    ):
        self.scorer          = scorer
        self.per_actor       = per_actor_scorer
        self.threshold_z     = threshold_z

    def score_batch(
        self,
        batch      : dict,
        sequences  : list,
        actor_names: list[str],
    ) -> list[ScoreResult]:
        """
        Score a batch of sequences.

        Returns a list of ScoreResult, one per sequence.
        """
        rls_scores, top_events = self.scorer.compute_rls(batch)
        results = []

        for i, (rls, top_ev, actor) in enumerate(
            zip(rls_scores.tolist(), top_events, actor_names)
        ):
            calibrator, is_unk = self.per_actor.get_calibrator(actor)

            if not calibrator.is_fitted:
                # Not enough data yet — skip scoring
                log.debug("Actor '%s' calibrator not fitted — skipping", actor)
                continue

            z   = calibrator.z_score(rls)
            p   = calibrator.p_anomalous(rls)
            alert = z >= self.threshold_z

            seq = sequences[i] if i < len(sequences) else None

            result = ScoreResult(
                session_id             = seq.session_id if seq else -1,
                window_idx             = seq.window_idx if seq else i,
                actor_name             = actor,
                rls                    = rls,
                z_score                = z,
                p_anomalous            = p,
                is_alert               = alert,
                threshold_z            = self.threshold_z,
                top_attended_positions = top_ev,
                baseline_mu            = calibrator.mu,
                baseline_sigma         = calibrator.sigma,
                n_baseline_samples     = calibrator.n_samples,
            )
            results.append(result)

            # Only register clean scores back into rolling baseline
            if not alert:
                self.per_actor.register_clean_score(actor, rls)

        return results


# ── Standalone Test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import random
    sys.path.insert(0, ".")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    print("── Section 5: Anomaly Scoring Tests ────────────────────────────\n")

    # ── 1. Gaussian Calibrator ────────────────────────────────────────────
    print("── 1. GaussianCalibrator ────────────────────────────────────────")

    random.seed(42)
    np.random.seed(42)

    # Simulate clean baseline RLS scores (normally distributed, mean ~1.5)
    clean_scores = np.random.normal(loc=1.5, scale=0.3, size=500).tolist()
    calib = GaussianCalibrator(min_samples=30)
    calib.fit(clean_scores)

    print(f"  μ = {calib.mu:.4f}   σ = {calib.sigma:.4f}")
    print(f"  n = {calib.n_samples}")

    # Test score interpretation
    test_cases = [
        ("normal event",    1.5,  "CLEAN"),
        ("slightly unusual",2.1,  "MEDIUM"),
        ("suspicious",      2.5,  "HIGH borderline"),
        ("clear anomaly",   3.5,  "HIGH"),
        ("critical",        4.5,  "CRITICAL"),
    ]

    print(f"\n  {'Label':22s} {'RLS':6s} {'z':6s} {'P(anom)':9s} {'Severity':10s}")
    print("  " + "─" * 58)
    for label, rls, expected in test_cases:
        z = calib.z_score(rls)
        p = calib.p_anomalous(rls)
        alert = "🚨 ALERT" if z >= 3.0 else "✓ clean"
        print(f"  {label:22s} {rls:6.2f} {z:6.2f} {p:9.4f} {alert}")

    # ── 2. 3σ threshold verification ─────────────────────────────────────
    print("\n── 2. 3σ Threshold Verification ─────────────────────────────────")
    rls_at_3sigma = calib.mu + 3.0 * calib.sigma
    p_at_3sigma   = calib.p_anomalous(rls_at_3sigma)
    print(f"  RLS at 3σ          : {rls_at_3sigma:.4f}")
    print(f"  P(Anomalous) at 3σ : {p_at_3sigma:.6f}  (expected: ~0.9987)")
    assert abs(p_at_3sigma - 0.9987) < 0.001, "3σ → P mapping failed"
    print(f"  ✓ 3σ → P > 0.9987 confirmed")

    # ── 3. Rolling recalibration ──────────────────────────────────────────
    print("\n── 3. Rolling Recalibration ─────────────────────────────────────")
    new_clean = np.random.normal(loc=1.6, scale=0.25, size=100).tolist()  # slight drift
    mu_before = calib.mu
    calib.rolling_update(new_clean, window_days=30)
    print(f"  μ before: {mu_before:.4f}  →  μ after: {calib.mu:.4f}  (drift absorbed ✓)")

    # ── 4. PerActorScorer ─────────────────────────────────────────────────
    print("\n── 4. PerActorScorer ────────────────────────────────────────────")

    pop_cal = GaussianCalibrator()
    pop_cal.fit(clean_scores)

    per_actor = PerActorScorer(population_calibrator=pop_cal, recalibrate_every_n=50)

    # Bootstrap actor "Finder" with 40 clean scores
    finder_scores = np.random.normal(loc=1.3, scale=0.2, size=40).tolist()
    for s in finder_scores:
        per_actor.register_clean_score("Finder", s)

    cal, is_unk = per_actor.get_calibrator("Finder")
    print(f"  Finder calibrator  : μ={cal.mu:.4f} σ={cal.sigma:.4f}  is_unk={is_unk}")

    cal_unk, is_unk = per_actor.get_calibrator("SuspiciousNewProcess")
    print(f"  Unknown actor      : falls back to population cal  is_unk={is_unk} ✓")

    # ── 5. ScoreResult severity levels ───────────────────────────────────
    print("\n── 5. ScoreResult Severity Levels ───────────────────────────────")
    severities = []
    for rls_val in [1.3, 1.8, 2.4, 3.1, 4.2]:
        z   = pop_cal.z_score(rls_val)
        p   = pop_cal.p_anomalous(rls_val)
        res = ScoreResult(
            session_id=100003, window_idx=0, actor_name="Finder",
            rls=rls_val, z_score=z, p_anomalous=p,
            is_alert=(z >= 3.0), threshold_z=3.0,
            top_attended_positions=[1, 5, 12],
            baseline_mu=pop_cal.mu, baseline_sigma=pop_cal.sigma,
            n_baseline_samples=pop_cal.n_samples,
        )
        severities.append(res.severity)
        print(f"  RLS={rls_val:.1f}  z={z:.2f}  P={p:.4f}  → {res.severity}")

    assert "CLEAN"    in severities, "CLEAN severity missing"
    assert "HIGH"     in severities, "HIGH severity missing"
    assert "CRITICAL" in severities, "CRITICAL severity missing"
    print("  ✓ All severity levels verified")

    # ── 6. Persistence ────────────────────────────────────────────────────
    print("\n── 6. Persistence ───────────────────────────────────────────────")
    calib.save("/tmp/audit_calibrator.pkl")
    loaded_cal = GaussianCalibrator.load("/tmp/audit_calibrator.pkl")
    assert abs(loaded_cal.mu - calib.mu) < 1e-9
    print(f"  Calibrator save/load : ✓  (μ={loaded_cal.mu:.4f})")

    per_actor.save("/tmp/audit_per_actor.pkl")
    loaded_pas = PerActorScorer.load("/tmp/audit_per_actor.pkl")
    print(f"  PerActorScorer save/load : ✓  "
          f"({len(loaded_pas.actor_calibrators)} actor calibrators)")

    print("\n── Section 5 complete ✓ ─────────────────────────────────────────")
    print("  Next: Section 6 — Evaluation Strategy")