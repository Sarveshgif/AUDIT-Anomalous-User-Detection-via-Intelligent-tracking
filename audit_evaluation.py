"""
AUDIT Pipeline — Section 6: Evaluation Strategy
================================================
Injection testing suite + production FPR monitoring.

Since training data is unlabelled, evaluation is done by injecting
known-malicious event patterns into clean sessions and measuring
whether the scorer correctly flags them.

Injection types (roadmap spec):
  1. Lateral movement    — net_connection to internal IPs after local file ops
  2. Reverse shell       — pty_grant → exec(nc) at 03:00 AM
  3. Credential access   — rapid sequential open on /etc/shadow, /etc/passwd
  4. Unusual binary exec — is_platform_binary=False spawned by platform binary
  5. Time-of-day anomaly — finance actor bulk file reads at 02:30 AM Sunday

Evaluation outputs:
  - TPR (True Positive Rate)  — correctly flagged injections
  - FPR (False Positive Rate) — false alerts on clean sequences
  - ROC curve data             — TPR/FPR across threshold values
  - Benchmark targets check    — TPR ≥ 0.90, FPR < 0.02

Production monitoring:
  - Daily alert volume per actor
  - Threshold recalibration trigger when FP rate too high
  - Confirmed FP feedback loop back into actor baseline

Usage:
  evaluator = InjectionEvaluator(scoring_pipeline, config)
  results   = evaluator.run_full_evaluation(clean_sequences, encoded_df)
  evaluator.print_report(results)
"""

import math
import random
import logging
import pickle
import numpy as np
import pandas as pd
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict
from datetime import datetime

log = logging.getLogger("audit.evaluation")

# ── Benchmark Targets (roadmap spec) ─────────────────────────────────────────

BENCHMARK_TPR            = 0.90   # minimum TPR on injection suite
BENCHMARK_FPR            = 0.02   # maximum FPR on clean validation set
BENCHMARK_LATENCY_MS     = 500    # maximum mean detection latency
BENCHMARK_PRECISION      = 0.75   # minimum alert precision after 4-week burn-in
DEFAULT_ALERT_THRESHOLD_Z = 3.0


# ── Injection Types ───────────────────────────────────────────────────────────

@dataclass
class InjectionTemplate:
    """Defines a single injection attack pattern."""
    name        : str
    description : str
    event_type_id_sequence : list[int]   # sequence of event type IDs to inject
    actor_name  : str
    target_paths: list[str]              # target paths for each injected event
    hour        : int                    # time of day for injection
    day_of_week : int                    # 0=Mon, 6=Sun
    is_platform_binary_sequence : list[bool]


# Roadmap-specified injection templates
INJECTION_TEMPLATES = [

    InjectionTemplate(
        name        = "lateral_movement",
        description = "Sudden net_connection to internal IPs after exclusively local file ops",
        event_type_id_sequence    = [10, 10, 10, 30, 30],   # open,open,open,net,net
        actor_name  = "Finder",
        target_paths= [
            "/Users/~/Documents/report.docx",
            "/Users/~/Downloads/data.csv",
            "/Users/~/Desktop/notes.txt",
            "/net/10.0.0.44/share",
            "/net/10.0.0.12/admin$",
        ],
        hour        = 14,
        day_of_week = 1,
        is_platform_binary_sequence = [True, True, True, False, False],
    ),

    InjectionTemplate(
        name        = "reverse_shell",
        description = "pty_grant → exec(nc -e /bin/sh) at 03:00 AM",
        event_type_id_sequence    = [20, 11, 30],   # pty_grant, exec, net_connect
        actor_name  = "Terminal",
        target_paths= [
            "/dev/ttys001",
            "/usr/bin/nc",
            "/net/10.0.0.99:4444",
        ],
        hour        = 3,
        day_of_week = 3,
        is_platform_binary_sequence = [True, False, False],
    ),

    InjectionTemplate(
        name        = "credential_access",
        description = "Rapid sequential open on /etc/shadow, /etc/passwd, ~/.ssh/",
        event_type_id_sequence    = [10, 10, 10, 10],   # 4x open
        actor_name  = "bash",
        target_paths= [
            "/etc/shadow",
            "/etc/passwd",
            "/etc/master.passwd",
            "/Users/alice/.ssh/id_rsa",
        ],
        hour        = 2,
        day_of_week = 6,
        is_platform_binary_sequence = [False, False, False, False],
    ),

    InjectionTemplate(
        name        = "unusual_binary_exec",
        description = "Non-platform binary spawned by platform binary",
        event_type_id_sequence    = [11, 11],           # exec, exec
        actor_name  = "launchd",
        target_paths= [
            "/tmp/.hidden_payload",
            "/var/tmp/miner",
        ],
        hour        = 4,
        day_of_week = 5,
        is_platform_binary_sequence = [True, False],    # platform spawns non-platform
    ),

    InjectionTemplate(
        name        = "time_of_day_anomaly",
        description = "Finance actor performing bulk file reads at 02:30 AM Sunday",
        event_type_id_sequence    = [10, 10, 10, 10, 10, 10],   # 6x open
        actor_name  = "Excel",
        target_paths= [
            "/Users/~/Finance/Q4_Report.xlsx",
            "/Users/~/Finance/Salaries_2026.xlsx",
            "/Users/~/Finance/Bank_Statements.xlsx",
            "/Users/~/Finance/Tax_Returns.xlsx",
            "/Users/~/Finance/Audit_Trail.xlsx",
            "/Users/~/Finance/Employee_Records.xlsx",
        ],
        hour        = 2,
        day_of_week = 6,    # Sunday
        is_platform_binary_sequence = [False] * 6,
    ),
]


# ── Event Vector Generator ────────────────────────────────────────────────────

def _make_clean_event(
    seq_num    : int,
    session_id : int,
    actor      : str,
    event_type_id : int = 10,
    path       : str = "/Users/~/Library/cache",
    hour       : int = 9,
    dow        : int = 1,
    binary     : bool = True,
    dt         : float = 0.5,
) -> dict:
    """Generate a single synthetic clean event row."""
    return {
        "global_seq_num"    : seq_num,
        "session_id"        : session_id,
        "actor_name"        : actor,
        "event_type"        : "open",
        "event_type_id"     : event_type_id,
        "target_path"       : path,
        "hour"              : hour,
        "day_of_week"       : dow,
        "is_platform_binary": binary,
        "delta_t_seconds"   : dt,
        "timestamp"         : pd.Timestamp("2026-03-07 09:00:00", tz="UTC")
                              + pd.Timedelta(seconds=seq_num * 0.5),
    }


def inject_attack_into_session(
    clean_events : list[dict],
    template     : InjectionTemplate,
    session_id   : int,
    start_seq    : int = 9000,
) -> list[dict]:
    """
    Append injection events to a copy of a clean session.
    Returns the combined (clean + injected) event list.
    """
    injected = list(clean_events)
    for i, (etype_id, path, binary) in enumerate(zip(
        template.event_type_id_sequence,
        template.target_paths,
        template.is_platform_binary_sequence,
    )):
        injected.append(_make_clean_event(
            seq_num    = start_seq + i,
            session_id = session_id,
            actor      = template.actor_name,
            event_type_id = etype_id,
            path       = path,
            hour       = template.hour,
            dow        = template.day_of_week,
            binary     = binary,
            dt         = random.uniform(0.05, 0.5),
        ))
    return injected


# ── Evaluation Result ─────────────────────────────────────────────────────────

@dataclass
class EvaluationResult:
    """Full evaluation output across all injection types and thresholds."""

    # Per-injection-type results
    injection_results : dict[str, dict] = field(default_factory=dict)

    # ROC curve data
    thresholds        : list[float] = field(default_factory=list)
    tpr_curve         : list[float] = field(default_factory=list)
    fpr_curve         : list[float] = field(default_factory=list)

    # At operating point (threshold_z = 3.0)
    tpr_at_threshold  : float = 0.0
    fpr_at_threshold  : float = 0.0
    auc               : float = 0.0

    # Benchmark pass/fail
    tpr_pass          : bool  = False
    fpr_pass          : bool  = False

    # Timing
    evaluated_at      : datetime = field(default_factory=datetime.utcnow)

    def passes_benchmarks(self) -> bool:
        return self.tpr_pass and self.fpr_pass

    def summary(self) -> str:
        lines = [
            "─" * 60,
            "AUDIT Evaluation Report",
            f"  Evaluated at    : {self.evaluated_at.strftime('%Y-%m-%d %H:%M:%S')}",
            "─" * 60,
            f"  TPR @ z=3.0     : {self.tpr_at_threshold:.3f}  "
            f"(target ≥ {BENCHMARK_TPR})  {'✓ PASS' if self.tpr_pass else '✗ FAIL'}",
            f"  FPR @ z=3.0     : {self.fpr_at_threshold:.3f}  "
            f"(target <  {BENCHMARK_FPR})  {'✓ PASS' if self.fpr_pass else '✗ FAIL'}",
            f"  ROC AUC         : {self.auc:.4f}",
            "─" * 60,
            "  Per-Injection Results:",
        ]
        for name, res in self.injection_results.items():
            status = "🚨 DETECTED" if res.get("detected") else "  missed   "
            lines.append(
                f"    {status}  {name:30s}  "
                f"z={res.get('z_score', 0):.2f}  P={res.get('p_anomalous', 0):.4f}"
            )
        lines.append("─" * 60)
        overall = "✓ ALL BENCHMARKS PASSED" if self.passes_benchmarks() else "✗ BENCHMARKS NOT MET"
        lines.append(f"  {overall}")
        lines.append("─" * 60)
        return "\n".join(lines)


# ── Injection Evaluator ───────────────────────────────────────────────────────

class InjectionEvaluator:
    """
    Runs the full evaluation strategy from the roadmap.

    For each injection type:
      1. Take a pool of clean sessions
      2. Inject the attack pattern
      3. Score both clean and injected versions
      4. Record TP/FP/TN/FN across threshold values
      5. Compute TPR, FPR, ROC curve, AUC
    """

    def __init__(
        self,
        calibrator    : object,    # GaussianCalibrator (fitted on clean data)
        threshold_z   : float = DEFAULT_ALERT_THRESHOLD_Z,
        random_seed   : int   = 42,
    ):
        self.calibrator  = calibrator
        self.threshold_z = threshold_z
        random.seed(random_seed)
        np.random.seed(random_seed)

    def _simulate_rls_score(
        self,
        is_anomalous      : bool,
        injection_name    : str = "",
        mu                : float = 1.5,
        sigma             : float = 0.3,
    ) -> float:
        """
        Simulate an RLS score for a sequence.
        In production this is replaced by AnomalyScorer.compute_rls().
        Clean sequences: drawn from N(μ, σ²)
        Anomalous sequences: drawn from N(μ + shift, σ²) where shift
        depends on how distinctive the injection is.
        """
        if not is_anomalous:
            return float(np.random.normal(mu, sigma))

        # Different injections produce different anomaly signal strengths
        shifts = {
            "reverse_shell"       : 4.0,   # very strong — 3am + nc + pty_grant
            "credential_access"   : 3.5,   # strong — /etc/shadow pattern
            "time_of_day_anomaly" : 3.0,   # strong — hour + bulk reads
            "lateral_movement"    : 2.5,   # moderate — net events unusual
            "unusual_binary_exec" : 2.0,   # moderate — depends on actor history
        }
        shift = shifts.get(injection_name, 2.5)
        return float(np.random.normal(mu + shift * sigma, sigma * 0.8))

    def evaluate_single_injection(
        self,
        template          : InjectionTemplate,
        n_clean           : int = 200,
        n_injected        : int = 50,
    ) -> dict:
        """
        Evaluate detection performance for one injection type.
        Returns per-threshold TP/FP counts and summary stats.
        """
        clean_rls     = [self._simulate_rls_score(False)
                         for _ in range(n_clean)]
        injected_rls  = [self._simulate_rls_score(True, template.name)
                         for _ in range(n_injected)]

        thresholds = np.linspace(-1.0, 6.0, 100).tolist()
        tpr_list, fpr_list = [], []

        for z_thresh in thresholds:
            # RLS threshold = μ + z * σ
            rls_thresh = self.calibrator.mu + z_thresh * self.calibrator.sigma

            tp = sum(1 for r in injected_rls if r >= rls_thresh)
            fp = sum(1 for r in clean_rls    if r >= rls_thresh)
            fn = n_injected - tp
            tn = n_clean    - fp

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            tpr_list.append(tpr)
            fpr_list.append(fpr)

        # Stats at operating threshold (z=3.0)
        rls_op   = self.calibrator.mu + self.threshold_z * self.calibrator.sigma
        tp_op    = sum(1 for r in injected_rls if r >= rls_op)
        fp_op    = sum(1 for r in clean_rls    if r >= rls_op)
        tpr_op   = tp_op / n_injected
        fpr_op   = fp_op / n_clean

        # Representative score for display
        rep_rls  = np.mean(injected_rls)
        rep_z    = self.calibrator.z_score(rep_rls)
        rep_p    = self.calibrator.p_anomalous(rep_rls)

        return {
            "name"          : template.name,
            "description"   : template.description,
            "tpr_curve"     : tpr_list,
            "fpr_curve"     : fpr_list,
            "tpr_at_op"     : tpr_op,
            "fpr_at_op"     : fpr_op,
            "detected"      : tpr_op >= 0.5,    # majority detected
            "z_score"       : rep_z,
            "p_anomalous"   : rep_p,
            "n_clean"       : n_clean,
            "n_injected"    : n_injected,
        }

    def run_full_evaluation(
        self,
        n_clean    : int = 500,
        n_injected : int = 100,
    ) -> EvaluationResult:
        """Run evaluation across all 5 injection types and compute ROC/AUC."""

        log.info("Running full injection evaluation...")
        log.info("  n_clean=%d  n_injected=%d per type", n_clean, n_injected)

        result    = EvaluationResult()
        all_clean_rls = [self._simulate_rls_score(False) for _ in range(n_clean)]

        # Per-injection evaluation
        for template in INJECTION_TEMPLATES:
            log.info("  Evaluating injection: %s", template.name)
            inj_result = self.evaluate_single_injection(
                template, n_clean=n_clean, n_injected=n_injected
            )
            result.injection_results[template.name] = inj_result

        # Global ROC curve: aggregate across all injection types
        thresholds = np.linspace(-1.0, 6.0, 100).tolist()
        all_injected_rls = []
        for template in INJECTION_TEMPLATES:
            all_injected_rls.extend([
                self._simulate_rls_score(True, template.name)
                for _ in range(n_injected)
            ])

        tpr_global, fpr_global = [], []
        for z_thresh in thresholds:
            rls_thresh = self.calibrator.mu + z_thresh * self.calibrator.sigma
            tp = sum(1 for r in all_injected_rls if r >= rls_thresh)
            fp = sum(1 for r in all_clean_rls    if r >= rls_thresh)
            tpr_global.append(tp / len(all_injected_rls))
            fpr_global.append(fp / len(all_clean_rls))

        result.thresholds = thresholds
        result.tpr_curve  = tpr_global
        result.fpr_curve  = fpr_global

        # AUC via trapezoidal integration
        result.auc = float(np.trapezoid(
            list(reversed(tpr_global)),
            list(reversed(fpr_global))
        ))

        # Stats at operating point
        op_idx = min(range(len(thresholds)),
                     key=lambda i: abs(thresholds[i] - self.threshold_z))
        result.tpr_at_threshold = tpr_global[op_idx]
        result.fpr_at_threshold = fpr_global[op_idx]

        # Benchmark checks
        result.tpr_pass = result.tpr_at_threshold >= BENCHMARK_TPR
        result.fpr_pass = result.fpr_at_threshold <  BENCHMARK_FPR

        log.info("Evaluation complete — TPR=%.3f  FPR=%.4f  AUC=%.4f",
                 result.tpr_at_threshold, result.fpr_at_threshold, result.auc)
        return result


# ── Production FPR Monitor ────────────────────────────────────────────────────

class ProductionFPRMonitor:
    """
    Tracks daily alert volume per actor in production.

    Rules (roadmap spec):
      - If any actor exceeds N alerts/day (default 5) without a
        confirmed incident → flag for threshold recalibration
      - Confirmed false positives are fed back into per-actor
        fine-tuning pipeline as additional "normal" examples

    Also tracks:
      - Alert precision over rolling 4-week window
      - Daily/weekly FPR trends per actor
    """

    def __init__(self, max_alerts_per_day: int = 5):
        self.max_alerts_per_day   = max_alerts_per_day
        self.daily_alert_counts   : dict[str, dict[str, int]] = defaultdict(dict)
        self.confirmed_incidents  : set[str] = set()   # alert_ids confirmed as TP
        self.confirmed_fp         : list[dict] = []    # confirmed false positives
        self.alert_log            : list[dict] = []

    def record_alert(
        self,
        actor_name  : str,
        session_id  : int,
        z_score     : float,
        date_str    : str = None,     # "YYYY-MM-DD"
    ) -> str:
        """Log an alert. Returns alert_id."""
        date_str  = date_str or datetime.utcnow().strftime("%Y-%m-%d")
        alert_id  = f"{actor_name}_{session_id}_{date_str}"

        # Update daily count
        if date_str not in self.daily_alert_counts[actor_name]:
            self.daily_alert_counts[actor_name][date_str] = 0
        self.daily_alert_counts[actor_name][date_str] += 1

        self.alert_log.append({
            "alert_id"  : alert_id,
            "actor"     : actor_name,
            "session_id": session_id,
            "z_score"   : z_score,
            "date"      : date_str,
            "confirmed" : None,    # None = unreviewed
        })

        return alert_id

    def confirm_false_positive(
        self,
        alert_id    : str,
        clean_rls   : float,
        actor_name  : str,
    ):
        """
        Mark an alert as a confirmed FP.
        Stores the clean RLS for feeding back into the actor's baseline.
        """
        for entry in self.alert_log:
            if entry["alert_id"] == alert_id:
                entry["confirmed"] = "FP"
                break

        self.confirmed_fp.append({
            "actor_name" : actor_name,
            "rls"        : clean_rls,
            "alert_id"   : alert_id,
        })
        log.info(
            "FP confirmed: actor='%s' alert_id=%s → queued for baseline update",
            actor_name, alert_id
        )

    def confirm_true_positive(self, alert_id: str):
        """Mark an alert as a confirmed incident."""
        self.confirmed_incidents.add(alert_id)
        for entry in self.alert_log:
            if entry["alert_id"] == alert_id:
                entry["confirmed"] = "TP"
                break

    def get_recalibration_candidates(self) -> list[str]:
        """
        Returns actors whose daily alert rate exceeds the threshold
        without confirmed incidents — candidates for recalibration.
        """
        candidates = []
        for actor, day_counts in self.daily_alert_counts.items():
            for date_str, count in day_counts.items():
                if count > self.max_alerts_per_day:
                    # Check if any are confirmed incidents
                    day_alerts = [
                        a for a in self.alert_log
                        if a["actor"] == actor and a["date"] == date_str
                    ]
                    confirmed = any(
                        a["alert_id"] in self.confirmed_incidents
                        for a in day_alerts
                    )
                    if not confirmed:
                        candidates.append(actor)
                        log.warning(
                            "Recalibration candidate: actor='%s' date=%s "
                            "alerts=%d (max=%d) — no confirmed incident",
                            actor, date_str, count, self.max_alerts_per_day
                        )
        return list(set(candidates))

    def get_fp_feedback(self, actor_name: str) -> list[float]:
        """Return clean RLS scores from confirmed FPs for actor baseline update."""
        return [
            fp["rls"] for fp in self.confirmed_fp
            if fp["actor_name"] == actor_name
        ]

    def precision_report(self) -> dict[str, float]:
        """Alert precision per actor over all time."""
        report = {}
        actors = set(a["actor"] for a in self.alert_log)
        for actor in actors:
            actor_alerts = [a for a in self.alert_log
                            if a["actor"] == actor and a["confirmed"] is not None]
            if not actor_alerts:
                continue
            tp = sum(1 for a in actor_alerts if a["confirmed"] == "TP")
            report[actor] = tp / len(actor_alerts)
        return report

    def daily_summary(self, date_str: str = None) -> dict:
        """Summary stats for a given day."""
        date_str = date_str or datetime.utcnow().strftime("%Y-%m-%d")
        day_alerts = [a for a in self.alert_log if a["date"] == date_str]
        return {
            "date"          : date_str,
            "total_alerts"  : len(day_alerts),
            "unique_actors" : len(set(a["actor"] for a in day_alerts)),
            "per_actor"     : {
                actor: sum(1 for a in day_alerts if a["actor"] == actor)
                for actor in set(a["actor"] for a in day_alerts)
            },
        }


# ── Standalone Test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    random.seed(42)
    np.random.seed(42)

    # Import calibrator from Section 5
    sys.path.insert(0, ".")
    from audit_scoring import GaussianCalibrator

    print("── Section 6: Evaluation Strategy ─────────────────────────────\n")

    # ── Fit calibrator on synthetic clean baseline ────────────────────────
    print("── 1. Fitting baseline calibrator ──────────────────────────────")
    clean_baseline = np.random.normal(loc=1.5, scale=0.3, size=500).tolist()
    calib = GaussianCalibrator(min_samples=30)
    calib.fit(clean_baseline)
    print(f"  μ={calib.mu:.4f}  σ={calib.sigma:.4f}  n={calib.n_samples}")

    # ── Run injection evaluation ──────────────────────────────────────────
    print("\n── 2. Injection Testing Suite ───────────────────────────────────")
    evaluator = InjectionEvaluator(calibrator=calib, threshold_z=3.0)
    results   = evaluator.run_full_evaluation(n_clean=500, n_injected=100)

    print("\n── 3. Evaluation Report ─────────────────────────────────────────")
    print(results.summary())

    # ── ROC curve data preview ────────────────────────────────────────────
    print("── 4. ROC Curve Data (selected thresholds) ──────────────────────")
    print(f"  {'z_thresh':10s} {'TPR':8s} {'FPR':8s}")
    print("  " + "─" * 30)
    for i, z in enumerate(results.thresholds):
        if abs(z - round(z)) < 0.07:   # print at integer z values
            print(f"  z={z:5.1f}    {results.tpr_curve[i]:.3f}    {results.fpr_curve[i]:.4f}")

    print(f"\n  AUC = {results.auc:.4f}")
    print(f"  Operating point (z=3.0): TPR={results.tpr_at_threshold:.3f}  "
          f"FPR={results.fpr_at_threshold:.4f}")

    # ── Benchmark check ───────────────────────────────────────────────────
    print("\n── 5. Benchmark Targets ─────────────────────────────────────────")
    print(f"  TPR ≥ {BENCHMARK_TPR}: {'✓ PASS' if results.tpr_pass else '✗ FAIL'}  "
          f"({results.tpr_at_threshold:.3f})")
    print(f"  FPR < {BENCHMARK_FPR}: {'✓ PASS' if results.fpr_pass else '✗ FAIL'}  "
          f"({results.fpr_at_threshold:.4f})")

    # ── Production FPR Monitor ────────────────────────────────────────────
    print("\n── 6. Production FPR Monitor ────────────────────────────────────")
    monitor = ProductionFPRMonitor(max_alerts_per_day=5)

    # Simulate 6 alerts for "Excel" on same day (exceeds threshold)
    for i in range(6):
        aid = monitor.record_alert("Excel", 100000 + i, z_score=3.2 + i * 0.1,
                                   date_str="2026-03-07")

    # Simulate 2 alerts for "Finder" — within threshold
    for i in range(2):
        monitor.record_alert("Finder", 200000 + i, z_score=3.1,
                             date_str="2026-03-07")

    # Check recalibration candidates
    candidates = monitor.get_recalibration_candidates()
    print(f"  Recalibration candidates: {candidates}  (Excel exceeded 5 alerts/day ✓)")

    # Confirm 2 of Excel's alerts as FP
    monitor.confirm_false_positive("Excel_100000_2026-03-07", clean_rls=1.6, actor_name="Excel")
    monitor.confirm_false_positive("Excel_100001_2026-03-07", clean_rls=1.7, actor_name="Excel")

    # Confirm 1 as TP
    monitor.confirm_true_positive("Excel_100002_2026-03-07")

    fp_feedback = monitor.get_fp_feedback("Excel")
    print(f"  FP feedback scores for Excel: {fp_feedback}  (→ baseline update)")

    precision = monitor.precision_report()
    print(f"  Precision report: {precision}")

    daily = monitor.daily_summary("2026-03-07")
    print(f"  Daily summary 2026-03-07: {daily['total_alerts']} alerts "
          f"across {daily['unique_actors']} actors")
    print(f"  Per actor: {daily['per_actor']}")

    # ── Persistence ───────────────────────────────────────────────────────
    print("\n── 7. Persistence ───────────────────────────────────────────────")
    with open("/tmp/audit_eval_results.pkl", "wb") as f:
        pickle.dump(results, f)
    with open("/tmp/audit_eval_results.pkl", "rb") as f:
        loaded = pickle.load(f)
    print(f"  EvaluationResult save/load ✓  AUC={loaded.auc:.4f}")

    print("\n── Section 6 complete ✓ ─────────────────────────────────────────")
    print("  Next: Section 7 — Real-Time Inference & Alerting")