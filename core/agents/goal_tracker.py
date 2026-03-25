"""Goal Tracker — monitors system performance against explicit targets.

Implements the Goal Setting and Monitoring agentic pattern.
Tracks metrics like face track stability, object identification speed,
response latency, and triggers corrective actions when goals are missed.
"""

import logging
import time
from collections import deque
from typing import Dict

logger = logging.getLogger(__name__)


class GoalTracker:
    """Monitors system metrics against configured goals.

    Usage::

        tracker = GoalTracker()
        tracker.record("face_track_duration", 45.0)
        tracker.record("object_identify_time", 3.2)
        report = tracker.check_goals()
        # report = {"face_stability": "OK", "object_speed": "MISSED: 3.2s > 2.0s target"}
    """

    def __init__(self) -> None:
        # Metric history: name → deque of (timestamp, value).
        self._metrics: Dict[str, deque] = {}
        self._max_history = 100

        # Goal definitions: metric_name → (target_value, comparator, description).
        self._goals = {
            "face_track_duration": (10.0, ">=", "Face track stays alive >= 10s"),
            "object_identify_time": (5.0, "<=", "Object identified within 5s of appearance"),
            "voice_latency": (3.0, "<=", "Voice response within 3s"),
            "face_match_score": (0.5, ">=", "Face match confidence >= 0.5"),
            "yolo_accuracy": (0.7, ">=", "YOLO class accuracy >= 70%"),
        }

        self._last_report_time: float = 0.0

    def record(self, metric: str, value: float) -> None:
        """Record a metric measurement."""
        if metric not in self._metrics:
            self._metrics[metric] = deque(maxlen=self._max_history)
        self._metrics[metric].append((time.monotonic(), value))

    def check_goals(self) -> Dict[str, str]:
        """Check all goals against recent metrics. Returns status dict."""
        report: Dict[str, str] = {}

        for metric, (target, comparator, desc) in self._goals.items():
            if metric not in self._metrics or not self._metrics[metric]:
                report[metric] = "NO DATA"
                continue

            values = [v for _, v in self._metrics[metric]]
            avg = sum(values) / len(values)

            if comparator == ">=" and avg >= target:
                report[metric] = f"OK (avg={avg:.1f})"
            elif comparator == "<=" and avg <= target:
                report[metric] = f"OK (avg={avg:.1f})"
            else:
                report[metric] = f"MISSED: avg={avg:.1f}, target {comparator} {target}"

        return report

    def get_summary(self) -> str:
        """Get a human-readable summary of all goals."""
        report = self.check_goals()
        lines = []
        for metric, status in report.items():
            icon = "+" if status.startswith("OK") else "!"
            lines.append(f"  [{icon}] {metric}: {status}")
        return "\n".join(lines) if lines else "No metrics recorded yet."

    def should_log(self, interval_s: float = 60.0) -> bool:
        """Check if enough time has passed to log a periodic report."""
        now = time.monotonic()
        if now - self._last_report_time >= interval_s:
            self._last_report_time = now
            return True
        return False
