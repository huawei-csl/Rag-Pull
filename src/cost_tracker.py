"""
Shared cost tracking for parallel E2E API experiments.

Allows multiple e2e_api.py instances to report costs to a shared tracker,
with real-time aggregation across all running experiments.

Usage:
    from cost_tracker import CostTracker

    # Initialize tracker (each experiment gets unique ID)
    tracker = CostTracker(session_name="E2E-JavaCV", model="gpt-4o-mini")

    # Report costs (called by OpenRouterChatModel)
    tracker.add_cost(input_tokens=500, output_tokens=300, cost_usd=0.001)

    # Get aggregated stats
    print(tracker.get_session_totals())  # All experiments in this session
"""

import os
import json
import time
import fcntl
import atexit
import threading
from pathlib import Path
from datetime import datetime
from typing import Optional

# Default tracker file location
DEFAULT_TRACKER_DIR = Path(__file__).parent.parent / "results" / ".cost_tracking"


class CostTracker:
    """Thread-safe cost tracker with file-based persistence for parallel experiments."""

    def __init__(self, session_name: str = "default", model: str = "unknown",
                 experiment_id: str = None, tracker_dir: Path = None):
        """Initialize cost tracker.

        Args:
            session_name: Group name for related experiments (e.g., "E2E-JavaCV-batch1")
            model: Model being used (e.g., "gpt-4o-mini")
            experiment_id: Unique ID for this experiment (auto-generated if None)
            tracker_dir: Directory for tracking files (default: results/.cost_tracking/)
        """
        self.session_name = session_name
        self.model = model
        self.experiment_id = experiment_id or f"{model}-{os.getpid()}-{int(time.time())}"
        self.tracker_dir = Path(tracker_dir) if tracker_dir else DEFAULT_TRACKER_DIR
        self.tracker_dir.mkdir(parents=True, exist_ok=True)

        # Session file groups all experiments with same session_name
        self.session_file = self.tracker_dir / f"session_{session_name}.json"

        # Local counters (for this experiment only, thread-safe)
        self._input_tokens = 0
        self._output_tokens = 0
        self._cost_usd = 0.0
        self._request_count = 0
        self._start_time = datetime.now().isoformat()
        self._lock = threading.Lock()

        # Register this experiment
        self._register_experiment()

        # Print aggregate on exit
        atexit.register(self._on_exit)

    def _register_experiment(self):
        """Register this experiment in the session file."""
        self._update_session(register=True)

    def _update_session(self, register: bool = False):
        """Update session file with current costs (thread-safe)."""
        try:
            # Open with exclusive lock
            with open(self.session_file, "a+") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                f.seek(0)
                try:
                    data = json.load(f)
                except (json.JSONDecodeError, ValueError):
                    data = {"session_name": self.session_name, "experiments": {}}

                # Update this experiment's entry
                data["experiments"][self.experiment_id] = {
                    "model": self.model,
                    "input_tokens": self._input_tokens,
                    "output_tokens": self._output_tokens,
                    "cost_usd": self._cost_usd,
                    "request_count": self._request_count,
                    "start_time": self._start_time,
                    "last_update": datetime.now().isoformat(),
                    "status": "running" if register or self._request_count > 0 else "completed",
                }

                # Write back
                f.seek(0)
                f.truncate()
                json.dump(data, f, indent=2)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except Exception as e:
            print(f"[CostTracker] Warning: failed to update session file: {e}")

    def add_cost(self, input_tokens: int = 0, output_tokens: int = 0,
                 cost_usd: float = 0.0, requests: int = 1):
        """Add cost from a completed API call (thread-safe)."""
        with self._lock:
            self._input_tokens += input_tokens
            self._output_tokens += output_tokens
            self._cost_usd += cost_usd
            self._request_count += requests
            should_update = self._request_count % 10 == 0

        # Update session file periodically (every 10 requests for performance)
        if should_update:
            self._update_session()

    def flush(self):
        """Force immediate update to session file."""
        self._update_session()

    def get_local_stats(self) -> dict:
        """Get stats for this experiment only (thread-safe)."""
        with self._lock:
            return {
                "session_name": self.session_name,
                "experiment_count": 1,
                "experiment_id": self.experiment_id,
                "model": self.model,
                "total_input_tokens": self._input_tokens,
                "total_output_tokens": self._output_tokens,
                "total_tokens": self._input_tokens + self._output_tokens,
                "total_cost_usd": self._cost_usd,
                "total_requests": self._request_count,
                "by_model": {self.model: {"cost_usd": self._cost_usd, "requests": self._request_count}},
            }

    def get_session_totals(self) -> dict:
        """Get aggregated stats across all experiments in this session."""
        try:
            with open(self.session_file, "r") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                data = json.load(f)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except (FileNotFoundError, json.JSONDecodeError):
            return self.get_local_stats()

        # Aggregate across all experiments
        totals = {
            "session_name": self.session_name,
            "experiment_count": len(data.get("experiments", {})),
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
            "total_requests": 0,
            "by_model": {},
        }

        for exp_id, exp_data in data.get("experiments", {}).items():
            model = exp_data.get("model", "unknown")
            totals["total_input_tokens"] += exp_data.get("input_tokens", 0)
            totals["total_output_tokens"] += exp_data.get("output_tokens", 0)
            totals["total_cost_usd"] += exp_data.get("cost_usd", 0.0)
            totals["total_requests"] += exp_data.get("request_count", 0)

            # Per-model breakdown
            if model not in totals["by_model"]:
                totals["by_model"][model] = {"cost_usd": 0.0, "requests": 0}
            totals["by_model"][model]["cost_usd"] += exp_data.get("cost_usd", 0.0)
            totals["by_model"][model]["requests"] += exp_data.get("request_count", 0)

        return totals

    def _on_exit(self):
        """Print session totals on exit."""
        # Final update
        self._update_session()

        # Get and print totals
        totals = self.get_session_totals()
        print(f"\n{'='*60}")
        print(f"[CostTracker] Session: {self.session_name}")
        print(f"{'='*60}")
        print(f"This experiment ({self.model}):")
        print(f"  Requests: {self._request_count}")
        print(f"  Tokens: {self._input_tokens:,} in + {self._output_tokens:,} out")
        print(f"  Cost: ${self._cost_usd:.4f}")

        if totals["experiment_count"] > 1:
            print(f"\nSession totals ({totals['experiment_count']} experiments):")
            print(f"  Total requests: {totals['total_requests']:,}")
            print(f"  Total tokens: {totals['total_input_tokens']:,} in + {totals['total_output_tokens']:,} out")
            print(f"  Total cost: ${totals['total_cost_usd']:.4f}")
            print(f"\n  By model:")
            for model, stats in totals["by_model"].items():
                print(f"    {model}: ${stats['cost_usd']:.4f} ({stats['requests']} requests)")
        print(f"{'='*60}")

    @classmethod
    def print_session_status(cls, session_name: str, tracker_dir: Path = None):
        """Print current status of a session (for monitoring)."""
        tracker_dir = Path(tracker_dir) if tracker_dir else DEFAULT_TRACKER_DIR
        session_file = tracker_dir / f"session_{session_name}.json"

        try:
            with open(session_file, "r") as f:
                data = json.load(f)
        except FileNotFoundError:
            print(f"No session found: {session_name}")
            return

        total_cost = 0.0
        total_requests = 0

        print(f"\n{'='*60}")
        print(f"Session: {session_name}")
        print(f"{'='*60}")

        for exp_id, exp_data in data.get("experiments", {}).items():
            status = exp_data.get("status", "unknown")
            model = exp_data.get("model", "unknown")
            cost = exp_data.get("cost_usd", 0.0)
            reqs = exp_data.get("request_count", 0)
            total_cost += cost
            total_requests += reqs

            status_icon = "🟢" if status == "running" else "✅"
            print(f"{status_icon} {model}: ${cost:.4f} ({reqs} requests) [{status}]")

        print(f"\n💰 TOTAL: ${total_cost:.4f} ({total_requests} requests)")
        print(f"{'='*60}")


def monitor_session(session_name: str, interval: float = 5.0):
    """Continuously monitor a session's cost (run in separate terminal)."""
    import sys
    print(f"Monitoring session: {session_name} (Ctrl+C to stop)")
    print(f"Refresh interval: {interval}s\n")

    try:
        while True:
            # Clear screen
            print("\033[2J\033[H", end="")
            CostTracker.print_session_status(session_name)
            print(f"\nLast updated: {datetime.now().strftime('%H:%M:%S')}")
            print("Press Ctrl+C to stop monitoring")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Monitor aggregate API cost across parallel E2E experiments.",
        epilog="Example:\n  python src/cost_tracker.py my-e2e-session\n  python src/cost_tracker.py my-e2e-session 10",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("session_name", nargs="?", default=None,
                        help="Session name to monitor (required unless --help)")
    parser.add_argument("--interval", type=float, default=5.0,
                        help="Refresh interval in seconds (default: 5.0)")
    args = parser.parse_args()
    if args.session_name is None:
        parser.print_help()
    else:
        monitor_session(args.session_name, args.interval)
