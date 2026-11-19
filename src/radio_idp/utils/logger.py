"""Experiment logging with Aim ML and structured JSONL."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from aim import Run


class ExperimentLogger:
    """Manages experiment logging to Aim ML and structured JSONL logs."""

    def __init__(
        self,
        log_dir: Path | str = "runs",
        experiment_name: str = "experiment",
        run_name: str | None = None,
        aim_repo: Path | str = ".",
    ):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = experiment_name
        self.run_name = run_name or f"{experiment_name}_{timestamp}"
        self.run_dir = Path(log_dir) / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.aim_repo = Path(aim_repo)
        self.run = Run(
            repo=str(self.aim_repo),
            experiment=experiment_name,
        )
        try:
            self.run.name = self.run_name
        except Exception:
            pass

        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self._jsonl_file = open(self.jsonl_path, "a", encoding="utf-8")

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters and configuration dictionaries to Aim."""
        for key, val in params.items():
            try:
                self.run[key] = val
            except Exception:
                pass

    def log_metrics(
        self,
        step: int,
        metrics: dict[str, Any],
        prefix: str = "",
    ) -> None:
        """Log a dictionary of scalar metrics to Aim and JSONL.

        Args:
            step: Training iteration step or epoch index.
            metrics: Dictionary of metric names to values.
            prefix: Optional category prefix (e.g. 'train', 'val').
        """
        step = int(step)
        now_iso = datetime.now().isoformat()
        json_record: dict[str, Any] = {
            "step": step,
            "timestamp": now_iso,
        }

        context = {"subset": prefix} if prefix else {}

        for key, val in metrics.items():
            if val is None:
                continue
            try:
                num_val = float(val)
            except (TypeError, ValueError):
                continue

            tag = f"{prefix}/{key}" if prefix else key
            self.run.track(num_val, name=key, step=step, context=context)
            json_record[tag] = num_val

        self._jsonl_file.write(json.dumps(json_record) + "\n")
        self._jsonl_file.flush()

    def log_figure(
        self,
        name: str,
        figure: Any,
        step: int,
        prefix: str = "",
        save_to_disk: bool = True,
    ) -> None:
        """Log a Matplotlib figure to Aim and optionally save to disk.

        Args:
            name: Metric or plot name identifier.
            figure: Matplotlib Figure instance.
            step: Training iteration step or epoch index.
            prefix: Optional category prefix (e.g. 'val', 'benchmark').
            save_to_disk: Whether to persist a PNG under run_dir/plots/.
        """
        step = int(step)
        if save_to_disk:
            try:
                plots_dir = self.run_dir / "plots"
                plots_dir.mkdir(parents=True, exist_ok=True)
                tag_slug = f"{prefix}_{name}".replace("/", "_").strip("_")
                save_path = plots_dir / f"{tag_slug}_step_{step:06d}.png"
                figure.savefig(save_path, dpi=200, bbox_inches="tight")
            except Exception:
                pass

        try:
            from aim import Figure

            aim_figure = Figure(figure)
            context = {"subset": prefix} if prefix else {}
            self.run.track(aim_figure, name=name, step=step, context=context)
        except Exception:
            pass

    def flush(self) -> None:
        """Flush buffer contents to disk."""
        self._jsonl_file.flush()

    def close(self) -> None:
        """Close logger resources."""
        self.run.close()
        if not self._jsonl_file.closed:
            self._jsonl_file.close()
