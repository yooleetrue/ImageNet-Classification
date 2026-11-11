import csv
import json
import logging
from pathlib import Path
from datetime import datetime


class ExperimentLogger:
    def __init__(self, output_dir, rank=0):
        self.rank = rank
        self.output_dir = Path(output_dir)

        if rank != 0:
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.output_dir / "metrics.csv"
        self.jsonl_path = self.output_dir / "metrics.jsonl"

        self.logger = logging.getLogger(
            f"imagenet_rank{rank}"
        )
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )

        console = logging.StreamHandler()
        console.setFormatter(formatter)

        file_handler = logging.FileHandler(
            self.output_dir / "train.log",
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)

        self.logger.addHandler(console)
        self.logger.addHandler(file_handler)

        self.csv_fields = [
            "timestamp",
            "epoch",
            "phase",
            "loss",
            "top1",
            "top5",
            "learning_rate",
            "samples",
        ]

        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=self.csv_fields
                )
                writer.writeheader()

    def log(self, message):
        if self.rank == 0:
            self.logger.info(message)

    def log_metrics(
        self,
        epoch,
        phase,
        metrics,
        learning_rate=None,
    ):
        if self.rank != 0:
            return

        record = {
            "timestamp": datetime.now().isoformat(),
            "epoch": epoch,
            "phase": phase,
            "loss": metrics["loss"],
            "top1": metrics["top1"],
            "top5": metrics["top5"],
            "learning_rate": learning_rate,
            "samples": metrics["samples"],
        }

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=self.csv_fields
            )
            writer.writerow(record)

        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self.log(
            f"Epoch {epoch} | {phase} | "
            f"Loss={record['loss']:.4f} | "
            f"Top1={record['top1']:.2f}% | "
            f"Top5={record['top5']:.2f}%"
        )
