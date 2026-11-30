import argparse
import csv
import json
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from imagenet.models.resnet import build_resnet50
from imagenet.datasets.parquet_dataset import ImageNetParquetDataset


ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "baseline": "checkpoints/baseline_2node/best.pth",
    "E1": "checkpoints/E1_label_smoothing/best.pth",
    "E2": "checkpoints/E2_mixup/best.pth",
    "E3": "checkpoints/E3_combined/best.pth",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="E1", choices=MODELS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    class_names = json.loads(
        (ROOT / "metadata/imagenet_class_names.json")
        .read_text(encoding="utf-8")
    )

    checkpoint_path = ROOT / MODELS[args.model]

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = build_resnet50(
        num_classes=1000,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    dataset = ImageNetParquetDataset(
        ROOT / "datasets/hf_parquet/validation",
        train=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    out = ROOT / "reports" / f"evaluation_{args.model}"
    out.mkdir(parents=True, exist_ok=True)

    predictions_path = out / "predictions.csv"
    errors_path = out / "misclassified.csv"

    confusion = np.zeros((1000, 1000), dtype=np.int64)
    class_total = np.zeros(1000, dtype=np.int64)
    class_top1 = np.zeros(1000, dtype=np.int64)
    class_top5 = np.zeros(1000, dtype=np.int64)

    total = 0
    correct1 = 0
    correct5 = 0
    start = time.perf_counter()

    fields = [
        "image_index",
        "true_id",
        "true_class",
        "predicted_id",
        "predicted_class",
        "top1_score_percent",
        "top1_correct",
        "top5_correct",
        "top5_ids",
        "top5_classes",
    ]

    with open(predictions_path, "w", newline="", encoding="utf-8") as pf, \
         open(errors_path, "w", newline="", encoding="utf-8") as ef:

        writer = csv.DictWriter(pf, fieldnames=fields)
        error_writer = csv.DictWriter(ef, fieldnames=fields)

        writer.writeheader()
        error_writer.writeheader()

        with torch.inference_mode():
            for step, (images, targets) in enumerate(loader, 1):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                logits = model(images)

                probabilities = torch.softmax(
                    logits.float(), dim=1
                )

                scores, indices = probabilities.topk(5, dim=1)

                pred = indices[:, 0]
                top1_ok = pred.eq(targets)
                top5_ok = indices.eq(
                    targets.unsqueeze(1)
                ).any(dim=1)

                targets_np = targets.cpu().numpy()
                pred_np = pred.cpu().numpy()
                indices_np = indices.cpu().numpy()
                scores_np = scores.cpu().numpy()
                top1_np = top1_ok.cpu().numpy()
                top5_np = top5_ok.cpu().numpy()

                np.add.at(
                    confusion,
                    (targets_np, pred_np),
                    1,
                )

                np.add.at(class_total, targets_np, 1)
                np.add.at(
                    class_top1,
                    targets_np,
                    top1_np.astype(np.int64),
                )
                np.add.at(
                    class_top5,
                    targets_np,
                    top5_np.astype(np.int64),
                )

                for j in range(len(targets_np)):
                    true_id = int(targets_np[j])
                    pred_id = int(pred_np[j])

                    row = {
                        "image_index": total + j,
                        "true_id": true_id,
                        "true_class": class_names[true_id],
                        "predicted_id": pred_id,
                        "predicted_class": class_names[pred_id],
                        "top1_score_percent": round(
                            float(scores_np[j, 0]) * 100, 4
                        ),
                        "top1_correct": bool(top1_np[j]),
                        "top5_correct": bool(top5_np[j]),
                        "top5_ids": ";".join(
                            map(str, indices_np[j].tolist())
                        ),
                        "top5_classes": ";".join(
                            class_names[int(i)]
                            for i in indices_np[j]
                        ),
                    }

                    writer.writerow(row)

                    if not top1_np[j]:
                        error_writer.writerow(row)

                batch = len(targets_np)
                total += batch
                correct1 += int(top1_np.sum())
                correct5 += int(top5_np.sum())

                if step % 20 == 0 or step == len(loader):
                    elapsed = time.perf_counter() - start
                    print(
                        f"Step {step}/{len(loader)} "
                        f"Images {total}/{len(dataset)} "
                        f"Top1 {100*correct1/total:.3f}% "
                        f"Top5 {100*correct5/total:.3f}% "
                        f"Throughput {total/elapsed:.1f} img/s",
                        flush=True,
                    )

    elapsed = time.perf_counter() - start

    # Per-class metrics
    per_class = []

    for i in range(1000):
        n = int(class_total[i])

        per_class.append({
            "class_id": i,
            "class_name": class_names[i],
            "samples": n,
            "top1_correct": int(class_top1[i]),
            "top1_accuracy": (
                100 * class_top1[i] / n if n else 0
            ),
            "top5_correct": int(class_top5[i]),
            "top5_accuracy": (
                100 * class_top5[i] / n if n else 0
            ),
        })

    per_class.sort(key=lambda x: x["top1_accuracy"])

    with open(
        out / "per_class_accuracy.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(per_class[0].keys())
        )
        writer.writeheader()
        writer.writerows(per_class)

    # Save raw and normalized confusion matrices
    np.save(out / "confusion_matrix.npy", confusion)

    row_sum = confusion.sum(axis=1, keepdims=True)

    normalized = np.divide(
        confusion,
        row_sum,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_sum != 0,
    )

    np.save(
        out / "confusion_matrix_normalized.npy",
        normalized,
    )

    # Top misclassification pairs
    pairs = []

    for true_id, pred_id in np.argwhere(confusion > 0):
        count = int(confusion[true_id, pred_id])

        if true_id != pred_id:
            pairs.append({
                "true_id": int(true_id),
                "true_class": class_names[true_id],
                "predicted_id": int(pred_id),
                "predicted_class": class_names[pred_id],
                "count": count,
            })

    pairs.sort(key=lambda x: x["count"], reverse=True)

    with open(
        out / "top_confusions.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "true_id", "true_class",
                "predicted_id", "predicted_class",
                "count",
            ],
        )
        writer.writeheader()
        writer.writerows(pairs[:100])

    summary = {
        "experiment": args.model,
        "checkpoint_epoch": checkpoint["epoch"] + 1,
        "samples": total,
        "top1_accuracy": 100 * correct1 / total,
        "top5_accuracy": 100 * correct5 / total,
        "elapsed_seconds": elapsed,
        "throughput_images_per_second": total / elapsed,
        "misclassified_samples": total - correct1,
        "classes": 1000,
    }

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== FULL EVALUATION ==========")
    print(json.dumps(summary, indent=2))
    print("Results:", out)


if __name__ == "__main__":
    main()
