import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image

from imagenet.datasets.parquet_dataset import ImageNetParquetDataset


parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    choices=["baseline", "E1", "E2", "E3"],
    default="E1",
)
parser.add_argument("--limit", type=int, default=24)
args = parser.parse_args()

EVAL_DIR = ROOT / "reports" / f"evaluation_{args.model}"
OUT = EVAL_DIR / "error_images"

errors_path = EVAL_DIR / "misclassified.csv"

if not errors_path.exists():
    raise FileNotFoundError(errors_path)

OUT.mkdir(parents=True, exist_ok=True)

errors = pd.read_csv(errors_path)

class_names = json.loads(
    (ROOT / "metadata/imagenet_class_names.json").read_text(
        encoding="utf-8"
    )
)

selected = errors.sort_values(
    "top1_score_percent",
    ascending=False,
).head(args.limit)

dataset = ImageNetParquetDataset(
    ROOT / "datasets/hf_parquet/validation",
    train=False,
)

mean = np.array([0.485, 0.456, 0.406])[:, None, None]
std = np.array([0.229, 0.224, 0.225])[:, None, None]

gallery = []

for rank, (_, row) in enumerate(selected.iterrows(), 1):
    index = int(row["image_index"])

    tensor, actual_label = dataset[index]

    true_id = int(row["true_id"])
    pred_id = int(row["predicted_id"])

    if int(actual_label) != true_id:
        raise RuntimeError(
            f"Label mismatch: index={index}, "
            f"dataset={actual_label}, CSV={true_id}"
        )

    arr = tensor.numpy()
    arr = (arr * std + mean).clip(0, 1)
    arr = (arr.transpose(1, 2, 0) * 255).astype(np.uint8)

    filename = f"{rank:02d}_index_{index}.jpg"

    Image.fromarray(arr).save(
        OUT / filename,
        quality=95,
    )

    gallery.append({
        "rank": rank,
        "image_index": index,
        "image_file": filename,
        "true_id": true_id,
        "true_class": class_names[true_id],
        "predicted_id": pred_id,
        "predicted_class": class_names[pred_id],
        "top1_score_percent": float(row["top1_score_percent"]),
        "top5_correct": bool(row["top5_correct"]),
    })

gallery_df = pd.DataFrame(gallery)

gallery_df.to_csv(
    EVAL_DIR / "error_gallery.csv",
    index=False,
    encoding="utf-8",
)

print("Model:", args.model)
print("Exported:", len(gallery))
print("Output:", OUT)

for item in gallery:
    print(
        item["image_file"],
        "| True:", item["true_class"],
        "| Pred:", item["predicted_class"],
        "| Score:", item["top1_score_percent"],
    )

print("ERROR GALLERY: PASS")
