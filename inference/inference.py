import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from imagenet.models.resnet import build_resnet50


EXPERIMENTS = {
    "baseline": "checkpoints/baseline_2node/best.pth",
    "E1": "checkpoints/E1_label_smoothing/best.pth",
    "E2": "checkpoints/E2_mixup/best.pth",
    "E3": "checkpoints/E3_combined/best.pth",
}


def load_model(experiment, device):
    checkpoint_path = ROOT / EXPERIMENTS[experiment]

    ckpt = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = build_resnet50(
        num_classes=1000,
        pretrained=False,
    )

    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    print("Experiment:", experiment)
    print("Checkpoint:", checkpoint_path)
    print("Checkpoint Epoch:", ckpt["epoch"] + 1)
    print("Best Metric:", ckpt["best_metric"])

    return model


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)
    parser.add_argument("--experiment", default="E1",
                        choices=EXPERIMENTS.keys())
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--device", default="auto")

    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    class_path = ROOT / "metadata/imagenet_class_names.json"

    with open(class_path, encoding="utf-8") as f:
        class_names = json.load(f)

    assert len(class_names) == 1000

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    model = load_model(args.experiment, device)

    image = Image.open(args.image).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits.float(), dim=1)

        scores, indices = probabilities.topk(
            min(args.topk, 1000),
            dim=1,
        )

    print("\n========== IMAGE CLASSIFICATION ==========")
    print("Image:", args.image)
    print("Image Size:", image.size)
    print("Device:", device)

    for rank, (idx, score) in enumerate(
        zip(indices[0].tolist(), scores[0].tolist()), 1
    ):
        print(
            f"Top-{rank}: "
            f"Class ID={idx:3d} | "
            f"{class_names[idx]} | "
            f"Score={score * 100:.3f}%"
        )

    print("\nINFERENCE COMPLETED")


if __name__ == "__main__":
    main()
