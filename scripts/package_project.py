import csv
import hashlib
import json
import zipfile

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
DIST.mkdir(exist_ok=True)

PACKAGE = DIST / "ImageNet-Classification-Submission.zip"

MODELS = [
    "baseline_2node",
    "E1_label_smoothing",
    "E2_mixup",
    "E3_combined",
]

EVALS = ["baseline", "E1", "E2", "E3"]

# --------------------------------------------------
# 1. Validate required deliverables
# --------------------------------------------------

required = [
    "README.md",
    "requirements.txt",
    "environment_snapshot.json",
    "scripts/dashboard_app.py",
    "scripts/evaluate_full.py",
    "scripts/export_misclassified.py",
    "scripts/build_final_report.py",
    "inference/inference.py",
    "metadata/imagenet_class_names.json",
    "reports/final_submission/ImageNet_Experiment_Report.md",
    "reports/final_submission/ImageNet_Experiment_Report.docx",
    "reports/final_submission/ImageNet_Experiment_Report.pdf",
]

for item in required:
    path = ROOT / item
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Required file missing: {item}")

# Validate four checkpoints and evaluation results
for model in MODELS:
    p = ROOT / "checkpoints" / model / "best.pth"

    if not p.exists() or p.stat().st_size < 100 * 1024 * 1024:
        raise RuntimeError(f"Checkpoint invalid: {p}")

for model in EVALS:
    folder = ROOT / "reports" / f"evaluation_{model}"

    summary_path = folder / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    if summary["samples"] != 50000:
        raise RuntimeError(f"Unexpected sample count: {model}")

    gallery = folder / "error_images"
    images = list(gallery.glob("*.jpg"))

    if len(images) != 24:
        raise RuntimeError(
            f"{model}: expected 24 error images, found {len(images)}"
        )

# Validate reports
for filename in [
    "ImageNet_Experiment_Report.md",
    "ImageNet_Experiment_Report.docx",
    "ImageNet_Experiment_Report.pdf",
]:
    p = ROOT / "reports/final_submission" / filename
    if p.stat().st_size < 1000:
        raise RuntimeError(f"Report file too small: {p}")

# --------------------------------------------------
# 2. Collect files
# --------------------------------------------------

files = set()


def add_file(path):
    if not path.is_file():
        return

    if any(part in {
        "__pycache__", ".git", ".cache", "node_modules"
    } for part in path.parts):
        return

    if path.suffix in {".pyc", ".bak", ".tmp"}:
        return

    if path.name.endswith(".before_ui_audit.bak"):
        return

    if path.name.endswith(".before_analytics.bak"):
        return

    if path.name.endswith(".before_error_gallery.bak"):
        return

    if path.name.endswith(".before_cross_model.bak"):
        return

    files.add(path)

def add_tree(folder):
    folder = ROOT / folder
    if not folder.exists():
        return

    for p in folder.rglob("*"):
        add_file(p)


# Project source and configuration
for folder in [
    "imagenet",
    "scripts",
    "inference",
    "configs",
    "metadata",
]:
    add_tree(folder)

# Root documentation
for name in [
    "README.md",
    "requirements.txt",
    "environment_snapshot.json",
    ".gitignore",
]:
    add_file(ROOT / name)

# Best checkpoints only; latest.pth is intentionally excluded
for model in MODELS:
    add_file(
        ROOT / "checkpoints" / model / "best.pth"
    )

# Training records
for folder in [
    "baseline_2node",
    "E1_label_smoothing",
    "E2_mixup",
    "E3_combined",
]:
    log_dir = ROOT / "logs" / folder

    for name in ["metrics.csv", "metrics.jsonl", "train.log"]:
        add_file(log_dir / name)

# Charts, demos, independent evaluations and reports
for folder in [
    "reports/curves",
    "reports/demo",
    "reports/evaluation_baseline",
    "reports/evaluation_E1",
    "reports/evaluation_E2",
    "reports/evaluation_E3",
    "reports/final_submission",
]:
    add_tree(folder)

# --------------------------------------------------
# 3. Build manifest
# --------------------------------------------------

relative_files = sorted(
    files,
    key=lambda p: str(p.relative_to(ROOT))
)

manifest_lines = [
    "ImageNet-Classification Submission Manifest",
    "",
    f"Files: {len(relative_files)}",
    "",
]

total_bytes = 0

for p in relative_files:
    size = p.stat().st_size
    total_bytes += size

    manifest_lines.append(
        f"{size:>14} bytes  {p.relative_to(ROOT)}"
    )

manifest = "\n".join(manifest_lines).encode("utf-8")

# --------------------------------------------------
# 4. Create ZIP
# --------------------------------------------------

if PACKAGE.exists():
    PACKAGE.unlink()

with zipfile.ZipFile(
    PACKAGE,
    "w",
    allowZip64=True,
) as zf:

    for i, p in enumerate(relative_files, 1):
        relative = p.relative_to(ROOT)
        archive_name = (
            Path("ImageNet-Classification") / relative
        ).as_posix()

        suffix = p.suffix.lower()

        # Already compressed or large model/data files
        if suffix in {
            ".pth", ".jpg", ".jpeg", ".png",
            ".npy", ".pdf", ".docx",
        }:
            compression = zipfile.ZIP_STORED
        else:
            compression = zipfile.ZIP_DEFLATED

        zf.write(
            p,
            archive_name,
            compress_type=compression,
        )

        if i % 50 == 0:
            print(f"Packaged {i}/{len(relative_files)} files")

    zf.writestr(
        "ImageNet-Classification/PACKAGE_MANIFEST.txt",
        manifest,
        compress_type=zipfile.ZIP_DEFLATED,
    )

# --------------------------------------------------
# 5. Verify archive
# --------------------------------------------------

with zipfile.ZipFile(PACKAGE, "r") as zf:
    bad = zf.testzip()

    if bad is not None:
        raise RuntimeError(f"Corrupt ZIP member: {bad}")

    names = zf.namelist()

    # 只排除项目根目录下的原始数据集。
    # imagenet/datasets/ 是必须保留的 Python 源代码。
    forbidden = [
        n for n in names
        if n.startswith("ImageNet-Classification/datasets/")
        or n.endswith("/latest.pth")
        or "/.git/" in n
        or "__pycache__" in n
    ]

    if forbidden:
        raise RuntimeError(
            "Forbidden files included: " + str(forbidden[:10])
        )

    required_names = [
        "ImageNet-Classification/checkpoints/"
        + model + "/best.pth"
        for model in MODELS
    ]

    for name in required_names:
        if name not in names:
            raise RuntimeError(f"Missing archive member: {name}")

# --------------------------------------------------
# 6. Summary
# --------------------------------------------------

print("\n========== PACKAGE COMPLETE ==========")
print("Files:", len(relative_files) + 1)
print("Source total:", round(total_bytes / 1024**3, 3), "GiB")
print("ZIP size:", round(PACKAGE.stat().st_size / 1024**3, 3), "GiB")
print("ZIP path:", PACKAGE)
print("ZIP integrity: PASS")
print("Dataset excluded: PASS")
print("Latest checkpoints excluded: PASS")
print("Four best checkpoints: PASS")
print("Four evaluation reports: PASS")
print("Four error galleries: PASS")
print("Final reports: PASS")
