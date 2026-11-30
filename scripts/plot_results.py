import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = {
    "Baseline": "baseline_2node",
    "Label Smoothing": "E1_label_smoothing",
    "Mixup": "E2_mixup",
    "Combined": "E3_combined",
}

DATA = {}

for name, folder in EXPERIMENTS.items():
    path = ROOT / "logs" / folder / "metrics.csv"

    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    DATA[name] = {
        "train": [r for r in rows if r["phase"] == "train"],
        "validation": [
            r for r in rows if r["phase"] == "validation"
        ],
    }

OUT = ROOT / "reports" / "curves"
OUT.mkdir(parents=True, exist_ok=True)


def draw(metric, phase, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(11, 6))

    for name, exp in DATA.items():
        rows = exp[phase]
        if not rows:
            continue

        x = [int(r["epoch"]) for r in rows]
        y = [float(r[metric]) for r in rows]

        ax.plot(x, y, label=name, linewidth=1.8)

    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180)
    plt.close(fig)


draw("loss", "train", "Training Loss", "Loss", "train_loss.png")
draw("loss", "validation", "Validation Loss", "Loss", "val_loss.png")
draw("top1", "validation", "Validation Top-1", "Accuracy (%)", "top1.png")
draw("top5", "validation", "Validation Top-5", "Accuracy (%)", "top5.png")

# Best Top-1 comparison
names, scores = [], []

for name, exp in DATA.items():
    rows = exp["validation"]
    best = max(rows, key=lambda r: float(r["top1"]))
    names.append(name)
    scores.append(float(best["top1"]))

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(names, scores)

ax.set_ylim(min(scores) - 1, max(scores) + 0.5)
ax.set_ylabel("Best Validation Top-1 (%)")
ax.set_title("ImageNet-1K Experiment Comparison")

for bar, score in zip(bars, scores):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.04,
        f"{score:.3f}%",
        ha="center"
    )

ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "comparison.png", dpi=180)
plt.close(fig)

# 输出准确率汇总
print("\n===== EXPERIMENT SUMMARY =====")

for name, exp in DATA.items():
    rows = exp["validation"]
    best = max(rows, key=lambda r: float(r["top1"]))

    print(
        name,
        "Epoch:", best["epoch"],
        "Top1:", best["top1"],
        "Top5:", best["top5"],
        "Validation records:", len(rows)
    )

print("\nCharts saved to:", OUT)
