import json
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docx import Document
from docx.shared import Inches, Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, Image as PDFImage, PageBreak
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final_submission"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Baseline": "baseline",
    "Label Smoothing": "E1",
    "Mixup": "E2",
    "Combined": "E3",
}

# --------------------------------------------------
# 1. Load and validate real results
# --------------------------------------------------

summaries = {}

for name, key in MODELS.items():
    path = ROOT / "reports" / f"evaluation_{key}" / "summary.json"

    if not path.exists():
        raise FileNotFoundError(path)

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["samples"] == 50000
    assert data["classes"] == 1000

    summaries[name] = data

baseline = summaries["Baseline"]

rows = []

for name, result in summaries.items():
    rows.append({
        "Experiment": name,
        "Checkpoint Epoch": result["checkpoint_epoch"],
        "Top-1 (%)": result["top1_accuracy"],
        "Top-5 (%)": result["top5_accuracy"],
        "Top-1 Gain (pp)": (
            result["top1_accuracy"] - baseline["top1_accuracy"]
        ),
        "Top-5 Gain (pp)": (
            result["top5_accuracy"] - baseline["top5_accuracy"]
        ),
        "Errors": result["misclassified_samples"],
        "Time (s)": result["elapsed_seconds"],
        "Throughput": result["throughput_images_per_second"],
    })

df = pd.DataFrame(rows)

assert len(df) == 4

best1 = df.loc[df["Top-1 (%)"].idxmax()]
best5 = df.loc[df["Top-5 (%)"].idxmax()]

# E1 category-level analysis
e1_dir = ROOT / "reports/evaluation_E1"

classes = pd.read_csv(e1_dir / "per_class_accuracy.csv")
confusions = pd.read_csv(e1_dir / "top_confusions.csv")

hardest = classes.sort_values("top1_accuracy").head(20)
easiest = classes.sort_values(
    "top1_accuracy", ascending=False
).head(20)

# --------------------------------------------------
# 2. Generate charts
# --------------------------------------------------

chart_dir = OUT / "figures"
chart_dir.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(df["Experiment"], df["Top-1 (%)"])
ax.set_ylabel("Top-1 Accuracy (%)")
ax.set_title("Independent ImageNet Validation Top-1")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(chart_dir / "top1_comparison.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(df["Experiment"], df["Top-5 (%)"])
ax.set_ylabel("Top-5 Accuracy (%)")
ax.set_title("Independent ImageNet Validation Top-5")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(chart_dir / "top5_comparison.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 7))
plot_data = hardest.sort_values("top1_accuracy")
ax.barh(plot_data["class_name"], plot_data["top1_accuracy"])
ax.set_xlabel("Top-1 Accuracy (%)")
ax.set_title("E1: 20 Hardest ImageNet Classes")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(chart_dir / "hardest_classes.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 7))
plot_data = confusions.head(15).sort_values("count")
labels = [
    f'{r.true_class} → {r.predicted_class}'
    for r in plot_data.itertuples()
]
ax.barh(labels, plot_data["count"])
ax.set_xlabel("Number of Errors")
ax.set_title("E1: Most Frequent Confusion Pairs")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(chart_dir / "confusion_pairs.png", dpi=180)
plt.close(fig)

# --------------------------------------------------
# 3. Generate Markdown report
# --------------------------------------------------

lines = [
    "# ImageNet-1K 图像分类实验报告",
    "",
    "## 摘要",
    "",
    "本项目基于 ResNet-50 和 ImageNet-1K 数据集，"
    "使用 16 张 NVIDIA A100 80GB GPU 进行分布式训练。"
    "设计 Baseline、Label Smoothing、Mixup 和联合改进四组实验，"
    "并在统一的 50,000 张验证集上进行独立评估。",
    "",
    f"独立验证最佳 Top-1 为 {best1['Top-1 (%)']:.3f}%，"
    f"来自 {best1['Experiment']}；"
    f"最佳 Top-5 为 {best5['Top-5 (%)']:.3f}%，"
    f"来自 {best5['Experiment']}。",
    "",
    "## 1. 实验目标",
    "",
    "1. 实现 ResNet-50 的 ImageNet-1K 图像分类。",
    "2. 实现多 GPU 分布式训练。",
    "3. 分析 Label Smoothing 和 Mixup 对分类性能的影响。",
    "4. 使用独立验证、类别级准确率和混淆矩阵分析模型。",
    "5. 实现单张图片 Top-5 推理及交互式 Dashboard。",
    "",
    "## 2. 数据集与模型",
    "",
    "- 数据集：ImageNet-1K。",
    "- 训练集：1,281,167 张图片。",
    "- 验证集：50,000 张图片。",
    "- 类别：1,000 类。",
    "- 数据格式：Hugging Face Parquet。",
    "- 模型：ResNet-50。",
    "- 输入分辨率：224 × 224。",
    "- 预处理：Resize、Center Crop、Normalize。",
    "",
    "## 3. 分布式训练配置",
    "",
    "| 参数 | 配置 |",
    "|---|---|",
    "| GPU | 16 × A100 80GB |",
    "| 训练方式 | PyTorch DDP |",
    "| Epoch | 90 |",
    "| Batch Size / GPU | 64 |",
    "| Global Batch Size | 1024 |",
    "| Optimizer | SGD + Nesterov |",
    "| Learning Rate | 0.4 |",
    "| Momentum | 0.9 |",
    "| Weight Decay | 0.0001 |",
    "| Warmup | 5 Epochs |",
    "| Scheduler | Cosine |",
    "| Precision | BF16 |",
    "",
    "## 4. 消融实验设计",
    "",
    "| 实验 | Label Smoothing | Mixup Alpha |",
    "|---|---:|---:|",
    "| Baseline | 0 | 0 |",
    "| E1 | 0.1 | 0 |",
    "| E2 | 0 | 0.2 |",
    "| E3 | 0.1 | 0.2 |",
    "",
    "## 5. 四组模型独立验证",
    "",
    "所有模型均使用相同的独立评估脚本和 50,000 张验证图片。",
    "",
    "| 实验 | Top-1 | Top-5 | Top-1 增益(pp) | Top-5 增益(pp) |",
    "|---|---:|---:|---:|---:|",
]

for r in rows:
    lines.append(
        f'| {r["Experiment"]} | {r["Top-1 (%)"]:.3f}% '
        f'| {r["Top-5 (%)"]:.3f}% '
        f'| {r["Top-1 Gain (pp)"]:+.3f} '
        f'| {r["Top-5 Gain (pp)"]:+.3f} |'
    )

lines += [
    "",
    "### 5.1 Top-1 对比",
    "",
    "![Top-1](figures/top1_comparison.png)",
    "",
    "### 5.2 Top-5 对比",
    "",
    "![Top-5](figures/top5_comparison.png)",
    "",
    "## 6. E1 类别级错误分析",
    "",
    "E1 在完整验证集上的 Top-1 为 77.158%，Top-5 为 93.520%。"
    "类别级统计显示，不同类别之间存在明显的识别难度差异。",
    "",
    "### 6.1 最难识别类别",
    "",
    "| Class | Top-1 | Top-5 |",
    "|---|---:|---:|",
]

for r in hardest.head(20).itertuples():
    lines.append(
        f"| {r.class_name} | {r.top1_accuracy:.1f}% "
        f"| {r.top5_accuracy:.1f}% |"
    )

lines += [
    "",
    "![Hardest Classes](figures/hardest_classes.png)",
    "",
    "### 6.2 高频混淆类别",
    "",
    "| 真实类别 | 预测类别 | 数量 |",
    "|---|---|---:|",
]

for r in confusions.head(15).itertuples():
    lines.append(
        f"| {r.true_class} | {r.predicted_class} | {r.count} |"
    )

lines += [
    "",
    "![Confusions](figures/confusion_pairs.png)",
    "",
    "## 7. 误分类样本分析",
    "",
    "每个模型选取 24 张 Top-1 误分类且预测分数较高的图片，"
    "共形成 96 张案例。高 Softmax 分数不保证预测正确，"
    "部分错误集中在视觉或语义相近的类别之间。",
    "",
    "## 8. 图片推理演示",
    "",
    "已实现 ResNet-50 单张图片推理，支持四组模型切换、"
    "Top-K 预测和 JSON 结果导出。",
    "",
    "ImageNet 验证样例曾正确识别为 Coucal，"
    "真实标签编号与预测编号均为 91。",
    "",
    "另一个外部上传的金毛图片被预测为 Golden Retriever，"
    "Class ID 207，Softmax 分数 78.9729%。"
    "该图片没有人工 Ground Truth，不计入验证准确率。",
    "",
    "## 9. 结论",
    "",
    f"1. E1 获得最高独立 Top-1：{best1['Top-1 (%)']:.3f}%。",
    f"2. E3 获得最高独立 Top-5：{best5['Top-5 (%)']:.3f}%。",
    "3. Mixup 单独使用没有提高 Top-1，但提高了 Top-5。",
    "4. 联合使用两种方法没有表现出明确的 Top-1 协同收益。",
    "5. 类别级分析发现模型在细粒度相似类别之间存在混淆。",
    "",
    "## 10. 实验局限性",
    "",
    "1. 每组实验仅进行一次训练，未进行多随机种子重复实验。",
    "2. 尚未进行统计显著性检验。",
    "3. E1 的训练日志与独立评估存在小幅指标差异，"
    "报告分别保留两种来源，不将其混合。",
    "4. E1 的类别级分析不能直接代表其他三个模型的类别表现。",
    "",
    "## 附录：独立验证运行效率",
    "",
    "| 实验 | 耗时(s) | Throughput(img/s) |",
    "|---|---:|---:|",
]

for r in rows:
    lines.append(
        f'| {r["Experiment"]} | {r["Time (s)"]:.2f} '
        f'| {r["Throughput"]:.1f} |'
    )

md_path = OUT / "ImageNet_Experiment_Report.md"
md_path.write_text("\n".join(lines), encoding="utf-8")

# --------------------------------------------------
# 4. Generate Word report
# --------------------------------------------------

doc = Document()
section = doc.sections[0]
section.top_margin = Cm(2)
section.bottom_margin = Cm(2)
section.left_margin = Cm(2.2)
section.right_margin = Cm(2.2)

style = doc.styles["Normal"]
style.font.name = "Microsoft YaHei"
style.font.size = Pt(10.5)

title = doc.add_heading("ImageNet-1K 图像分类实验报告", 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

p = doc.add_paragraph(
    "ResNet-50 · 16-GPU Distributed Training · Ablation Study"
)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_heading("摘要", level=1)
doc.add_paragraph(
    "本项目基于 ResNet-50 和 ImageNet-1K 数据集，"
    "采用 16 张 NVIDIA A100 80GB GPU 进行分布式训练，"
    "比较 Baseline、Label Smoothing、Mixup 和联合改进四组实验。"
    "所有模型进一步在同一份 50,000 张验证集上独立评估。"
)

doc.add_heading("1. 数据集与模型", level=1)
doc.add_paragraph(
    "训练集包含 1,281,167 张图片，验证集包含 50,000 张图片，"
    "共 1,000 个类别。模型为 ResNet-50，输入尺寸 224×224。"
)

doc.add_heading("2. 分布式训练配置", level=1)

config_table = [
    ["参数", "配置"],
    ["GPU", "16 × A100 80GB"],
    ["训练方式", "PyTorch DDP"],
    ["Epoch", "90"],
    ["Batch / GPU", "64"],
    ["Global Batch", "1024"],
    ["Optimizer", "SGD + Nesterov"],
    ["Learning Rate", "0.4"],
    ["Warmup", "5 Epochs"],
    ["Scheduler", "Cosine"],
    ["Precision", "BF16"],
]

t = doc.add_table(rows=0, cols=2)
t.style = "Light Shading Accent 1"

for row in config_table:
    cells = t.add_row().cells
    cells[0].text = row[0]
    cells[1].text = row[1]

doc.add_heading("3. 消融实验结果", level=1)

t = doc.add_table(rows=0, cols=5)
t.style = "Light Shading Accent 1"

headers = [
    "Experiment", "Top-1", "Top-5",
    "Top-1 Gain", "Top-5 Gain"
]

cells = t.add_row().cells
for i, h in enumerate(headers):
    cells[i].text = h

for r in rows:
    cells = t.add_row().cells
    values = [
        r["Experiment"],
        f'{r["Top-1 (%)"]:.3f}%',
        f'{r["Top-5 (%)"]:.3f}%',
        f'{r["Top-1 Gain (pp)"]:+.3f}',
        f'{r["Top-5 Gain (pp)"]:+.3f}',
    ]
    for i, value in enumerate(values):
        cells[i].text = str(value)

doc.add_heading("4. 独立验证结果对比", level=1)

for filename, caption in [
    ("top1_comparison.png", "图1 四组模型 Top-1 对比"),
    ("top5_comparison.png", "图2 四组模型 Top-5 对比"),
]:
    doc.add_picture(
        str(chart_dir / filename),
        width=Inches(6.0),
    )
    doc.add_paragraph(caption)

doc.add_heading("5. E1 类别级分析", level=1)
doc.add_paragraph(
    "E1 的完整验证 Top-1 为 77.158%，Top-5 为 93.520%。"
    "类别级准确率显示，模型在不同类别上的识别表现存在差异。"
)

doc.add_picture(
    str(chart_dir / "hardest_classes.png"),
    width=Inches(6.0),
)
doc.add_paragraph("图3 E1 最难识别的 20 个类别")

doc.add_picture(
    str(chart_dir / "confusion_pairs.png"),
    width=Inches(6.0),
)
doc.add_paragraph("图4 E1 高频混淆类别")

doc.add_heading("6. 图片推理演示", level=1)
doc.add_paragraph(
    "系统支持四组模型切换、单张图片上传和 Top-5 分类输出。"
    "ImageNet 验证样例 Coucal 的真实标签和预测编号均为 91。"
    "外部金毛图片预测为 Golden Retriever，分数 78.9729%，"
    "该图片没有 Ground Truth，因此仅作为功能演示。"
)

doc.add_heading("7. 实验结论与局限性", level=1)
doc.add_paragraph(
    f"E1 获得最高 Top-1（{best1['Top-1 (%)']:.3f}%），"
    f"E3 获得最高 Top-5（{best5['Top-5 (%)']:.3f}%）。"
    "Mixup 单独使用没有提高 Top-1。联合改进没有表现出明确的 "
    "Top-1 协同收益。"
)
doc.add_paragraph(
    "所有实验均为单次训练，尚未进行多随机种子重复实验和"
    "统计显著性检验。E1 训练日志与独立验证结果存在小幅差异，"
    "两种数据来源分别保留。"
)

docx_path = OUT / "ImageNet_Experiment_Report.docx"
doc.save(docx_path)

# --------------------------------------------------
# 5. Generate PDF with Chinese font
# --------------------------------------------------

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

styles = getSampleStyleSheet()

normal = ParagraphStyle(
    "Chinese",
    parent=styles["BodyText"],
    fontName="STSong-Light",
    fontSize=9.5,
    leading=16,
    spaceAfter=6,
)

heading = ParagraphStyle(
    "ChineseHeading",
    parent=normal,
    fontSize=15,
    leading=22,
    spaceBefore=12,
    spaceAfter=8,
)

title_style = ParagraphStyle(
    "ChineseTitle",
    parent=normal,
    fontSize=21,
    leading=30,
    alignment=TA_CENTER,
    spaceAfter=12,
)

story = []

story.append(Paragraph("ImageNet-1K 图像分类实验报告", title_style))
story.append(Paragraph(
    "ResNet-50 · 16-GPU Distributed Training · Ablation Study",
    normal
))

def add_heading(text):
    story.append(Paragraph(text, heading))

def add_text(text):
    story.append(Paragraph(text, normal))

def add_table(data, widths=None):
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(table)
    story.append(Spacer(1, 10))

add_heading("摘要")
add_text(
    "本项目基于 ResNet-50 和 ImageNet-1K 数据集，"
    "使用 16 张 NVIDIA A100 80GB GPU 进行分布式训练。"
    "设计四组消融实验，并在统一的 50,000 张验证集上独立评估。"
)

add_heading("1. 数据集与训练配置")
add_table([
    ["参数", "配置"],
    ["训练图片", "1,281,167"],
    ["验证图片", "50,000"],
    ["类别", "1,000"],
    ["GPU", "16 × A100 80GB"],
    ["Epoch", "90"],
    ["Batch / GPU", "64"],
    ["Global Batch", "1024"],
    ["Optimizer", "SGD + Nesterov"],
    ["Learning Rate", "0.4"],
    ["Precision", "BF16"],
])

add_heading("2. 四组独立验证结果")

table_data = [[
    "实验", "Top-1 (%)", "Top-5 (%)",
    "Top-1 增益", "Top-5 增益"
]]

for r in rows:
    table_data.append([
        r["Experiment"],
        f'{r["Top-1 (%)"]:.3f}',
        f'{r["Top-5 (%)"]:.3f}',
        f'{r["Top-1 Gain (pp)"]:+.3f}',
        f'{r["Top-5 Gain (pp)"]:+.3f}',
    ])

add_table(table_data)

for filename, caption in [
    ("top1_comparison.png", "Top-1 准确率对比"),
    ("top5_comparison.png", "Top-5 准确率对比"),
    ("hardest_classes.png", "E1 最难识别类别"),
    ("confusion_pairs.png", "E1 高频混淆类别"),
]:
    story.append(Spacer(1, 8))
    story.append(Paragraph(caption, heading))
    story.append(PDFImage(
        str(chart_dir / filename),
        width=16*cm,
        height=9*cm if "classes" not in filename else 11*cm,
    ))

add_heading("3. 实验结论")
add_text(
    f"E1 获得最高 Top-1，为 {best1['Top-1 (%)']:.3f}%；"
    f"E3 获得最高 Top-5，为 {best5['Top-5 (%)']:.3f}%。"
)
add_text(
    "Mixup 单独使用没有提高 Top-1。联合改进没有表现出明确的 "
    "Top-1 协同收益。所有实验均为单次训练，尚未进行多随机种子"
    "统计检验。"
)

add_heading("4. 实验局限性")
add_text(
    "训练日志与独立验证结果存在小幅差异，报告分别保留两种来源。"
    "类别级详细分析目前以 E1 为重点。"
)

pdf_path = OUT / "ImageNet_Experiment_Report.pdf"

pdf = SimpleDocTemplate(
    str(pdf_path),
    pagesize=A4,
    rightMargin=1.8*cm,
    leftMargin=1.8*cm,
    topMargin=1.8*cm,
    bottomMargin=1.8*cm,
)

pdf.build(story)

# --------------------------------------------------
# 6. Final summary
# --------------------------------------------------

print("\n========== REPORT GENERATION COMPLETE ==========")
print("Markdown:", md_path)
print("Word:", docx_path)
print("PDF:", pdf_path)

for p in [md_path, docx_path, pdf_path]:
    print(p.name, round(p.stat().st_size / 1024, 1), "KB")

print("Best Top-1:", best1["Experiment"], best1["Top-1 (%)"])
print("Best Top-5:", best5["Experiment"], best5["Top-5 (%)"])
