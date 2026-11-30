import json
import csv
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import torch
import yaml

from PIL import Image, UnidentifiedImageError
from torchvision import transforms

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from imagenet.models.resnet import build_resnet50

from typing import cast

# ==================================================
# Configuration
# ==================================================

st.set_page_config(
    page_title="ImageNet Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXPERIMENTS = {
    "Baseline": {
        "folder": "baseline_2node",
        "checkpoint": "checkpoints/baseline_2node/best.pth",
        "config": "configs/baseline_2node.yaml",
        "ls": 0.0,
        "mixup": 0.0,
    },
    "Label Smoothing": {
        "folder": "E1_label_smoothing",
        "checkpoint": "checkpoints/E1_label_smoothing/best.pth",
        "config": "configs/E1_label_smoothing.yaml",
        "ls": 0.1,
        "mixup": 0.0,
    },
    "Mixup": {
        "folder": "E2_mixup",
        "checkpoint": "checkpoints/E2_mixup/best.pth",
        "config": "configs/E2_mixup.yaml",
        "ls": 0.0,
        "mixup": 0.2,
    },
    "Combined": {
        "folder": "E3_combined",
        "checkpoint": "checkpoints/E3_combined/best.pth",
        "config": "configs/E3_combined.yaml",
        "ls": 0.1,
        "mixup": 0.2,
    },
}

CLASS_PATH = ROOT / "metadata/imagenet_class_names.json"


# ==================================================
# Load experiment metrics
# ==================================================

@st.cache_data
def load_metrics(name, modified):
    folder = EXPERIMENTS[name]["folder"]
    path = ROOT / "logs" / folder / "metrics.csv"

    columns = [
        "timestamp", "epoch", "phase", "loss",
        "top1", "top5", "learning_rate", "samples"
    ]

    if not path.exists():
        return pd.DataFrame(columns=columns)

    df = pd.read_csv(path)

    if df.empty:
        return pd.DataFrame(columns=columns)

    df["epoch"] = pd.to_numeric(df["epoch"])
    for col in ["loss", "top1", "top5", "learning_rate", "samples"]:
        df[col] = pd.to_numeric(df[col])

    return df


def load_all_metrics():
    result = {}

    for name, cfg in EXPERIMENTS.items():
        path = ROOT / "logs" / cfg["folder"] / "metrics.csv"
        modified = path.stat().st_mtime if path.exists() else 0
        result[name] = load_metrics(name, modified)

    return result


def get_summary(data):
    result = []

    for name, df in data.items():
        val = df[df["phase"] == "validation"].copy()

        if val.empty:
            continue

        best1 = val.loc[val["top1"].idxmax()]
        best5 = val.loc[val["top5"].idxmax()]
        last = val.iloc[-1]

        result.append({
            "Experiment": name,
            "Best Epoch": int(best1["epoch"]),
            "Best Top-1 (%)": float(best1["top1"]),
            "Top-5 at Best Top-1 (%)": float(best1["top5"]),
            "Best Top-5 (%)": float(best5["top5"]),
            "Best Top-5 Epoch": int(best5["epoch"]),
            "Final Top-1 (%)": float(last["top1"]),
            "Validation Records": len(val),
        })

    return pd.DataFrame(result)


data = load_all_metrics()
summary = get_summary(data)

if summary.empty:
    st.error("No experiment metrics found.")
    st.stop()


# ==================================================
# Load model and labels
# ==================================================

@st.cache_data
def load_class_names():
    with open(CLASS_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model(name, device_name):
    path = ROOT / EXPERIMENTS[name]["checkpoint"]

    if not path.exists():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    model = build_resnet50(
        num_classes=1000,
        pretrained=False,
    )

    model.load_state_dict(checkpoint["model"])
    model.to(torch.device(device_name))
    model.eval()

    return model, checkpoint["epoch"] + 1


# ==================================================
# Header
# ==================================================

st.title("🧠 ImageNet Lab")
st.caption(
    "ResNet-50 · ImageNet-1K · "
    "Distributed Training · Experiment Analysis"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

st.sidebar.title("Navigation")
st.sidebar.caption("ImageNet Classification Platform")
st.sidebar.success(f"Inference device: {device.upper()}")

page = st.sidebar.radio(
    "Select Page",
    [
        "Overview",
        "Training Curves",
        "Ablation Study",
        "Evaluation",
        "Evaluation Analytics",
        "Cross-Model Evaluation",
        "Image Inference",
        "Model Management",
    ],
)

# ==================================================
# Overview
# ==================================================

if page == "Overview":
    st.header("Experiment Overview")

    best1 = summary.loc[summary["Best Top-1 (%)"].idxmax()]
    best5 = summary.loc[summary["Best Top-5 (%)"].idxmax()]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Best Top-1",
        f'{best1["Best Top-1 (%)"]:.3f}%',
        f'Experiment: {best1["Experiment"]}',
    )

    c2.metric(
        "Best Top-5",
        f'{best5["Best Top-5 (%)"]:.3f}%',
        f'Experiment: {best5["Experiment"]}',
    )

    c3.metric("Experiments", str(len(summary)))
    epoch_count = int(summary["Validation Records"].max())
    c4.metric("Training Epochs", f"{epoch_count} × {len(summary)}")

    st.subheader("Experiment Comparison")

    fig = px.bar(
        summary,
        x="Experiment",
        y="Best Top-1 (%)",
        text="Best Top-1 (%)",
        title="Best Validation Top-1",
    )
    fig.update_traces(texttemplate="%{text:.3f}%")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Results Table")

    st.dataframe(
        summary.round(3),
        width="stretch",
        hide_index=True,
    )

    st.info(
        "All four experiments use ResNet-50, ImageNet-1K, "
        "16 A100 GPUs, Global Batch Size 1024 and 90 epochs."
    )


# ==================================================
# Training Curves
# ==================================================

elif page == "Training Curves":
    st.header("Training Dynamics")

    metric = st.radio(
        "Select Metric",
        [
            "Training Loss",
            "Validation Loss",
            "Validation Top-1",
            "Validation Top-5",
        ],
        horizontal=True,
    )

    phase_map = {
        "Training Loss": ("train", "loss"),
        "Validation Loss": ("validation", "loss"),
        "Validation Top-1": ("validation", "top1"),
        "Validation Top-5": ("validation", "top5"),
    }

    phase, column = phase_map[metric]

    frames = []

    for name, df in data.items():
        part = df[df["phase"] == phase].copy()

        if not part.empty:
            part["Experiment"] = name
            frames.append(part)

    if frames:
        merged = pd.concat(frames, ignore_index=True)

        fig = px.line(
            merged,
            x="epoch",
            y=column,
            color="Experiment",
            markers=False,
            title=metric,
        )

        fig.update_layout(
            xaxis_title="Epoch",
            yaxis_title=metric,
            hovermode="x unified",
        )

        st.plotly_chart(fig, width="stretch")

    if metric == "Training Loss":
        st.warning(
            "Different experiments use different training objectives. "
            "Training Loss values are not strictly comparable."
        )

    if metric == "Validation Loss":
        st.warning(
            "Label Smoothing and Mixup alter the training objective. "
            "Validation Loss should not be interpreted as a "
            "strictly identical loss across all experiments."
        )

    # 仅显示当前选择的指标曲线，避免重复图表。


# ==================================================
# Ablation Study
# ==================================================

elif page == "Ablation Study":
    st.header("Ablation Study")

    st.markdown(
        "We evaluate Label Smoothing and Mixup "
        "independently and jointly."
    )

    ablation = summary.copy()

    baseline_row = ablation[
        ablation["Experiment"] == "Baseline"
    ]

    if not baseline_row.empty:
        baseline_score = float(
            baseline_row.iloc[0]["Best Top-1 (%)"]
        )

        ablation["Top-1 Gain (pp)"] = (
            ablation["Best Top-1 (%)"] - baseline_score
        ).round(3)

    st.dataframe(
        ablation.round(3),
        width="stretch",
        hide_index=True,
    )

    fig = px.bar(
        ablation,
        x="Experiment",
        y="Top-1 Gain (pp)",
        text="Top-1 Gain (pp)",
        title="Top-1 Improvement over Baseline",
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Parameter Settings")

    params = pd.DataFrame([
        {
            "Experiment": name,
            "Label Smoothing": cfg["ls"],
            "Mixup Alpha": cfg["mixup"],
        }
        for name, cfg in EXPERIMENTS.items()
    ])

    st.dataframe(params, hide_index=True, width="stretch")

    st.markdown("""
    **Interpretation**

    - Label Smoothing achieved the highest Top-1.
    - Mixup alone did not improve Top-1 over Baseline.
    - Combined regularization achieved the highest Top-5.
    - These results are from single runs and do not establish
      statistical significance.
    """)


# ==================================================
# Evaluation
# ==================================================

elif page == "Evaluation":
    st.header("Model Evaluation")

    selected = st.radio(
        "Select Experiment",
        list(EXPERIMENTS.keys()),
        horizontal=True,
    )

    df = data[selected]

    val = df[df["phase"] == "validation"].copy()

    if val.empty:
        st.warning("Validation data unavailable.")
    else:
        best = val.loc[val["top1"].idxmax()]
        last = val.iloc[-1]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Best Top-1",
            f'{best["top1"]:.3f}%',
            f'Epoch {int(best["epoch"])}',
        )

        c2.metric(
            "Top-5 at Best Top-1",
            f'{best["top5"]:.3f}%',
        )

        c3.metric(
            "Validation Samples",
            f'{int(last["samples"]):,}',
        )

        st.subheader("Epoch-wise Validation Results")

        st.dataframe(
            val[
                ["epoch", "loss", "top1", "top5",
                 "learning_rate", "samples"]
            ].round(4),
            width="stretch",
            hide_index=True,
        )

        st.download_button(
            "Download Validation CSV",
            val.to_csv(index=False),
            file_name=f"{selected}_validation.csv",
            mime="text/csv",
        )


# ==================================================
# Image Inference
# ==================================================



elif page == "Evaluation Analytics":
    import numpy as np

    st.header("Evaluation Analytics")

    analysis_models = {
        "Baseline": "baseline",
        "Label Smoothing": "E1",
        "Mixup": "E2",
        "Combined": "E3",
    }

    analysis_model = st.radio(
        "Select Evaluation Model",
        list(analysis_models.keys()),
        index=1,
        horizontal=True,
    )

    eval_dir = ROOT / "reports" / (
        f"evaluation_{analysis_models[analysis_model]}"
    )

    st.caption(
        f"{analysis_model} · ResNet-50 · "
        "ImageNet-1K · 50,000 Validation Images"
    )

    required = [
        "summary.json",
        "per_class_accuracy.csv",
        "top_confusions.csv",
        "misclassified.csv",
        "confusion_matrix.npy",
    ]

    missing = [x for x in required if not (eval_dir / x).exists()]

    if missing:
        st.error("Evaluation files missing: " + ", ".join(missing))
        st.stop()

    with (eval_dir / "summary.json").open() as f:
        ev_summary = json.load(f)

    per_class = pd.read_csv(eval_dir / "per_class_accuracy.csv")
    confusions = pd.read_csv(eval_dir / "top_confusions.csv")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Top-1", f'{ev_summary["top1_accuracy"]:.3f}%')
    c2.metric("Top-5", f'{ev_summary["top5_accuracy"]:.3f}%')
    c3.metric("Misclassified", f'{ev_summary["misclassified_samples"]:,}')
    c4.metric("Throughput", f'{ev_summary["throughput_images_per_second"]:.1f} img/s')

    st.divider()

    # Category accuracy ranking
    st.subheader("Category Accuracy Ranking")

    ranking = st.radio(
        "Ranking Mode",
        ["Hardest 20 Classes", "Easiest 20 Classes"],
        horizontal=True,
    )

    if ranking == "Hardest 20 Classes":
        ranked = per_class.sort_values(
            ["top1_accuracy", "class_name"],
            ascending=[True, True],
        ).head(20)
    else:
        ranked = per_class.sort_values(
            ["top1_accuracy", "class_name"],
            ascending=[False, True],
        ).head(20)

    fig = px.bar(
        ranked.sort_values("top1_accuracy"),
        x="top1_accuracy",
        y="class_name",
        orientation="h",
        text="top1_accuracy",
        hover_data=["class_id", "samples", "top5_accuracy"],
        title=ranking,
        labels={
            "top1_accuracy": "Top-1 Accuracy (%)",
            "class_name": "ImageNet Class",
        },
    )

    fig.update_traces(texttemplate="%{text:.1f}%")
    fig.update_layout(yaxis_title="", xaxis_title="Top-1 Accuracy (%)")

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        ranked[
            ["class_id", "class_name", "samples",
             "top1_accuracy", "top5_accuracy"]
        ].round(2),
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download Category Accuracy CSV",
        per_class.to_csv(index=False),
        file_name="imagenet_per_class_accuracy.csv",
        mime="text/csv",
    )

    st.divider()

    # Frequent confusion pairs
    st.subheader("Most Frequent Confusion Pairs")

    pair_count = st.radio(
        "Number of confusion pairs",
        ["10", "20", "50"],
        horizontal=True,
    )

    shown_confusions = confusions.head(int(pair_count)).copy()

    fig = px.bar(
        shown_confusions.sort_values("count"),
        x="count",
        y="true_class",
        color="predicted_class",
        orientation="h",
        hover_data=["true_id", "predicted_id"],
        title="True Class → Predicted Class",
        labels={
            "count": "Misclassified Images",
            "true_class": "True Class",
            "predicted_class": "Predicted Class",
        },
    )

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        shown_confusions,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download Confusion Pairs CSV",
        confusions.to_csv(index=False),
        file_name="imagenet_confusion_pairs.csv",
        mime="text/csv",
    )

    st.divider()

    # Focused confusion matrix
    st.subheader("Confusion Matrix · Most Confused Classes")

    matrix = np.load(eval_dir / "confusion_matrix.npy")
    class_names = load_class_names()

    important_ids = set(
        shown_confusions["true_id"].astype(int).tolist()
        + shown_confusions["predicted_id"].astype(int).tolist()
    )

    important_ids = sorted(important_ids)

    if important_ids:
        sub_matrix = matrix[np.ix_(important_ids, important_ids)]

        labels = [
            f"{i}: {class_names[i][:24]}"
            for i in important_ids
        ]

        fig = px.imshow(
            sub_matrix,
            x=labels,
            y=labels,
            color_continuous_scale="Blues",
            aspect="auto",
            title="Confusion Matrix Subset",
            labels={
                "x": "Predicted Class",
                "y": "True Class",
                "color": "Count",
            },
        )

        fig.update_layout(
            xaxis_tickangle=-45,
            height=650,
        )

        st.plotly_chart(fig, width="stretch")

        st.caption(
            "This heatmap shows the classes involved in the selected "
            "high-frequency confusion pairs, not the entire 1000-class matrix."
        )

    st.divider()

    # Misclassified samples
    st.subheader("Misclassified Samples")

    errors = pd.read_csv(eval_dir / "misclassified.csv")

    st.metric("Total Top-1 Errors", f"{len(errors):,}")

    st.dataframe(
        errors.head(30),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Misclassified Image Gallery")

    gallery_path = eval_dir / "error_gallery.csv"

    if gallery_path.exists():
        gallery = pd.read_csv(gallery_path)

        st.caption(
            "展示模型 Top-1 判断错误且置信度较高的典型图片"
        )

        cols = st.columns(4)

        for i, (_, item) in enumerate(gallery.iterrows()):
            image_path = (
                eval_dir / "error_images" / item["image_file"]
            )

            if not image_path.exists():
                continue

            with cols[i % 4]:
                st.image(
                    str(image_path),
                    width="stretch",
                )

                st.caption(
                    f"True: {item['true_class']}\n"
                    f"Pred: {item['predicted_class']}\n"
                    f"Score: {item['top1_score_percent']:.2f}%"
                )

        st.download_button(
            "Download Error Gallery CSV",
            gallery.to_csv(index=False),
            file_name="error_gallery.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "Run scripts/export_misclassified.py "
            "to generate the image gallery."
        )

    st.download_button(
        "Download Misclassified Samples CSV",
        errors.to_csv(index=False),
        file_name="imagenet_misclassified.csv",
        mime="text/csv",
    )

    st.info(
        "All results are derived from the independent E1 evaluation "
        "on the complete 50,000-image validation set."
    )



elif page == "Cross-Model Evaluation":
    st.header("Cross-Model Evaluation")
    st.caption(
        "Independent evaluation · 50,000 ImageNet-1K validation images"
    )

    model_map = {
        "Baseline": "baseline",
        "Label Smoothing": "E1",
        "Mixup": "E2",
        "Combined": "E3",
    }

    records = []

    for name, key in model_map.items():
        path = ROOT / "reports" / f"evaluation_{key}" / "summary.json"

        if not path.exists():
            continue

        with path.open(encoding="utf-8") as f:
            item = json.load(f)

        records.append({
            "Experiment": name,
            "Checkpoint Epoch": item["checkpoint_epoch"],
            "Samples": item["samples"],
            "Top-1 (%)": item["top1_accuracy"],
            "Top-5 (%)": item["top5_accuracy"],
            "Errors": item["misclassified_samples"],
            "Time (s)": item["elapsed_seconds"],
            "Throughput (img/s)": item["throughput_images_per_second"],
        })

    if not records:
        st.error("No independent evaluation results found.")
    else:
        result_df = pd.DataFrame(records)

        baseline_rows = result_df[
            result_df["Experiment"] == "Baseline"
        ]

        if not baseline_rows.empty:
            b1 = float(baseline_rows.iloc[0]["Top-1 (%)"])
            b5 = float(baseline_rows.iloc[0]["Top-5 (%)"])

            result_df["Top-1 Gain (pp)"] = (
                result_df["Top-1 (%)"] - b1
            ).round(3)

            result_df["Top-5 Gain (pp)"] = (
                result_df["Top-5 (%)"] - b5
            ).round(3)

        best1 = result_df.loc[result_df["Top-1 (%)"].idxmax()]
        best5 = result_df.loc[result_df["Top-5 (%)"].idxmax()]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Best Top-1",
            f'{best1["Top-1 (%)"]:.3f}%',
            best1["Experiment"],
        )

        c2.metric(
            "Best Top-5",
            f'{best5["Top-5 (%)"]:.3f}%',
            best5["Experiment"],
        )

        c3.metric("Models Evaluated", len(result_df))
        c4.metric("Validation Images", "50,000")

        st.subheader("Independent Evaluation Results")

        st.dataframe(
            result_df.round(3),
            width="stretch",
            hide_index=True,
        )

        for metric in ["Top-1 (%)", "Top-5 (%)"]:
            fig = px.bar(
                result_df,
                x="Experiment",
                y=metric,
                text=metric,
                title=f"Independent Validation {metric}",
            )
            fig.update_traces(texttemplate="%{text:.3f}%")
            st.plotly_chart(fig, width="stretch")

        if "Top-1 Gain (pp)" in result_df.columns:
            st.subheader("Accuracy Gain over Baseline")

            fig = px.bar(
                result_df,
                x="Experiment",
                y="Top-1 Gain (pp)",
                text="Top-1 Gain (pp)",
                title="Top-1 Improvement (Percentage Points)",
            )
            fig.update_traces(texttemplate="%{text:.3f}")
            st.plotly_chart(fig, width="stretch")

        st.subheader("Inference Performance")

        fig = px.bar(
            result_df,
            x="Experiment",
            y="Throughput (img/s)",
            text="Throughput (img/s)",
            title="Single-GPU Evaluation Throughput",
        )
        st.plotly_chart(fig, width="stretch")

        st.download_button(
            "Download Four-Model Evaluation CSV",
            result_df.to_csv(index=False),
            file_name="four_model_independent_evaluation.csv",
            mime="text/csv",
        )

        st.info(
            "All models were evaluated using the same 50,000-image "
            "validation set and the same evaluation script."
        )


elif page == "Image Inference":
    import io
    import json

    st.header("Image Classification")
    st.caption(
        "Upload an image and classify it using "
        "your trained ImageNet-1K ResNet-50."
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        selected = st.radio(
            "Select Model",
            list(EXPERIMENTS.keys()),
            index=1,
            horizontal=True,
        )

        topk = st.slider(
            "Top-K Predictions",
            min_value=1,
            max_value=10,
            value=5,
        )

        source = st.radio(
            "Image Source",
            ["Upload Image", "Validation Demo"],
            horizontal=True,
        )

        uploaded = None

        if source == "Upload Image":
            uploaded = st.file_uploader(
                "Upload JPG / JPEG / PNG",
                type=["jpg", "jpeg", "png"],
            )

    image = None
    true_label = None

    if source == "Upload Image":
        if uploaded is not None:
            try:
                image = Image.open(
                    io.BytesIO(uploaded.getvalue())
                ).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"Cannot read uploaded image: {exc}")
    else:
        demo_path = ROOT / "reports/demo/validation_sample.jpg"
        demo_meta_path = ROOT / "reports/demo/validation_sample.json"

        if demo_path.exists():
            try:
                image = Image.open(demo_path).convert("RGB")

                if demo_meta_path.exists():
                    with demo_meta_path.open(encoding="utf-8") as f:
                        demo_meta = json.load(f)

                    true_label = int(demo_meta["label"])

            except (UnidentifiedImageError, OSError, ValueError, KeyError) as exc:
                st.error(f"Cannot read validation demo: {exc}")
        else:
            st.error("Validation demo image not found.")

    if image is not None:
        with col1:
            st.image(
                image,
                caption=f"Input Image · {image.width} × {image.height}",
                width="stretch",
            )

        with col2:
            st.markdown("### Prediction")

            if st.button(
                "Run Classification",
                type="primary",
                width="stretch",
            ):
                try:
                    class_names = load_class_names()

                    model, checkpoint_epoch = load_model(
                        selected, device
                    )

                    transform = transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=(0.485, 0.456, 0.406),
                            std=(0.229, 0.224, 0.225),
                        ),
                    ])

                    tensor = cast(torch.Tensor, transform(image))
                    tensor = torch.unsqueeze(tensor, dim=0)
                    tensor = tensor.to(device)


                    with torch.inference_mode():
                        logits = model(tensor)
                        probabilities = torch.softmax(
                            logits.float(), dim=1
                        )

                        scores, indices = probabilities.topk(
                            topk, dim=1
                        )

                    predictions = []

                    for rank, (idx, score) in enumerate(
                        zip(
                            indices[0].tolist(),
                            scores[0].tolist(),
                        ),
                        1,
                    ):
                        predictions.append({
                            "Rank": rank,
                            "Class ID": idx,
                            "Class": class_names[idx],
                            "Score (%)": round(score * 100, 4),
                        })

                    top1_id = predictions[0]["Class ID"]

                    st.success("Classification completed")

                    st.metric(
                        "Top-1 Class",
                        class_names[top1_id],
                        f'{predictions[0]["Score (%)"]:.3f}%',
                    )

                    st.caption(
                        f"Model: {selected} | "
                        f"Checkpoint Epoch: {checkpoint_epoch} | "
                        f"Device: {device.upper()}"
                    )

                    if true_label is not None:
                        st.markdown("### Ground Truth Verification")

                        st.write(
                            "Ground Truth:",
                            class_names[true_label],
                        )

                        if top1_id == true_label:
                            st.success("Top-1 prediction is correct")
                        else:
                            st.warning("Top-1 prediction is incorrect")

                    st.markdown("### Top-K Predictions")

                    result_df = pd.DataFrame(predictions)

                    st.dataframe(
                        result_df,
                        width="stretch",
                        hide_index=True,
                    )

                    fig = px.bar(
                        result_df,
                        x="Score (%)",
                        y="Class",
                        orientation="h",
                        text="Score (%)",
                        title="Classification Confidence",
                    )

                    fig.update_layout(
                        yaxis={"categoryorder": "total ascending"},
                        xaxis_title="Softmax Score (%)",
                        yaxis_title="",
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch",
                    )

                    output = {
                        "experiment": selected,
                        "checkpoint_epoch": checkpoint_epoch,
                        "image_size": list(image.size),
                        "predictions": predictions,
                        "ground_truth": true_label,
                    }

                    st.download_button(
                        "Download Prediction JSON",
                        json.dumps(
                            output,
                            ensure_ascii=False,
                            indent=2,
                        ),
                        file_name="imagenet_prediction.json",
                        mime="application/json",
                    )

                    st.caption(
                        "Softmax scores are model outputs and "
                        "are not necessarily calibrated probabilities."
                    )

                except Exception as e:
                    st.error(f"Inference failed: {e}")

    else:
        st.info(
            "Upload an image or select the built-in validation demo "
            "to start classification."
        )



# ==================================================
# Model Management
# ==================================================

elif page == "Model Management":
    st.header("Model Management")

    rows = []

    for name, cfg in EXPERIMENTS.items():
        path = ROOT / cfg["checkpoint"]
        exists = path.exists()

        rows.append({
            "Experiment": name,
            "Checkpoint": str(cfg["checkpoint"]),
            "Available": exists,
            "Size (MB)": (
                round(path.stat().st_size / 1024**2, 2)
                if exists else None
            ),
        })

    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Training Configuration")

    config_experiment = st.radio(
        "Select Experiment Configuration",
        list(EXPERIMENTS.keys()),
        horizontal=True,
    )

    cfg_path = ROOT / EXPERIMENTS[config_experiment]["config"]

    if cfg_path.exists():
        with cfg_path.open(encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        st.caption(f"Configuration: {cfg_path.relative_to(ROOT)}")
        st.json(cfg)
    else:
        st.warning(f"Configuration file not found: {cfg_path}")

    st.subheader("Class Mapping")

    if CLASS_PATH.exists():
        names = load_class_names()
        st.success(f"ImageNet classes: {len(names)}")

        class_id = st.number_input(
            "Search Class ID",
            min_value=0,
            max_value=999,
            value=91,
        )

        st.write(names[int(class_id)])
    else:
        st.error("Class mapping not found.")


st.sidebar.divider()
st.sidebar.caption("ImageNet Lab · ResNet-50 · ImageNet-1K")
st.sidebar.caption("16 × NVIDIA A100 80GB")
