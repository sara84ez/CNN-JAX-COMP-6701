#!/usr/bin/env python3
"""Assemble report figures from unchanged crops of saved FULL-run plots.

The compact main figure keeps the prespecified example and channel choices.
Appendix PDFs rearrange the original RGB panels with readable labels; source
PNGs, their titles, and their original color scales remain in the evidence.
No model inference, training, or recoloring is performed.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def long_runs(mask, minimum=100):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [(int(a), int(b)) for a, b in changes.reshape(-1, 2) if b - a >= minimum]


def panel_boxes(image):
    rgb = np.asarray(image.convert("RGB"))
    vertical = long_runs(np.any(rgb[:, 220, :] < 250, axis=-1))
    assert len(vertical) == 4, vertical
    y0, y1 = vertical[0]
    horizontal = long_runs(np.any(rgb[y0:y1, :, :] < 250, axis=(0, 2)))
    assert len(horizontal) == 7, horizontal
    return [[(x0, top, x1, bottom) for x0, x1 in horizontal] for top, bottom in vertical]


def filter_panel_boxes(image):
    rgb = np.asarray(image.convert("RGB"))
    colorful = rgb.max(axis=-1) - rgb.min(axis=-1) > 10
    vertical = long_runs(np.count_nonzero(colorful, axis=1) > image.width / 3)
    assert len(vertical) == 2, vertical
    y0, y1 = vertical[0]
    horizontal = long_runs(np.any(colorful[y0:y1, :], axis=0))
    assert len(horizontal) == 6, horizontal
    panel_columns = np.zeros(image.width, dtype=bool)
    for x0, x1 in horizontal:
        panel_columns[x0:x1] = True
    clean_vertical = []
    for top, bottom in vertical:
        # The source's next-row titles can overprint the last image pixel row.
        # Coolwarm image pixels are brighter than this dark-text threshold.
        dark_rows = np.flatnonzero(
            np.any(rgb[top:bottom, panel_columns, :].max(axis=-1) < 160, axis=1)
        )
        if len(dark_rows):
            assert dark_rows[0] >= bottom - top - 3, "Unexpected interior text in a filter panel"
            bottom = top + int(dark_rows[0])
        clean_vertical.append((top, bottom))
    return [[(x0, top, x1, bottom) for x0, x1 in horizontal]
            for top, bottom in clean_vertical]


def unchanged_crop(image, box):
    crop = np.asarray(image.crop(box))
    assert np.array_equal(
        crop, np.asarray(image)[box[1]:box[3], box[0]:box[2]]
    )
    return crop


def place_crop(fig, crop, x, y, size, width, height):
    ax = fig.add_axes([
        (x - size / 2) / width, y / height, size / width, size / height
    ])
    ax.imshow(crop, interpolation="none")
    ax.set_axis_off()


def save_appendix_figure(fig, out, stem, title):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for label in fig.texts:
        box = label.get_window_extent(renderer)
        assert (
            bounds.x0 - 1 <= box.x0 and box.x1 <= bounds.x1 + 1
            and bounds.y0 - 1 <= box.y0 and box.y1 <= bounds.y1 + 1
        ), (stem, label.get_text(), tuple(box.extents))
    fig.savefig(out / (stem + ".pdf"), metadata={
        "Title": title, "Creator": "make_full_feature_maps.py",
        "CreationDate": None,
    })
    fig.savefig(out / (stem + ".png"), dpi=400)


def make_appendix_features(image, boxes, out, dataset, name, sample_id):
    width, height = 5.5, 3.0
    size = 0.55
    centers = 1.175 + 0.65 * np.arange(7)
    row_bottoms = (2.075, 1.415, 0.755, 0.095)
    stages = (
        ("conv1_relu", "Conv1 + ReLU", (24, 24), 6),
        ("pool1", "Max pool 1", (12, 12), 6),
        ("conv2_relu", "Conv2 + ReLU", (8, 8), 16),
        ("pool2", "Max pool 2", (4, 4), 16),
    )
    title = f"{name} | validation index {sample_id} | seed 0"
    fig = plt.figure(figsize=(width, height), facecolor="white")
    records = []
    try:
        fig.text(
            0.5, 2.98 / height, title, ha="center", va="top",
            fontsize=9, color="#1B2938",
        )
        for x, label in zip(centers, ["Input"] + [f"ch. {c}" for c in range(6)]):
            fig.text(
                x / width, 2.73 / height, label, ha="center", va="center",
                fontsize=8, color="#1B2938",
            )
        for row, ((stage, label, shape, channel_count), y) in enumerate(zip(stages, row_bottoms)):
            fig.text(
                0.03 / width, (y + size / 2) / height,
                label + f"\n{shape[0]} x {shape[1]}",
                ha="left", va="center", fontsize=8, linespacing=1.15,
                color="#1B2938",
            )
            for col, x in enumerate(centers):
                box = boxes[row][col]
                crop = unchanged_crop(image, box)
                place_crop(fig, crop, x, y, size, width, height)
                records.append({
                    "stage": "input" if col == 0 else stage,
                    "row_stage": stage,
                    "channel_zero_based": None if col == 0 else col - 1,
                    "spatial_shape": (28, 28) if col == 0 else shape,
                    "source_row": row, "source_column": col,
                    "crop_box": box,
                    "crop_rgb_sha256": hashlib.sha256(crop.tobytes()).hexdigest(),
                    "source_layer_channels": 1 if col == 0 else channel_count,
                })
        stem = dataset + "_full_feature_maps"
        save_appendix_figure(fig, out, stem, title)
    finally:
        plt.close(fig)
    return {
        "files": [stem + ".pdf", stem + ".png"],
        "figure_width_inches": width, "figure_height_inches": height,
        "label_size_points": 8, "title_size_points": 9,
        "layout": "Four rows of seven panels: repeated input followed by channels 0 through 5.",
        "displayed_channels_note": "The original plots show all six conv1/pool1 channels and the first six of sixteen conv2/pool2 channels.",
        "prediction_labels": "True labels and predictions are not restated; the unmodified source PNG retains its original title.",
        "panels": records,
    }


def make_appendix_filters(path, out, dataset, name, selected_epoch):
    image = Image.open(path).convert("RGB")
    boxes = filter_panel_boxes(image)
    width, height = 5.5, 2.2
    size = 0.64
    centers = 1.12 + 0.77 * np.arange(6)
    row_bottoms = (1.12, 0.20)
    title = f"{name} | first-layer filters | seed 0"
    fig = plt.figure(figsize=(width, height), facecolor="white")
    records = []
    try:
        fig.text(
            0.5, 2.17 / height, title, ha="center", va="top",
            fontsize=9, color="#1B2938",
        )
        for channel, x in enumerate(centers):
            fig.text(
                x / width, 1.88 / height, f"ch. {channel}",
                ha="center", va="center", fontsize=8, color="#1B2938",
            )
        for row, (state, y) in enumerate(zip(("initial", "trained"), row_bottoms)):
            row_label = "Initial\n5 x 5" if state == "initial" else f"Trained\nEpoch {selected_epoch}"
            fig.text(
                0.04 / width, (y + size / 2) / height, row_label,
                ha="left", va="center", fontsize=8, linespacing=1.15,
                color="#1B2938",
            )
            for channel, x in enumerate(centers):
                box = boxes[row][channel]
                crop = unchanged_crop(image, box)
                place_crop(fig, crop, x, y, size, width, height)
                records.append({
                    "state": state, "channel_zero_based": channel,
                    "spatial_shape": (5, 5), "input_channel_zero_based": 0,
                    "source_row": row, "source_column": channel,
                    "crop_box": box,
                    "crop_rgb_sha256": hashlib.sha256(crop.tobytes()).hexdigest(),
                })
        fig.text(
            0.5, 0.075 / height,
            "Shared color scale for all initial and trained filters",
            ha="center", va="center", fontsize=8, color="#374151",
        )
        stem = dataset + "_full_filters"
        save_appendix_figure(fig, out, stem, title)
    finally:
        plt.close(fig)
    return {
        "files": [stem + ".pdf", stem + ".png"],
        "figure_width_inches": width, "figure_height_inches": height,
        "label_size_points": 8, "title_size_points": 9,
        "source_plot": path.name, "source_plot_sha256": digest(path),
        "layout": "Six initial filters above the same six channels at the validation-selected checkpoint.",
        "crop_boundary_detection": "Colored plot regions are identified by RGB channel range above 10 and row occupancy above one third of the source width. Any final border row contaminated by overprinted dark source-title text is excluded; the check permits at most three border rows, not interior cropping. Cropped RGB pixels and all 5-by-5 cell values are unchanged.",
        "scaling": "The saved plot uses coolwarm with one symmetric limit equal to the maximum absolute weight across all initial and trained first-layer filters for this dataset. RGB crops preserve that scale.",
        "panels": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=Path(__file__).resolve().parent / "evidence/full_run")
    args = parser.parse_args()
    source = args.source_run.resolve()
    root = Path(__file__).resolve().parent
    out = root / "figures"
    out.mkdir(exist_ok=True)
    cfg = json.loads((source / "config.json").read_text())
    env = json.loads((source / "environment.json").read_text())
    assert cfg["mode"] == "full" and cfg["val_n"] == 5000 and cfg["seeds"] == [0, 1, 2]
    assert len(list(source.glob("*/*_seed*/summary.json"))) == 36, "FULL training is not complete"
    choices = [("input", None, 0, 0, (28, 28)), ("conv1_relu", 3, 0, 4, (24, 24)),
               ("pool1", 3, 1, 4, (12, 12)), ("conv2_relu", 2, 2, 3, (8, 8)),
               ("pool2", 2, 3, 3, (4, 4))]
    headers = ["Input\n28 x 28", "Conv1 + ReLU\nch. 3, 24 x 24", "Max pool 1\nch. 3, 12 x 12",
               "Conv2 + ReLU\nch. 2, 8 x 8", "Max pool 2\nch. 2, 4 x 4"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2, "pdf.fonttype": 42, "ps.fonttype": 42})
    width, height = 5.5, 1.75
    fig = plt.figure(figsize=(width, height), facecolor="white")
    centers = np.array([1.40, 2.28, 3.16, 4.04, 4.92])
    panel_size = 0.60
    for x, title in zip(centers, headers):
        fig.text(x / width, 1.72 / height, title, ha="center", va="top", fontsize=8.0, linespacing=1.15, color="#1B2938")
    records = []
    for row, (dataset, name) in enumerate((("mnist", "MNIST"), ("fashion_mnist", "Fashion-MNIST"))):
        indices = json.loads((source / f"{dataset}_visualization_indices.json").read_text())
        assert len(indices) == 3
        sample_id = int(indices[0])
        path = source / f"{dataset}_feature_maps_{sample_id}.png"
        image = Image.open(path).convert("RGB")
        boxes = panel_boxes(image)
        checkpoint = source / dataset / "cnn_max_seed0/best_params.npz"
        summary = json.loads((checkpoint.parent / "summary.json").read_text())
        with np.load(source / f"{dataset}_split_indices.npz", allow_pickle=False) as ix:
            official_index = int(ix["validation"][sample_id])
        y = (0.86, 0.15)[row]
        fig.text(0.06 / width, (y + 0.36) / height, name, ha="left", va="center", fontsize=8.5, weight="bold", color="#1B2938")
        fig.text(0.06 / width, (y + 0.19) / height, f"Validation {sample_id}", ha="left", va="center", fontsize=7.7, color="#374151")
        panels = []
        for x, (stage, channel, source_row, source_col, shape) in zip(centers, choices):
            box = boxes[source_row][source_col]
            crop = np.asarray(image.crop(box))
            assert np.array_equal(crop, np.asarray(image)[box[1]:box[3], box[0]:box[2]])
            ax = fig.add_axes([(x - panel_size / 2) / width, y / height, panel_size / width, panel_size / height])
            ax.imshow(crop, interpolation="none")
            ax.set_axis_off()
            panels.append({"stage": stage, "channel_zero_based": channel, "spatial_shape": shape,
                           "source_row": source_row, "source_column": source_col, "crop_box": box,
                           "crop_rgb_sha256": hashlib.sha256(crop.tobytes()).hexdigest()})
        records.append({"dataset": dataset, "validation_position_zero_based": sample_id,
                        "selected_validation_positions": indices, "official_training_index_zero_based": official_index,
                        "training_seed": 0, "selected_epoch": summary["best_epoch"],
                        "checkpoint_sha256": digest(checkpoint), "source_plot": path.name,
                        "source_plot_sha256": digest(path), "panels": panels})
        records[-1]["appendix_feature_maps"] = make_appendix_features(
            image, boxes, out, dataset, name, sample_id
        )
        records[-1]["appendix_filters"] = make_appendix_filters(
            source / f"{dataset}_filters.png", out, dataset, name, summary["best_epoch"]
        )
    fig.savefig(out / "full_feature_stages.pdf", metadata={"Title": "Selected CNN feature maps from the FULL experiment"})
    fig.savefig(out / "full_feature_stages.png", dpi=400)
    plt.close(fig)
    provenance = {"configuration_id": env["config_id"], "run_started_utc": env["run_started_utc"],
                  "method": "Unchanged RGB crops of saved activation plots; no recoloring or activation recomputation.",
                  "example_selection": "First of three validation indices selected with NumPy seed 3162, without inspecting predictions.",
                  "channel_selection": "Fixed channels 3 for conv1/pool1 and 2 for conv2/pool2, selected before viewing FULL visualizations; illustrative rather than representative.",
                  "scaling": "Original scales are shared across channels within each image/layer, not across different images or layers.",
                  "appendix_method": "The same selected example is rearranged into four readable rows of input plus channels 0 through 5. Filter figures use all six initial and six trained first-layer panels. All panels are unchanged RGB crops; labels are redrawn at the final 5.5-inch page width.",
                  "source_preservation": "Original PNGs and their original titles remain unmodified in the source evidence directory.",
                  "records": records}
    (out / "full_feature_stages_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    ids = records[0]["selected_validation_positions"]
    assert all(r["selected_validation_positions"] == ids for r in records)
    (root / "generated/full_visualization.tex").write_text(
        f"\\newcommand{{\\FullVisualIndex}}{{{ids[0]}}}\n"
        + "\\newcommand{\\FullVisualIndices}{" + ", ".join(map(str, ids)) + "}\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
