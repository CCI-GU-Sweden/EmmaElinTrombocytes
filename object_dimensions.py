"""Summarize dimensions of manually annotated OMERO rectangles.

Set OMERO_TOKEN and DATASET_IDS below, then run: python object_dimensions.py
Dimensions are measured in original image pixels. Results are saved in the
script's dimension_stats folder. Requires OMERO/CCIPy and matplotlib.
"""

OMERO_TOKEN = "affc8f0f-a51b-4818-a7d8-d94c0f6ef06c"
DATASET_IDS = [10755, 1803, 8005, 3204, 9203, 1214, 1226, 1305, 1551, 1952, 2202, 3751, 1354]  # Example: [1159, 1214]
OMERO_GROUP = "Emma-Josefsson-Lab"
OMERO_HOST = "omero-cci-cli.gu.se"
OMERO_PORT = "4064"

import logging
import math
from pathlib import Path
from statistics import mean, pstdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omero.rtypes import unwrap
from ccipy.omero.cci_omero_connection import OmeroConnection
from ccipy.omero.omero_getter_ctx import OmeroGetterCtx
from ccipy.utils.cci_logger import CCILogger

CLASS_COLORS = {(0, 181, 255): "cell", (255, 255, 0): "granule"}
OUTPUT_DIR = Path(__file__).resolve().parent / "dimension_stats"


def collect_dimensions(rois, image_id, dimensions):
    """Collect width and height from unnamed ROIs with matching stroke colors."""
    for roi in rois:
        if unwrap(roi.getName()):
            continue
        for shape in roi.copyShapes():
            color = unwrap(shape.getStrokeColor())
            rgb = tuple((color >> shift) & 255 for shift in (24, 16, 8)) if color is not None else None
            name = CLASS_COLORS.get(rgb)
            if name is None:
                continue
            try:
                width = float(unwrap(shape.getWidth()))
                height = float(unwrap(shape.getHeight()))
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"Image {image_id}: {name} shape is not a valid rectangle") from exc
            if not all(math.isfinite(value) and value > 0 for value in (width, height)):
                raise ValueError(f"Image {image_id}: invalid {name} rectangle dimensions")
            dimensions[name].append((width, height))


def save_results(dimensions):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["Object dimensions in original image pixels", "Standard deviation: population", "Datasets: " + ", ".join(map(str, DATASET_IDS)), ""]
    for name, pairs in dimensions.items():
        lines.extend([f"{name.capitalize()} (n = {len(pairs)})"])
        if not pairs:
            lines.append("No matching annotations found.")
        values = {
            "Width": [width for width, _ in pairs],
            "Height": [height for _, height in pairs],
            "Mean of width and height": [(width + height) / 2 for width, height in pairs],
        }
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        for ax, (label, data) in zip(axes, values.items()):
            if data:
                lines.append(f"  {label}: average = {mean(data):.3f}, std = {pstdev(data):.3f}")
                if label == "Mean of width and height":
                    # Preserve the evaluation script's use of the rounded reference values.
                    average = float(f"{mean(data):.3f}")
                    std = float(f"{pstdev(data):.3f}")
                    for multiplier in (1, 2, 3):
                        lower, upper = average - multiplier * std, average + multiplier * std
                        count = sum(value < lower or value > upper for value in data)
                        lines.append(f"    Outside mean +/- {multiplier} std [{lower:.3f}, {upper:.3f}]: {count}")
            ax.hist(data, bins="auto", edgecolor="black")
            ax.set_title(label)
            ax.set_xlabel("Pixels")
            ax.set_ylabel("Number of objects")
        if pairs:
            ratios = [max(width, height) / min(width, height) for width, height in pairs]
            ratio_mean, ratio_std = mean(ratios), pstdev(ratios)
            lines.append(f"  Aspect ratio (larger / smaller dimension): average = {ratio_mean:.3f}, std = {ratio_std:.3f}")
            for multiplier in (1, 2, 3):
                lower, upper = ratio_mean - multiplier * ratio_std, ratio_mean + multiplier * ratio_std
                count = sum(value < lower or value > upper for value in ratios)
                lines.append(f"    Outside mean +/- {multiplier} std [{lower:.3f}, {upper:.3f}]: {count}")
        fig.suptitle(f"{name.capitalize()} dimensions (n = {len(pairs)})")
        fig.savefig(OUTPUT_DIR / f"{name}_dimensions.png", dpi=150)
        plt.close(fig)
        lines.append("")
    (OUTPUT_DIR / "dimension_stats.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    if not OMERO_TOKEN or not OMERO_GROUP or not DATASET_IDS:
        raise ValueError("Set OMERO_TOKEN, OMERO_GROUP and DATASET_IDS at the top of the script")
    if any(type(dataset_id) is not int or dataset_id <= 0 for dataset_id in DATASET_IDS) or len(set(DATASET_IDS)) != len(DATASET_IDS):
        raise ValueError("DATASET_IDS must contain unique positive integers")
    logger = logging.getLogger("object_dimensions")
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    CCILogger._logger = logger
    dimensions = {"cell": [], "granule": []}
    seen_images = set()
    connection = OmeroConnection(OMERO_HOST, OMERO_PORT, OMERO_TOKEN)
    try:
        connection.set_group_name_for_session(OMERO_GROUP)
        with OmeroGetterCtx(connection) as getter:
            for dataset_id in DATASET_IDS:
                if connection.get_dataset(dataset_id) is None:
                    raise ValueError(f"Dataset {dataset_id} is unavailable")
                for image_id in getter.get_image_ids_from_dataset(dataset_id):
                    if image_id in seen_images:
                        continue
                    seen_images.add(image_id)
                    collect_dimensions(getter.get_rois_for_image(image_id), image_id, dimensions)
                print(f"Processed dataset {dataset_id}")
    finally:
        connection.close()
    save_results(dimensions)
    print(f"Results saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
