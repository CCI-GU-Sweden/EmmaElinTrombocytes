"""Evaluate named AI and unnamed human rectangle ROIs without changing OMERO."""
import argparse
import csv
import math
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_THRESHOLD = 0.5
CLASS_COLORS = {"granule": (255, 255, 0), "cell": (0, 181, 255)}
OUTPUT_DIR = Path("evaluation")
METRIC_COLUMNS = ["tp", "fp", "fn", "tn", "precision", "recall", "f1_score", "tpr", "fpr", "fnr"]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def match_indices(truth, predictions):
    """Return indices of valid one-to-one matches, maximizing count then IoU."""
    if not truth or not predictions:
        return set(), set()
    overlaps = np.array([[iou(a, b) for b in predictions] for a in truth])
    valid = overlaps > IOU_THRESHOLD
    # A valid match must outweigh any possible change in the total IoU.
    scores = valid * (min(len(truth), len(predictions)) + 1 + overlaps)
    rows, cols = linear_sum_assignment(scores, maximize=True)
    pairs = [(int(row), int(col)) for row, col in zip(rows, cols) if valid[row, col]]
    return {row for row, _ in pairs}, {col for _, col in pairs}


def match_counts(truth, predictions):
    matched_truth, _ = match_indices(truth, predictions)
    tp = len(matched_truth)
    return tp, len(predictions) - tp, len(truth) - tp


def ignore_border_cell(box, image_width, image_height, mean, std, tolerance, border_width=10):
    """Identify unmatched cell boxes near a border with an unusual aspect ratio."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    near_border = (x1 <= border_width or y1 <= border_width or
                   x2 >= image_width - border_width or y2 >= image_height - border_width)
    aspect = max(width, height) / min(width, height)
    return near_border and not mean - tolerance * std <= aspect <= mean + tolerance * std


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(counts):
    tp, fp, fn = counts
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return [tp, fp, fn, None, precision, recall,
            ratio(2 * tp, 2 * tp + fp + fn), precision,
            ratio(fp, tp + fp), ratio(fn, tp + fn)]


def write_csv(path, results):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class", *METRIC_COLUMNS])
        for name in CLASS_COLORS:
            writer.writerow([name] + ["N/A" if value is None else value for value in metrics(results[name])])


def write_dataset_csv(path, results, mode, class_name):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset_id", *METRIC_COLUMNS])
        for dataset_id, result in results.items():
            values = metrics(result[mode]["counts"][class_name])
            writer.writerow([dataset_id] + ["N/A" if value is None else value for value in values])


def write_cases(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset_id", "image_id", "case", "class"])
        writer.writerows(rows)


def plot_matrices(path, results, vmax, title, names):
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5), squeeze=False)
    for ax, name in zip(axes[0], names):
        tp, fp, fn = results[name]
        matrix = np.ma.array([[tp, fn], [fp, 0]], mask=[[False, False], [False, True]])
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for row, col, value in [(0, 0, tp), (0, 1, fn), (1, 0, fp)]:
            ax.text(col, row, str(value), ha="center", va="center", color="white" if value > vmax / 2 else "black")
        ax.text(1, 1, "N/A", ha="center", va="center")
        ax.set(xticks=[0, 1], xticklabels=["Detected", "Missed"], yticks=[0, 1],
               yticklabels=["Object", "Background"], xlabel="Prediction", ylabel="Ground truth", title=name.capitalize())
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Count", shrink=0.8)
    fig.suptitle(title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def collect_dataset(getter, dataset_id, cell_ar_mean, cell_ar_std, cell_ar_tolerance):
    from omero.rtypes import unwrap
    import config

    if getter.conn.get_dataset(dataset_id) is None:
        raise ValueError(f"Dataset {dataset_id} is unavailable")
    outcomes = {
        mode: {"counts": {name: [0, 0, 0] for name in CLASS_COLORS},
               "missed": [], "hallucinated": [], "images": 0}
        for mode in ("all_images", "annotated_images")
    }
    colors = {color: name for name, color in CLASS_COLORS.items()}
    for image_id in getter.get_image_ids_from_dataset(dataset_id):
        image = getter.conn.get_image(image_id)
        if image is None:
            raise ValueError(f"Image {image_id} is unavailable")
        image_width, image_height = image.getSizeX(), image.getSizeY()
        boxes = defaultdict(lambda: {"truth": [], "prediction": []})
        has_ground_truth = False
        for roi in getter.get_rois_for_image(image_id):
            name = unwrap(roi.getName())
            if name and config.AI_ROI_NAME in name:
                category = "prediction"
            elif not name:
                category = "truth"
            else:
                continue
            shapes = roi.copyShapes()
            if category == "truth" and shapes:
                has_ground_truth = True
            for shape in shapes:
                color = unwrap(shape.getStrokeColor())
                # OMERO stores RGBA as a signed 32-bit integer. Alpha is not
                # part of the class, and can differ between human and AI ROIs.
                rgb = tuple((color >> shift) & 255 for shift in (24, 16, 8)) if color is not None else None
                class_name = colors.get(rgb)
                if class_name is None:
                    continue
                try:
                    x, y, width, height = (float(unwrap(getattr(shape, method)())) for method in ("getX", "getY", "getWidth", "getHeight"))
                except (AttributeError, TypeError, ValueError) as exc:
                    raise ValueError(f"Image {image_id}: {class_name} ROI contains a non-rectangular or invalid shape") from exc
                if not all(math.isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
                    raise ValueError(f"Image {image_id}: {class_name} ROI has invalid rectangle dimensions")
                boxes[class_name][category].append((x, y, x + width, y + height))
        modes = ["all_images"]
        if has_ground_truth:
            modes.append("annotated_images")
        for mode in modes:
            outcomes[mode]["images"] += 1
        cell_groups = boxes.get("cell", {"truth": [], "prediction": []})
        _, matched_cells = match_indices(cell_groups["truth"], cell_groups["prediction"])
        ignored_cells = [box for index, box in enumerate(cell_groups["prediction"])
                         if index not in matched_cells and ignore_border_cell(
                             box, image_width, image_height, cell_ar_mean, cell_ar_std, cell_ar_tolerance)]
        for class_name, groups in boxes.items():
            matched_truth, matched_predictions = match_indices(groups["truth"], groups["prediction"])
            for mode in modes:
                ignored = 0
                if mode == "annotated_images" and class_name == "cell":
                    ignored = len(ignored_cells)
                elif mode == "annotated_images" and class_name == "granule":
                    for index, (x1, y1, x2, y2) in enumerate(groups["prediction"]):
                        if index in matched_predictions:
                            continue
                        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
                        if any(cx1 <= center_x <= cx2 and cy1 <= center_y <= cy2
                               for cx1, cy1, cx2, cy2 in ignored_cells):
                            ignored += 1
                tp = len(matched_truth)
                fp = len(groups["prediction"]) - len(matched_predictions) - ignored
                fn = len(groups["truth"]) - tp
                values = (tp, fp, fn)
                outcome = outcomes[mode]
                outcome["counts"][class_name] = [a + b for a, b in zip(outcome["counts"][class_name], values)]
                outcome["missed"].extend([(dataset_id, image_id, "missed", class_name)] * fn)
                outcome["hallucinated"].extend([(dataset_id, image_id, "hallucinated", class_name)] * fp)
    for mode, outcome in outcomes.items():
        print(f"  {mode}: {outcome['images']} images")
        for class_name, (tp, fp, fn) in outcome["counts"].items():
            print(f"    {class_name}: {tp + fn} ground truth, {tp + fp} predictions, {tp} matches, {fp} false positives, {fn} false negatives")
    return outcomes


def main():
    from common import add_common_args, init, read_config_from_file
    from ccipy.omero.omero_getter_ctx import OmeroGetterCtx
    import logging
    from ccipy.utils.cci_logger import CCILogger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=int, help="Single OMERO dataset ID")
    add_common_args(parser)
    args = parser.parse_args()
    logger = logging.getLogger("omero_evaluation")
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    CCILogger._logger = logger
    ids = [args.dataset] if args.dataset is not None else []
    group, host = args.group, args.use_test_host
    model_dir = None
    trainsplit = None
    cell_ar_mean = cell_ar_std = cell_ar_tolerance = None
    if args.config_name:
        common, settings = read_config_from_file("evaluate", args.config_name)
        group = settings.get("omero_group", common.get("omero_group", group))
        host = settings.get("use_test_host", common.get("use_test_host", host))
        ids = settings.get("dataset_ids", [settings["dataset_id"]] if "dataset_id" in settings else ids)
        model_dir = settings.get("model_dir")
        trainsplit = settings.get("trainsplit")
        cell_ar_mean = settings.get("cell_AR_mean")
        cell_ar_std = settings.get("cell_AR_std")
        cell_ar_tolerance = settings.get("cell_AR_tolerance")
    if not isinstance(ids, list) or not ids or any(type(x) is not int or x <= 0 for x in ids) or len(set(ids)) != len(ids):
        parser.error("Provide a non-empty list of unique positive integer dataset IDs")
    if not group:
        parser.error("Provide an OMERO group via --group or the configuration")
    for label, value in (("cell_AR_mean", cell_ar_mean), ("cell_AR_std", cell_ar_std), ("cell_AR_tolerance", cell_ar_tolerance)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            parser.error(f"{label} must be a non-negative finite number in the evaluation configuration")
    if cell_ar_mean < 1:
        parser.error("cell_AR_mean must be at least 1 (larger dimension / smaller dimension)")
    print("Use test host:", host)
    print("Group:", group)
    print("Datasets:", ids)
    print("Model dir:", model_dir if model_dir is not None else "not specified")
    print(f"Annotated-image border cell filter: 10 original pixels; aspect ratio {cell_ar_mean} +/- {cell_ar_tolerance} * {cell_ar_std}; unmatched predictions only")
    confirm = input("\nIs this correct? (Press 'y' to confirm, any other key to exit): ").strip().lower()
    if confirm != "y":
        print("Exiting. Please check your input and try again.")
        return
    connection = init(args.token, group, use_test_host=host, init_log=False)
    results = {}
    try:
        with OmeroGetterCtx(connection) as getter:
            for dataset_id in ids:
                print(f"Evaluating dataset {dataset_id}")
                results[dataset_id] = collect_dataset(getter, dataset_id, cell_ar_mean, cell_ar_std, cell_ar_tolerance)
    finally:
        connection.close()
    modes = ("all_images", "annotated_images")
    totals = {mode: {name: [sum(results[dataset_id][mode]["counts"][name][i] for dataset_id in ids)
                           for i in range(3)] for name in CLASS_COLORS} for mode in modes}
    vmax = max(1, *(value for mode in modes for counts in totals[mode].values() for value in counts))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_trainsplit_{trainsplit}" if trainsplit is not None else ""
    run_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y-%m-%d_%H-%M-%S_"), suffix=suffix, dir=OUTPUT_DIR))
    dataset_info = "".join(f"{dataset_id}\n" for dataset_id in ids)
    if model_dir is not None:
        dataset_info += f"model_dir: {model_dir}\n"
    dataset_info += (f"annotated_images unmatched cell border filter: 10 original pixels; "
                     f"aspect ratio mean={cell_ar_mean}, std={cell_ar_std}, tolerance={cell_ar_tolerance}\n")
    (run_dir / "dataset_ids.txt").write_text(dataset_info)
    for mode in modes:
        output_dir = run_dir / mode
        output_dir.mkdir()
        for dataset_id, result in results.items():
            counts = result[mode]["counts"]
            for name in CLASS_COLORS:
                plot_matrices(output_dir / f"{dataset_id}_confusion_matrix_{name}.png", counts, vmax, f"Dataset {dataset_id}", [name])
        for name in CLASS_COLORS:
            write_dataset_csv(output_dir / f"results_{name}s_by_dataset.csv", results, mode, name)
        write_csv(output_dir / "results_cumulative.csv", totals[mode])
        for name in CLASS_COLORS:
            plot_matrices(output_dir / f"all_datasets_{name}.png", totals[mode], vmax, "All datasets", [name])
        for case in ("missed", "hallucinated"):
            write_cases(output_dir / f"{case}_cases.csv", [row for dataset_id in ids for row in results[dataset_id][mode][case]])
    print(f"Results saved in {run_dir}/")


if __name__ == "__main__":
    main()
