"""Experimental TEM image QC on the 1024-pixel, contrast-stretched images.

Calibrate: python image_quality.py calibrate training_data qc_thresholds.json
Report:    python image_quality.py report qc_data qc_thresholds.json qc_report.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.transform import resize

METRICS = ("contrast", "sharpness", "noise")
QC_VERSION = 2


def _raw_cutoff(plane, cutoff):
    return 12 if plane.dtype == np.uint8 and cutoff == 1000 else cutoff


def grid_mask(plane, cutoff=1000):
    """Find raw, below-cutoff pixels connected to an image edge.

    This fixed acquisition-unit cutoff is a heuristic, not a grid segmentation model.
    """
    if plane.ndim != 2:
        raise ValueError("Grid masking requires a grayscale image")
    cutoff = _raw_cutoff(plane, cutoff)
    labels, _ = ndimage.label(plane < cutoff)
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    border = border[border != 0]
    return np.isin(labels, border) if len(border) else np.zeros(plane.shape, dtype=bool)


def grid_aware_stretch(plane, mask, cutoff=1000, dark_fraction=0.1):
    """Stretch using only unmasked pixels; grid never enters the histogram."""
    if plane.shape != mask.shape or plane.ndim != 2:
        raise ValueError("Grid mask must match the grayscale image")
    cutoff = _raw_cutoff(plane, cutoff)
    pixels = plane[~mask]
    if not pixels.size:
        return np.zeros(plane.shape, dtype=np.float32)
    if np.count_nonzero(pixels < cutoff) / pixels.size > dark_fraction:
        pixels = pixels[pixels > cutoff]
    if not pixels.size:
        return np.zeros(plane.shape, dtype=np.float32)
    lo, hi = np.percentile(pixels, (1, 99))
    if hi <= lo:
        return np.zeros(plane.shape, dtype=np.float32)
    stretched = (plane.astype(np.float32) - lo) / (hi - lo)
    stretched[mask] = 0
    return stretched


def measure_quality(image, mask):
    """Measure signal away from the raw-image grid mask and padding."""
    array = np.asarray(image.convert("L") if isinstance(image, Image.Image) else image)
    if array.ndim != 2 or array.shape != (1024, 1024):
        raise ValueError("QC requires a 1024x1024 grayscale image")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != array.shape:
        raise ValueError("QC requires a matching 1024x1024 grid mask")
    # Measure at a fixed scale to make whole-dataset calibration practical.
    valid = image[mask].ravel()
    fraction = float(len(valid))/float(len(image.ravel()))
    if fraction < 0.5:
        return {"valid_fraction": fraction, **{key: None for key in METRICS}}
    values = array.astype(np.float32)
    pixels = values[valid]
    contrast = float(np.percentile(pixels, 95) - np.percentile(pixels, 5))
    laplace = ndimage.laplace(values)
    sharpness = float(np.sqrt(np.mean(laplace[valid] ** 2)))
    residual = values - ndimage.median_filter(values, size=3)
    noise = float(np.median(np.abs(residual[valid])))
    return {"valid_fraction": fraction, "contrast": contrast, "sharpness": sharpness, "noise": noise}


def assess_quality(image, mask, thresholds):
    metrics = measure_quality(image, mask)
    reasons = []
    if metrics["contrast"] is None:
        reasons.append("insufficient_valid_area")
    else:
        for key in ("contrast", "sharpness"):
            if metrics[key] < thresholds[key]:
                reasons.append("low_" + key)
        if metrics["noise"] > thresholds["noise"]:
            reasons.append("high_noise")
    return metrics, reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    calibration = sub.add_parser("calibrate")
    calibration.add_argument("images", type=Path)
    calibration.add_argument("output", type=Path)
    report = sub.add_parser("report")
    report.add_argument("images", type=Path)
    report.add_argument("thresholds", type=Path)
    report.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.images.glob("*.png"))
    if not paths:
        parser.error("No PNG images found")
    missing = [p for p in paths if not (args.images / "grid_masks" / p.name).is_file()]
    if missing:
        parser.error(f"{len(missing)} images lack a raw grid mask (first: {missing[0]}). Re-download them with the current downloader into a new directory.")
    if args.command == "calibrate":
        data = []
        for path in paths:
            with Image.open(path) as image:
                with Image.open(args.images / "grid_masks" / path.name) as mask:
                    result = measure_quality(image, np.asarray(mask) != 0)
            if result["contrast"] is not None:
                data.append(result)
        if not data:
            parser.error("No images had sufficient valid area")
        thresholds = {key: float(np.percentile([row[key] for row in data], 99 if key == "noise" else 1)) for key in METRICS}
        payload = {"version": QC_VERSION, "image_size": 1024, "training_images": len(data), "percentile": 1, "thresholds": thresholds}
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Calibrated on {len(data)} images: {thresholds}")
    else:
        payload = json.loads(args.thresholds.read_text(encoding="utf-8"))
        if payload.get("version") != QC_VERSION or payload.get("image_size") != 1024:
            raise ValueError("Unsupported QC calibration")
        with args.output.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["image", "QC_FLAG", "reasons", "valid_fraction", *METRICS])
            for path in paths:
                with Image.open(path) as image:
                    with Image.open(args.images / "grid_masks" / path.name) as mask:
                        metrics, reasons = assess_quality(image, np.asarray(mask) != 0, payload["thresholds"])
                writer.writerow([path.stem, bool(reasons), ";".join(reasons), metrics["valid_fraction"], *(metrics[key] for key in METRICS)])
        print(f"Wrote {len(paths)} image results to {args.output}")


if __name__ == "__main__":
    main()
