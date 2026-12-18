import argparse
import csv
import io
import json
import logging
import sys
import config
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import distutils.util
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.transform import resize
from PIL import Image
from omero.rtypes import unwrap
from evaluate_omero_dataset_detections import iou, IOU_THRESHOLD, CLASS_COLORS
from omero.gateway import FileAnnotationWrapper
from omero.model import FileAnnotationI
from omero.rtypes import rstring
from common import init, class_to_color, get_class_name_from_id, add_common_args, read_config_from_file
from common import crop_from_predicted_bbox, evaluate_granule
from ccipy.utils.cci_logger import CCILogger
from ccipy.utils.cci_colors import rgb_color
from ccipy.yolo_utils.cci_yolo_wrapper import CCIYoloWrapper
from ccipy.utils.roi_geometry import RoiRectangle
from ccipy.omero.omero_getter_ctx import OmeroGetterCtx
from ccipy.omero.geometry_to_roi import geometry_to_roi_shape
from image_quality import assess_quality, grid_mask, grid_aware_stretch, QC_VERSION


def prepare_image_and_qc(plane, thresholds, image_size):
    """Prepare inference image and evaluate QC using the same raw grid mask."""
    if plane.ndim != 2 or plane.shape != (4096, 4096) or image_size != 1024:
        raise ValueError("Image QC requires a 4096x4096 raw plane and 1024-pixel inference image")
    mask = grid_mask(plane, config.LOW_CUTOFF)
    stretched = grid_aware_stretch(plane, mask, config.LOW_CUTOFF, config.FRACTION_DARK_TO_USE_CUTOFF)
    scaled = resize(stretched, (image_size, image_size), anti_aliasing=True)
    pixels = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    valid = ~resize(mask, (image_size, image_size), order=0, preserve_range=True, anti_aliasing=False).astype(bool)
    _, reasons = assess_quality(pixels, valid, thresholds)
    return Image.fromarray(pixels).convert("RGB"), reasons


def ground_truth_boxes(getter, image_id):
    """Read recognized rectangle classes from unnamed human ROIs."""
    colors = {color: name for name, color in CLASS_COLORS.items()}
    truth = []
    for roi in getter.get_rois_for_image(image_id):
        if unwrap(roi.getName()):
            continue
        for shape in roi.copyShapes():
            color = unwrap(shape.getStrokeColor())
            rgb = tuple((color >> shift) & 255 for shift in (24, 16, 8)) if color is not None else None
            name = colors.get(rgb)
            if name is None:
                continue
            try:
                x, y, width, height = (float(unwrap(getattr(shape, method)())) for method in ("getX", "getY", "getWidth", "getHeight"))
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"Image {image_id}: {name} ROI contains a non-rectangular or invalid shape") from exc
            if not all(math.isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
                raise ValueError(f"Image {image_id}: {name} ROI has invalid rectangle dimensions")
            truth.append((name, (x, y, width, height)))
    return truth


def match_detections(truth, detections):
    """Return matched truth and prediction indices using the evaluator's rule."""
    matched_truth, matched_detections = set(), set()
    for class_name in CLASS_COLORS:
        truth_indices = [i for i, (name, _) in enumerate(truth) if name == class_name]
        detection_indices = [i for i, (name, _) in enumerate(detections) if name.lower() == class_name]
        if not truth_indices or not detection_indices:
            continue
        def xyxy(rect):
            x, y, width, height = rect
            return x, y, x + width, y + height
        overlaps = np.array([[iou(xyxy(truth[i][1]), xyxy(detections[j][1]))
                              for j in detection_indices] for i in truth_indices])
        valid = overlaps > IOU_THRESHOLD
        scores = valid * (min(len(truth_indices), len(detection_indices)) + 1 + overlaps)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        for row, col in zip(rows, cols):
            if valid[row, col]:
                matched_truth.add(truth_indices[row])
                matched_detections.add(detection_indices[col])
    return matched_truth, matched_detections


def classify_detections(truth, detections, rejected):
    """Match accepted detections first, then rejected detections to remaining truth."""
    if len(detections) != len(rejected):
        raise ValueError("Every detection must have a rejection status")
    accepted_indices = [i for i, is_rejected in enumerate(rejected) if not is_rejected]
    rejected_indices = [i for i, is_rejected in enumerate(rejected) if is_rejected]
    accepted_truth, accepted_matches = match_detections(truth, [detections[i] for i in accepted_indices])
    remaining_truth_indices = [i for i in range(len(truth)) if i not in accepted_truth]
    _, rejected_matches = match_detections(
        [truth[i] for i in remaining_truth_indices], [detections[i] for i in rejected_indices]
    )
    outcomes = ["FP"] * len(detections)
    for i in accepted_matches:
        outcomes[accepted_indices[i]] = "TP"
    for i in rejected_matches:
        outcomes[rejected_indices[i]] = "FN"
    return outcomes, accepted_truth


def attach_result_csv(connection, dataset_id, csv_text, run_timestamp, case, trainsplit=None):
    """Attach one of this run's per-dataset result CSVs."""
    gateway = connection.get_omero_connection()
    dataset = connection.get_dataset(dataset_id)
    if dataset is None:
        raise ValueError(f"Dataset {dataset_id} is unavailable; CSV was not attached")
    split_part = f"_{trainsplit}" if trainsplit is not None else ""
    name = f"{dataset_id}{split_part}_{case}_{run_timestamp}.csv"
    data = csv_text.encode("utf-8")
    with io.BytesIO(data) as source:
        original = gateway.createOriginalFileFromFileObj(source, "/", name, len(data), mimetype="text/csv")
    annotation = FileAnnotationI()
    annotation.setFile(original._obj)
    annotation.setDescription(rstring(f"{case} for dataset {dataset_id}"))
    saved = connection.get_update_service().saveAndReturnObject(annotation)
    dataset.linkAnnotation(FileAnnotationWrapper(gateway, saved))
    CCILogger.info(f"Attached CSV {name} to dataset {dataset_id}.")

def rectangles_intersect(rect1, rect2):
    """Check if two RoiRectangle objects overlap (any intersection counts as within)."""
    return not (rect1.x + rect1.width < rect2.x or
                rect2.x + rect2.width < rect1.x or
                rect1.y + rect1.height < rect2.y or
                rect2.y + rect2.height < rect1.y)

def configure_console_logger(token):
    class RedactToken(logging.Filter):
        def filter(self, record):
            record.msg = record.getMessage().replace(token, "[REDACTED]") if token else record.getMessage()
            record.args = ()
            return True

    logger = logging.getLogger("omero_inference")
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(RedactToken())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    CCILogger._logger = logger


def attach_csv_to_dataset(connection, dataset_id, csv_text, prefix="annotations", trainsplit=None):
    """Upload a CSV directly from memory as a new dataset file annotation."""
    gateway = connection.get_omero_connection()
    dataset = connection.get_dataset(dataset_id)
    if dataset is None:
        raise ValueError(f"Dataset {dataset_id} is unavailable; CSV was not attached")
    name = f"{prefix}_{datetime.now():%Y-%m-%d_%H-%M-%S}_{uuid4().hex[:8]}.csv"
    if trainsplit is not None:
        name = f"trainsplit_{trainsplit}_{name}"
    name = f"{dataset_id}_{name}"
    data = csv_text.encode("utf-8")
    with io.BytesIO(data) as source:
        original = gateway.createOriginalFileFromFileObj(
            source, "/", name, len(data), mimetype="text/csv"
        )
    annotation = FileAnnotationI()
    annotation.setFile(original._obj)
    annotation.setDescription(rstring(f"Annotations for dataset {dataset_id}"))
    saved = connection.get_update_service().saveAndReturnObject(annotation)
    dataset.linkAnnotation(FileAnnotationWrapper(gateway, saved))
    CCILogger.info(f"Attached CSV {name} to dataset {dataset_id}.")


def remove_ai_rois(connection, image_id):
    """Delete ROIs whose names contain 'from AI'; preserve unnamed ROIs."""
    gateway = connection.get_omero_connection()
    result = gateway.getRoiService().findByImage(image_id, None)
    roi_ids = []
    for roi in result.rois:
        name = roi.getName()
        if name is not None and name.getValue() is not None and "from AI" in name.getValue():
            roi_ids.append(roi.getId().getValue())
    if roi_ids:
        gateway.deleteObjects("Roi", roi_ids, wait=True)
        CCILogger.info(f"Deleted {len(roi_ids)} ROIs containing 'from AI' in their name from image {image_id}.")


def pixel_size_nm(image):
    """Read per-image pixel sizes, rejecting units or anisotropy we cannot evaluate."""
    pixels = image.getPrimaryPixels()._obj
    sizes = []
    for length in (pixels.getPhysicalSizeX(), pixels.getPhysicalSizeY()):
        if length is None:
            raise ValueError("Granule quality checks require physical pixel sizes")
        unit = str(length.getUnit()).lower().split(".")[-1]
        factors = {"nanometer": 1, "nm": 1, "micrometer": 1000, "µm": 1000, "um": 1000}
        if unit not in factors:
            raise ValueError(f"Unsupported pixel size unit: {unit}")
        value = float(length.getValue()) * factors[unit]
        if value <= 0:
            raise ValueError("Pixel size must be positive")
        sizes.append(value)
    if abs(sizes[0] - sizes[1]) > max(sizes) * 1e-6:
        raise ValueError("Granule quality checks require equal X and Y pixel sizes")
    return sizes[0]


def main():
    parser = argparse.ArgumentParser(description="Process a list of numbers and a connection token.")

    # Add arguments
    parser.add_argument(
        "--dataset",
        type=int,
        required=False,
        help="ID of the OMERO dataset to annotate"
    )

    parser.add_argument(
        "--model_dir",
        type=str,
        required=False,
        help="Relative path to model directory"
    )

    parser.add_argument(
        "--filter_border",
        type=distutils.util.strtobool,
        required=False,
        default=False,
        help="Filter boxes at the border of the image"
    )

    parser.add_argument(
        "--border_width",
        type=int,
        required=False,
        default=0,
        help="Boxes closer to the border than this value (in pixels) will be filtered if --filter_border is set"
    )

    parser.add_argument(
        "--confidence_threshold",
        type=float,
        required=False,
        default=0.0,
        help="Set confidence threshold for predictions. Dont include boxes with confidence below this threshold."
    )

    add_common_args(parser)

    # Parse arguments
    args = parser.parse_args()

    configure_console_logger(args.token)

    if args.token is None:
        CCILogger.error("Token is required. Please provide a token using the --token argument.")
        exit(1)

    dataset_ids = [args.dataset] if args.dataset is not None else []
    token = args.token
    model_dir = ""
    if args.model_dir is not None:
        model_dir = Path(args.model_dir)
    filter_border = args.filter_border
    border_width = args.border_width
    group = args.group if args.group else None
    use_test_host = args.use_test_host
    confidence_threshold = args.confidence_threshold
    min_granule_diameter = None
    max_granule_diameter = None
    remove_rois = False
    qc_thresholds_path = None
    trainsplit = None

    if args.config_name is not None:
        config_from_file = read_config_from_file("annotate", args.config_name)
        if config_from_file is not None:
            common_config, config_from_file = config_from_file

            #first read common config, then overwrite with specific config values if they exist
            group = common_config.get("omero_group", None)
            use_test_host = common_config.get("use_test_host", use_test_host)

            #read specific config values
            if "dataset_ids" in config_from_file:
                dataset_ids = config_from_file["dataset_ids"]
            elif "dataset_id" in config_from_file:
                dataset_ids = [config_from_file["dataset_id"]]
            model_dir = Path(config_from_file.get("model_dir", model_dir))
            filter_border = config_from_file.get("filter_border", filter_border)
            remove_rois = config_from_file.get("remove_rois", False)
            trainsplit = config_from_file.get("trainsplit")
            border_width = config_from_file.get("border_width", border_width)
            confidence_threshold = config_from_file.get("confidence_threshold", confidence_threshold)
            min_granule_diameter = config_from_file.get("min_granule_diameter")
            max_granule_diameter = config_from_file.get("max_granule_diameter")
            qc_thresholds_path = config_from_file.get("qc_thresholds", config_from_file.get("thresholds"))

            #overrides for common config with specific config values if they exist
            group = config_from_file.get("omero_group", group)
            use_test_host = config_from_file.get("use_test_host", use_test_host)
        else:
            CCILogger.warning(f"Could not read config {args.config_name} from file config file.")
            exit(1)

    if not isinstance(remove_rois, bool):
        raise ValueError("remove_rois must be true or false")
    if not isinstance(dataset_ids, list) or not dataset_ids or any(type(dataset_id) is not int or dataset_id <= 0 for dataset_id in dataset_ids):
        raise ValueError("Provide a non-empty list of positive integer dataset IDs")
    if len(set(dataset_ids)) != len(dataset_ids):
        raise ValueError("Dataset IDs must not contain duplicates")

    if group is None:
        CCILogger.error("Group is required. Please provide a group using the --group argument or in the config file.")
        exit(1)

    if (min_granule_diameter is None) != (max_granule_diameter is None):
        raise ValueError("Both granule diameter limits must be provided in nanometers")
    quality_enabled = min_granule_diameter is not None
    if quality_enabled and not (0 <= min_granule_diameter <= max_granule_diameter):
        raise ValueError("Invalid granule diameter range")

    if not qc_thresholds_path:
        raise ValueError("Set qc_thresholds or thresholds in the annotation config to a QC calibration")
    qc_config = json.loads(Path(qc_thresholds_path).read_text(encoding="utf-8"))
    if qc_config.get("version") not in (1, QC_VERSION) or qc_config.get("image_size") != config.YOLO_IMAGE_SIZE or config.YOLO_IMAGE_SIZE != 1024:
        raise ValueError("QC calibration must be version 1 or 2 and match the 1024-pixel inference image")
    if qc_config.get("version") == 1:
        CCILogger.warning("Using version 1 QC thresholds with the current masked QC measurements; flags may differ from the original calibration method.")
    qc_thresholds = qc_config["thresholds"]
    if any(key not in qc_thresholds or not isinstance(qc_thresholds[key], (int, float)) or not math.isfinite(qc_thresholds[key]) for key in ("contrast", "sharpness", "noise")):
        raise ValueError("QC calibration must contain finite contrast, sharpness and noise thresholds")

    print("Use test host:", use_test_host)
    print("Group:", group)

    print("Datasets:", dataset_ids)

    roi_name = f"from AI {trainsplit}" if trainsplit is not None else config.AI_ROI_NAME
    print("Delete existing ROIs containing 'from AI' in their name on eligible images:", remove_rois)
    print("Unnamed ROIs and names without 'from AI' will be preserved.")
    print("ROI name:", roi_name)
    print("ROI description:", config.AI_ROI_DESCRIPTION)


    print("Model dir:", model_dir)
    print("Filter border boxes:", filter_border)
    print("Border width:", border_width)
    print("Confidence threshold:", confidence_threshold)
    print("Image QC calibration:", qc_thresholds_path or "disabled")
    print(f"Evaluation: per-class one-to-one matching, IoU > {IOU_THRESHOLD}; images without unnamed ground truth are included.")

    # Ask for confirmation
    confirm = input("\nIs this correct? (Press 'y' to confirm, any other key to exit): ").strip().lower()
    if confirm != 'y':
        print("Exiting. Please check your input and try again.")
        return

    session_token = token
    connection = init(session_token, group, use_test_host=use_test_host, init_log=False)
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    try:
        my_img_size = config.YOLO_IMAGE_SIZE

        yolo_wrapper = CCIYoloWrapper()
        yolo_wrapper.load_model(weights_path=model_dir)

        for dataset_id in dataset_ids:
            CCILogger.info(f"Processing dataset {dataset_id}.")
            csv_buffer = io.StringIO(newline="")
            csv_writer = csv.writer(csv_buffer)
            detection_header = ["dataset", "image name", "image id", "pixel size nm", "class name", "class id", "color", "conf", "TP/FP/FN", "x topleft pixels", "y topleft pixels", "width pixels", "height pixels", "object diameter nm", "object validity", "rejection reason"]
            csv_writer.writerow(detection_header)
            fp_buffer = io.StringIO(newline="")
            fp_writer = csv.writer(fp_buffer)
            fp_writer.writerow(detection_header)
            fn_buffer = io.StringIO(newline="")
            fn_writer = csv.writer(fn_buffer)
            fn_writer.writerow(["dataset", "image name", "image id", "class name", "x topleft pixels", "y topleft pixels", "width pixels", "height pixels"])
            row_count = 0
            qc_buffer = io.StringIO(newline="")
            qc_writer = csv.writer(qc_buffer)
            qc_writer.writerow(["dataset", "image id", "qc result", "reason"])

            with OmeroGetterCtx(connection) as getter:

                for img_id in getter.get_image_ids_from_dataset(dataset_id):

                    img = getter.conn.get_image(img_id)
                    img_name = img.getName()
                    if not (img_name.endswith("ome.tif") or img_name.endswith("ome.tiff")):
                        CCILogger.info(f"Skipping image {img_id}: not an OME-TIF or OME-TIFF.")
                        qc_writer.writerow([dataset_id, img_id, "SKIPPED", "not an OME-TIFF"])
                        continue

                    if (img.getSizeX(), img.getSizeY()) != (4096, 4096) or (img.getSizeZ(), img.getSizeC(), img.getSizeT()) != (1, 1, 1):
                        CCILogger.warning(f"Skipping image {img_id}: inference requires a 4096x4096 single-plane grayscale image.")
                        qc_writer.writerow([dataset_id, img_id, "SKIPPED", "inference requires a 4096x4096 single-plane grayscale image"])
                        continue

                    img_arr = img.getPrimaryPixels().getPlane(theZ=0, theC=0, theT=0)
                    inference_image, reasons = prepare_image_and_qc(img_arr, qc_thresholds, my_img_size)
                    qc_writer.writerow([dataset_id, img_id, "FLAGGED" if reasons else "PASS", ";".join(reasons)])
                    if reasons:
                        CCILogger.warning(f"QC_FLAG image {img_id}: {', '.join(reasons)}")
                    if remove_rois:
                        remove_ai_rois(connection, img_id)
                    truth = ground_truth_boxes(getter, img_id)
                    img_width, img_height = img.getSizeX(), img.getSizeY()
                    pred = yolo_wrapper.predict(img=inference_image)
                    if not pred or len(pred) == 0:
                        CCILogger.warning(f"No prediction returned for image {img_id}")
                        for class_name, bbox in truth:
                            fn_writer.writerow([dataset_id, img_name, img_id, class_name, *bbox])
                        del pred, inference_image, img_arr
                        continue

                    CCILogger.info(f"Processing predictions for image {img_id}")
                    boxes = pred[0].boxes
                    px_size = pixel_size_nm(img) if quality_enabled else None

                    # First pass: collect all cell rectangles
                    cell_rects = []
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        if cls_id == 0:  # Cell class
                            conf = float(box.conf[0])
                            if conf < confidence_threshold:
                                continue
                            xyxyn = box.xyxyn[0].tolist()
                            rect = RoiRectangle.from_normalized_xyxy(xyxyn[0], xyxyn[1], xyxyn[2], xyxyn[3], img_width, img_height, None, "Cell")
                            if not (filter_border and (rect.x <= border_width or rect.y <= border_width or rect.x + rect.width >= img_width - border_width or rect.y + rect.height >= img_height - border_width)):
                                cell_rects.append(rect)

                    # Second pass: process all boxes
                    shapes = []
                    rows = []
                    detections = []
                    rejected_detections = []
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        if conf < confidence_threshold:
                            CCILogger.warning(f"Skipping box with confidence {conf:.4f} below threshold {confidence_threshold}")
                            continue
                        xyxyn = box.xyxyn[0].tolist()  # [x1, y1, w, h] normalized
                        class_name = get_class_name_from_id(cls_id)
                        r,g,b = class_to_color(cls_id)
                        color = rgb_color(r, g, b)
                        rect = RoiRectangle.from_normalized_xyxy(xyxyn[0], xyxyn[1], xyxyn[2], xyxyn[3], img_width, img_height, color, class_name + f" ({conf:.2f})")

                        #filter this rect if it is at the border of the image
                        if filter_border and (rect.x <= border_width or rect.y <= border_width or rect.x + rect.width >= img_width - border_width or rect.y + rect.height >= img_height - border_width):
                            CCILogger.warning(f"Skipping box at image border: {rect.x}, {rect.y}, {rect.width}, {rect.height}")
                            continue

                        # Filter granules: keep only if they overlap with at least one cell
                        if cls_id in [1, 2, 3]:  # Granule classes
                            if not cell_rects:
                                CCILogger.warning(f"Skipping granule (class {cls_id}) because no cells were detected in image")
                                continue
                            if not any(rectangles_intersect(rect, cell_rect) for cell_rect in cell_rects):
                                CCILogger.info(f"Skipping granule (class {cls_id}) because it is not within any cell")
                                continue

                        object_diameter, quality_check, rejection_reason = None, None, "N.A."
                        if quality_enabled and class_name == "Cell":
                            object_diameter = 0.5 * (rect.width + rect.height) * px_size
                            quality_check = True
                        elif quality_enabled and class_name == "Granule":
                            crop = crop_from_predicted_bbox(img_arr, rect)
                            result = evaluate_granule(crop, pixel_size_nm=px_size, diameter_range=(min_granule_diameter, max_granule_diameter))
                            del crop
                            if result is None:
                                quality_check, rejection_reason = False, "No object found"
                            else:
                                _, object_diameter, quality_check, rejection_reason = result

                        roi_shape = geometry_to_roi_shape(rect)
                        if quality_check is False:
                            roi_shape.setTextValue(rstring(class_name + f" ({conf:.2f}) - REJECTED"))
                        shapes.append(roi_shape)
                        rows.append([dataset_id, img_name, img_id, px_size, class_name, cls_id, color, conf, rect.x, rect.y, rect.width, rect.height, object_diameter, quality_check, rejection_reason])
                        detections.append((class_name, (rect.x, rect.y, rect.width, rect.height)))
                        rejected_detections.append(quality_check is False)
                        CCILogger.info(f"Class ID: {cls_id}, Confidence: {conf:.4f}, Box: {xyxyn}, Color: ({r}, {g}, {b})")

                    if shapes:
                        getter.set_rois_on_image(img_id, shapes, roi_name, config.AI_ROI_DESCRIPTION)
                    outcomes, matched_truth = classify_detections(truth, detections, rejected_detections)
                    for row, outcome in zip(rows, outcomes):
                        result_row = row[:8] + [outcome] + row[8:]
                        csv_writer.writerow(result_row)
                        if outcome == "FP":
                            fp_writer.writerow(result_row)
                    for index, (class_name, bbox) in enumerate(truth):
                        if index not in matched_truth:
                            fn_writer.writerow([dataset_id, img_name, img_id, class_name, *bbox])
                    row_count += len(rows)
                    del pred, boxes, inference_image, img_arr, shapes

            attach_result_csv(connection, dataset_id, csv_buffer.getvalue(), run_timestamp, "results", trainsplit)
            attach_result_csv(connection, dataset_id, fp_buffer.getvalue(), run_timestamp, "false_positives", trainsplit)
            attach_result_csv(connection, dataset_id, fn_buffer.getvalue(), run_timestamp, "false_negatives", trainsplit)
            csv_buffer.close()
            fp_buffer.close()
            fn_buffer.close()
            attach_result_csv(connection, dataset_id, qc_buffer.getvalue(), run_timestamp, "image_qc", trainsplit)
            qc_buffer.close()
        CCILogger.info("Done.")
    finally:
        connection.close()

if __name__ == "__main__":
    main()
