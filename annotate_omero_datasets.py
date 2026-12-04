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
from omero.gateway import FileAnnotationWrapper
from omero.model import FileAnnotationI
from omero.rtypes import rstring
from common import init, load_inference_image_in_memory, class_to_color, get_class_name_from_id, add_common_args, read_config_from_file
from common import crop_from_predicted_bbox, evaluate_granule
from ccipy.utils.cci_logger import CCILogger
from ccipy.utils.cci_colors import rgb_color
from ccipy.yolo_utils.cci_yolo_wrapper import CCIYoloWrapper
from ccipy.utils.roi_geometry import RoiRectangle
from ccipy.omero.omero_getter_ctx import OmeroGetterCtx
from ccipy.omero.geometry_to_roi import geometry_to_roi_shape
from image_quality import assess_quality, QC_VERSION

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
            qc_thresholds_path = config_from_file.get("qc_thresholds")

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

    qc_thresholds = None
    if qc_thresholds_path:
        qc_config = json.loads(Path(qc_thresholds_path).read_text(encoding="utf-8"))
        if qc_config.get("version") != QC_VERSION or qc_config.get("image_size") != config.YOLO_IMAGE_SIZE or config.YOLO_IMAGE_SIZE != 1024:
            raise ValueError("QC calibration must be version 2 and match the 1024-pixel inference image; re-download and recalibrate older images")
        qc_thresholds = qc_config["thresholds"]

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

    # Ask for confirmation
    confirm = input("\nIs this correct? (Press 'y' to confirm, any other key to exit): ").strip().lower()
    if confirm != 'y':
        print("Exiting. Please check your input and try again.")
        return

    session_token = token
    connection = init(session_token, group, use_test_host=use_test_host, init_log=False)

    try:
        my_img_size = config.YOLO_IMAGE_SIZE

        yolo_wrapper = CCIYoloWrapper()
        yolo_wrapper.load_model(weights_path=model_dir)

        for dataset_id in dataset_ids:
            CCILogger.info(f"Processing dataset {dataset_id}.")
            csv_buffer = io.StringIO(newline="")
            csv_writer = csv.writer(csv_buffer)
            csv_writer.writerow(["dataset", "image name", "image id", "pixel size nm", "class name", "class id", "color", "conf", "x topleft pixels", "y topleft pixels", "width pixels", "height pixels", "object diameter nm", "object validity", "rejection reason"])
            row_count = 0
            qc_buffer = io.StringIO(newline="")
            qc_writer = csv.writer(qc_buffer)
            qc_writer.writerow(["dataset", "image name", "image id", "QC_FLAG", "reasons", "valid_fraction", "contrast", "sharpness", "noise"])
            qc_count = 0

            with OmeroGetterCtx(connection) as getter:

                for img_id in getter.get_image_ids_from_dataset(dataset_id):

                    img = getter.conn.get_image(img_id)
                    img_name = img.getName()
                    if not (img_name.endswith("ome.tif") or img_name.endswith("ome.tiff")):
                        CCILogger.info(f"Skipping image {img_id}: not an OME-TIF or OME-TIFF.")
                        continue

                    if (img.getSizeX(), img.getSizeY()) != (4096, 4096) or (img.getSizeZ(), img.getSizeC(), img.getSizeT()) != (1, 1, 1):
                        CCILogger.warning(f"Skipping image {img_id}: inference requires a 4096x4096 single-plane grayscale image.")
                        continue

                    if remove_rois:
                        remove_ai_rois(connection, img_id)
                    inference_image = load_inference_image_in_memory(img, img_size=my_img_size)
                    img_arr = img.getPrimaryPixels().getPlane(theZ=0, theC=0, theT=0)
                    if qc_thresholds is not None:
                        qc, reasons = assess_quality(inference_image, qc_thresholds)
                        qc_writer.writerow([dataset_id, img_name, img_id, bool(reasons), ";".join(reasons), qc["valid_fraction"], qc["contrast"], qc["sharpness"], qc["noise"]])
                        qc_count += 1
                        if reasons:
                            CCILogger.warning(f"QC_FLAG image {img_id}: {', '.join(reasons)}")
                    img_width, img_height = img.getSizeX(), img.getSizeY()
                    pred = yolo_wrapper.predict(img=inference_image)
                    if not pred or len(pred) == 0:
                        CCILogger.warning(f"No prediction returned for image {img_id}")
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
                        CCILogger.info(f"Class ID: {cls_id}, Confidence: {conf:.4f}, Box: {xyxyn}, Color: ({r}, {g}, {b})")

                    if shapes:
                        getter.set_rois_on_image(img_id, shapes, roi_name, config.AI_ROI_DESCRIPTION)
                        csv_writer.writerows(rows)
                        row_count += len(rows)
                    del pred, boxes, inference_image, img_arr, shapes

            if row_count:
                attach_csv_to_dataset(connection, dataset_id, csv_buffer.getvalue(), trainsplit=trainsplit)
            else:
                CCILogger.info(f"No annotation rows for dataset {dataset_id}; no CSV attached.")
            csv_buffer.close()
            if qc_count:
                attach_csv_to_dataset(connection, dataset_id, qc_buffer.getvalue(), prefix="image_qc")
            qc_buffer.close()
        CCILogger.info("Done.")
    finally:
        connection.close()

if __name__ == "__main__":
    main()
