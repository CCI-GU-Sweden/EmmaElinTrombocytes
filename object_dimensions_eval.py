"""Count manual annotations outside the saved dimension statistics.

Set the OMERO token and dataset IDs in object_dimensions.py, then run:
    python object_dimensions_eval.py
The reference statistics come from dimension_stats/dimension_stats.txt. The
results are written to dimension_stats/dimension_eval.txt. OMERO is read only.
"""

import logging
import math
import re

from ccipy.omero.cci_omero_connection import OmeroConnection
from ccipy.omero.omero_getter_ctx import OmeroGetterCtx
from ccipy.utils.cci_logger import CCILogger

from object_dimensions import (
    DATASET_IDS, OMERO_GROUP, OMERO_HOST, OMERO_PORT, OMERO_TOKEN, OUTPUT_DIR,
    collect_dimensions,
)


def read_reference(path):
    """Read the mean and population standard deviation for each class."""
    references = {}
    current_class = None
    pattern = re.compile(r"Mean of width and height: average = ([^,]+), std = (\S+)")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"(Cell|Granule) \(n = \d+\)", line.strip())
        if match:
            current_class = match.group(1).lower()
            continue
        match = pattern.fullmatch(line.strip())
        if match and current_class:
            average, std = map(float, match.groups())
            if not math.isfinite(average) or not math.isfinite(std) or std < 0:
                raise ValueError(f"Invalid reference statistics for {current_class}")
            references[current_class] = (average, std)
    missing = {"cell", "granule"} - references.keys()
    if missing:
        raise ValueError(f"Missing mean and standard deviation for: {', '.join(sorted(missing))} in {path}")
    return references


def main():
    if not OMERO_TOKEN or not OMERO_GROUP or not DATASET_IDS:
        raise ValueError("Set OMERO_TOKEN, OMERO_GROUP and DATASET_IDS in object_dimensions.py")
    if any(type(i) is not int or i <= 0 for i in DATASET_IDS) or len(set(DATASET_IDS)) != len(DATASET_IDS):
        raise ValueError("DATASET_IDS must contain unique positive integers")
    references = read_reference(OUTPUT_DIR / "dimension_stats.txt")
    logger = logging.getLogger("object_dimensions_eval")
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

    lines = ["Manual annotation dimensions outside reference ranges (pixels)",
             "Reference: dimension_stats.txt (values as rounded in that file)",
             "Evaluation datasets: " + ", ".join(map(str, DATASET_IDS)),
             "Counts are cumulative; boundaries are included in the range.", ""]
    for name, pairs in dimensions.items():
        average, std = references[name]
        values = [(width + height) / 2 for width, height in pairs]
        lines.append(f"{name.capitalize()} (n = {len(values)}; reference mean = {average:g}, std = {std:g})")
        for multiplier in (1, 2, 3):
            lower, upper = average - multiplier * std, average + multiplier * std
            count = sum(value < lower or value > upper for value in values)
            lines.append(f"  Outside mean +/- {multiplier} std [{lower:.3f}, {upper:.3f}]: {count}")
        lines.append("")
    result = "\n".join(lines)
    (OUTPUT_DIR / "dimension_eval.txt").write_text(result, encoding="utf-8")
    print(result)
    print(f"Results saved to {OUTPUT_DIR / 'dimension_eval.txt'}")


if __name__ == "__main__":
    main()
