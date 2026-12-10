"""Prepare local copies of the benchmark inputs from the provider files."""
import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat, savemat, whosmat

from utils import Progress, read_json, run_lock
from data import PROTOCOL, array_sha, read_asset


HOUSTON_PREFIX = "2013_IEEE_GRSS_DF_Contest_"
PROVIDER_FILES = {
    "Houston2013": (
        (("houston_hsi.mat", "houston_hsi"), (HOUSTON_PREFIX + "CASI.tif", None), ("HSI.mat", "HSI")),
        (("houston_lidar.mat", "houston_lidar"), (HOUSTON_PREFIX + "LiDAR.tif", None), ("LiDAR.mat", "LiDAR")),
        ((HOUSTON_PREFIX + "Samples_TR.tif", None), (HOUSTON_PREFIX + "Samples_TR.txt", None),
         ("Samples_TR.txt", None)),
        ((HOUSTON_PREFIX + "Samples_VA.tif", None), (HOUSTON_PREFIX + "Samples_VA.txt", None),
         ("Samples_VA.txt", None)),
    ),
    "Trento": (
        (("HSI.mat", "HSI"),),
        (("LiDAR.mat", "LiDAR"),),
        (("TRLabel.mat", "TRLabel"),),
        (("TSLabel.mat", "TSLabel"),),
    ),
    "Augsburg": (
        (("data_HS_LR.mat", "data_HS_LR"),),
        (("data_SAR_HR.mat", "data_SAR_HR"),),
        (("TrainImage.mat", "TrainImage"),),
        (("TestImage.mat", "TestImage"),),
    ),
}
MEMBERS = ("hsi.mat", "aux.mat", "original_train.mat", "original_test.mat")


def roi_mask(path, shape):
    """Convert the ENVI ASCII ROI export's one-based X/Y coordinates to a mask."""
    rows = path.read_text(encoding="utf-8-sig").splitlines()
    counts = [int(line.rsplit(":", 1)[1]) for line in rows if line.startswith("; ROI npts:")]
    points = [tuple(map(int, line.split()[:3])) for line in rows
              if re.match(r"^\s*\d+\s+\d+\s+\d+(?:\s|$)", line)]
    if not counts or sum(counts) != len(points):
        raise ValueError(f"Invalid Houston2013 ENVI ROI export: {path}.")
    result = np.zeros(shape, dtype=np.uint8)
    offset = 0
    for cls, count in enumerate(counts, 1):
        for index, (identifier, x, y) in enumerate(points[offset:offset + count], 1):
            if identifier != index or not (1 <= y <= shape[0] and 1 <= x <= shape[1]) or result[y-1, x-1]:
                raise ValueError(f"Invalid point ID or coordinates in {path}.")
            result[y-1, x-1] = cls
        offset += count
    return result


def provider_array(path, key, shape):
    suffix = path.suffix.lower()
    if suffix == ".mat":
        if key is None:
            keys = [name for name, dims, _ in whosmat(path) if dims in (shape, shape[:2])]
            if len(keys) != 1:
                raise ValueError(f"Expected one elevation array of shape {shape} in {path}.")
            key = keys[0]
        value = loadmat(path, variable_names=[key]).get(key)
        if value is None:
            raise ValueError(f"Expected MATLAB variable {key!r} in {path}.")
        return value
    if suffix == ".txt":
        return roi_mask(path, shape)
    from tifffile import imread

    value = imread(path)
    if len(shape) == 3 and value.shape == (shape[-1], *shape[:2]):
        value = value.transpose(1, 2, 0)
    return value


def canonical_array(path, key, spec, member, dataset):
    shape = tuple(spec["shape"])
    array = provider_array(path, key, shape)
    if array.ndim == 2 and len(shape) == 3 and shape[-1] == 1:
        array = array[..., None]
    if array.shape != shape:
        raise ValueError(f"{path} has shape {array.shape}; expected {shape}.")
    dtype = np.dtype(spec["dtype"])
    if dataset == "Houston2013" and member == "aux.mat" and not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{path.name} is an integerized image. Supply the matching floating-point Houston2013 "
                         "elevation DSM (houston_lidar.mat or floating GeoTIFF) with --houston-dsm.")
    if not np.isfinite(array).all():
        raise ValueError(f"{path} contains a nonfinite value.")
    converted = array.astype(dtype, copy=False)
    if np.issubdtype(dtype, np.integer) and not np.array_equal(converted, array):
        raise ValueError(f"Conversion to {dtype} would modify the values in {path}.")
    if array_sha(converted) != spec["array_sha256"]:
        raise ValueError(f"{path} does not contain the exact dataset array used in the paper ({member}).")
    return converted


def select_input(args, member, spec, alternatives):
    if args.dataset == "Houston2013" and member == "aux.mat" and args.houston_dsm is not None:
        return args.houston_dsm, None
    for filename, key in ((member, spec["key"]), *alternatives):
        path = args.source / filename
        if path.is_file():
            return path, key
    options = ", ".join(name for name, _ in alternatives)
    raise FileNotFoundError(f"{args.source} is missing {member}; expected {options}.")


def prepare(args):
    if args.houston_dsm is not None and args.dataset != "Houston2013":
        raise ValueError("--houston-dsm is only used for Houston2013.")
    manifest = read_json(PROTOCOL)["datasets"][args.dataset]["raw_files"]
    destination = args.data_root / args.dataset
    progress = Progress().stage(f"{args.dataset}/prepare benchmark files", total=len(MEMBERS) * 2)
    with run_lock(destination), TemporaryDirectory(dir=destination.parent, prefix=".prepare-") as temporary:
        pending = Path(temporary)
        for index, (name, alternatives) in enumerate(zip(MEMBERS, PROVIDER_FILES[args.dataset]), 1):
            spec = manifest[name]
            target = destination / name
            if target.is_file():
                read_asset(destination, name, spec, tuple(spec["shape"]))
            else:
                path, key = select_input(args, name, spec, alternatives)
                values = canonical_array(path, key, spec, name, args.dataset)
                savemat(pending / name, {spec["key"]: values}, do_compression=True)
                del values
                read_asset(pending, name, spec, tuple(spec["shape"]))
            progress.update(index, f"verified {name}")
        for index, name in enumerate(MEMBERS, len(MEMBERS) + 1):
            staged = pending / name
            if staged.is_file():
                staged.replace(destination / name)
            progress.update(index, f"ready {destination / name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(PROVIDER_FILES))
    parser.add_argument("--source", type=Path, required=True, help="Directory holding extracted provider files.")
    parser.add_argument("--data-root", type=Path, required=True, help="Where to write validated MAT files.")
    parser.add_argument("--houston-dsm", type=Path, help="Path to the original floating-point Houston2013 DSM.")
    args = parser.parse_args()
    try:
        prepare(args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
