"""Local dataset splitting and preprocessing for the three classification benchmarks."""
import hashlib
from pathlib import Path
from random import Random

import numpy as np
import torch
from scipy.io import loadmat

from utils import ROOT, Progress, canonical_sha, read_json, sha256
from model.ocernet import AuxCDF, STATES


PROTOCOL = ROOT / "configs" / "protocol.json"
TRAIN_CENTERS_PER_CLASS = 40


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def state_sha(state):
    return canonical_sha({key: array_sha(tensor.detach().cpu().numpy()) for key, tensor in state.items()})


def read_asset(root, filename, spec, shape):
    path = root / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Follow the dataset preparation steps in README.md.")
    key = spec["key"]
    value = loadmat(path, variable_names=[key]).get(key)
    if value is None:
        raise ValueError(f"MAT variable {key!r} is missing in {path}")
    if sha256(path) != spec["sha256"]:
        expected = spec.get("array_sha256")
        if expected is None or array_sha(value) != expected:
            raise ValueError(f"Expected the paper dataset values in {path}; see configs/protocol.json.")
    if value.ndim == 2 and len(shape) == 3:
        value = value[..., None]
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected a finite array with shape {shape} in {path}")
    return value


def population(original, shape, classes, split_seed):
    rng = Random(split_seed)
    training = np.zeros(original.size, dtype=bool)
    for label in range(1, classes + 1):
        candidates = np.flatnonzero(original == label)
        if len(candidates) <= TRAIN_CENTERS_PER_CLASS:
            raise ValueError(f"Class {label} needs more than {TRAIN_CENTERS_PER_CLASS} labeled centers.")
        ranks = rng.sample(range(len(candidates)), TRAIN_CENTERS_PER_CLASS)
        training[candidates[ranks]] = True
    flat = np.flatnonzero(original)
    parts = []
    for ids in (flat[training[flat]], flat[~training[flat]]):
        coords = np.column_stack(np.unravel_index(ids, shape)).astype(np.int64, copy=False)
        labels = original[ids].astype(np.int64) - 1
        parts.append((coords, labels))
    return parts


class Scene:
    def __init__(self, dataset, data_root, split_seed, tracker=None):
        self.dataset, self.split_seed = dataset, split_seed
        metadata = read_json(PROTOCOL)["datasets"][dataset]
        self.shape = tuple(metadata["geometry"])
        self.dimensions = tuple(metadata["dimensions"])
        self.aux_modality = metadata["aux_modality"]
        assets = metadata["raw_files"]
        folder = Path(data_root) / dataset
        tracker = Progress() if tracker is None else tracker
        stage = tracker.stage(f"{dataset}/prepare data", total=6)

        original_train = read_asset(folder, "original_train.mat", assets["original_train.mat"], self.shape)
        stage.update(1, "read benchmark training labels")
        original_test = read_asset(folder, "original_test.mat", assets["original_test.mat"], self.shape)
        stage.update(2, "read benchmark testing labels")
        if np.any((original_train != 0) & (original_test != 0)):
            raise ValueError("The original benchmark masks overlap.")
        original = np.maximum(original_train, original_test).ravel()
        if np.any((original < 0) | (original > self.dimensions[-1])):
            raise ValueError("The original masks contain an invalid class ID.")
        (self.train_xy, self.train_y), (self.test_xy, self.test_y) = population(
            original, self.shape, self.dimensions[-1], split_seed
        )
        stage.update(3, f"local split {len(self.train_y)} train / {len(self.test_y)} test")

        support = np.zeros(self.shape, dtype=bool)
        for row, col in self.train_xy:
            support[max(0, row-16):row+17, max(0, col-16):col+17] = True
        support_xy = np.argwhere(support)
        pixels = tuple(support_xy.T)
        self.scale, self.images = {}, {}
        for number, (sensor, channels) in enumerate(zip(("hsi", "aux"), self.dimensions[:2]), 4):
            filename = f"{sensor}.mat"
            image = read_asset(folder, filename, assets[filename], (*self.shape, channels)).astype(np.float32)
            observed = image[pixels]
            lower, upper = float(observed.min()), float(observed.max())
            if not upper > lower:
                raise ValueError(f"Degenerate training scale for {dataset}/{sensor}")
            del observed
            image -= lower
            image /= upper - lower
            self.images[sensor] = image
            self.scale[sensor] = [lower, upper]
            stage.update(number, f"read and scale {sensor}")

        self.conditioner = AuxCDF(self.dimensions[1])
        self.conditioner.fit(torch.from_numpy(np.ascontiguousarray(self.images["aux"][pixels])))
        self.audit = dict(
            train_n=len(self.train_y),
            class_counts=np.bincount(self.train_y, minlength=self.dimensions[-1]).tolist(),
            coords_sha256=array_sha(self.train_xy),
            labels_sha256=array_sha(self.train_y),
            normalization_support_sha256=array_sha(support_xy),
            normalization_pixels=len(support_xy),
            scales=self.scale,
            conditioner_sha256=state_sha(self.conditioner.state_dict()),
            test_labels_used=False,
        )
        self.package_data = {key: value["sha256"] for key, value in assets.items()}
        self.identity = canonical_sha(dict(
            raw=self.package_data,
            audit=self.audit,
            test_coords=array_sha(self.test_xy),
            test_y=array_sha(self.test_y),
        ))
        stage.update(6, "computed training scales and LiDAR/SAR CDF")

    def patches(self, coords, device, mode="both"):
        if mode not in STATES:
            raise ValueError(f"Unknown input state {mode!r}.")
        row, col = coords.T
        inputs = {}
        for sensor, radius in (("hsi", 5), ("aux", 16)):
            if mode not in ("both", sensor):
                continue
            offsets = np.arange(-radius, radius+1)
            rr = np.clip(row[:, None] + offsets, 0, self.shape[0]-1)
            cc = np.clip(col[:, None] + offsets, 0, self.shape[1]-1)
            pixels = self.images[sensor][rr[:, :, None], cc[:, None, :]].transpose(0, 3, 1, 2)
            inputs[sensor] = torch.from_numpy(np.ascontiguousarray(pixels)).to(device)
        return inputs


def transform(patches, views):
    def symmetry(x, view):
        rotated = torch.rot90(x, int(view) % 4, (-2, -1))
        return rotated.flip(-1).contiguous() if int(view) >= 4 else rotated.contiguous()

    if np.isscalar(views):
        return {key: symmetry(x, views) for key, x in patches.items()}
    result = {}
    for key, batch in patches.items():
        if len(batch) != len(views):
            raise ValueError(f"Expected one symmetry per {key} patch.")
        result[key] = torch.stack([symmetry(x, view) for x, view in zip(batch, views)])
    return result
