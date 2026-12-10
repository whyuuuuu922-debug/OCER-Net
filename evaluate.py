"""Evaluate a trained student on its held-out pixels in all input states."""

import argparse
from pathlib import Path

import numpy as np
import torch

from utils import Progress, atomic_write, canonical_sha, read_json, run_lock, sha256, write_json
from data import PROTOCOL, Scene
from model.ocernet import STATES, load_student
from train import configure, runtime


def metrics(labels, scores, classes):
    confusion = np.bincount(
        classes * labels + scores.argmax(axis=1), minlength=classes**2
    ).reshape(classes, classes)
    rows, columns = confusion.sum(1), confusion.sum(0)
    diagonal = confusion.diagonal()
    oa = float(diagonal.sum() / len(labels))
    agreement = float((rows @ columns) / len(labels)**2)
    recall = diagonal / rows
    return dict(
        n=len(labels), correct=int(diagonal.sum()), oa=oa, aa=float(recall.mean()),
        kappa=(oa-agreement)/(1-agreement), recall=recall.tolist(), confusion=confusion.tolist(),
    )


@torch.inference_mode()
def evaluate(model, scene, directory, binding, device, tracker):
    coords, labels = scene.test_xy, scene.test_y
    batch, shard = binding["batch"], binding["shard"]
    classes = scene.dimensions[-1]
    paths = directory / "shards"
    identifier = canonical_sha(binding)
    progress = tracker.stage("evaluate", total=len(labels))
    saving = tracker.stage("save evaluation", total=2)
    scores = {mode: np.empty((len(labels), classes), dtype=np.float32) for mode in STATES}
    for start in range(0, len(labels), shard):
        end = min(start + shard, len(labels))
        path = paths / f"{start:07d}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["binding"]) != identifier:
                    raise ValueError(f"Evaluation inputs changed. Choose another output directory: {directory}.")
                for mode in STATES:
                    values = saved[mode]
                    if values.shape != (end-start, classes) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid scores in {path}.")
                    scores[mode][start:end] = values
            progress.update(end, "loaded saved predictions")
            continue

        for left in range(start, end, batch):
            right = min(left + batch, end)
            inputs = scene.patches(coords[left:right], device)
            for mode in STATES:
                observed = inputs if mode == "both" else {mode: inputs[mode]}
                scores[mode][left:right] = model(**observed).cpu().numpy()
            progress.update(right)
        payload = {mode: scores[mode][start:end] for mode in STATES}
        atomic_write(path, lambda stream: np.savez(stream, binding=identifier, **payload))

    predictions = directory / "predictions.npz"
    atomic_write(predictions, lambda stream: np.savez_compressed(stream, coords=coords, labels=labels, **scores))
    saving.update(1, "saved predictions")
    results = {mode: metrics(labels, scores[mode], classes) for mode in STATES}
    write_json(directory / "metrics.json",
               dict(binding=binding, predictions_sha256=sha256(predictions), metrics=results))
    saving.update(2, "saved scores and metrics")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    configure(device)
    model, record = load_student(args.checkpoint, device)
    tracker = Progress()
    scene = Scene(record["dataset"], args.data_root, record["split_seed"], tracker=tracker)
    if (record["data_identity"] != scene.identity or record["dimensions"] != list(scene.dimensions)
            or record["normalization"] != scene.scale):
        raise ValueError("The student and the local data have different training or test populations.")
    config = read_json(PROTOCOL)["training"]
    binding = dict(data_identity=scene.identity, checkpoint_sha256=sha256(args.checkpoint),
                   batch=config["eval_batch"], shard=config["eval_shard"], runtime=runtime(device))

    directory = args.output_dir / scene.dataset
    with run_lock(directory):
        results = evaluate(model, scene, directory, binding, device, tracker)
    for mode, row in results.items():
        print(f"{mode}  OA {100*row['oa']:.2f}  AA {100*row['aa']:.2f}  Kappa {100*row['kappa']:.2f}", flush=True)


if __name__ == "__main__":
    main()
