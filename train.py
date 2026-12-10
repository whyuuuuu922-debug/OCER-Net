"""Train the student from a locally generated encoder and teacher source."""
import argparse
import math
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
import torch
from torch.nn import functional as F

from utils import ROOT, Progress, atomic_write, canonical_sha, read_json, run_lock, sha256, stream_sha, write_json
from data import Scene, PROTOCOL, array_sha, transform
from model.ocernet import initial_student


def save_torch(path, record):
    atomic_write(path, lambda stream: torch.save(record, stream))


def load_torch(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def configure(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select --device cpu or install a CUDA build of PyTorch.")


def rate(index, length, warmup):
    if index < warmup:
        return (index + 1) / max(1, warmup)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (index - warmup) / max(1, length - warmup)))


def adam(groups):
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), foreach=False, fused=False)


def base_optimizer(named_parameters):
    groups = {}
    positions = {"cls", "pos", "ctx_pos", "hsi_pos", "hsi_ctx_pos", "hsi_type"}
    for name, parameter in named_parameters:
        slow = name.startswith(("blocks.", "norm.")) or name in {"cls", "pos", "hsi_pos", "hsi_type"}
        decay = parameter.ndim >= 2 and name not in positions
        groups.setdefault((slow, decay), []).append(parameter)
    options = [dict(params=params, lr=1e-4 if slow else 3e-4, base_lr=1e-4 if slow else 3e-4,
                    weight_decay=0.05 if decay else 0)
               for (slow, decay), params in groups.items()]
    return adam(options)


def student_optimizers(model):
    native = list(model.encoder.named_parameters()) + list(model.adapters.named_parameters(prefix="adapters"))
    shared = {}
    for name, param in model.evidence.named_parameters():
        decay = param.ndim >= 2 and name not in ("queries", "states")
        shared.setdefault(decay, []).append(param)
    side = adam([dict(params=params, lr=3e-4, base_lr=3e-4, weight_decay=0.05 if decay else 0)
                 for decay, params in shared.items()])
    joint = adam([dict(params=model.joint_adapter.parameters(), lr=3e-4, base_lr=3e-4, weight_decay=0.05)])
    return dict(native=base_optimizer(native), evidence=side, joint=joint)


def three_state_ce(scores, labels, denominator):
    full = F.nll_loss(scores["both"], labels, reduction="none")
    hsi = F.cross_entropy(scores["hsi"], labels, reduction="none")
    lidar = F.cross_entropy(scores["aux"], labels, reduction="none")
    return (full + 0.5 * hsi + 0.5 * lidar).sum() / denominator


def update(model, optimizers, data, targets, mask, ids, views, device, microbatch, use_kd, lr_scale):
    model.train()
    for optimizer in optimizers.values():
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_scale
    total = 0.0
    for start in range(0, len(ids), microbatch):
        selected, symmetries = ids[start:start+microbatch], views[start:start+microbatch]
        inputs = transform(data.patches(data.train_xy[selected], device), symmetries)
        labels = torch.from_numpy(data.train_y[selected]).to(device)
        native, evidence, joint = model.training_scores(**inputs)
        native_ce = three_state_ce(native, labels, len(ids))
        distill = torch.zeros_like(labels, dtype=native["hsi"].dtype)
        if use_kd:
            q = targets[selected].to(device)
            eligible = mask[symmetries.astype(np.int64), selected].to(device)
            for state in ("hsi", "aux"):
                kl = F.kl_div(F.log_softmax(native[state] / 2, -1), q, reduction="none").sum(-1)
                distill = distill + 0.5 * 0.5 * 2**2 * kl * eligible
        loss = native_ce + distill.sum() / len(ids) + three_state_ce(evidence, labels, len(ids))
        loss.backward()
        joint_ce = F.nll_loss(joint, labels, reduction="sum") / len(ids)
        joint_ce.backward()
        total += float(loss.detach() + joint_ce.detach())
    groups = (list(model.encoder.parameters()) + list(model.adapters.parameters()),
              model.evidence.parameters(), model.joint_adapter.parameters())
    for group in groups:
        torch.nn.utils.clip_grad_norm_(group, 1, error_if_nonfinite=True)
    for optimizer in optimizers.values():
        optimizer.step()
    return total


CHECKPOINTS = ("student.pt", "resume.pt", "phase1_resume.pt")


def runtime(device):
    cuda = device.type == "cuda"
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        scipy=scipy.__version__,
        device=device.type,
        hardware=torch.cuda.get_device_name(device) if cuda else platform.processor(),
        cuda=torch.version.cuda if cuda else None,
        cudnn=torch.backends.cudnn.version() if cuda else None,
        threads=torch.get_num_threads(),
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )


def training_inputs(scene, source):
    keys = ("dataset", "split_seed", "dimensions", "data_identity")
    expected_binding = (scene.dataset, scene.split_seed, list(scene.dimensions), scene.identity)
    if tuple(source[key] for key in keys) != expected_binding:
        raise ValueError("The student initialization and teacher targets belong to a different split.")
    targets, mask = source["targets"], source["mask"]
    labels = len(scene.train_y)
    if (targets.shape != (labels, scene.dimensions[-1]) or mask.shape != (8, labels)
            or not torch.isfinite(targets).all() or not torch.all((mask == 0) | (mask == 1))):
        raise ValueError("The teacher probabilities or the view-correctness mask are invalid.")
    return source["initial"], targets, mask


def sample_schedule(labels, seed, config):
    """Balance classes and sample a view for each example from the local seed."""
    steps, batch = config["phase_steps"], config["batch"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1907]))
    buckets = [np.flatnonzero(labels == cls) for cls in range(int(labels.max()) + 1)]
    draw = np.empty((steps, batch), np.int64)
    for index in range(steps):
        ids = np.concatenate([rng.choice(bucket, max(1, batch // len(buckets)), replace=True)
                              for bucket in buckets]).tolist()
        while len(ids) < batch:
            ids.append(int(rng.integers(len(labels))))
        rng.shuffle(ids)
        draw[index] = ids[:batch]
    view_rng = np.random.default_rng(np.random.SeedSequence([seed, 290119]))
    views = view_rng.integers(0, 8, size=draw.shape, dtype=np.uint8)
    return draw, views


def completed_training(folder, identity):
    path = folder / "training.json"
    if not path.is_file():
        return False
    stored = read_json(path)
    if (stored["identity"] != identity or stored["updates"] != 2 * identity["training"]["phase_steps"]
            or set(stored["files"]) != set(CHECKPOINTS)):
        raise ValueError(f"The completed run has a different binding: {folder}")
    for name, expected in stored["files"].items():
        if sha256(folder / name) != expected:
            raise ValueError(f"Completed checkpoint failed its checksum: {folder / name}")
    return True


def train_run(scene, source, source_hash, config, output, device, tracker, stop_after):
    phase = config["phase_steps"]
    steps = 2 * phase
    stop = steps if stop_after is None else stop_after
    seed = source["seed"]
    run_key = scene.dataset
    folder = output / scene.dataset
    draw, views = sample_schedule(scene.train_y, seed, config)
    schedule_hash = canonical_sha({"shape": list(draw.shape), "draw": array_sha(draw), "views": array_sha(views)})
    identity = {
        "dataset": scene.dataset,
        "seed": seed,
        "split_seed": scene.split_seed,
        "source_sha256": source_hash,
        "schedule_sha256": schedule_hash,
        "data_identity": scene.identity,
        "training": config,
        "runtime": runtime(device),
    }
    with run_lock(folder):
        if completed_training(folder, identity):
            tracker.stage(f"{run_key}/inputs").update(2, "validated completed case")
            tracker.stage(f"{run_key}/student training").update(steps, "validated completed case")
            tracker.stage(f"{run_key}/save").update(len(CHECKPOINTS), "verified checkpoint checksums")
            return
        source_stage = tracker.stage(f"{run_key}/inputs")
        initial, targets, mask = training_inputs(scene, source)
        source_stage.update(1, "verified student initialization and teacher supervision")
        source_stage.update(2, "verified sample schedule and augmentation views")
        torch.manual_seed(seed)
        student = initial_student(scene.dimensions, initial).to(device)
        optimizers = student_optimizers(student)
        resume_path = folder / "resume.pt"

        start = 0
        optimization_seconds = 0.0
        cuda = device.type == "cuda"
        if resume_path.is_file():
            saved = load_torch(resume_path)
            if saved["identity"] != identity:
                raise ValueError(f"Training inputs or runtime do not match {resume_path}.")
            start = saved["step"]
            if not 0 <= start <= stop:
                raise ValueError(f"Invalid resume step {start} for requested stop step {stop}.")
            student.load_state_dict(saved["model"], strict=True)
            for name, optimizer in optimizers.items():
                optimizer.load_state_dict(saved["optimizers"][name])
            torch.set_rng_state(saved["rng_cpu"])
            if cuda:
                torch.cuda.set_rng_state(saved["rng_cuda"], device)
            optimization_seconds = saved["optimization_seconds"]
            del saved
        stage = tracker.stage(f"{run_key}/student training", start=start)
        stage.update(start, "restored saved state" if start else "initialized student")
        for index in range(start, stop):
            pos = index % phase
            started = perf_counter()
            loss = update(student, optimizers, scene, targets, mask, draw[pos], views[pos],
                          device, config["microbatch"], index < phase, rate(pos, phase, config["warmup"]))
            if cuda:
                torch.cuda.synchronize(device)
            optimization_seconds += perf_counter() - started
            step = index + 1
            if step in (phase, stop) or step % config["save_every"] == 0:
                snapshot = dict(
                    identity=identity, step=step, model=student.state_dict(),
                    optimizers={name: opt.state_dict() for name, opt in optimizers.items()},
                    optimization_seconds=optimization_seconds, rng_cpu=torch.get_rng_state(),
                    rng_cuda=torch.cuda.get_rng_state(device) if cuda else None,
                )
                if step == phase:
                    save_torch(folder / "phase1_resume.pt", snapshot)
                save_torch(resume_path, snapshot)
            stage.update(step, f"loss={loss:.6f} distillation={int(index < phase)}")
        if stop < steps:
            print(f"Paused at {stop}/{steps}. Resume with the same arguments and a later stop step.", flush=True)
            return
        save_torch(folder / "student.pt", dict(
            dataset=scene.dataset, seed=seed, split_seed=scene.split_seed, dimensions=list(scene.dimensions),
            normalization=scene.scale, data_identity=scene.identity, state=student.state_dict(),
        ))
        sealing = tracker.stage(f"{run_key}/save")
        hashes = {}
        for index, name in enumerate(CHECKPOINTS, start=1):
            hashes[name] = sha256(folder / name)
            sealing.update(index, name)
        write_json(folder / "training.json", dict(
            identity=identity, updates=steps, files=hashes, optimization_seconds=optimization_seconds,
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="source.pt produced by pretrain.py.")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing the prepared datasets.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stop-after", type=int, help="Pause at this update and save an exact resume point.")
    args = parser.parse_args()

    protocol = read_json(PROTOCOL)
    config = protocol["training"]
    if not args.source.is_file():
        parser.error(f"Missing {args.source}. Run pretrain.py to create source.pt.")
    with args.source.open("rb") as stream:
        source_hash = stream_sha(stream)
        stream.seek(0)
        source = load_torch(stream)
    dataset = source.get("dataset")
    if dataset not in protocol["datasets"] or not all(type(source.get(key)) is int and 0 <= source[key] < 2**32
                                                      for key in ("seed", "split_seed")):
        parser.error("--source must name a source.pt generated by pretrain.py.")
    steps = 2 * config["phase_steps"]
    if args.stop_after is not None and not (0 < args.stop_after < steps):
        parser.error(f"--stop-after must be between 1 and {steps-1}.")

    device = torch.device(args.device)
    configure(device)
    tracker = Progress()
    tracker.plan(f"{dataset}/inputs", 2, family="training inputs")
    tracker.plan(f"{dataset}/student training", steps, family="student training")
    tracker.plan(f"{dataset}/save", len(CHECKPOINTS), family="write checkpoints")
    scene = Scene(dataset, args.data_root, source["split_seed"], tracker=tracker)
    train_run(scene, source, source_hash, config, args.output, device, tracker, args.stop_after)


if __name__ == "__main__":
    main()
