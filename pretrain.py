"""Train the masked encoder and EMA teacher for a local dataset."""

import argparse
import copy
import math
from pathlib import Path
import secrets

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from utils import ROOT, Progress, read_json, run_lock, sha256, write_json
from data import Scene, transform
from model.ocernet import Encoder, PixelStem, STATES, Student
from train import configure, load_torch, rate, runtime, save_torch


def initialize(scene, device):
    """Recreate the staged initialization procedure on the configured device."""
    hsi_channels, aux_channels, classes = scene.dimensions
    split_seed = scene.split_seed
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    model = Encoder(*scene.dimensions)
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(split_seed)
        model.pixel_stem = PixelStem(aux_channels)
        model.ctx_proj = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128))
        nn.init.normal_(model.ctx_pos, std=0.02)
        model.to(device)
        torch.manual_seed(split_seed + 99173)
        nn.init.xavier_uniform_(model.head.weight)
        nn.init.zeros_(model.head.bias)
        torch.manual_seed(split_seed + 130013)
        for layer in model.blocks.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.normal_(model.cls, std=0.02)
        nn.init.normal_(model.pos, std=0.02)

        torch.manual_seed(split_seed + 290029)
        model.hsi_pixel_stem = PixelStem(hsi_channels).to(device)
        model.hsi_ctx_proj = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128)).to(device)
        for parameter in (model.hsi_pos, model.hsi_ctx_pos, model.hsi_type):
            nn.init.normal_(parameter, std=0.02)
        torch.manual_seed(split_seed + 740017)
        heads = nn.ModuleDict({"hsi": nn.Linear(128, hsi_channels), "aux": nn.Linear(128, aux_channels)})

    model.conditioner.load_state_dict(scene.conditioner.state_dict())
    return model, heads.to(device)


def spatial_masks(coords, positions, shape, split_seed, step):
    masks = []
    for (row, col), position in zip(coords, positions):
        seed = np.random.SeedSequence([740039, split_seed, step, int(position)])
        rng = np.random.default_rng(seed)
        offsets = np.arange(-16, 17)
        rows = np.clip(row + offsets, 0, shape[0] - 1) - row + 16
        cols = np.clip(col + offsets, 0, shape[1] - 1) - col + 16
        while True:
            cells = np.zeros(121, dtype=bool)
            cells[rng.choice(121, 73, replace=False)] = True
            mask = cells.reshape(11, 11).repeat(3, 0).repeat(3, 1)[rows[:, None], cols[None, :]]
            if mask[11:22, 11:22].any():
                masks.append(mask)
                break
    return np.stack(masks)


def target_statistics(scene, device):
    support = np.zeros(scene.shape, dtype=bool)
    for row, col in scene.train_xy:
        support[max(row - 16, 0):row + 17, max(col - 16, 0):col + 17] = True
    aux = torch.from_numpy(np.ascontiguousarray(scene.images["aux"][support].T[None, :, :, None]))
    values = {"hsi": scene.images["hsi"][support], "aux": scene.conditioner(aux)[0, :, :, 0].T.numpy()}
    stats = {}
    for sensor, pixels in values.items():
        pixels = pixels.astype(np.float64)
        stats[sensor] = tuple(torch.as_tensor(x, dtype=torch.float32, device=device)
                              for x in (pixels.mean(0), np.maximum(pixels.std(0), 1e-4)))
    return stats


def reconstruction(model, heads, inputs, mask, stats):
    center_mask = mask[:, 11:22, 11:22]
    masked = {sensor: patch.masked_fill((mask if sensor == "aux" else center_mask)[:, None], 0)
              for sensor, patch in inputs.items()}
    tokens = model.norm(model(**masked).block4)
    included = center_mask.flatten(1)
    losses = []
    for sensor in ("aux", "hsi"):
        if sensor not in inputs:
            continue
        patch = inputs[sensor]
        target = model.conditioner(patch[:, :, 11:22, 11:22]) if sensor == "aux" else patch
        target = target.flatten(2).transpose(1, 2)
        mean, std = stats[sensor]
        offset = 131 if sensor == "hsi" and "aux" in inputs else 1
        squared = (heads[sensor](tokens[:, offset:offset + 121]) - (target - mean) / std).square().mean(-1)
        losses.append((squared * included).sum(1) / included.sum(1))
    return torch.stack(losses).mean(0)


def sample_stream(labels, steps, seed, reconstruction_stage):
    if reconstruction_stage:
        rng = np.random.default_rng(seed + 740211)
        return [(rng.integers(len(labels), size=64, dtype=np.int64),
                 rng.integers(3, size=64, dtype=np.int64)) for _ in range(steps)]
    rng = np.random.default_rng(seed + 1907)
    state_rng = np.random.default_rng(seed + 290119)
    buckets = [np.flatnonzero(labels == cls) for cls in range(int(labels.max()) + 1)]
    draws = []
    for _ in range(steps):
        ids = [int(i) for bucket in buckets for i in rng.choice(bucket, 64 // len(buckets), replace=True)]
        while len(ids) < 64:
            ids.append(int(rng.integers(len(labels))))
        rng.shuffle(ids)
        states = state_rng.integers(0, 3, size=64 + 256, dtype=np.int8)[:64]
        draws.append((np.asarray(ids), states))
    return draws


@torch.no_grad()
def update_ema(average, model):
    for shadow, value in zip(average.parameters(), model.parameters()):
        shadow.mul_(0.999).add_(value, alpha=1 - 0.999)
    for shadow, value in zip(average.buffers(), model.buffers()):
        shadow.copy_(value)


def optimizer_for_source(named):
    groups = {}
    positions = {"cls", "pos", "ctx_pos", "hsi_pos", "hsi_ctx_pos", "hsi_type"}
    for key, parameter in named:
        slow = key.startswith(("blocks.", "norm.")) or key in {"cls", "pos", "hsi_pos", "hsi_type"}
        decay = parameter.ndim >= 2 and key not in positions
        groups.setdefault((slow, decay), []).append(parameter)
    options = []
    for (slow, decay), values in groups.items():
        learning_rate = 1e-4 if slow else 3e-4
        options.append(dict(params=values, lr=learning_rate, base_lr=learning_rate,
                            weight_decay=0.05 if decay else 0.0))
    return torch.optim.AdamW(options, betas=(0.9, 0.999))


def train_stage(name, model, scene, steps, identity, device, folder, progress, heads=None, stats=None):
    prefix = heads is not None
    average = None if prefix else copy.deepcopy(model).eval().requires_grad_(False)
    auxiliary = heads if prefix else average
    named = list(model.named_parameters())
    if prefix:
        named.extend(heads.named_parameters(prefix="reconstruction"))
    optimizer = optimizer_for_source(named)
    parameters = [value for _, value in named]
    snapshot = folder / ("prefix_resume.pt" if prefix else "teacher_resume.pt")
    start = 0
    if snapshot.is_file():
        record = load_torch(snapshot)
        if record["identity"] != identity:
            raise ValueError(f"Source configuration differs from {snapshot}. Choose a separate run directory.")
        model.load_state_dict(record["model"], strict=True)
        auxiliary.load_state_dict(record["auxiliary"], strict=True)
        optimizer.load_state_dict(record["optimizer"])
        start = record["step"]

    stage = progress.stage(name, start=start)
    draws = sample_stream(scene.train_y, steps, scene.split_seed, prefix)
    model.train()
    for step in range(start, steps):
        ids, states = draws[step]
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * rate(step, steps, 200 if prefix else 500)
        total = 0.0
        for state_index, state in enumerate(STATES):
            group = np.flatnonzero(states == state_index)
            for begin in range(0, len(group), 32):
                positions = group[begin:begin + 32]
                coords = scene.train_xy[ids[positions]]
                inputs = scene.patches(coords, device, state)
                if prefix:
                    mask = torch.from_numpy(
                        spatial_masks(coords, positions, scene.shape, scene.split_seed, step)
                    ).to(device)
                    loss = reconstruction(model, heads, inputs, mask, stats).sum()
                else:
                    labels = torch.from_numpy(scene.train_y[ids[positions]]).to(device)
                    loss = F.cross_entropy(model(**inputs).logits, labels, reduction="sum")
                loss = loss / len(ids)
                loss.backward()
                total += float(loss.detach())
        nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        optimizer.step()
        if average is not None:
            update_ema(average, model)
        if (step + 1) % 250 == 0 or step + 1 == steps:
            save_torch(snapshot, dict(identity=identity, step=step + 1, model=model.state_dict(),
                                      auxiliary=auxiliary.state_dict(), optimizer=optimizer.state_dict()))
        stage.update(step + 1, f"loss={total:.6f}")
    selected = model if prefix else average
    return {key: value.detach().cpu().clone() for key, value in selected.state_dict().items()}


@torch.inference_mode()
def teacher_cache(teacher, scene, device, progress):
    batches = math.ceil(len(scene.train_y) / 16)
    stage = progress.stage("teacher targets", total=8 * batches)
    teacher.eval()
    logits = torch.empty((8, len(scene.train_y), scene.dimensions[-1]))
    for view in range(8):
        for index, start in enumerate(range(0, len(scene.train_y), 16)):
            stop = min(start + 16, len(scene.train_y))
            patches = transform(scene.patches(scene.train_xy[start:stop], device), view)
            logits[view, start:stop] = teacher(**patches).logits.cpu()
            stage.update(view * batches + index + 1)
    correct = logits.argmax(-1) == torch.from_numpy(scene.train_y)[None]
    return (logits[0] / 2).softmax(-1), (correct & correct[:1]).float()


def local_seed(folder, requested):
    path = folder / "run_seed.json"
    if path.is_file():
        saved = read_json(path)["seed"]
        if requested is not None and requested != saved:
            raise ValueError(f"The seed differs from {path}. Use a different --output directory for a new run.")
        return saved
    seed = secrets.randbits(32) if requested is None else requested
    write_json(path, {"seed": seed})
    return seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("Houston2013", "Trento", "Augsburg"))
    parser.add_argument("--seed", type=int, help="Local run seed. If omitted, generate one and save it for resume.")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing the prepared datasets.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "source_training")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prefix-steps", type=int, default=2000)
    parser.add_argument("--teacher-steps", type=int, default=6000)
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    if min(args.prefix_steps, args.teacher_steps) <= 0:
        parser.error("Both stage lengths must be positive.")
    device = torch.device(args.device)
    configure(device)
    progress = Progress()
    folder = args.output / args.dataset
    with run_lock(folder):
        seed = local_seed(folder, args.seed)
        scene = Scene(args.dataset, args.data_root, seed, tracker=progress)
        identity = dict(dataset=scene.dataset, seed=seed, split_seed=scene.split_seed, data_identity=scene.identity,
                        prefix_steps=args.prefix_steps, teacher_steps=args.teacher_steps, runtime=runtime(device))
        path = folder / "source.pt"
        receipt = folder / "source_training.json"
        if receipt.is_file():
            saved = read_json(receipt)
            source_hash = saved.pop("source_sha256")
            if saved != identity or not path.is_file() or sha256(path) != source_hash:
                raise ValueError(f"Source configuration or checkpoint differs in {folder}. Use a different --output.")
            print(f"Verified completed source {path}")
            return
        progress.plan("masked pretraining", args.prefix_steps)
        progress.plan("teacher training", args.teacher_steps)
        progress.plan("teacher targets", 8 * math.ceil(len(scene.train_y) / 16))
        progress.plan("save source", 1)
        model, heads = initialize(scene, device)
        stats = target_statistics(scene, device)
        prefix = train_stage("masked pretraining", model, scene, args.prefix_steps, identity,
                             device, folder, progress, heads, stats)
        teacher = train_stage("teacher training", model, scene, args.teacher_steps, identity,
                              device, folder, progress)
        model.load_state_dict(teacher)
        targets, mask = teacher_cache(model, scene, device, progress)
        # Keep the pretrained encoder and initialize the student-specific modules from the split seed.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(scene.split_seed)
            student = Student(*scene.dimensions)
        encoder_keys = {key for key in student.encoder.state_dict() if not key.startswith("geometry.")}
        if set(prefix) != encoder_keys:
            raise ValueError("Pretrained encoder keys do not match the student's shared encoder.")
        student.encoder.load_state_dict(prefix, strict=False)
        source = dict(dataset=scene.dataset, seed=seed, split_seed=scene.split_seed, dimensions=list(scene.dimensions),
                      data_identity=scene.identity, initial=student.state_dict(), teacher=teacher,
                      targets=targets, mask=mask)
        save_torch(path, source)
        write_json(receipt, dict(**identity, source_sha256=sha256(path)))
        progress.stage("save source").update(1, str(path))


if __name__ == "__main__":
    main()
