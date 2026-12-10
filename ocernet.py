"""Three-state student with nine HSI regions and a compatible source teacher."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


STATES = ("both", "hsi", "aux")
TILED = "tiled"
LOCAL = "local_stats"


class AuxCDF(nn.Module):
    """Piecewise-linear map through the empirical training quantiles."""

    def __init__(self, channels):
        super().__init__()
        self.register_buffer("z", torch.linspace(-4, 4, 1025))
        self.register_buffer("knots", torch.zeros(channels, 1025))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, pixels):
        if pixels.ndim != 2 or pixels.shape[1] != len(self.knots):
            raise ValueError("CDF expects [training support pixels, auxiliary channels].")
        pixels = pixels.detach().double().cpu()
        levels = 0.5 * (1 + torch.erf(self.z.double().cpu() / math.sqrt(2)))
        self.knots.copy_(torch.quantile(pixels, levels, dim=0).T)
        self.fitted.fill_(True)

    def forward(self, image):
        if not bool(self.fitted):
            raise RuntimeError("Load a fitted checkpoint or fit the auxiliary CDF first.")
        channels = []
        for index, knots in enumerate(self.knots):
            values = image[:, index].to(self.knots.dtype).contiguous()
            hi = torch.searchsorted(knots, values, right=True).clamp(1, len(knots) - 1)
            lo = hi - 1
            fraction = ((values - knots[lo]) / (knots[hi] - knots[lo]).clamp_min(1e-30)).clamp(0, 1)
            channels.append(self.z[lo] + fraction * (self.z[hi] - self.z[lo]))
        return torch.stack(channels, dim=1)


class PixelStem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channels, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 128),
        )

    def forward(self, image):
        return self.net(image.flatten(2).transpose(1, 2))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(128, 384)
        self.proj = nn.Linear(128, 128)

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, 8, 16)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        weights = (q.float() @ k.float().transpose(-2, -1) * 0.25).softmax(-1)
        values = (weights @ v.float()).to(qkv.dtype)
        return self.proj(values.transpose(1, 2).reshape(batch, length, width))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 128)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(128, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(128, eps=1e-6)
        self.mlp = FeedForward()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class RegionalPool(nn.Module):
    """One query per 11×11 auxiliary cell, conditioned on an observed feature."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(128, 64)
        self.key = nn.Linear(128, 64)
        self.value = nn.Linear(128, 64)
        self.regions = nn.Parameter(torch.empty(9, 64))
        nn.init.normal_(self.regions, std=0.02)
        self.key_position = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 64))
        self.value_position = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 64))
        self.norm = nn.LayerNorm(64)
        self.output = nn.Linear(64, 128)
        self.donor_norm = nn.LayerNorm(128)
        self.donor = nn.Linear(128, 64)
        self.states = nn.Embedding(2, 16)
        self.condition = nn.Sequential(nn.Linear(144, 64), nn.GELU(), nn.Linear(64, 64))
        for layer in (self.output, self.condition[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def cells(x):
        batch, _, _, channels = x.shape
        return x.reshape(batch, 3, 11, 3, 11, channels).permute(0, 1, 3, 2, 4, 5).reshape(batch, 9, 121, channels)

    def forward(self, image, hsi_donor):
        batch = len(image)
        center = image[:, 11:22, 11:22].mean((1, 2))
        source = center if hsi_donor is None else hsi_donor
        state = self.states.weight[int(hsi_donor is None)].expand(batch, -1)
        query = self.query(center)
        donor = self.donor(self.donor_norm(source.detach()))
        query = query + self.condition(torch.cat((query, donor, state), -1))
        q = (query[:, None] + self.regions[None]).reshape(batch, 9, 4, 1, 16)

        axis = (torch.arange(33, device=image.device, dtype=image.dtype) - 16) / 16
        pos = self.cells(torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1)[None])
        coarse = pos.mean(2, keepdim=True).expand_as(pos)
        features = self.cells(image)
        k = (self.key(features) + self.key_position(pos)).reshape(batch, 9, 121, 4, 16).transpose(2, 3)
        v = (self.value(features) + self.value_position(coarse)).reshape(batch, 9, 121, 4, 16).transpose(2, 3)
        with sdpa_kernel(SDPBackend.MATH):
            result = F.scaled_dot_product_attention(q, k, v)
        return self.output(self.norm(result.reshape(batch, 9, 64)))


class HSIRegions(nn.Module):
    """Partition the observed 11x11 into nine disjoint cells in row-major order."""

    def __init__(self):
        super().__init__()
        bounds = ((0, 4), (4, 7), (7, 11))
        indices = torch.zeros(9, 16, dtype=torch.long)
        valid = torch.zeros_like(indices, dtype=torch.bool)
        for i, (r0, r1) in enumerate(bounds):
            for j, (c0, c1) in enumerate(bounds):
                ids = [11 * r + c for r in range(r0, r1) for c in range(c0, c1)]
                indices[3*i+j, :len(ids)] = torch.tensor(ids)
                valid[3*i+j, :len(ids)] = True
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("valid", valid, persistent=False)

    def forward(self, center_tokens):
        cells = center_tokens[:, self.indices]
        observed = cells.masked_fill(~self.valid[None, :, :, None], 0)
        counts = self.valid.sum(-1)[:, None]
        mean = observed.sum(2) / counts
        second = observed.square().sum(2) / counts
        std = (second - mean.square()).clamp_min(0).add(1e-6).sqrt()
        return torch.cat((mean, std), -1)


class Encoded(NamedTuple):
    block2: torch.Tensor
    block4: torch.Tensor
    cls: torch.Tensor
    logits: torch.Tensor


class Encoder(nn.Module):
    """Four shared blocks. A source teacher uses the same encoder without regional pooling."""

    def __init__(self, hsi_channels, aux_channels, classes, regional=False, hsi_context=TILED):
        super().__init__()
        if hsi_context not in (TILED, LOCAL):
            raise ValueError(f"Unknown HSI context: {hsi_context}")
        self.hsi_channels = hsi_channels
        self.aux_channels = aux_channels
        self.conditioner = AuxCDF(aux_channels)
        self.pixel_stem = PixelStem(aux_channels)
        self.blocks = nn.ModuleList(EncoderBlock() for _ in range(4))
        self.norm = nn.LayerNorm(128, eps=1e-6)
        self.ctx_proj = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128))
        self.head = nn.Linear(128, classes)
        self.hsi_pixel_stem = PixelStem(hsi_channels)
        self.hsi_ctx_proj = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128))
        for name, size in (("cls", 1), ("pos", 121), ("ctx_pos", 9), ("hsi_pos", 121),
                           ("hsi_ctx_pos", 9), ("hsi_type", 1)):
            position = nn.Parameter(torch.empty(1, size, 128))
            nn.init.normal_(position, std=0.02)
            setattr(self, name, position)
        self.geometry = RegionalPool() if regional else None
        self.hsi_regions = HSIRegions() if hsi_context != TILED else None

    @staticmethod
    def statistics(feature):
        mean = F.adaptive_avg_pool2d(feature, 3)
        second = F.adaptive_avg_pool2d(feature.square(), 3)
        std = (second - mean.square()).clamp_min(0).add(1e-6).sqrt()
        return torch.cat((mean, std), 1).flatten(2).transpose(1, 2)

    def forward(self, hsi=None, aux=None, *, hsi_donor=None):
        sequence = []
        if aux is not None:
            if aux.ndim != 4 or aux.shape[1:] != (self.aux_channels, 33, 33):
                raise ValueError(f"Expected auxiliary input [batch, {self.aux_channels}, 33, 33].")
            center = aux[:, :, 11:22, 11:22]
            central = self.pixel_stem(self.conditioner(center))
            features = self.pixel_stem(self.conditioner(aux)).transpose(1, 2).reshape(-1, 128, 33, 33)
            context = self.ctx_proj(self.statistics(features)) + self.ctx_pos
            if self.geometry is not None:
                context = context + self.geometry(features.permute(0, 2, 3, 1), hsi_donor)
            sequence.extend((central + self.pos, context))
        if hsi is not None:
            if hsi.ndim != 4 or hsi.shape[1:] != (self.hsi_channels, 11, 11):
                raise ValueError(f"Expected HSI input [batch, {self.hsi_channels}, 11, 11].")
            central = self.hsi_pixel_stem(hsi)
            if self.hsi_regions is None:
                features = self.hsi_pixel_stem(hsi.repeat(1, 1, 3, 3)).transpose(1, 2).reshape(-1, 128, 33, 33)
                stats = self.statistics(features)
            else:
                stats = self.hsi_regions(central)
            context = self.hsi_ctx_proj(stats) + self.hsi_ctx_pos + self.hsi_type
            sequence.extend((central + self.hsi_pos + self.hsi_type, context))
        if not sequence:
            raise ValueError("Provide at least one observed sensor.")
        tokens = torch.cat((self.cls.expand(len(sequence[0]), -1, -1), *sequence), 1)
        block2 = self.blocks[1](self.blocks[0](tokens))
        block4 = self.blocks[3](self.blocks[2](block2))
        cls = self.norm(block4)[:, 0]
        return Encoded(block2, block4, cls, self.head(cls))


class MonoAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(128, 32)
        self.up = nn.Linear(32, 128)
        self.gate = nn.Linear(32, 1)
        for layer in (self.up, self.gate):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, cls):
        reduced = F.gelu(self.down(cls))
        return cls + self.gate(reduced).sigmoid() * self.up(reduced)


class ClassEvidence(nn.Module):
    """Shared class queries read observed values directly from the original encoder taps."""

    def __init__(self, classes):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(classes, 64))
        self.states = nn.Parameter(torch.empty(3, 64))
        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.states, std=0.02)
        self.projections = nn.ModuleList(nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64)) for _ in range(2))
        self.layers = nn.ModuleList(nn.TransformerDecoderLayer(
            64, 4, 128, dropout=0, activation="gelu", batch_first=True, norm_first=True
        ) for _ in range(2))
        self.norm = nn.LayerNorm(64)
        self.frame_norm = nn.LayerNorm(128)
        self.frame_query = nn.Linear(128, 64, bias=False)
        self.value = nn.Linear(128, 64, bias=False)
        self.transport = nn.MultiheadAttention(64, 4, dropout=0.0, bias=False, batch_first=True)
        self.transport_norm = nn.LayerNorm(64, elementwise_affine=False)
        self.query_binding = nn.Linear(64, 64, bias=False)
        self.content_binding = nn.Linear(64, 64, bias=False)
        self.score = nn.Linear(64, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, encoded, mode, encoder):
        taps = (encoded.block2.detach(), encoded.block4.detach())
        with torch.no_grad():
            memory = encoder.norm(taps[-1])
            frame = encoder.head.weight - encoder.head.weight.mean(0, keepdim=True)
        query = self.queries + self.states[STATES.index(mode)] + self.frame_query(self.frame_norm(frame))
        query = query[None].expand(len(memory), -1, -1)
        with sdpa_kernel(SDPBackend.MATH):
            for layer, projection, tokens in zip(self.layers, self.projections, taps):
                query = layer(query, projection(tokens))
            normalized = self.norm(query)
            keys = self.projections[-1](taps[-1])
            content = self.transport(normalized, keys, self.value(memory), need_weights=False)[0]
        binding = F.gelu(self.query_binding(normalized)) * F.gelu(self.content_binding(self.transport_norm(content)))
        scores = self.score(binding).squeeze(-1)
        return scores - scores.mean(-1, keepdim=True)


class JointCLSAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128, eps=1e-6, elementwise_affine=False)
        self.down = nn.Linear(128, 32, bias=False)
        self.up = nn.Linear(32, 128, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, tokens):
        cls = tokens[:, :1]
        cls = cls + self.up(F.gelu(self.down(self.norm(cls))))
        return torch.cat((cls, tokens[:, 1:]), 1)


class Student(nn.Module):
    def __init__(self, hsi_channels, aux_channels, classes):
        super().__init__()
        self.encoder = Encoder(hsi_channels, aux_channels, classes, regional=True, hsi_context=LOCAL)
        self.adapters = nn.ModuleDict({mode: MonoAdapter() for mode in ("hsi", "aux")})
        self.evidence = ClassEvidence(classes)
        self.joint_adapter = JointCLSAdapter()

    def read(self, encoded, mode):
        adapter = None if mode == "both" else self.adapters[mode]
        native = encoded.logits if adapter is None else self.encoder.head(adapter(encoded.cls))
        return native, self.evidence(encoded, mode, self.encoder)

    def refined_joint(self, encoded, shared):
        tokens = self.joint_adapter(encoded.block2.detach())
        # Gradients pass through the native tail to the CLS write, while its
        # parameters are learned exclusively by the native objective.
        def replay(layer, x):
            if not torch.is_grad_enabled():
                return layer(x)
            weights = {name: value.detach() for name, value in layer.named_parameters()}
            return torch.func.functional_call(layer, weights, (x,), strict=True)
        for block in self.encoder.blocks[2:]:
            tokens = replay(block, tokens)
        cls = replay(self.encoder.norm, tokens)[:, 0]
        return F.log_softmax((replay(self.encoder.head, cls) + shared.detach()).float(), -1)

    def training_scores(self, hsi, aux):
        """Native supervision, shared-evidence supervision and isolated joint supervision."""
        h = self.encoder(hsi=hsi)
        joint = self.encoder(hsi, aux, hsi_donor=h.cls)
        a = self.encoder(aux=aux)
        native, shared = {}, {}
        for mode, encoded in zip(STATES, (joint, h, a)):
            native[mode], shared[mode] = self.read(encoded, mode)
        evidence = {mode: native[mode].detach() + shared[mode] for mode in STATES}
        evidence["both"] = F.log_softmax(evidence["both"].float(), -1)
        native["both"] = torch.logaddexp(F.log_softmax(h.logits.float(), -1),
                                         F.log_softmax(joint.logits.float(), -1)) - math.log(2)
        return native, evidence, self.refined_joint(joint, shared["both"])

    def forward(self, hsi=None, aux=None):
        """One score per class. Pass only physically observed, min–max scaled BCHW patches."""
        if hsi is not None and aux is not None:
            donor = self.encoder(hsi=hsi).cls
            joint = self.encoder(hsi, aux, hsi_donor=donor)
            _, shared = self.read(joint, "both")
            return self.refined_joint(joint, shared)
        encoded = self.encoder(hsi=hsi, aux=aux)
        raw, shared = self.read(encoded, "hsi" if hsi is not None else "aux")
        return raw + shared


def initial_student(dimensions, state):
    student = Student(*dimensions)
    key = "evidence.content_binding.weight"
    if tuple(state[key].shape) == (64, 128):
        state = dict(state)
        state[key] = state[key][:, :64].contiguous()
    student.load_state_dict(state, strict=True)
    return student


def load_student(path, device="cpu"):
    """Load the published inference state or a freshly trained student."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Student(*checkpoint["dimensions"])
    model.load_state_dict(checkpoint["state"], strict=True)
    if not bool(model.encoder.conditioner.fitted):
        raise ValueError("The checkpoint is missing the fitted auxiliary CDF.")
    return model.to(device).eval(), checkpoint
