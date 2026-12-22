"""Detector side of the pipeline: image decoding (CPU I/O), frozen FP32 feature extraction and strict scoring (GPU).

* Decoding a registered file (read bytes, verify size and SHA-256, PIL decode) is file I/O and stays on the CPU.
* The official preprocessing ``ToTensor + Normalize`` is executed on the GPU with true (non-reciprocal) float32
  division, which is bit-identical to the CPU transform; the ResNet-50 + whitening forward and the strict
  hypercone scoring run on the GPU in FP32 with TF32 disabled.
"""
from __future__ import annotations

import hashlib
import io
import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from . import contracts as C
from . import gpu

EXTRACT_BATCH = 64          # frozen detector group size (reports/local_gpu_profile.json recommended_batch)
SCORE_CHUNK = 512           # logical chunk of the registered scoring protocol
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EPS = 2.0 ** -11            # enclosure slack of the FP32 strict scorer (scripts: score_p51_events.py)
CALLS = {"extract_rows": 0, "images": 0}   # process-wide detector access counters (Y04 must end with zero)


@dataclass(frozen=True)
class ImageItem:
    sample_id: str
    path: str
    sha256: str | None = None
    size: int | None = None


class ImageFailure(C.NeedsInput):
    def __init__(self, item: ImageItem, reason: str):
        super().__init__("IMAGE_UNAVAILABLE", f"{item.sample_id}: {reason}", affected=item.sample_id,
                         expected=item.sha256, observed=reason,
                         action=f"등록된 원본 이미지 {item.sample_id} ({item.path})를 기대 SHA-256 {item.sha256}로 복구한 뒤 재개하십시오.")


# --------------------------------------------------------------------------- decoding (CPU I/O)
def read_verified_bytes(item: ImageItem) -> bytes:
    try:
        data = Path(item.path).read_bytes()
    except OSError as error:
        raise ImageFailure(item, f"cannot read file: {error}") from error
    if item.size is not None and len(data) != item.size:
        raise ImageFailure(item, f"size {len(data)} != registered {item.size}")
    if item.sha256 is not None and hashlib.sha256(data).hexdigest() != item.sha256:
        raise ImageFailure(item, "SHA-256 differs from the registered image")
    return data


def decode_rgb(data: bytes, max_pixels: int = 40_000_000) -> np.ndarray:
    """PIL decode to uint8 RGB [H,W,3] (identical to ``im.convert('RGB')`` of the official path)."""
    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > max_pixels:
            raise ValueError("image exceeds the frozen pixel limit")
        return np.array(image.convert("RGB"), dtype=np.uint8)


def load_item(item: ImageItem, max_pixels: int = 40_000_000) -> np.ndarray:
    data = read_verified_bytes(item)
    try:
        return decode_rgb(data, max_pixels)
    except Exception as error:
        raise ImageFailure(item, f"decode failed: {error}") from error


class Prefetcher:
    """Ordered, bounded read-ahead of decoded images; the committing consumer sees registered order."""

    def __init__(self, items: Sequence[ImageItem], *, workers: int = 8, window: int = 256,
                 loader: Callable[[ImageItem], np.ndarray] | None = None):
        self.items = list(items)
        self.loader = loader or load_item
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers))
        self.window = max(1, window)
        self._pending: list = []
        self._next = 0
        self._cancelled = False

    def _fill(self) -> None:
        while not self._cancelled and self._next < len(self.items) and len(self._pending) < self.window:
            self._pending.append(self.pool.submit(self.loader, self.items[self._next]))
            self._next += 1

    def __iter__(self):
        try:
            self._fill()
            while self._pending:
                future = self._pending.pop(0)
                self._fill()
                yield future.result()
        finally:
            self.close()

    def close(self) -> None:
        self._cancelled = True
        for future in self._pending:
            future.cancel()
        self._pending.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)


# ----------------------------------------------------------------------------- GPU transform
class GpuTransform:
    """Official ``ToTensor`` + ``Normalize`` (ImageNet) on the GPU, bit-identical to the CPU pipeline."""

    def __init__(self):
        torch = gpu.require_cuda()
        self.torch = torch
        dev = torch.device("cuda", 0)
        self.device = dev
        # tensor operands (not Python scalars): CUDA would otherwise multiply by the reciprocal
        self.d255 = torch.tensor(255.0, dtype=torch.float32, device=dev)
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=dev).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=dev).view(3, 1, 1)

    def __call__(self, rgb: np.ndarray):
        torch = self.torch
        tensor = torch.from_numpy(rgb).pin_memory().to(self.device, non_blocking=True)
        x = tensor.permute(2, 0, 1).to(torch.float32).contiguous()
        x = torch.div(x, self.d255)
        x = torch.sub(x, self.mean)
        return torch.div(x, self.std)


# ------------------------------------------------------------------------------ detectors
class Detector:
    dimension = 2048
    name = "abstract"

    def extract(self, arrays: Sequence[np.ndarray]):
        """Features float32 CUDA [len(arrays), 2048] for one registered group (frozen grouping rule)."""
        raise NotImplementedError

    def identity(self) -> dict:
        raise NotImplementedError


def official_commit(repo: Path) -> str:
    """HEAD commit of the pinned official checkout, read from the .git files (no git executable needed)."""
    git = Path(repo) / ".git"
    head = (git / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref:"):
        return head
    ref = head.split(":", 1)[1].strip()
    path = git / ref
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
        if line.endswith(" " + ref):
            return line.split()[0]
    raise C.ContractError("cannot resolve the official checkout commit")


# Vendor modules of the pinned official commit whose content defines the registered detector arithmetic
# (SHA-256 recorded in reports/P39_repair/fixed_study/p41_protocol_lock.json).
VENDOR_MODULE_SHA256 = {
    "decode.py": "96aa1e7414bcc5c864e448c6940556cf7e383bc7c64e861fec4e70f4d134321e",
    "utils.py": "a909f355929894e6dc3fcd17b22485c5d93edd01f463b0f96fb0a48e2ad528cd",
    "utils_img.py": "4393c573df0215b3d118f8fefe8638628b0038e7cf01c10bbbe1e4a3fab9c59b",
}


class FrozenDetector(Detector):
    """The official Fernandez 0-bit DINO ResNet-50 + 2048-d whitening, FP32, built exactly like ``SSLAdapter``
    (same strict checkpoint loading and whitening rule) but without the git executable: the pinned commit is read
    from the ``.git`` files and the three vendor modules are verified by SHA-256 instead of ``git status``."""

    name = "dino_r50_whitening"

    def __init__(self, assets: dict):
        from sl02.ssl_adapter import _clean_encoder_state, _load_pinned_checkpoint
        torch = self.torch = gpu.require_cuda()
        import torchvision
        c = self.assets = dict(assets)
        repo = Path(c["official_repo"]).resolve(strict=True)
        commit = official_commit(repo)
        C.require(len(c["official_commit"]) == 40 and commit.lower() == c["official_commit"].lower(),
                  "official checkout commit differs from the registered commit")
        for name, expected in VENDOR_MODULE_SHA256.items():
            C.require(C.sha256_file(repo / name) == expected, f"official vendor module changed: {name}")
        for key in ("encoder", "whitening"):
            C.require(C.sha256_file(c[key + "_path"]).lower() == c[key + "_sha256"].lower(), f"{key} SHA-256 mismatch")
        C.require(c.get("device", "cuda") == "cuda" and c.get("dtype", "float32") == "float32",
                  "CUDA float32 required; CPU fallback forbidden")
        backbone = torchvision.models.resnet50(weights=None)
        backbone.fc = torch.nn.Identity()
        cleaned, removed, projection_removed = _clean_encoder_state(_load_pinned_checkpoint(torch, c["encoder_path"]))
        expected_state = backbone.state_dict()
        C.require(set(cleaned) == set(expected_state), "strict encoder keys mismatch")
        C.require(all(tuple(cleaned[k].shape) == tuple(expected_state[k].shape) and cleaned[k].dtype == expected_state[k].dtype
                      for k in expected_state), "encoder tensor shape/dtype mismatch")
        C.require(all(not v.is_floating_point() or bool(torch.isfinite(v).all()) for v in cleaned.values()),
                  "non-finite encoder state")
        backbone.load_state_dict(cleaned, strict=True)
        white = _load_pinned_checkpoint(torch, c["whitening_path"])
        C.require(isinstance(white, dict) and {"weight", "bias"} <= set(white), "whitening weight/bias required")
        weight, bias = white["weight"], white["bias"]
        C.require(weight.ndim == 2 and bias.ndim == 1 and len(bias) == weight.shape[0] and weight.shape[1] == 2048
                  and bool(torch.isfinite(weight).all()) and bool(torch.isfinite(bias).all()), "whitening shape/finite mismatch")
        dim = int(weight.shape[1])
        layer = torch.nn.Linear(dim, int(weight.shape[0]))
        with torch.no_grad():
            layer.weight.copy_(dim * weight)
            layer.bias.copy_(dim * bias)
        model = torch.nn.Sequential(backbone, layer).to("cuda", dtype=torch.float32).eval()
        model.requires_grad_(False)
        self.model = model.to(memory_format=torch.channels_last)
        self.dimension = int(weight.shape[0])
        self.transform = GpuTransform()
        self.max_pixels = c["max_image_pixels"]
        self.load_report = {"official_commit": commit, "vendor_modules_sha256": VENDOR_MODULE_SHA256,
                            "encoder_sha256": c["encoder_sha256"], "whitening_sha256": c["whitening_sha256"],
                            "removed_classifier_keys": removed, "removed_unused_DINO_projection_keys": projection_removed,
                            "whitening_rule": "D*weight,D*bias; D=weight.shape[1]", "dimension": self.dimension,
                            "dtype": "float32", "tf32": False, "group": EXTRACT_BATCH,
                            "total_parameters": sum(p.numel() for p in self.model.parameters())}

    def identity(self) -> dict:
        return {"detector": self.name, "assets": {k: self.assets[k] for k in sorted(self.assets)},
                "load_report": self.load_report, "env": gpu.environment()}

    def extract(self, arrays: Sequence[np.ndarray]):
        torch = self.torch
        pictures = [self.transform(a) for a in arrays]
        with torch.inference_mode():
            if len({tuple(p.shape) for p in pictures}) == 1:
                batch = torch.stack(pictures).contiguous(memory_format=torch.channels_last)
                values = self.model(batch)
            else:
                # frozen rule: different transformed sizes are forwarded one image at a time
                values = torch.cat([self.model(p.unsqueeze(0)) for p in pictures], dim=0)
        return values


class FixtureDetector(Detector):
    """Deterministic stand-in detector for Fixture runs: fixed spectral projection of RGB pixels (GPU)."""

    name = "fixture_projection"

    def __init__(self, seed_words=("PAPER9-H4H5-fixture", "detector"), side: int = 16):
        from .gpu_rng import CounterRng
        torch = gpu.require_cuda()
        self.torch = torch
        self.side = side
        self.in_dim = 3 * side * side
        rng = CounterRng(*seed_words)
        counter = torch.arange(self.in_dim * 2048, device="cuda", dtype=torch.int64)
        raw = rng.normal(counter).view(self.in_dim, 2048)
        # decaying spectrum: a few strong directions dominate, as for real whitened features
        decay = (torch.arange(1, 2049, device="cuda", dtype=torch.float64) ** -0.85)
        self.matrix = (raw * decay[None, :]).to(torch.float32)

    def identity(self) -> dict:
        return {"detector": self.name, "side": self.side, "matrix_sha256": C.array_digest(self.matrix, "<f4"),
                "env": gpu.environment()}

    def features_from_pix(self, pix):
        """Features of pooled pixel vectors [N, 3*side*side] (uint8 values, channel-first order)."""
        x = (pix.to(self.torch.float32) - 127.5) / 127.5
        return x @ self.matrix

    def extract(self, arrays: Sequence[np.ndarray]):
        torch = self.torch
        outputs = []
        for array in arrays:
            x = torch.from_numpy(array).to("cuda").to(torch.float32)
            x = x.permute(2, 0, 1).unsqueeze(0)
            x = torch.nn.functional.adaptive_avg_pool2d(x, self.side).reshape(1, -1)
            x = (x - 127.5) / 127.5
            outputs.append(x @ self.matrix)
        return torch.cat(outputs, dim=0)


# -------------------------------------------------------------------------- feature extraction
def extract_rows(detector: Detector, items: Sequence[ImageItem], *, workers: int = 8, group: int = EXTRACT_BATCH,
                 loader: Callable[[ImageItem], np.ndarray] | None = None,
                 on_group: Callable[[int, int], None] | None = None, oom: gpu.OomGuard | None = None):
    """Features float32 CUDA [len(items), D] following the frozen grouping: consecutive ``group`` rows form one
    detector call (one batch when all shapes agree, otherwise per-image calls).

    The batch composition is part of the numerics, so an out-of-memory condition frees caches and *waits*
    (``OomGuard(shrink=False)``) instead of changing the group size.
    """
    torch = gpu.require_cuda()
    CALLS["extract_rows"] += 1
    CALLS["images"] += len(items)
    out = torch.empty((len(items), detector.dimension), dtype=torch.float32, device="cuda")
    if not len(items):
        return out
    loader = loader or (lambda item: load_item(item, getattr(detector, "max_pixels", 40_000_000)))
    oom = oom or gpu.OomGuard("detector batch", group, shrink=False)
    prefetch = Prefetcher(items, workers=workers, window=max(2 * group, 128), loader=loader)
    buffer: list[np.ndarray] = []
    done = 0
    for array in prefetch:
        buffer.append(array)
        if len(buffer) == group or done + len(buffer) == len(items):
            arrays, buffer = buffer, []
            features = oom.run(lambda _size, arrays=arrays: detector.extract(arrays))
            if features.shape != (len(arrays), detector.dimension) or features.dtype != torch.float32:
                raise C.ContractError("detector returned an unexpected shape/dtype")
            out[done:done + len(arrays)] = features
            done += len(arrays)
            if on_group:
                on_group(done, len(items))
    finite = torch.isfinite(out).all(dim=1)
    nonzero = (out != 0).any(dim=1)
    if not bool((finite & nonzero).all()):
        bad = (~(finite & nonzero)).nonzero().flatten().tolist()
        item = items[bad[0]]
        raise ImageFailure(item, "non-finite or zero feature vector")
    return out


# --------------------------------------------------------------------------- strict scoring
class StrictScorer:
    """Strict ``R > 0`` events for float32 features against fixed keys; GPU only.

    Pairs well separated from the cone boundary are classified by a float64 enclosure of the frozen FP32
    arithmetic; the remaining pairs are re-evaluated with the vendor's scalar FP32 operations
    (``rho * dot**2 - norm**2``), so the result equals the official detector bit for bit.
    """

    def __init__(self, keys, angle: float):
        torch = gpu.require_cuda()
        self.torch = torch
        self.keys32 = torch.as_tensor(keys).to("cuda", torch.float32)
        self.keys64 = self.keys32.double()
        self.rho_value = 1.0 + math.tan(angle) ** 2
        self.rho = torch.tensor(self.rho_value, dtype=torch.float32, device="cuda")
        self.key_norm = self.keys64.norm(dim=1)
        if not bool(torch.isfinite(self.keys64).all() & ((self.key_norm - 1).abs() < EPS).all()):
            raise C.ContractError("invalid key length for the strict scorer")
        if not (1.0 < float(self.rho) <= 2.0 ** 16):
            raise C.ContractError("acceptance coefficient outside the validated FP32 range")

    def exact_scores(self, features, pairs):
        torch = self.torch
        rows = []
        for i, j in pairs:
            f = features[i:i + 1]
            k = self.keys32[j:j + 1]
            dot = (f @ k.T).squeeze()
            rows.append(self.rho * dot ** 2 - torch.norm(f, dim=-1) ** 2)
        return torch.stack(rows).reshape(-1)

    def events(self, features):
        """bool[B,192] events, number of pairs rechecked by the scalar path, strict-zero count."""
        torch = self.torch
        with torch.inference_mode():
            ft = features.to("cuda", torch.float32)
            fd = ft.double()
            length2 = (fd * fd).sum(dim=-1)
            if not bool(torch.isfinite(length2).all() & (length2 >= 2.0 ** -60).all() & (length2 <= 2.0 ** 60).all()):
                raise C.ContractError("feature norm outside the validated FP32 range; no event emitted")
            projected = (fd @ self.keys64.T).abs() / length2.sqrt()[:, None]
            delta = EPS * self.key_norm[None, :]
            rho = self.rho.double()
            lo = (projected - delta).clamp_min(0).square() * rho * (1 - EPS) - (1 + EPS)
            hi = (projected + delta).square() * rho * (1 + EPS) - (1 - EPS)
            event = lo > 0
            uncertain = (lo <= 0) & (hi >= 0)
            indices = uncertain.nonzero()
            ties = 0
            if len(indices):
                scores = self.exact_scores(ft, indices.tolist())
                if not bool(torch.isfinite(scores).all()):
                    raise C.ContractError("non-finite official FP32 boundary score; no event emitted")
                ties = int((scores == 0).sum().item())
                event[indices[:, 0], indices[:, 1]] = scores > 0
            return event, int(len(indices)), ties

    def scalar_events(self, features, pairs):
        """Reference: vendor scalar arithmetic for chosen (row, key) pairs (boundary audit)."""
        return self.exact_scores(features, pairs) > 0
