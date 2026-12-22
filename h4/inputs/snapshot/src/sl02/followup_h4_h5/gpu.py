"""GPU-only compute environment: CUDA checks, VRAM budgeting and out-of-memory back-off.

All numerical work of the H4/H5 pipeline is dispatched to the CUDA device configured here.
Out-of-memory conditions never abort a run silently: the failing unit is retried with a smaller
tile (when the arithmetic allows it), or after the memory has been released, and every event is
reported through the ``on_event`` callback so that the console and the log show it.
"""
from __future__ import annotations

import gc
import time
from typing import Any, Callable

from .contracts import NeedsInput

GIB = 1024 ** 3


class GpuUnavailable(NeedsInput):
    def __init__(self, message: str = "CUDA GPU를 사용할 수 없습니다."):
        super().__init__("GPU_UNAVAILABLE", message, affected="CUDA device",
                         expected="CUDA 12.8 build of PyTorch and an NVIDIA RTX GPU",
                         observed="torch.cuda.is_available() is False",
                         action="NVIDIA 드라이버와 공용 Python의 CUDA 빌드 PyTorch를 확인하고 같은 명령으로 재개하십시오.")


class GpuMemoryExhausted(NeedsInput):
    def __init__(self, unit: str, tried: int, free: int, total: int):
        super().__init__("GPU_MEMORY_EXHAUSTED", f"{unit}: 최소 크기 {tried}에서도 VRAM이 부족합니다.",
                         affected=unit, expected="free VRAM for the minimum tile",
                         observed=f"free {free / GIB:.2f} GiB of {total / GIB:.2f} GiB",
                         action="다른 GPU 프로그램을 종료한 뒤 같은 재개 명령을 실행하십시오. 마지막 검증된 청크부터 이어집니다.")


def torch_module():
    import torch
    return torch


def is_oom(error: BaseException) -> bool:
    torch = torch_module()
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    text = str(error).lower()
    return isinstance(error, RuntimeError) and ("out of memory" in text or "cublas_status_alloc_failed" in text
                                                or "cudnn_status_alloc_failed" in text
                                                or "cuda error: out of memory" in text)


def require_cuda(*, strict_fp32: bool = True):
    """Return the torch module with CUDA verified and the FP32 policy applied."""
    try:
        torch = torch_module()
    except Exception as error:  # pragma: no cover - import failure is environmental
        raise GpuUnavailable(f"PyTorch를 불러오지 못했습니다: {error}") from error
    if not torch.cuda.is_available():
        raise GpuUnavailable()
    if strict_fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    return torch


def device():
    return require_cuda().device("cuda", 0)


def free_memory() -> None:
    gc.collect()
    torch = torch_module()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def environment() -> dict:
    """Identity of the compute stack; recorded in Y00 and sealed in Y03."""
    torch = require_cuda(strict_fp32=False)
    prop = torch.cuda.get_device_properties(0)
    import numpy
    import platform
    try:
        import torchvision
        tv = torchvision.__version__
    except Exception:  # pragma: no cover
        tv = None
    return {"gpu": prop.name, "capability": list(torch.cuda.get_device_capability(0)),
            "vram_bytes": int(prop.total_memory), "cuda": torch.version.cuda, "torch": torch.__version__,
            "torchvision": tv, "numpy": numpy.__version__, "python": platform.python_version(),
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32), "arch_list": torch.cuda.get_arch_list()}


_SMI_FAILED = False
_UTIL_CACHE = (0.0, None)


def _utilization() -> int | None:
    """GPU utilisation in percent: NVML through torch, then ``nvidia-smi``; None when neither works."""
    global _SMI_FAILED, _UTIL_CACHE
    torch = torch_module()
    try:
        return int(torch.cuda.utilization())
    except Exception:
        pass
    if _SMI_FAILED:
        return None
    now = time.monotonic()
    if now - _UTIL_CACHE[0] < 2.0:
        return _UTIL_CACHE[1]
    try:
        import subprocess
        text = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5, check=True).stdout.split()[0]
        value = int(text)
    except Exception:
        _SMI_FAILED = True
        return None
    _UTIL_CACHE = (now, value)
    return value


def status() -> dict:
    """Live GPU numbers shown in the console: device-wide VRAM, this process and utilisation."""
    torch = torch_module()
    if not torch.cuda.is_available():
        return {"available": False}
    free, total = torch.cuda.mem_get_info()
    util = _utilization()
    return {"available": True, "name": torch.cuda.get_device_name(0), "total": int(total), "free": int(free),
            "used": int(total - free), "allocated": int(torch.cuda.memory_allocated()),
            "reserved": int(torch.cuda.memory_reserved()), "peak": int(torch.cuda.max_memory_allocated()),
            "utilization": util}


def format_status(info: dict | None = None) -> str:
    info = info or status()
    if not info.get("available"):
        return "GPU 없음"
    util = "n/a" if info["utilization"] is None else f"{info['utilization']}%"
    short = info["name"].replace("NVIDIA GeForce ", "")
    return (f"GPU {short} {util} | VRAM {info['used'] / GIB:.1f}/{info['total'] / GIB:.1f} GiB"
            f" (프로세스 {info['reserved'] / GIB:.1f})")


def budget_bytes(fraction: float = 0.60, *, reserve: int = 512 * 1024 ** 2) -> int:
    """Bytes a single kernel working set may use right now (fraction of the *currently free* VRAM)."""
    torch = torch_module()
    free, _ = torch.cuda.mem_get_info()
    return max(64 * 1024 ** 2, int((free - reserve) * fraction))


def plan_tile(bytes_per_item: int, *, fraction: float = 0.60, floor: int = 1, cap: int | None = None) -> int:
    """Largest number of items whose working set fits the VRAM budget (maximises GPU occupancy)."""
    items = max(floor, budget_bytes(fraction) // max(1, int(bytes_per_item)))
    return min(items, cap) if cap else items


class OomGuard:
    """Run ``fn(size)`` for tile-size ``size``; on OOM shrink the tile and continue without stopping.

    * ``shrink=True``  (arithmetic is tile independent): halve the tile until ``minimum``.
    * ``shrink=False`` (e.g. the frozen detector batch): keep the size, free caches and wait.
    After ``patience`` seconds without success a :class:`GpuMemoryExhausted` is raised so that the
    run stops as NEEDS_INPUT with the exact resume command; completed units are preserved.
    """

    def __init__(self, name: str, initial: int, *, minimum: int = 1, shrink: bool = True,
                 patience: float = 600.0, on_event: Callable[[dict], None] | None = None,
                 grow_after: int = 8):
        self.name = name
        self.initial = max(1, int(initial))
        self.size = self.initial
        self.minimum = max(1, int(minimum))
        self.shrink = shrink
        self.patience = patience
        self.on_event = on_event or (lambda event: None)
        self.grow_after = grow_after
        self.events: list[dict] = []
        self._clean = 0

    def _emit(self, **event: Any) -> None:
        event = {"unit": self.name, "time": time.time(), **event}
        self.events.append(event)
        self.on_event(event)

    def run(self, fn: Callable[[int], Any]) -> Any:
        waited_since: float | None = None
        delay = 0.5
        while True:
            try:
                result = fn(self.size)
            except BaseException as error:
                if not is_oom(error):
                    raise
                free_memory()
                info = status()
                if self.shrink and self.size > self.minimum:
                    old = self.size
                    self.size = max(self.minimum, self.size // 2)
                    self._clean = 0
                    self._emit(kind="oom_shrink", old=old, new=self.size, free=info.get("free"))
                    continue
                waited_since = waited_since or time.monotonic()
                if time.monotonic() - waited_since > self.patience:
                    raise GpuMemoryExhausted(self.name, self.size, info.get("free", 0), info.get("total", 0)) from error
                self._emit(kind="oom_wait", size=self.size, free=info.get("free"), waited=time.monotonic() - waited_since)
                time.sleep(delay)
                delay = min(10.0, delay * 2)
                continue
            self._clean += 1
            if self.shrink and self.size < self.initial and self._clean >= self.grow_after:
                self.size = min(self.initial, self.size * 2)
                self._clean = 0
                self._emit(kind="grow", new=self.size)
            return result
