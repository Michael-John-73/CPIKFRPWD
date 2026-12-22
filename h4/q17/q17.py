"""I verify the archived analysis plan and report replay progress."""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN_HASH = "45451c6f25e94b84ccb962591d61b0ba881bd7cad8b5d357b3bbe62d040640f9"
START = time.perf_counter()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    return digest(path.read_bytes())


def plan() -> dict:
    data = (HERE / "plan.json").read_bytes()
    require(digest(data.replace(b"\r\n", b"\n")) == PLAN_HASH, "Analysis plan changed")
    return json.loads(data)


def emit(percent: float, message: str) -> None:
    elapsed = time.perf_counter() - START
    remaining = elapsed * (100.0 / percent - 1)
    print(f"[ECHO] {datetime.now():%H:%M:%S} {percent:.1f}% elapsed={elapsed:.1f}s ETA={remaining:.1f}s | {message}",
          flush=True)
