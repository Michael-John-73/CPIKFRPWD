"""I verify or retrieve the exact public assets specified by the H4 manifest."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
PHOTO_PATH = re.compile(r"iNaturalist/H4_candidates/original/(\d+)\.([a-z]+)")
PHOTO_HOST = "https://inaturalist-open-data.s3.amazonaws.com/photos/"


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its root: {relative}")
    return path


def valid(path: Path, sha: str, size: int | None) -> bool:
    return path.is_file() and (size is None or path.stat().st_size == size) and file_hash(path) == sha


def fetch(path: Path, url: str, sha: str, size: int | None, download: bool) -> str:
    if valid(path, sha, size):
        return "reused"
    if not download:
        raise OSError(f"Missing or altered file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".download")
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "CPIKFRPWD-Reproduction/2.0",
                                            "Accept-Encoding": "identity"})
            with urlopen(request, timeout=45) as response, temp.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            if not valid(temp, sha, size):
                raise ValueError(f"Provider bytes differ from the frozen SHA-256: {url}")
            temp.replace(path)
            return "downloaded"
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
            retry = error.headers.get("Retry-After", "")
            time.sleep(min(60, int(retry)) if retry.isdigit() else 2 ** attempt)
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            temp.unlink(missing_ok=True)
    raise RuntimeError(f"Retry limit reached: {url}")


def read_roster() -> list[dict]:
    roster = INPUTS / "roster.jsonl"
    if file_hash(roster) != (INPUTS / "roster.sha256").read_text(encoding="ascii").strip():
        raise ValueError("The frozen H4 roster SHA-256 differs")
    rows = []
    for line in roster.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        match = PHOTO_PATH.fullmatch(row["shared_data_relpath"])
        if match is None or row["sample_id"] != "inat:" + match[1]:
            raise ValueError(f"Unexpected object identity: {row['sample_id']}")
        photo_id, extension = match.groups()
        row["original_url"] = f"{PHOTO_HOST}{photo_id}/original.{extension}"
        rows.append(row)
    if len(rows) != 74120 or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected H4 roster size or duplicate photo")
    return rows


def assets(root: Path, download: bool) -> None:
    spec = json.loads((INPUTS / "detector_assets.json").read_text(encoding="utf-8"))
    checkout = checked_path(root, "vendor/ssl_watermarking")
    if not (checkout / ".git").exists():
        if not download:
            raise OSError(f"Missing pinned vendor checkout: {checkout}")
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", spec["checkout"], str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", spec["commit"]], check=True)
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if commit != spec["commit"]:
        raise ValueError(f"Vendor checkout commit mismatch: {commit}")
    for name, meta in spec["files"].items():
        path = checked_path(root, name)
        status = fetch(path, meta.get("origin", ""), meta["sha256"], None,
                       download and "origin" in meta)
        print(f"[ECHO] {datetime.now():%H:%M:%S} | {status} | {name}", flush=True)


def check_photos(rows: list[dict], root: Path, workers: int, download: bool,
                 size_only: bool) -> None:
    started = time.monotonic()
    stop = HERE / "raw" / "STOP"
    total = len(rows)
    failures = []
    counts = {"reused": 0, "downloaded": 0, "size verified": 0}

    def process(row: dict):
        if stop.exists():
            return "paused", ""
        path = checked_path(root, row["shared_data_relpath"])
        try:
            if size_only:
                if path.stat().st_size != row["bytes"]:
                    raise ValueError(f"Byte count differs: {path}")
                return "size verified", ""
            return fetch(path, row["original_url"], row["sha256"], row["bytes"], download), ""
        except (OSError, ValueError) as error:
            return "failed", f"{row['sample_id']} {row['original_url']} {error}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, total, 128):
            window = rows[start:start + 128]
            for status, reason in pool.map(process, window):
                if status == "paused":
                    raise SystemExit("Paused: remove h4/raw/STOP and rerun to verify and reuse completed files.")
                if status == "failed":
                    failures.append(reason)
                else:
                    counts[status] += 1
            done = start + len(window)
            elapsed = time.monotonic() - started
            bars = int(20 * done / total)
            print(f"[ECHO] {datetime.now():%H:%M:%S} [{'#'*bars}{'-'*(20-bars)}] {done}/{total} "
                  f"| elapsed={elapsed:.1f}s | ETA={elapsed*(total-done)/done:.1f}s "
                  f"| failed={len(failures)}", flush=True)
    report = dict(rows=total, scope="size" if size_only else "sha256", counts=counts, failures=failures)
    target = HERE / "raw" / "asset_verification.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(f"{len(failures)} assets require attention. See {target}. Frozen images cannot be replaced.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--scope", choices=("spot", "full"), default="spot")
    parser.add_argument("--download", action="store_true", help="Fetch only missing or altered inputs.")
    parser.add_argument("--size-only", action="store_true", help="Check existing photo sizes without hashing.")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    args = parser.parse_args()
    if not (args.data_root or args.asset_root) or args.size_only and args.download:
        parser.error("Give --data-root or --asset-root. Use --size-only without --download.")
    if args.asset_root:
        assets(args.asset_root, args.download)
    if args.data_root:
        rows = read_roster()
        if args.scope == "spot":
            fits = {"F00_160", "F01_160", "F02_160"}
            rows = [r for r in rows if r["role"] in fits
                    or r["role"] in ("C", "V1", "V2") and r["role_ordinal"] < 512]
        check_photos(rows, args.data_root, args.workers, args.download, args.size_only)


if __name__ == "__main__":
    main()
